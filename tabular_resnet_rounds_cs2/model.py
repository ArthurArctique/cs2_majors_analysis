"""PyTorch Tabular ResNet with Entity Embeddings, optional PLR periodic encoding, and HF serialization."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file


def compute_embedding_dim(cardinality: int, max_dim: int = 24) -> int:
    """Heuristic embedding size tailored to compact tabular datasets."""
    return min(max_dim, max(4, int(round(1.6 * (cardinality ** 0.56)))))


@dataclass
class TabularResNetConfig:
    """Configuration serialized to config.json alongside model.safetensors."""

    num_features: int
    cat_cardinalities: List[int]
    cat_cols: List[str] = field(default_factory=list)
    cat_emb_dims: Optional[List[int]] = None
    d_hidden: int = 96
    n_blocks: int = 2
    dropout: float = 0.35
    embedding_dropout: float = 0.30
    identity_cat_cols: List[str] = field(
        default_factory=lambda: ["equipe_T", "equipe_CT", "awper_T", "awper_CT"]
    )
    use_periodic_embeddings: bool = False
    periodic_n_bins: int = 8
    periodic_sigma: float = 1.0
    periodic_out_dim: int = 2
    # Calibration & decision threshold metadata (saved in config.json for predict.py)
    logit_offset: float = 0.0
    calibrator_type: str = "none"
    calibrator_a: float = 1.0
    calibrator_b: float = 0.0
    optimal_threshold: float = 0.5
    task: str = "no_plant_winner"
    label_map: Dict[str, str] = field(default_factory=dict)
    architecture: str = "TabularResNet"

    def __post_init__(self) -> None:
        if self.cat_emb_dims is None:
            self.cat_emb_dims = [compute_embedding_dim(c) for c in self.cat_cardinalities]

    def to_json(self, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path: Path) -> "TabularResNetConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


class PeriodicEmbeddings(nn.Module):
    """Lightweight PLR-style periodic numerical encoding (Gorishniy et al., 2022)."""

    def __init__(self, num_features: int, n_bins: int = 8, sigma: float = 1.0, out_dim: int = 2) -> None:
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(num_features, n_bins) * sigma)
        self.proj = nn.Linear(2 * n_bins, out_dim)
        self.act = nn.SiLU()

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        # x_num: [B, D] -> v: [B, D, n_bins]
        v = 2.0 * math.pi * x_num.unsqueeze(-1) * self.freqs.unsqueeze(0)
        sc = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)  # [B, D, 2*n_bins]
        h = self.act(self.proj(sc))  # [B, D, out_dim]
        return h.flatten(start_dim=1)  # [B, D * out_dim]


class ResNetBlock(nn.Module):
    """Pre-norm tabular residual block: LayerNorm -> Linear -> SiLU -> Dropout -> Linear -> Dropout."""

    def __init__(self, d_hidden: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_hidden)
        self.fc1 = nn.Linear(d_hidden, d_hidden)
        self.act = nn.SiLU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop1(h)
        h = self.fc2(h)
        h = self.drop2(h)
        return residual + h


class TabularResNet(nn.Module):
    """Pure-PyTorch Tabular ResNet with Entity Embeddings, optional PLR, and HF serialization."""

    def __init__(self, config: TabularResNetConfig) -> None:
        super().__init__()
        self.config = config

        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=card, embedding_dim=dim)
            for card, dim in zip(config.cat_cardinalities, config.cat_emb_dims or [])
        ])

        identity_set = set(config.identity_cat_cols)
        self.emb_dropouts = nn.ModuleList([
            nn.Dropout(
                config.embedding_dropout
                if (i < len(config.cat_cols) and config.cat_cols[i] in identity_set)
                else config.embedding_dropout * 0.5
            )
            for i in range(len(config.cat_cardinalities))
        ])

        self.periodic_enc: Optional[PeriodicEmbeddings] = None
        num_out_dim = config.num_features
        if config.use_periodic_embeddings and config.num_features > 0:
            self.periodic_enc = PeriodicEmbeddings(
                num_features=config.num_features,
                n_bins=config.periodic_n_bins,
                sigma=config.periodic_sigma,
                out_dim=config.periodic_out_dim,
            )
            num_out_dim += config.num_features * config.periodic_out_dim

        total_emb_dim = sum(config.cat_emb_dims or [])
        d_in = num_out_dim + total_emb_dim

        self.input_layer = nn.Linear(d_in, config.d_hidden)
        self.blocks = nn.ModuleList([
            ResNetBlock(config.d_hidden, config.dropout)
            for _ in range(config.n_blocks)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(config.d_hidden),
            nn.SiLU(),
            nn.Linear(config.d_hidden, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        parts = [x_num]
        if self.periodic_enc is not None:
            parts.append(self.periodic_enc(x_num))

        for i, (emb, drop) in enumerate(zip(self.embeddings, self.emb_dropouts)):
            e = emb(x_cat[:, i])
            e = drop(e)
            parts.append(e)

        x = torch.cat(parts, dim=1) if len(parts) > 1 else x_num
        h = self.input_layer(x)
        for block in self.blocks:
            h = block(h)
        logits = self.head(h).squeeze(-1)
        return logits

    def save_pretrained(self, save_dir: Path | str) -> None:
        """Save model weights in safetensors format + config.json (Hugging Face style)."""
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.config.to_json(out / "config.json")
        state_dict = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state_dict, str(out / "model.safetensors"))

    @classmethod
    def from_pretrained(cls, load_dir: Path | str, device: str | torch.device = "cpu") -> "TabularResNet":
        """Load model from config.json and model.safetensors."""
        in_dir = Path(load_dir)
        config = TabularResNetConfig.from_json(in_dir / "config.json")
        model = cls(config)
        state_dict = load_file(str(in_dir / "model.safetensors"), device=str(device))
        model.load_state_dict(state_dict)
        model.to(device)
        return model


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def apply_logit_calibration(logits: np.ndarray, config: TabularResNetConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Apply pos_weight offset and post-hoc Platt/Temperature calibration to raw logits."""
    logits_corr = logits - float(config.logit_offset)
    probs_uncal = _sigmoid_np(logits_corr)
    logits_cal = float(config.calibrator_a) * logits_corr + float(config.calibrator_b)
    probs_cal = _sigmoid_np(logits_cal)
    return probs_uncal.astype(np.float32), probs_cal.astype(np.float32)
