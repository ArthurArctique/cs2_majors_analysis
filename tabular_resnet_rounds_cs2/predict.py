"""Inference script for Tabular ResNet checkpoints (calibrated ensemble over saved CV folds)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd
import polars as pl
import torch

from data import FoldPreprocessor, ensure_diff_features_pd
from model import TabularResNet, apply_logit_calibration


def predict_dataframe(
    df: Union[pl.DataFrame, pd.DataFrame],
    checkpoints_dir: Union[str, Path],
    batch_size: int = 512,
    device: Optional[str] = None,
    threshold: Optional[float] = None,
) -> pd.DataFrame:
    """Run calibrated ensemble inference across all fold checkpoints in checkpoints_dir."""
    if isinstance(df, pl.DataFrame):
        str_cols = [c for c, dt in df.schema.items() if dt == pl.String or dt == pl.Utf8]
        if str_cols:
            df = df.with_columns([pl.col(c).str.strip_chars().alias(c) for c in str_cols])
        pdf = df.to_pandas()
    else:
        pdf = df.copy()
        for c in pdf.select_dtypes(include=["object", "string"]).columns:
            pdf[c] = pdf[c].fillna("<MISSING>").astype(str).str.strip()

    ckpt_root = Path(checkpoints_dir)
    fold_dirs = sorted([d for d in ckpt_root.iterdir() if d.is_dir() and (d / "model.safetensors").exists()])
    if not fold_dirs:
        raise FileNotFoundError(f"Aucun checkpoint trouvé dans {ckpt_root}")

    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

    fold_probs_cal: List[np.ndarray] = []
    fold_probs_raw: List[np.ndarray] = []
    saved_thresholds: List[float] = []
    label_map = {}

    for fdir in fold_dirs:
        prep = FoldPreprocessor.load(fdir / "preprocessor.pkl")
        model = TabularResNet.from_pretrained(fdir, device=dev)
        model.eval()
        label_map = model.config.label_map
        saved_thresholds.append(float(model.config.optimal_threshold))

        pdf_fold = pdf
        if any(c.startswith("diff_") for c in prep.num_cols):
            pdf_fold = ensure_diff_features_pd(pdf_fold)

        for c in prep.cat_cols:
            if c in pdf_fold.columns:
                pdf_fold[c] = pdf_fold[c].fillna("<MISSING>").astype(str).str.strip()

        x_num, x_cat = prep.transform(pdf_fold)
        logits_chunks = []
        with torch.no_grad():
            for start in range(0, len(x_num), batch_size):
                end = min(start + batch_size, len(x_num))
                xb_num = torch.from_numpy(x_num[start:end]).to(dev)
                xb_cat = torch.from_numpy(x_cat[start:end]).to(dev)
                logits_chunks.append(model(xb_num, xb_cat).cpu().numpy())

        logits = np.concatenate(logits_chunks, axis=0)
        p_raw, p_cal = apply_logit_calibration(logits, model.config)
        fold_probs_raw.append(p_raw)
        fold_probs_cal.append(p_cal)

    mean_prob = np.mean(fold_probs_cal, axis=0)
    mean_prob_raw = np.mean(fold_probs_raw, axis=0)
    used_thr = float(threshold) if threshold is not None else float(np.mean(saved_thresholds))
    pred_class = (mean_prob >= used_thr).astype(np.int64)

    out = pdf[[c for c in ["major", "match", "carte", "round"] if c in pdf.columns]].copy()
    out["prob_class_1_raw"] = mean_prob_raw
    out["prob_class_1"] = mean_prob
    out["threshold_used"] = used_thr
    out["pred_class"] = pred_class
    if label_map:
        out["pred_label"] = [label_map.get(str(int(c)), str(int(c))) for c in pred_class]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Inférence Tabular ResNet calibré sur un fichier .parquet.")
    parser.add_argument("--input_path", type=str, required=True, help="Chemin vers le fichier .parquet à prédire")
    parser.add_argument("--checkpoints_dir", type=str, required=True, help="Dossier checkpoints/ d'un run")
    parser.add_argument("--output_path", type=str, default="predictions.parquet", help="Fichier de sortie (.parquet ou .csv)")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=None, help="Seuil optionnel (défaut: seuil optimal sauvegardé)")
    args = parser.parse_args()

    df = pl.read_parquet(args.input_path)
    out_df = predict_dataframe(df, args.checkpoints_dir, batch_size=args.batch_size, threshold=args.threshold)

    out_p = Path(args.output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.suffix == ".csv":
        out_df.to_csv(out_p, index=False)
    else:
        out_df.to_parquet(out_p, index=False)
    print(f"Prédictions sauvegardées ({len(out_df)} rounds, seuil={out_df['threshold_used'].iloc[0]:.3f}) -> {out_p.resolve()}")


if __name__ == "__main__":
    main()
