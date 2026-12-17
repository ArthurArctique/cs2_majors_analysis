"""Evaluation metrics (global, per-map, nested threshold optimization) and PNG/SVG diagnostic plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def _save_fig_png_and_svg(out_path: Path) -> None:
    """Save the current matplotlib figure as both .png and .svg."""
    png_path = out_path.with_suffix(".png")
    svg_path = out_path.with_suffix(".svg")
    plt.savefig(png_path, dpi=150)
    plt.savefig(svg_path, format="svg")
    plt.close()


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute Log-Loss, Brier, ROC-AUC, PR-AUC, F1-macro, F1-pos (F1-T), Balanced Acc, and Accuracy."""
    eps = 1e-7
    probs = np.clip(y_prob, eps, 1.0 - eps)
    preds = (probs >= threshold).astype(np.int64)

    n_classes = len(np.unique(y_true))
    roc_auc = float(roc_auc_score(y_true, probs)) if n_classes == 2 else float("nan")
    pr_auc = float(average_precision_score(y_true, probs)) if n_classes == 2 else float("nan")

    return {
        "n_samples": int(len(y_true)),
        "pos_rate": float(np.mean(y_true)),
        "threshold": float(threshold),
        "log_loss": float(log_loss(y_true, probs, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, probs)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1_macro": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "f1_pos": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true, preds)) if n_classes == 2 else float("nan"),
        "accuracy": float(accuracy_score(y_true, preds)),
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1_macro",
) -> Tuple[float, float]:
    """Grid-search decision threshold in [0.05, 0.95] maximizing f1_macro or f1_pos."""
    best_thr = 0.50
    best_score = -1.0
    for thr in np.arange(0.05, 0.951, 0.01):
        preds = (y_prob >= thr).astype(np.int64)
        if metric == "f1_pos":
            score = float(f1_score(y_true, preds, pos_label=1, zero_division=0))
        else:
            score = float(f1_score(y_true, preds, average="macro", zero_division=0))
        if score > best_score:
            best_score = score
            best_thr = float(round(thr, 2))
    return best_thr, best_score


def compute_nested_oof_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    folds: np.ndarray,
    metric: str = "f1_macro",
) -> Tuple[np.ndarray, float, List[float]]:
    """Leakage-free threshold selection: for each fold k, fit threshold on folds != k and apply to fold k."""
    unique_folds = pd.unique(folds)
    nested_preds = np.zeros(len(y_true), dtype=np.int64)
    fold_thrs: List[float] = []

    if len(unique_folds) < 2:
        thr, _ = find_optimal_threshold(y_true, y_prob, metric=metric)
        return (y_prob >= thr).astype(np.int64), thr, [thr]

    for f in unique_folds:
        val_mask = folds == f
        tr_mask = ~val_mask
        thr, _ = find_optimal_threshold(y_true[tr_mask], y_prob[tr_mask], metric=metric)
        fold_thrs.append(thr)
        nested_preds[val_mask] = (y_prob[val_mask] >= thr).astype(np.int64)

    mean_thr = float(round(float(np.mean(fold_thrs)), 3))
    return nested_preds, mean_thr, fold_thrs


def compute_per_map_metrics(
    df_oof: pd.DataFrame,
    prob_col: str = "prob_resnet",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compute binary classification metrics broken down by map ('carte')."""
    rows = []
    for carte, grp in df_oof.groupby("carte"):
        m = compute_binary_metrics(grp["y_true"].values, grp[prob_col].values, threshold=threshold)
        m["carte"] = carte
        rows.append(m)
    res = pd.DataFrame(rows)
    cols = [
        "carte", "n_samples", "pos_rate", "log_loss", "brier",
        "roc_auc", "pr_auc", "f1_macro", "f1_pos", "balanced_acc", "accuracy",
    ]
    return res[cols].sort_values("n_samples", ascending=False).reset_index(drop=True)


def plot_loss_curves(histories: List[Dict[str, List[float]]], out_path: Path) -> None:
    """Plot unweighted Train BCE vs Val Log-Loss: (left) mean +/- std, (right) all individual folds."""
    if not histories:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Mean +/- Std across folds (up to common length, or padded with NaN)
    max_len = max(len(h["val_loss"]) for h in histories)
    tr_mat = np.full((len(histories), max_len), np.nan)
    va_mat = np.full((len(histories), max_len), np.nan)
    for i, h in enumerate(histories):
        L = len(h["val_loss"])
        tr_mat[i, :L] = h["train_loss"]
        va_mat[i, :L] = h["val_loss"]

    epochs = np.arange(1, max_len + 1)
    tr_mean = np.nanmean(tr_mat, axis=0)
    tr_std = np.nanstd(tr_mat, axis=0)
    va_mean = np.nanmean(va_mat, axis=0)
    va_std = np.nanstd(va_mat, axis=0)

    ax = axes[0]
    ax.plot(epochs, tr_mean, color="#2b6cb0", linestyle="--", linewidth=2, label="Train BCE (moy. ± écart-type)")
    ax.fill_between(epochs, tr_mean - tr_std, tr_mean + tr_std, color="#2b6cb0", alpha=0.15)
    ax.plot(epochs, va_mean, color="#c53030", linewidth=2, label="Val Log-Loss (moy. ± écart-type)")
    ax.fill_between(epochs, va_mean - va_std, va_mean + va_std, color="#c53030", alpha=0.15)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Log-Loss non pondérée")
    ax.set_title("Convergence moyenne (échelle identique train / val)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    # Right: All individual folds with full legend
    ax = axes[1]
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(histories), 1)))
    for i, h in enumerate(histories):
        ep = np.arange(1, len(h["val_loss"]) + 1)
        ax.plot(ep, h["train_loss"], color=colors[i], linestyle="--", alpha=0.65, label=f"Train fold {i}")
        ax.plot(ep, h["val_loss"], color=colors[i], linestyle="-", alpha=0.9, label=f"Val fold {i}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Log-Loss non pondérée")
    ax.set_title("Courbes individuelles par fold")
    ax.legend(loc="best", fontsize=7.5, ncol=2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save_fig_png_and_svg(out_path)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label_names: Tuple[str, str],
    out_path: Path,
    opt_threshold: float = 0.5,
    nested_preds: Optional[np.ndarray] = None,
) -> None:
    """Side-by-side confusion matrices: threshold 0.50 vs optimal F1-macro threshold."""
    preds_050 = (y_prob >= 0.50).astype(np.int64)
    preds_opt = nested_preds if nested_preds is not None else (y_prob >= opt_threshold).astype(np.int64)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    configs = [
        (axes[0], preds_050, "Seuil fixe = 0.50"),
        (axes[1], preds_opt, f"Seuil optimisé F1-macro (~{opt_threshold:.2f})"),
    ]

    for ax, preds, title in configs:
        cm = confusion_matrix(y_true, preds, labels=[0, 1])
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, np.maximum(row_sums, 1)) * 100.0
        annot = np.empty_like(cm, dtype=object)
        for r in range(2):
            for c in range(2):
                annot[r, c] = f"{cm[r, c]}\n({cm_pct[r, c]:.1f}%)"

        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=label_names,
            yticklabels=label_names,
            ax=ax,
            cbar=False,
        )
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        ax.set_title(title)

    plt.suptitle("Matrices de confusion Out-of-Fold (effectifs et taux par classe réelle)", y=1.02)
    plt.tight_layout()
    _save_fig_png_and_svg(out_path)


def plot_calibration(
    y_true: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    plt.figure(figsize=(7, 5.8))
    plt.plot([0, 1], [0, 1], "k--", label="Parfaitement calibré")
    for name, probs in probs_dict.items():
        p_clip = np.clip(probs, 1e-7, 1.0 - 1e-7)
        brier = brier_score_loss(y_true, p_clip)
        ll = log_loss(y_true, p_clip, labels=[0, 1])
        frac_pos, mean_pred = calibration_curve(y_true, p_clip, n_bins=10, strategy="quantile")
        plt.plot(mean_pred, frac_pos, marker="o", label=f"{name} (Brier={brier:.4f}, LL={ll:.4f})")
    plt.xlabel("Probabilité prédite moyenne")
    plt.ylabel("Fraction de positifs observée")
    plt.title("Courbe de calibration (Out-of-Fold)")
    plt.legend(loc="best", fontsize=8.5)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_fig_png_and_svg(out_path)


def plot_roc_pr(
    y_true: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    for name, probs in probs_dict.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc_val = roc_auc_score(y_true, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.4f})")
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title("Courbe ROC (Out-of-Fold)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    baseline = float(np.mean(y_true))
    ax.axhline(baseline, color="k", linestyle="--", alpha=0.5, label=f"Aléatoire ({baseline:.3f})")
    for name, probs in probs_dict.items():
        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        ax.plot(rec, prec, label=f"{name} (PR-AUC={ap:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Courbe Precision-Recall (Out-of-Fold)")
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save_fig_png_and_svg(out_path)


def _assign_feature_family(name: str) -> str:
    """Group individual features into semantic families to mitigate collinearity in importance plots."""
    if name.endswith("__isna") or name.endswith("_prec") or name in {"momentum_T", "awper_comp_T", "awper_comp_CT"}:
        return "historique_prec"
    if "_en_main" in name:
        return "grenades_en_main"
    if name.startswith(("equipe_", "awper_")) or name in {"carte", "major"}:
        return "identites_equipes_awp"
    if name in {
        "ecart_score", "preference_A_T", "defaite_vs_eco_T", "defaite_vs_eco_CT",
        "type_achat_T", "type_achat_CT", "round",
    }:
        return "economie_score"
    return "equip_debut"


def plot_permutation_importance(
    predict_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x_num: np.ndarray,
    x_cat: np.ndarray,
    y_true: np.ndarray,
    num_feature_names: List[str],
    cat_cols: List[str],
    out_path: Path,
    top_k: int = 20,
    n_repeats: int = 5,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute individual and family-grouped permutation importance (delta Log-Loss)."""
    rng = np.random.default_rng(seed)
    base_probs = np.clip(predict_fn(x_num, x_cat), 1e-7, 1 - 1e-7)
    base_loss = log_loss(y_true, base_probs, labels=[0, 1])

    importances: List[Tuple[str, float, float]] = []
    family_indices: Dict[str, Tuple[List[int], List[int]]] = {}

    for j, name in enumerate(num_feature_names):
        fam = _assign_feature_family(name)
        family_indices.setdefault(fam, ([], []))[0].append(j)
        deltas = []
        orig = x_num[:, j].copy()
        for _ in range(n_repeats):
            x_num[:, j] = rng.permutation(orig)
            p = np.clip(predict_fn(x_num, x_cat), 1e-7, 1 - 1e-7)
            deltas.append(log_loss(y_true, p, labels=[0, 1]) - base_loss)
        x_num[:, j] = orig
        importances.append((name, float(np.mean(deltas)), float(np.std(deltas))))

    for j, name in enumerate(cat_cols):
        fam = _assign_feature_family(name)
        family_indices.setdefault(fam, ([], []))[1].append(j)
        deltas = []
        orig = x_cat[:, j].copy()
        for _ in range(n_repeats):
            x_cat[:, j] = rng.permutation(orig)
            p = np.clip(predict_fn(x_num, x_cat), 1e-7, 1 - 1e-7)
            deltas.append(log_loss(y_true, p, labels=[0, 1]) - base_loss)
        x_cat[:, j] = orig
        importances.append((name, float(np.mean(deltas)), float(np.std(deltas))))

    imp_df = pd.DataFrame(importances, columns=["feature", "delta_log_loss", "std"]).sort_values(
        "delta_log_loss", ascending=False
    )

    # Grouped permutation by family (simultaneously permute all columns in the family)
    grouped_rows: List[Tuple[str, int, float, float]] = []
    for fam, (num_idxs, cat_idxs) in family_indices.items():
        deltas = []
        orig_num = x_num[:, num_idxs].copy() if num_idxs else None
        orig_cat = x_cat[:, cat_idxs].copy() if cat_idxs else None
        for _ in range(n_repeats):
            perm = rng.permutation(len(y_true))
            if num_idxs:
                x_num[:, num_idxs] = orig_num[perm]
            if cat_idxs:
                x_cat[:, cat_idxs] = orig_cat[perm]
            p = np.clip(predict_fn(x_num, x_cat), 1e-7, 1 - 1e-7)
            deltas.append(log_loss(y_true, p, labels=[0, 1]) - base_loss)
        if num_idxs:
            x_num[:, num_idxs] = orig_num
        if cat_idxs:
            x_cat[:, cat_idxs] = orig_cat
        grouped_rows.append((fam, len(num_idxs) + len(cat_idxs), float(np.mean(deltas)), float(np.std(deltas))))

    grouped_df = pd.DataFrame(
        grouped_rows, columns=["family", "n_features", "delta_log_loss", "std"]
    ).sort_values("delta_log_loss", ascending=False)

    # Plot 1: Top-k individual features
    top_df = imp_df.head(top_k).iloc[::-1]
    plt.figure(figsize=(8.5, max(5, top_k * 0.28)))
    plt.barh(top_df["feature"], top_df["delta_log_loss"], xerr=top_df["std"], color="#2b6cb0", alpha=0.85)
    plt.xlabel("Augmentation de Log-Loss après permutation (+ = plus important)")
    plt.title(f"Top {top_k} variables par importance par permutation")
    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    _save_fig_png_and_svg(out_path)

    # Plot 2: Grouped importance by family
    grp_plot = grouped_df.iloc[::-1]
    plt.figure(figsize=(8, 4.2))
    labels = [f"{r.family} ({r.n_features})" for r in grp_plot.itertuples()]
    plt.barh(labels, grp_plot["delta_log_loss"], xerr=grp_plot["std"], color="#2f855a", alpha=0.85)
    plt.xlabel("Augmentation de Log-Loss après permutation groupée")
    plt.title("Importance groupée par famille de variables (anti-colinéarité)")
    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    _save_fig_png_and_svg(out_path.parent / "feature_importance_grouped.png")

    return imp_df, grouped_df


def save_full_evaluation(
    df_oof: pd.DataFrame,
    histories: List[Dict[str, List[float]]],
    label_map: Dict[str, str],
    out_dir: Path,
    prob_raw_col: str = "prob_resnet_raw",
    prob_cal_col: str = "prob_resnet",
    gbdt_col: Optional[str] = "prob_gbdt",
    ens_col: Optional[str] = "prob_ensemble",
) -> Dict[str, object]:
    """Compute all metrics (0.50 + nested optimal F1-macro + F1-pos), save JSON/CSV, and generate PNG/SVG plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true = df_oof["y_true"].values
    prob_cal = df_oof[prob_cal_col].values
    folds = df_oof["fold"].values if "fold" in df_oof.columns else np.zeros(len(df_oof))

    nested_preds, mean_opt_thr, fold_thrs = compute_nested_oof_predictions(
        y_true, prob_cal, folds, metric="f1_macro"
    )
    thr_f1_pos, _ = find_optimal_threshold(y_true, prob_cal, metric="f1_pos")

    resnet_050 = compute_binary_metrics(y_true, prob_cal, threshold=0.50)
    resnet_opt = compute_binary_metrics(y_true, prob_cal, threshold=mean_opt_thr)
    # Exact nested OOF thresholded metrics (zero leakage)
    resnet_opt["f1_macro_nested"] = float(f1_score(y_true, nested_preds, average="macro", zero_division=0))
    resnet_opt["f1_pos_nested"] = float(f1_score(y_true, nested_preds, pos_label=1, zero_division=0))
    resnet_opt["balanced_acc_nested"] = float(balanced_accuracy_score(y_true, nested_preds))
    resnet_opt["accuracy_nested"] = float(accuracy_score(y_true, nested_preds))
    resnet_opt["fold_thresholds"] = fold_thrs

    resnet_f1pos = compute_binary_metrics(y_true, prob_cal, threshold=thr_f1_pos)

    probs_cal_dict: Dict[str, np.ndarray] = {}
    if prob_raw_col in df_oof.columns and df_oof[prob_raw_col].notna().all():
        probs_cal_dict["TabularResNet brut"] = df_oof[prob_raw_col].values
    probs_cal_dict["TabularResNet calibré"] = prob_cal

    probs_roc_dict: Dict[str, np.ndarray] = {"TabularResNet calibré": prob_cal}

    summary: Dict[str, object] = {
        "tabular_resnet_thr_0.50": resnet_050,
        "tabular_resnet_opt_f1_macro": resnet_opt,
        "tabular_resnet_opt_f1_pos": resnet_f1pos,
        "optimal_threshold_f1_macro": mean_opt_thr,
    }

    if gbdt_col and gbdt_col in df_oof.columns and df_oof[gbdt_col].notna().all():
        prob_gbdt = df_oof[gbdt_col].values
        gbdt_thr, _ = find_optimal_threshold(y_true, prob_gbdt, metric="f1_macro")
        summary["gbdt_thr_0.50"] = compute_binary_metrics(y_true, prob_gbdt, threshold=0.50)
        summary["gbdt_opt_f1_macro"] = compute_binary_metrics(y_true, prob_gbdt, threshold=gbdt_thr)
        probs_cal_dict["GBDT v2"] = prob_gbdt
        probs_roc_dict["GBDT v2"] = prob_gbdt

    if ens_col and ens_col in df_oof.columns and df_oof[ens_col].notna().all():
        prob_ens = df_oof[ens_col].values
        ens_nested_preds, ens_thr, _ = compute_nested_oof_predictions(
            y_true, prob_ens, folds, metric="f1_macro"
        )
        ens_metrics = compute_binary_metrics(y_true, prob_ens, threshold=ens_thr)
        ens_metrics["f1_macro_nested"] = float(f1_score(y_true, ens_nested_preds, average="macro", zero_division=0))
        ens_metrics["f1_pos_nested"] = float(f1_score(y_true, ens_nested_preds, pos_label=1, zero_division=0))
        ens_metrics["balanced_acc_nested"] = float(balanced_accuracy_score(y_true, ens_nested_preds))
        ens_metrics["accuracy_nested"] = float(accuracy_score(y_true, ens_nested_preds))
        summary["ensemble_resnet_gbdt"] = ens_metrics
        probs_cal_dict["Ensemble (ResNet+GBDT)"] = prob_ens
        probs_roc_dict["Ensemble (ResNet+GBDT)"] = prob_ens

    per_map_resnet = compute_per_map_metrics(df_oof, prob_col=prob_cal_col, threshold=mean_opt_thr)
    per_map_resnet.to_csv(out_dir / "metrics_per_map_resnet.csv", index=False)

    with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    label_names = (label_map.get("0", "0"), label_map.get("1", "1"))
    plot_loss_curves(histories, out_dir / "loss_curves.png")
    plot_confusion_matrix(
        y_true,
        prob_cal,
        label_names,
        out_dir / "confusion_matrix.png",
        opt_threshold=mean_opt_thr,
        nested_preds=nested_preds,
    )
    plot_calibration(y_true, probs_cal_dict, out_dir / "calibration_curve.png")
    plot_roc_pr(y_true, probs_roc_dict, out_dir / "roc_pr_curves.png")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Ré-évaluer un fichier OOF sauvegardé.")
    parser.add_argument("--oof_path", type=str, required=True, help="Chemin vers oof_predictions.parquet ou .csv")
    parser.add_argument("--out_dir", type=str, default=None, help="Dossier de sortie des métriques/graphiques")
    args = parser.parse_args()

    p = Path(args.oof_path)
    df_oof = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    out_dir = Path(args.out_dir) if args.out_dir else p.parent
    summary = save_full_evaluation(
        df_oof=df_oof,
        histories=[],
        label_map={"0": "Classe 0", "1": "Classe 1"},
        out_dir=out_dir,
    )
    print(json.dumps(summary, indent=2))
    print("\nMétriques par carte :")
    print(compute_per_map_metrics(df_oof).to_string(index=False))


if __name__ == "__main__":
    main()
