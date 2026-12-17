"""End-to-end training script for calibrated Tabular ResNet, regularized GBDT, and Ensemble."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return iterable

from data import (
    FoldPreprocessor,
    build_cv_splits,
    load_and_clean_raw_df,
    prepare_task_dataframe,
    run_data_audit,
)
from evaluate import (
    compute_binary_metrics,
    compute_nested_oof_predictions,
    compute_per_map_metrics,
    plot_permutation_importance,
    save_full_evaluation,
)
from model import TabularResNet, TabularResNetConfig, apply_logit_calibration


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_posthoc_calibrator(
    logits_corr: np.ndarray,
    y_true: np.ndarray,
    method: str,
) -> Tuple[float, float]:
    """Fit post-hoc calibration (temperature or platt) on held-out inner calibration logits."""
    if method == "none" or len(np.unique(y_true)) < 2:
        return 1.0, 0.0

    if method == "temperature":
        def obj(T: float) -> float:
            scaled = np.clip(logits_corr / T, -40.0, 40.0)
            p = 1.0 / (1.0 + np.exp(-scaled))
            return float(log_loss(y_true, np.clip(p, 1e-7, 1.0 - 1e-7), labels=[0, 1]))

        res = minimize_scalar(obj, bounds=(0.1, 10.0), method="bounded")
        T_opt = float(res.x)
        return 1.0 / T_opt, 0.0

    if method == "platt":
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
        lr.fit(logits_corr.reshape(-1, 1), y_true)
        return float(lr.coef_[0, 0]), float(lr.intercept_[0])

    raise ValueError(f"Méthode de calibration inconnue: {method}")


def train_gbdt_fold(
    x_num_tr: np.ndarray,
    x_cat_tr: np.ndarray,
    y_tr: np.ndarray,
    x_num_va: np.ndarray,
    x_cat_va: np.ndarray,
    y_va: np.ndarray,
    backend: str,
    seed: int,
) -> Optional[np.ndarray]:
    """Train a regularized GBDT baseline on the exact same fold arrays (unweighted Log-Loss)."""
    if backend == "none":
        return None

    x_tr = np.hstack([x_num_tr, x_cat_tr.astype(np.float32)])
    x_va = np.hstack([x_num_va, x_cat_va.astype(np.float32)])
    cat_idx = list(range(x_num_tr.shape[1], x_tr.shape[1]))

    if backend == "lightgbm":
        try:
            import lightgbm as lgb

            model = lgb.LGBMClassifier(
                n_estimators=1500,
                learning_rate=0.03,
                max_depth=5,
                num_leaves=23,
                min_child_samples=40,
                colsample_bytree=0.8,
                subsample=0.8,
                subsample_freq=1,
                reg_alpha=1.0,
                reg_lambda=8.0,
                scale_pos_weight=1.0,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(
                x_tr,
                y_tr,
                eval_set=[(x_va, y_va)],
                categorical_feature=cat_idx if cat_idx else "auto",
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            return model.predict_proba(x_va)[:, 1]
        except ImportError:
            backend = "sklearn_hgb"

    if backend == "catboost":
        try:
            from catboost import CatBoostClassifier

            df_tr = pd.DataFrame(x_tr)
            df_va = pd.DataFrame(x_va)
            for idx in cat_idx:
                df_tr[idx] = df_tr[idx].astype(int)
                df_va[idx] = df_va[idx].astype(int)
            model = CatBoostClassifier(
                iterations=1500,
                learning_rate=0.03,
                depth=5,
                l2_leaf_reg=8.0,
                min_data_in_leaf=40,
                scale_pos_weight=1.0,
                random_seed=seed,
                verbose=0,
            )
            model.fit(df_tr, y_tr, eval_set=(df_va, y_va), cat_features=cat_idx, early_stopping_rounds=60)
            return model.predict_proba(df_va)[:, 1]
        except ImportError:
            backend = "sklearn_hgb"

    if backend == "sklearn_hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.03,
            max_depth=5,
            min_samples_leaf=40,
            l2_regularization=8.0,
            categorical_features=cat_idx if cat_idx else None,
            early_stopping=True,
            random_state=seed,
        )
        model.fit(x_tr, y_tr)
        return model.predict_proba(x_va)[:, 1]

    return None


@torch.no_grad()
def predict_resnet_logits(
    model: TabularResNet,
    x_num: np.ndarray,
    x_cat: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    logits_list = []
    n = len(x_num)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb_num = torch.from_numpy(x_num[start:end]).to(device)
        xb_cat = torch.from_numpy(x_cat[start:end]).to(device)
        logits_list.append(model(xb_num, xb_cat).cpu().numpy())
    return np.concatenate(logits_list, axis=0)


def train_resnet_fold(
    model: TabularResNet,
    x_num_tr: np.ndarray,
    x_cat_tr: np.ndarray,
    y_tr: np.ndarray,
    x_num_va: np.ndarray,
    x_cat_va: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    label_smoothing: float,
    pos_weight: Optional[float],
    scheduler_type: str,
    early_stop_metric: str,
    seed: int,
    fold_name: str = "fold",
    show_progress: bool = True,
) -> Tuple[TabularResNet, Dict[str, List[float]], np.ndarray]:
    """Train one TabularResNet fold with warmup+cosine or OneCycleLR, aligned unweighted BCE logging, and early stopping."""
    model.to(device)
    logit_offset = math.log(pos_weight) if (pos_weight is not None and pos_weight != 1.0) else 0.0
    model.config.logit_offset = float(logit_offset)

    ds_tr = TensorDataset(
        torch.from_numpy(x_num_tr),
        torch.from_numpy(x_cat_tr),
        torch.from_numpy(y_tr.astype(np.float32)),
    )
    gen = torch.Generator().manual_seed(seed)
    loader_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen)

    pw_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=device) if pos_weight else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = max(1, len(loader_tr))
    total_steps = max(1, epochs * steps_per_epoch)
    if scheduler_type == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr * 3.0,
            total_steps=total_steps,
            pct_start=0.1,
        )
        step_per_batch = True
    else:
        # 10% linear warmup + cosine annealing per step
        warmup_steps = max(1, int(0.10 * total_steps))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        step_per_batch = True

    best_score = float("inf") if early_stop_metric == "val_logloss" else -float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_val_logits = np.zeros(len(y_va), dtype=np.float32)
    wait = 0

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_opt_loss = 0.0
        n_seen = 0

        batch_iter = tqdm(
            loader_tr,
            desc=f"{fold_name} | Ep {epoch:02d}/{epochs}",
            leave=False,
            disable=not show_progress,
        )
        for xb_num, xb_cat, yb in batch_iter:
            xb_num = xb_num.to(device)
            xb_cat = xb_cat.to(device)
            yb = yb.to(device)

            yb_target = yb * (1.0 - label_smoothing) + 0.5 * label_smoothing if label_smoothing > 0.0 else yb

            optimizer.zero_grad()
            logits = model(xb_num, xb_cat)
            loss = criterion(logits, yb_target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if step_per_batch:
                scheduler.step()

            total_opt_loss += float(loss.item()) * len(yb)
            n_seen += len(yb)
            if show_progress and hasattr(batch_iter, "set_postfix"):
                batch_iter.set_postfix(loss=f"{total_opt_loss / max(1, n_seen):.4f}")

        # Evaluate BOTH train and val on the exact same unweighted Log-Loss scale (after logit_offset)
        tr_logits = predict_resnet_logits(model, x_num_tr, x_cat_tr, device=device)
        tr_probs_corr = 1.0 / (1.0 + np.exp(-np.clip(tr_logits - logit_offset, -40.0, 40.0)))
        train_bce_unweighted = float(log_loss(y_tr, np.clip(tr_probs_corr, 1e-7, 1.0 - 1e-7), labels=[0, 1]))

        val_logits = predict_resnet_logits(model, x_num_va, x_cat_va, device=device)
        val_probs_corr = 1.0 / (1.0 + np.exp(-np.clip(val_logits - logit_offset, -40.0, 40.0)))
        val_probs_clipped = np.clip(val_probs_corr, 1e-7, 1.0 - 1e-7)
        val_loss = float(log_loss(y_va, val_probs_clipped, labels=[0, 1]))

        history["train_loss"].append(train_bce_unweighted)
        history["val_loss"].append(val_loss)

        if early_stop_metric == "val_pr_auc":
            cur_score = float(average_precision_score(y_va, val_probs_clipped))
            improved = cur_score > best_score + 1e-5
        else:
            cur_score = val_loss
            improved = cur_score < best_score - 1e-5

        if improved:
            best_score = cur_score
            best_state = copy.deepcopy(model.state_dict())
            best_val_logits = val_logits
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model, history, best_val_logits


def run_cv_experiment(args: argparse.Namespace, raw_df, save_artifacts: bool = True) -> Tuple[Dict[str, object], float]:
    """Run full CV training + calibration + GBDT + ensemble and return (summary, mean_cal_logloss)."""
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pdf, y, groups, majors, cat_cols, num_cols, label_map = prepare_task_dataframe(
        df=raw_df,
        task=args.task,
        exclude_ot=args.exclude_ot,
        exclude_round1=args.exclude_round1,
        map_filter=args.map,
        include_major_feature=args.include_major_feature,
        include_round_feature=args.include_round_feature,
        exclude_cols=args.exclude_cols,
        cv_mode=args.cv_mode,
        add_diff_features=args.add_diff_features,
        drop_identity_cols=args.drop_identity_cols,
    )

    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / "v2_calibrated"
    if save_artifacts:
        out_dir.mkdir(parents=True, exist_ok=True)

    splits = build_cv_splits(y, groups, majors, cv_mode=args.cv_mode, n_splits=args.n_splits, seed=args.seed)
    print(f"[CV] Mode={args.cv_mode} | {len(splits)} folds | {len(cat_cols)} cat + {len(num_cols)} num features | device={device}")

    oof_resnet_raw = np.full(len(y), np.nan, dtype=np.float32)
    oof_resnet_cal = np.full(len(y), np.nan, dtype=np.float32)
    oof_gbdt = np.full(len(y), np.nan, dtype=np.float32)
    oof_folds = np.array([""] * len(y), dtype=object)
    histories: List[Dict[str, List[float]]] = []
    saved_models: List[Tuple[Path, TabularResNet]] = []

    last_model: Optional[TabularResNet] = None
    last_prep: Optional[FoldPreprocessor] = None
    last_val_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    for fold_i, (tr_idx, val_idx, fold_name) in enumerate(splits):
        df_tr_full = pdf.iloc[tr_idx].reset_index(drop=True)
        df_va = pdf.iloc[val_idx].reset_index(drop=True)
        y_tr_full, y_va = y[tr_idx], y[val_idx]
        groups_tr_full = groups[tr_idx]

        # Inner calibration split (~16.7% grouped by (major, match)) so calibrator never leaks val_idx
        if args.calibration != "none" and len(np.unique(groups_tr_full)) >= 6:
            inner_sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=args.seed + fold_i)
            inner_tr, inner_cal = next(inner_sgkf.split(np.zeros((len(y_tr_full), 1)), y_tr_full, groups_tr_full))
            df_tr = df_tr_full.iloc[inner_tr].reset_index(drop=True)
            df_cal = df_tr_full.iloc[inner_cal].reset_index(drop=True)
            y_tr = y_tr_full[inner_tr]
            y_cal = y_tr_full[inner_cal]
        else:
            df_tr = df_tr_full
            df_cal = None
            y_tr = y_tr_full
            y_cal = None

        prep = FoldPreprocessor(
            cat_cols=cat_cols,
            num_cols=num_cols,
            scaler_type=args.scaler,
            seed=args.seed + fold_i,
        ).fit(df_tr)

        x_num_tr, x_cat_tr = prep.transform(df_tr)
        x_num_va, x_cat_va = prep.transform(df_va)

        pos_weight: Optional[float] = None
        if args.pos_weight_mode == "auto":
            n_neg = float((y_tr == 0).sum())
            n_pos = float((y_tr == 1).sum())
            if n_pos > 0 and abs(n_neg / n_pos - 1.0) > 0.25:
                pos_weight = n_neg / n_pos

        config = TabularResNetConfig(
            num_features=x_num_tr.shape[1],
            cat_cardinalities=prep.get_cat_cardinalities(),
            cat_cols=cat_cols,
            d_hidden=args.d_hidden,
            n_blocks=args.n_blocks,
            dropout=args.dropout,
            embedding_dropout=args.embedding_dropout,
            use_periodic_embeddings=args.use_periodic_embeddings,
            calibrator_type=args.calibration,
            task=args.task,
            label_map=label_map,
        )
        model = TabularResNet(config)

        model, hist, val_logits = train_resnet_fold(
            model=model,
            x_num_tr=x_num_tr,
            x_cat_tr=x_cat_tr,
            y_tr=y_tr,
            x_num_va=x_num_va,
            x_cat_va=x_cat_va,
            y_va=y_va,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            label_smoothing=args.label_smoothing,
            pos_weight=pos_weight,
            scheduler_type=args.scheduler,
            early_stop_metric=args.early_stop_metric,
            seed=args.seed + fold_i,
            fold_name=fold_name,
            show_progress=not args.no_progress,
        )
        histories.append(hist)

        # Fit post-hoc calibrator strictly on inner_cal
        if df_cal is not None and y_cal is not None and args.calibration != "none":
            x_num_cal, x_cat_cal = prep.transform(df_cal)
            cal_logits = predict_resnet_logits(model, x_num_cal, x_cat_cal, device=device)
            cal_logits_corr = cal_logits - float(model.config.logit_offset)
            a, b = fit_posthoc_calibrator(cal_logits_corr, y_cal, method=args.calibration)
            model.config.calibrator_a = a
            model.config.calibrator_b = b

        val_probs_raw, val_probs_cal = apply_logit_calibration(val_logits, model.config)
        oof_resnet_raw[val_idx] = val_probs_raw
        oof_resnet_cal[val_idx] = val_probs_cal
        oof_folds[val_idx] = fold_name

        # Train GBDT on the full train fold (or inner_tr; using df_tr_full with same preprocessor is standard)
        prep_gbdt = FoldPreprocessor(
            cat_cols=cat_cols,
            num_cols=num_cols,
            scaler_type=args.scaler,
            seed=args.seed + fold_i,
        ).fit(df_tr_full)
        xn_tr_g, xc_tr_g = prep_gbdt.transform(df_tr_full)
        xn_va_g, xc_va_g = prep_gbdt.transform(df_va)
        val_probs_gbdt = train_gbdt_fold(
            xn_tr_g, xc_tr_g, y_tr_full,
            xn_va_g, xc_va_g, y_va,
            backend=args.gbdt_backend,
            seed=args.seed + fold_i,
        )
        if val_probs_gbdt is not None:
            oof_gbdt[val_idx] = val_probs_gbdt

        if save_artifacts:
            fold_dir = out_dir / "checkpoints" / fold_name
            model.save_pretrained(fold_dir)
            prep.save(fold_dir / "preprocessor.pkl")
            saved_models.append((fold_dir, model))

        m_res = compute_binary_metrics(y_va, val_probs_cal)
        msg = (
            f"[{fold_name}] ResNet({args.calibration}) | ep={len(hist['val_loss']):02d} | "
            f"LogLoss={m_res['log_loss']:.4f} | AUC={m_res['roc_auc']:.4f} | PR-AUC={m_res['pr_auc']:.4f}"
        )
        if val_probs_gbdt is not None:
            m_gb = compute_binary_metrics(y_va, val_probs_gbdt)
            msg += f" || GBDT | LogLoss={m_gb['log_loss']:.4f} | AUC={m_gb['roc_auc']:.4f} | PR-AUC={m_gb['pr_auc']:.4f}"
        print(msg)

        last_model = model
        last_prep = prep
        last_val_data = (x_num_va, x_cat_va, y_va)

    valid_mask = ~np.isnan(oof_resnet_cal)
    y_eval = y[valid_mask]
    p_res_eval = oof_resnet_cal[valid_mask]
    p_gbdt_eval = oof_gbdt[valid_mask]
    folds_eval = oof_folds[valid_mask]

    mean_cal_logloss = float(log_loss(y_eval, np.clip(p_res_eval, 1e-7, 1.0 - 1e-7), labels=[0, 1]))

    # Optimize weighted ensemble w * p_resnet_cal + (1 - w) * p_gbdt in nested OOF
    oof_ens = np.full(len(y), np.nan, dtype=np.float32)
    best_w_mean = 0.5
    if not np.isnan(p_gbdt_eval).any():
        unique_folds = pd.unique(folds_eval)
        ens_eval = np.zeros(len(y_eval), dtype=np.float32)
        ws: List[float] = []
        for f in unique_folds:
            vm = folds_eval == f
            tm = ~vm
            best_w, best_ll = 0.5, float("inf")
            for w in np.linspace(0.0, 1.0, 51):
                p_mix = np.clip(w * p_res_eval[tm] + (1.0 - w) * p_gbdt_eval[tm], 1e-7, 1.0 - 1e-7)
                ll = float(log_loss(y_eval[tm], p_mix, labels=[0, 1]))
                if ll < best_ll:
                    best_ll = ll
                    best_w = float(w)
            ws.append(best_w)
            ens_eval[vm] = best_w * p_res_eval[vm] + (1.0 - best_w) * p_gbdt_eval[vm]
        best_w_mean = float(round(float(np.mean(ws)), 3))
        oof_ens[valid_mask] = ens_eval
        print(f"[Ensemble] Poids moyen ResNet w={best_w_mean:.3f} (GBDT={1.0 - best_w_mean:.3f})")

    if not save_artifacts:
        return {}, mean_cal_logloss

    # Save optimal decision threshold into every checkpoint's config.json for predict.py
    _, mean_opt_thr, _ = compute_nested_oof_predictions(y_eval, p_res_eval, folds_eval, metric="f1_macro")
    for fold_dir, mdl in saved_models:
        mdl.config.optimal_threshold = mean_opt_thr
        mdl.config.to_json(fold_dir / "config.json")

    df_oof = pd.DataFrame({
        "major": pdf.loc[valid_mask, "major"].values,
        "match": pdf.loc[valid_mask, "match"].values,
        "carte": pdf.loc[valid_mask, "carte"].values,
        "round": pdf.loc[valid_mask, "round"].values,
        "fold": folds_eval,
        "y_true": y_eval,
        "prob_resnet_raw": oof_resnet_raw[valid_mask],
        "prob_resnet": p_res_eval,
        "prob_gbdt": p_gbdt_eval,
        "prob_ensemble": oof_ens[valid_mask],
    })
    df_oof.to_parquet(out_dir / "oof_predictions.parquet", index=False)
    df_oof.to_csv(out_dir / "oof_predictions.csv", index=False)

    summary = save_full_evaluation(
        df_oof=df_oof,
        histories=histories,
        label_map=label_map,
        out_dir=out_dir,
    )
    summary["ensemble_weight_resnet"] = best_w_mean

    with open(out_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False, default=str)

    if last_model is not None and last_prep is not None and last_val_data is not None:
        xn_va, xc_va, y_va_last = last_val_data

        def _pred_cal(xn: np.ndarray, xc: np.ndarray) -> np.ndarray:
            lg = predict_resnet_logits(last_model, xn, xc, device=device)
            return apply_logit_calibration(lg, last_model.config)[1]

        imp_df, grouped_df = plot_permutation_importance(
            predict_fn=_pred_cal,
            x_num=xn_va.copy(),
            x_cat=xc_va.copy(),
            y_true=y_va_last,
            num_feature_names=last_prep.feature_names_out,
            cat_cols=last_prep.cat_cols,
            out_path=out_dir / "feature_importance_permutation.png",
            seed=args.seed,
        )
        imp_df.to_csv(out_dir / "feature_importance.csv", index=False)
        grouped_df.to_csv(out_dir / "feature_importance_grouped.csv", index=False)

    print("\n" + "=" * 80)
    print(f"RÉSULTATS GLOBAUX OUT-OF-FOLD ({args.task}) -> {out_dir}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nMÉTRIQUES PAR CARTE (TabularResNet calibré) :")
    print(compute_per_map_metrics(df_oof, threshold=mean_opt_thr).to_string(index=False))
    print("=" * 80)

    return summary, mean_cal_logloss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraînement Tabular ResNet calibré + GBDT sur rounds CS2.")
    parser.add_argument("--task", type=str, default="no_plant_winner", choices=["site", "no_plant_winner", "all_rounds_winner"])
    parser.add_argument("--data_path", type=str, default=None, help="Chemin vers tous_les_rounds.parquet")
    parser.add_argument("--out_dir", "--output_dir", dest="out_dir", type=str, default=None, help="Dossier de sortie")
    parser.add_argument("--cv_mode", type=str, default="group_kfold", choices=["group_kfold", "temporal_major"])
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--exclude_ot", action="store_true")
    parser.add_argument("--exclude_round1", action="store_true")
    parser.add_argument("--map", type=str, default=None)
    parser.add_argument("--include_major_feature", action="store_true")
    parser.add_argument("--include_round_feature", action="store_true")
    parser.add_argument("--exclude_cols", nargs="*", default=[])
    parser.add_argument("--add_diff_features", action="store_true", help="Ajouter les features différentielles T - CT")
    parser.add_argument("--drop_identity_cols", action="store_true", help="Exclure equipe_T/CT et awper_T/CT")
    parser.add_argument("--scaler", type=str, default="quantile", choices=["quantile", "robust"])
    parser.add_argument("--use_periodic_embeddings", action="store_true", help="Encodage périodique PLR léger")
    parser.add_argument("--d_hidden", type=int, default=96)
    parser.add_argument("--n_blocks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--embedding_dropout", type=float, default=0.30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--scheduler", type=str, default="warmup_cosine", choices=["warmup_cosine", "onecycle"])
    parser.add_argument("--weight_decay", type=float, default=2e-2)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--early_stop_metric", type=str, default="val_logloss", choices=["val_logloss", "val_pr_auc"])
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--pos_weight_mode", type=str, default="none", choices=["none", "auto"])
    parser.add_argument("--calibration", type=str, default="platt", choices=["none", "temperature", "platt"])
    parser.add_argument("--gbdt_backend", type=str, default="lightgbm", choices=["lightgbm", "catboost", "sklearn_hgb", "none"])
    parser.add_argument("--tune_optuna", action="store_true", help="Recherche d'hyperparamètres Optuna")
    parser.add_argument("--n_trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_audit", action="store_true")
    parser.add_argument("--no_progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_df = load_and_clean_raw_df(args.data_path)
    if not args.skip_audit:
        run_data_audit(raw_df)

    if args.tune_optuna:
        try:
            import optuna
        except ImportError:
            print("[Optuna] Package 'optuna' non installé — exécution directe avec les hyperparamètres fournis.")
        else:
            def objective(trial: "optuna.Trial") -> float:
                t_args = copy.deepcopy(args)
                t_args.d_hidden = trial.suggest_categorical("d_hidden", [64, 96, 128])
                t_args.n_blocks = trial.suggest_int("n_blocks", 1, 3)
                t_args.dropout = trial.suggest_float("dropout", 0.2, 0.5)
                t_args.embedding_dropout = trial.suggest_float("embedding_dropout", 0.15, 0.45)
                t_args.weight_decay = trial.suggest_float("weight_decay", 5e-3, 5e-2, log=True)
                t_args.lr = trial.suggest_float("lr", 1e-4, 1e-3, log=True)
                t_args.batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
                t_args.no_progress = True
                t_args.gbdt_backend = "none"
                _, mean_ll = run_cv_experiment(t_args, raw_df, save_artifacts=False)
                return mean_ll

            study = optuna.create_study(direction="minimize")
            study.optimize(objective, n_trials=args.n_trials)
            print(f"[Optuna] Meilleurs paramètres (LogLoss={study.best_value:.4f}) : {study.best_params}")
            for k, v in study.best_params.items():
                setattr(args, k, v)

    run_cv_experiment(args, raw_df, save_artifacts=True)


if __name__ == "__main__":
    main()
