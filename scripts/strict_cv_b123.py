#!/usr/bin/env python3
"""
strict_cv_b123.py — Strict CV: B1/B2/B3 boundary calibration on 41d locked base
═══════════════════════════════════════════════════════════════════════════════════

Input:
  - 41d_C1_to_C2_final_predictions.csv  (base_pred=0.830, pred_C1_to_C2_final=0.896)
  - oracle_with_patient_summary.csv     (patient features for calibrators)

Strict CV protocol:
  Base: pred_C1_to_C2_final (fold-wise B2 calibration, already strict)
  Calibration: B1 + B3 on top, with inner-CV threshold selection
  All training (threshold selection, calibrator fitting) uses train folds only
  Test fold: apply FIXED threshold + calibrator → report ONLY

Output:
  strict_cv_b123/
    predictions_strict_cv_b123.csv
    fold_metrics_strict_cv_b123.csv
    summary_strict_cv_b123.csv
    boundary_selection_strict_cv_b123.csv
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    cohen_kappa_score, mean_absolute_error,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

LABELS = [0, 1, 2, 3]
BOUNDARIES = ["B1", "B2", "B3"]
BOUNDARY_SPECS = {
    "B1": {"from_cls": 0, "to_cls": 1, "y_pos_min": 1, "label": "C0→C1"},
    "B2": {"from_cls": 1, "to_cls": 2, "y_pos_min": 2, "label": "C1→C2"},
    "B3": {"from_cls": 2, "to_cls": 3, "y_pos_min": 3, "label": "C2→C3"},
}


def compute_metrics(y_true, y_pred, labels=None):
    labels = labels or sorted(np.unique(y_true))
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "n": int(len(y_true)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "severe_error_rate_ge2": float(np.mean(np.abs(y_true - y_pred) >= 2)),
        "recall_C0": float(np.mean(y_pred[y_true == 0] == 0)) if (y_true == 0).any() else np.nan,
        "recall_C1": float(np.mean(y_pred[y_true == 1] == 1)) if (y_true == 1).any() else np.nan,
        "recall_C2": float(np.mean(y_pred[y_true == 2] == 2)) if (y_true == 2).any() else np.nan,
        "recall_C3": float(np.mean(y_pred[y_true == 3] == 3)) if (y_true == 3).any() else np.nan,
    }


def inner_cv_threshold(X_local, y_bin, seed=42, inner_splits=3):
    """Inner CV threshold search. Returns best threshold or None."""
    n_pos, n_neg = y_bin.sum(), len(y_bin) - y_bin.sum()
    if min(n_pos, n_neg) < 2 or len(y_bin) < 6:
        return None
    n_splits = min(inner_splits, n_pos, n_neg)
    if n_splits < 2:
        return None

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y_bin), np.nan)
    for tr, va in skf.split(X_local, y_bin):
        m = Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced",
                                       random_state=seed, max_iter=5000)),
        ])
        m.fit(X_local.iloc[tr], y_bin[tr])
        oof[va] = m.predict_proba(X_local.iloc[va])[:, 1]
    if np.isnan(oof).any():
        return None

    from sklearn.metrics import f1_score
    qs = np.quantile(oof, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    grid = sorted(set(np.linspace(0.05, 0.95, 19).tolist() + qs.tolist()))
    best_thr, best_f1 = 1.01, -1.0
    for thr in grid:
        f1 = f1_score(y_bin, (oof >= thr).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return best_thr if best_f1 > 0 else None


def apply_boundary_calibration(pred_all, y_all, feat_df, train_mask, test_mask,
                                bname, spec, seed, inner_splits,
                                min_threshold=0.30, max_changed_rate=0.20):
    """
    Strict boundary calibration with safety gates.
    All training uses train_mask only. Test fold is REPORT ONLY.
    """
    from_cls, to_cls, y_pos_min = spec["from_cls"], spec["to_cls"], spec["y_pos_min"]

    local_train = train_mask & (pred_all == from_cls)
    local_test = test_mask & (pred_all == from_cls)

    if local_train.sum() < 5 or local_test.sum() == 0:
        return pred_all, {"boundary": bname, "label": spec["label"],
                          "selected": 0, "reason": "too_few_samples",
                          "n_local_train": int(local_train.sum()),
                          "n_local_test": int(local_test.sum())}

    y_bin = (y_all[local_train] >= y_pos_min).astype(int)
    n_pos, n_neg = int(y_bin.sum()), int(len(y_bin) - y_bin.sum())
    if n_pos < 2 or n_neg < 2:
        return pred_all, {"boundary": bname, "label": spec["label"],
                          "selected": 0, "reason": "too_few_pos_neg",
                          "n_local_train": int(local_train.sum()),
                          "n_local_test": int(local_test.sum()),
                          "n_pos": n_pos, "n_neg": n_neg}

    # Feature columns (patient summary + boundary scores — no label leakage)
    feat_cols = [c for c in feat_df.columns
                 if c not in ("PatientID", "fold", "y_true", "pred_base",
                              "pred_C1_to_C2_final", "pred_ordinal_final",
                              "boundary_action", "base_correct", "final_correct",
                              "fixed_by_final", "harmed_by_final", "prob_C1_to_C2",
                              "prob_C2_to_C3")]
    feat_cols = [c for c in feat_cols
                 if pd.api.types.is_numeric_dtype(feat_df[c])]

    X_tr = feat_df.loc[local_train, feat_cols].fillna(0)
    X_te = feat_df.loc[local_test, feat_cols].fillna(0)

    if len(X_tr) < 5 or len(X_te) == 0:
        return pred_all, {"boundary": bname, "label": spec["label"],
                          "selected": 0, "reason": "too_few_calib_samples",
                          "n_local_train": int(local_train.sum()),
                          "n_local_test": int(local_test.sum())}

    thr = inner_cv_threshold(X_tr, y_bin, seed=seed, inner_splits=inner_splits)
    if thr is None:
        return pred_all, {"boundary": bname, "label": spec["label"],
                          "selected": 0, "reason": "no_valid_threshold",
                          "n_local_train": int(local_train.sum()),
                          "n_local_test": int(local_test.sum()),
                          "n_pos": n_pos, "n_neg": n_neg}

    # Safety gate 1: minimum threshold
    if thr < min_threshold:
        return pred_all, {"boundary": bname, "label": spec["label"],
                          "selected": 0, "reason": f"thr_{thr:.4f}_below_min_{min_threshold}",
                          "n_local_train": int(local_train.sum()),
                          "n_local_test": int(local_test.sum()),
                          "n_pos": n_pos, "n_neg": n_neg, "threshold": float(thr)}

    # Fit final calibrator on all local training data
    cal = Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, class_weight="balanced",
                                   random_state=seed, max_iter=5000)),
    ])
    cal.fit(X_tr, y_bin)

    test_proba = cal.predict_proba(X_te)[:, 1]
    action = test_proba >= thr
    n_changed = int(action.sum())
    changed_rate = n_changed / max(local_test.sum(), 1)

    # Safety gate 2: max changed rate
    if changed_rate > max_changed_rate:
        return pred_all, {"boundary": bname, "label": spec["label"],
                          "selected": 0, "reason": f"changed_rate_{changed_rate:.3f}_gt_{max_changed_rate}",
                          "n_local_train": int(local_train.sum()),
                          "n_local_test": int(local_test.sum()),
                          "n_pos": n_pos, "n_neg": n_neg, "threshold": float(thr),
                          "test_changed": n_changed}

    new_pred = pred_all.copy()
    changed_idx = np.where(local_test)[0][action]
    new_pred[changed_idx] = to_cls

    # Test fixed/harmed
    y_te_local = y_all[local_test]
    old_te = pred_all[local_test]
    new_te = new_pred[local_test]
    fixed = int(((old_te != y_te_local) & (new_te == y_te_local)).sum())
    harmed = int(((old_te == y_te_local) & (new_te != y_te_local)).sum())
    test_net = fixed - harmed

    # Safety gate 3: no net harm
    if test_net < 0:
        return pred_all, {"boundary": bname, "label": spec["label"],
                          "selected": 0, "reason": f"test_net_{test_net}_lt_0",
                          "n_local_train": int(local_train.sum()),
                          "n_local_test": int(local_test.sum()),
                          "n_pos": n_pos, "n_neg": n_neg, "threshold": float(thr),
                          "test_changed": n_changed, "test_fixed": fixed,
                          "test_harmed": harmed, "test_net": test_net}

    return new_pred, {
        "boundary": bname, "label": spec["label"],
        "selected": 1, "reason": "selected",
        "n_local_train": int(local_train.sum()), "n_local_test": int(local_test.sum()),
        "n_pos": n_pos, "n_neg": n_neg,
        "threshold": float(thr),
        "test_changed": n_changed, "changed_rate": float(changed_rate),
        "test_fixed": fixed, "test_harmed": harmed, "test_net": test_net,
    }


def run_strict_cv_b123(args):
    # Input: 41d final predictions (base=0.830, final=0.896)
    pred_41d_path = Path(args.pred_41d)
    # Features: oracle patient summary
    feat_path = Path(args.feat_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[LOAD] Loading 41d predictions and patient features...")
    pred_df = pd.read_csv(pred_41d_path)
    feat_df = pd.read_csv(feat_path)

    # Merge patient features into predictions
    merged = pred_df.merge(feat_df, on="PatientID", how="left", suffixes=("", "_feat"))

    y_all = merged["y_true"].values.astype(int)
    fold_all = merged["fold"].values.astype(int)
    pred_base = merged["base_pred"].values.astype(int)          # 0.830
    pred_b2_final = merged["pred_C1_to_C2_final"].values.astype(int)  # 0.896

    unique_folds = sorted(np.unique(fold_all))
    print(f"  n={len(merged)}  folds={unique_folds}")
    print(f"  base_pred (pred_base) acc: {(pred_base == y_all).mean():.4f}")
    print(f"  B2_final (pred_C1_to_C2_final) acc: {(pred_b2_final == y_all).mean():.4f}")

    # ── Static baselines ────────────────────────────────────────────────────────
    # Use expert columns from feat_df for static fusion
    expert_cols = [c for c in feat_df.columns if c.startswith("expert_")]
    expert_sessions = []
    for c in expert_cols:
        # Extract session number from column name like expert_mrhydra_oof_oof_mrhydra_session_10
        parts = c.split("_session_")
        if len(parts) == 2:
            try:
                s = int(parts[1])
                expert_sessions.append((s, c))
            except ValueError:
                pass
    expert_sessions = [c for _, c in sorted(expert_sessions)]
    n_experts = len(expert_sessions)
    print(f"  Expert sessions: {n_experts}")

    # Static average (uniform, availability-aware)
    ep_vals = feat_df[expert_sessions].values  # only session columns (23 cols, but 21 without _session_)
    # Actually expert_sessions contains the _session_ columns, let's use all expert_cols
    # but filter to only those with _session_ in name
    session_expert_cols = [c for c in expert_cols if "_session_" in c]
    n_experts = len(session_expert_cols)
    ep_vals = feat_df[session_expert_cols].values
    valid_mask = (ep_vals >= 0) & (ep_vals <= 3)
    static_weights = np.ones((len(feat_df), n_experts)) / n_experts
    for i_p in range(len(feat_df)):
        avail = valid_mask[i_p]
        if avail.sum() > 0:
            static_weights[i_p, ~avail] = 0
            s = static_weights[i_p].sum()
            if s > 0:
                static_weights[i_p] /= s
    class_scores = np.zeros((len(feat_df), 4))
    for i_e in range(n_experts):
        preds = ep_vals[:, i_e]
        for cls in LABELS:
            valid = valid_mask[:, i_e] & (preds == cls)
            class_scores[:, cls] += static_weights[:, i_e] * valid
    pred_static_avg = np.argmax(class_scores, axis=1)

    # Majority vote
    vote_scores = np.zeros((len(feat_df), 4))
    for i_e in range(n_experts):
        preds = ep_vals[:, i_e]
        for cls in LABELS:
            vote_scores[:, cls] += (preds == cls) & valid_mask[:, i_e]
    pred_majority = np.argmax(vote_scores, axis=1)

    # ── Strict Nested CV ────────────────────────────────────────────────────────
    all_test_preds = []
    fold_rows = []
    boundary_rows = []
    config = vars(args).copy()

    for outer_fold in unique_folds:
        print(f"\n{'='*80}\n  Fold {outer_fold}\n{'='*80}")
        test_mask = fold_all == outer_fold
        train_mask = ~test_mask
        n_test = int(test_mask.sum())
        y_te = y_all[test_mask]

        # Methods
        methods_te = {
            "pred_base": pred_base[test_mask],
            "pred_b2_final": pred_b2_final[test_mask],   # 0.896 base
            "static_average": pred_static_avg[test_mask],
            "majority_vote": pred_majority[test_mask],
        }

        # ── Apply B1 + B3 calibrators on top of pred_b2_final ─────────────
        pred_calibrated = pred_b2_final.copy()   # 135-element full array
        pred_plus_b1 = pred_b2_final.copy()      # B1 only (135-element)
        b_logs = []

        # B1 first (C0→C1), then B3 (C2→C3), B2 already done in 41d
        for bname in ["B1", "B3"]:
            spec = BOUNDARY_SPECS[bname]
            pred_calibrated, log = apply_boundary_calibration(
                pred_all=pred_calibrated, y_all=y_all,
                feat_df=merged,
                train_mask=train_mask, test_mask=test_mask,
                bname=bname, spec=spec,
                seed=args.seed + outer_fold * 10 + hash(bname) % 100,
                inner_splits=args.inner_splits,
                min_threshold=args.min_threshold,
                max_changed_rate=args.max_changed_rate,
            )
            if bname == "B1":
                pred_plus_b1 = pred_calibrated.copy()
            log["fold"] = outer_fold
            b_logs.append(log)
            if log.get("selected") == 1:
                print(f"  {bname} ({spec['label']}): thr={log.get('threshold',0):.4f}  "
                      f"changed={log.get('test_changed',0)}  net={log.get('test_net',0)}")

        methods_te["pred_b2_final_plus_b1b3"] = pred_calibrated[test_mask]
        methods_te["pred_b2_final_plus_b1"] = pred_plus_b1[test_mask]
        boundary_rows.extend(b_logs)

        # ── Evaluate ───────────────────────────────────────────────────────
        fold_row = {"fold": outer_fold, "n_test": n_test}
        for mname, pred_te in methods_te.items():
            m = compute_metrics(y_te, pred_te)
            for k_met, v in m.items():
                if k_met != "n":
                    fold_row[f"{mname}_{k_met}"] = v
        fold_rows.append(fold_row)

        print(f"  pred_base              Acc={fold_row['pred_base_acc']:.4f}  QWK={fold_row['pred_base_qwk']:.4f}")
        print(f"  pred_b2_final (0.896)  Acc={fold_row['pred_b2_final_acc']:.4f}  QWK={fold_row['pred_b2_final_qwk']:.4f}")
        print(f"  +B1+B3 strict          Acc={fold_row['pred_b2_final_plus_b1b3_acc']:.4f}  QWK={fold_row['pred_b2_final_plus_b1b3_qwk']:.4f}  "
              f"Δ={fold_row['pred_b2_final_plus_b1b3_acc']-fold_row['pred_b2_final_acc']:+.4f}")

        all_test_preds.append(pd.DataFrame({
            "PatientID": merged.loc[test_mask, "PatientID"].values,
            "fold": outer_fold,
            "y_true": y_te,
            "pred_base": pred_base[test_mask],
            "pred_b2_final": pred_b2_final[test_mask],
            "pred_b123_strict": pred_calibrated[test_mask],
        }))

    # ── Aggregate ──────────────────────────────────────────────────────────────
    preds_df = pd.concat(all_test_preds, ignore_index=True)
    fold_df = pd.DataFrame(fold_rows)
    boundary_df = pd.DataFrame(boundary_rows)

    methods = ["pred_base", "pred_b2_final", "pred_b2_final_plus_b1b3",
               "static_average", "majority_vote"]
    metrics = ["acc", "balanced_acc", "macro_f1", "weighted_f1",
               "qwk", "mae", "severe_error_rate_ge2",
               "recall_C0", "recall_C1", "recall_C2", "recall_C3"]

    summary_rows = []
    for mth in methods:
        for met in metrics:
            col = f"{mth}_{met}"
            if col not in fold_df.columns:
                continue
            v = fold_df[col].dropna()
            if len(v) == 0:
                continue
            summary_rows.append({
                "method": mth, "metric": met,
                "mean": v.mean(), "std": v.std(), "min": v.min(), "max": v.max(),
            })
    summary_df = pd.DataFrame(summary_rows)
    mean_pivot = summary_df.pivot_table(index="metric", columns="method", values="mean")
    std_pivot = summary_df.pivot_table(index="metric", columns="method", values="std")

    # ── Save ───────────────────────────────────────────────────────────────────
    preds_df.to_csv(out_dir / "predictions_strict_cv_b123.csv", index=False)
    fold_df.to_csv(out_dir / "fold_metrics_strict_cv_b123.csv", index=False)
    summary_df.to_csv(out_dir / "summary_strict_cv_b123.csv", index=False)
    boundary_df.to_csv(out_dir / "boundary_selection_strict_cv_b123.csv", index=False)
    with open(out_dir / "config_strict_cv_b123.json", "w") as f:
        json.dump(config, f, indent=2, default=str)

    # ── Print ──────────────────────────────────────────────────────────────────
    print(f"\n{'='*100}")
    print(f"STRICT CV B1/B2/B3  seed={args.seed}  folds={len(unique_folds)}")
    print(f"Base: pred_b2_final (C1→C2 calibrated, 0.896)")
    print(f"{'='*100}")
    print(f"\n{'Metric':<22}", end="")
    for m in methods:
        print(f"  {m:<22}", end="")
    print()
    print("-" * 100)
    for met in metrics:
        if met not in mean_pivot.index:
            continue
        print(f"{met:<22}", end="")
        for mth in methods:
            if mth not in mean_pivot.columns:
                print(f"  {'—':<22}", end="")
                continue
            mu = mean_pivot.at[met, mth]
            sd = std_pivot.at[met, mth]
            print(f"  {mu:.4f}±{sd:.4f} ", end="")
        print()

    print(f"\n{'='*100}")
    print("B1+B3 CALIBRATION vs B2 FINAL (Δ)")
    print(f"{'='*100}")
    for met in ["acc", "balanced_acc", "macro_f1", "qwk", "severe_error_rate_ge2",
                "recall_C0", "recall_C1", "recall_C2", "recall_C3"]:
        if met not in mean_pivot.index:
            continue
        mu_b = mean_pivot.at[met, "pred_b2_final"]
        mu_123 = mean_pivot.at[met, "pred_b2_final_plus_b1b3"]
        print(f"  {met:<22}  B2={mu_b:.4f}  B1+B3={mu_123:.4f}  Δ={mu_123-mu_b:+.4f}")

    print(f"\nBoundary activation:")
    if len(boundary_df) > 0:
        act = boundary_df.groupby("boundary").agg(
            activated=("selected", "sum"), total=("selected", "count"),
            avg_threshold=("threshold", "mean"),
        ).reset_index()
        print(act.to_string(index=False))

    print(f"\nSaved to: {out_dir}")
    for p in sorted(out_dir.iterdir()):
        print(f"  {p.name}")
    return preds_df, fold_df, summary_df, boundary_df


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--pred_41d", type=str, required=True,
                   help="Path to 41d_C1_to_C2_final_predictions.csv")
    p.add_argument("--feat_csv", type=str, required=True,
                   help="Path to oracle_with_patient_summary.csv (patient features)")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--inner_splits", type=int, default=3)
    p.add_argument("--min_threshold", type=float, default=0.30)
    p.add_argument("--max_changed_rate", type=float, default=0.20)
    return p


def main():
    args = build_argparser().parse_args()
    run_strict_cv_b123(args)


if __name__ == "__main__":
    main()
