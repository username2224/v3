#!/usr/bin/env python3
"""
Generate all paper figures from locked_final_summary.csv + predictions CSV.
Class labels: Normal / Mild / Moderate / Severe (C0/C1/C2/C3)
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

# ── paths ───────────────────────────────────────────────────────────────────
ROOT = Path("/home/ynuse-m4/zyy/multirocket/github_protocol_v2")
OUT  = ROOT / "outputs/shimmer/seed42/figures/paper_figures"
OUT.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV = ROOT / "outputs/shimmer/seed42/experiments/comparison_protocol/locked_final_summary.csv"
PRED_CSV    = ROOT / "outputs/shimmer/seed42/final_41d_v2_base_pred/41d_C1_to_C2_final_predictions.csv"
CONF_BASE   = ROOT / "outputs/shimmer/seed42/expert_pool/y5to4/confusion_base_input.csv"
CONF_GATE   = ROOT / "outputs/shimmer/seed42/expert_pool/y5to4/confusion_y5to4_gate.csv"
CONF_FINAL  = ROOT / "outputs/shimmer/seed42/final_41d_v2_base_pred/41d_C1_to_C2_final_confusion_final.csv"

LABELS = ["Normal", "Mild", "Moderate", "Severe"]  # C0 C1 C2 C3
N = 4

# ── metrics ─────────────────────────────────────────────────────────────────
def qwk(y_true, y_pred):
    n = len(y_true)
    w_mat = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            w_mat[i, j] = ((i - j) ** 2) / ((N - 1) ** 2)
    hist_r = np.bincount(y_true, minlength=N) / n
    hist_c = np.bincount(y_pred, minlength=N) / n
    exp = np.outer(hist_r, hist_c)
    obs = np.zeros((N, N))
    for yt, yp in zip(y_true, y_pred):
        obs[yt, yp] += 1
    obs /= n
    num = np.sum(exp * (1 - w_mat))
    den = np.sum(obs * (1 - w_mat))
    return 1.0 - num / den if num > 0 else 0.0

def severe_rate(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred) >= 2))

def eval_all(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n = len(y_true)
    acc = float(np.mean(y_true == y_pred))
    recs, precs, f1s = [], [], []
    for c in range(N):
        m = y_true == c
        r = float(np.mean(y_pred[m] == c)) if m.sum() > 0 else 0.0
        p = float(np.mean(y_true[y_pred == c] == c)) if (y_pred == c).sum() > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        recs.append(r); precs.append(p); f1s.append(f)
    return {
        "acc": acc, "balanced_acc": float(np.mean(recs)), "macro_f1": float(np.mean(f1s)),
        "qwk": qwk(y_true, y_pred), "mae": float(np.mean(np.abs(y_true - y_pred))),
        "severe_error_rate_ge2": severe_rate(y_true, y_pred),
        "recall_C0": recs[0], "recall_C1": recs[1], "recall_C2": recs[2], "recall_C3": recs[3],
        "f1_C0": f1s[0], "f1_C1": f1s[1], "f1_C2": f1s[2], "f1_C3": f1s[3],
    }

# ── load data (all in one block, no forward references) ────────────────────
df_pred = pd.read_csv(PRED_CSV)
y_true_arr     = df_pred["y_true"].values.astype(int)
base_pred_arr  = df_pred["base_pred"].values.astype(int)
knn_pred_arr   = df_pred["pred_knn_router"].values.astype(int)
final_pred_arr = df_pred["pred_C1_to_C2_final"].values.astype(int)
fixed_arr      = df_pred["fixed_by_final"].values
harmed_arr     = df_pred["harmed_by_final"].values
prob_c12_arr   = (df_pred["prob_C1_to_C2"].values
                  if "prob_C1_to_C2" in df_pred.columns else np.full(len(df_pred), np.nan))
print(f"Predictions: {len(df_pred)} samples")

df_sum = pd.read_csv(SUMMARY_CSV)
print("Summary rows:", len(df_sum))
print(df_sum[["variant","acc","balanced_acc","qwk","recall_C2"]])

# Build methods dict
methods = {}
for _, row in df_sum.iterrows():
    methods[row["variant"]] = {k: row[k] for k in row.index
                               if k not in ("variant",)}

# KNN Router not in summary → compute from predictions
knn_m = eval_all(y_true_arr, knn_pred_arr)
methods["pred_knn_router"] = {
    "acc": knn_m["acc"], "balanced_acc": knn_m["balanced_acc"],
    "macro_f1": knn_m["macro_f1"], "qwk": knn_m["qwk"],
    "mae": knn_m["mae"], "severe_error_rate_ge2": knn_m["severe_error_rate_ge2"],
    "recall_C0": knn_m["recall_C0"], "recall_C1": knn_m["recall_C1"],
    "recall_C2": knn_m["recall_C2"], "recall_C3": knn_m["recall_C3"],
}
print("KNN Router:", {k: f"{v:.4f}" for k, v in knn_m.items()})

DISPLAY = {
    "base_input": "Base",
    "pred_knn_router": "KNN Router",
    "boundary_upgrade_C1_to_C2_final": "B2-Focused Final",
}
ORDER   = ["base_input", "pred_knn_router", "boundary_upgrade_C1_to_C2_final"]
COLORS  = ["#bdd7e7", "#6baed6", "#08519c"]

# ── load confusion matrices ─────────────────────────────────────────────────
def load_conf(path):
    return pd.read_csv(path, index_col=0).values.astype(int)

conf_base  = load_conf(CONF_BASE)
conf_gate  = load_conf(CONF_GATE)
conf_final = load_conf(CONF_FINAL)
print("Confusion shapes:", conf_base.shape, conf_gate.shape, conf_final.shape)

# ── style ───────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
})

def save(fig, name):
    p = OUT / name
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {name}")

def annotate_cells(ax, matrix, fmt="{:.0f}", fs=9):
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            c = "white" if v > matrix.max() * 0.55 else "#333333"
            ax.text(j, i, fmt.format(v), ha="center", va="center",
                    color=c, fontsize=fs, fontweight="bold")

# ════════════════════════════════════════════════════════════════════════════
# 1. Main results table (publication-quality figure)
# ════════════════════════════════════════════════════════════════════════════
def fig_main_table():
    rows_data = []
    for v in ORDER:
        m = methods[v]
        rows_data.append([
            m["acc"], m["balanced_acc"], m["macro_f1"], m["qwk"],
            m["mae"], m["severe_error_rate_ge2"], m["recall_C2"],
        ])
    col_labels = ["Acc", "Balanced Acc", "Macro-F1", "QWK", "MAE",
                  "SevErr>=2", "C2 Recall"]
    row_labels = [DISPLAY[v] for v in ORDER]
    cell_text  = [[f"{v:.4f}" for v in row] for row in rows_data]

    fig, ax = plt.subplots(figsize=(13, 3))
    ax.axis("off")
    tbl = ax.table(cellText=cell_text, rowLabels=row_labels, colLabels=col_labels,
                   cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 2.5)

    # Col header: row 0, cols 0..n-1
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor("#2166ac")
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    # Data rows
    for i, v in enumerate(ORDER):
        row_i = i + 1
        for j in range(len(col_labels)):
            tbl[row_i, j].set_facecolor(COLORS[i])
            tbl[row_i, j].set_text_props(
                color="white", fontweight="bold" if v == ORDER[-1] else "normal")
    ax.set_title("Table 1. Main Results — Ordinal 4-Class Classification\n"
                 "(Normal / Mild / Moderate / Severe)  |  B2-focused B2 calibration",
                 pad=18, fontsize=12, fontweight="bold")
    save(fig, "table_01_main_results.png")

    # Also save CSV
    pd.DataFrame(rows_data, index=row_labels, columns=col_labels).to_csv(
        OUT / "table_01_main_results.csv")
    print("  ✓ table_01_main_results.csv")

# ════════════════════════════════════════════════════════════════════════════
# 2. Confusion matrix before / after (3-panel)
# ════════════════════════════════════════════════════════════════════════════
def fig_confusion():
    cmap = LinearSegmentedColormap.from_list("p", ["#f7fbff", "#08519c"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, mat, title in zip(axes, [conf_base, conf_gate, conf_final],
        ["(a) Base Input", "(b) After KNN Router", "(c) B2-Focused Final"]):
        im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=conf_final.max())
        annotate_cells(ax, mat)
        ax.set_xticks(range(N)); ax.set_xticklabels(LABELS, rotation=30, ha="right")
        ax.set_yticks(range(N)); ax.set_yticklabels(LABELS)
        ax.set_xlabel("Predicted", fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Count")
    axes[0].set_ylabel("True Label", fontweight="bold")
    fig.suptitle("Figure 1. Confusion Matrices — Base → KNN Router → B2-Focused Final\n"
                 "Key change: C1→C2 upgrades fix the B2 ordinal boundary",
                 fontsize=12, fontweight="bold", y=1.03)
    save(fig, "fig_01_confusion_matrices.png")

# ════════════════════════════════════════════════════════════════════════════
# 3. Per-class recall
# ════════════════════════════════════════════════════════════════════════════
def fig_perclass_recall():
    x = np.arange(N); w = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, v in enumerate(ORDER):
        vals = [methods[v][f"recall_C{c}"] for c in range(N)]
        ax.bar(x + (i-1)*w, vals, w, label=DISPLAY[v], color=COLORS[i],
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(LABELS, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Recall", fontweight="bold")
    ax.set_xlabel("Class", fontweight="bold")
    ax.set_title("Figure 2. Per-Class Recall\n"
                 "C2 recall: 0.381 → 0.905 (+52.4 pp); C0/C1/C3 stable",
                 fontweight="bold")
    ax.legend(loc="upper left", framealpha=0.9)
    # arrow annotation
    c2_base  = methods["base_input"]["recall_C2"]
    c2_final = methods["boundary_upgrade_C1_to_C2_final"]["recall_C2"]
    ax.annotate(f"+{c2_final-c2_base:.3f}\nC2 gain",
                xy=(2, c2_final), xytext=(2.3, 1.02),
                arrowprops=dict(arrowstyle="->", color="red", lw=1.5),
                fontsize=9, color="red", fontweight="bold")
    save(fig, "fig_02_perclass_recall.png")

# ════════════════════════════════════════════════════════════════════════════
# 4. Ordinal error distance
# ════════════════════════════════════════════════════════════════════════════
def fig_error_distance():
    err_base  = np.abs(y_true_arr - base_pred_arr)
    err_final = np.abs(y_true_arr - final_pred_arr)
    bins = [-0.5, 0.5, 1.5, 2.5, 3.5]
    err_labels = ["0 (correct)", "1", "2", "3"]
    mae_base  = methods["base_input"]["mae"]
    mae_final = methods["boundary_upgrade_C1_to_C2_final"]["mae"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, err, title, mae_v, color in zip(
        axes, [err_base, err_final], ["Base", "B2-Focused Final"],
        [mae_base, mae_final], ["#bdd7e7", "#08519c"]):
        counts, _ = np.histogram(err, bins=bins)
        pcts = counts / len(err) * 100
        bars = ax.bar(range(4), pcts, color=color, edgecolor="white", width=0.6)
        for bar, pct, cnt in zip(bars, pcts, counts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                    f"{cnt}\n({pct:.1f}%)", ha="center", va="bottom",
                    fontsize=9, fontweight="bold")
        ax.set_xticks(range(4)); ax.set_xticklabels(err_labels)
        ax.set_ylim(0, max(pcts.max() * 1.35, 15))
        ax.set_ylabel("Percentage (%)", fontweight="bold")
        ax.set_xlabel("Ordinal Error Distance  |y_true − y_pred|", fontweight="bold")
        ax.set_title(f"({title})  MAE = {mae_v:.4f}", fontweight="bold")
    fig.suptitle("Figure 3. Ordinal Error Distance Distribution\n"
                 "Final reduces off-by-one and severe errors (MAE 0.193 → 0.119)",
                 fontsize=12, fontweight="bold", y=1.02)
    save(fig, "fig_03_ordinal_error_distance.png")

# ════════════════════════════════════════════════════════════════════════════
# 5. Transition matrix base → final
# ════════════════════════════════════════════════════════════════════════════
def fig_transition():
    trans = np.zeros((N, N), dtype=int)
    for bt, fp in zip(base_pred_arr, final_pred_arr):
        trans[bt, fp] += 1
    fig, ax = plt.subplots(figsize=(6, 5.5))
    cmap = LinearSegmentedColormap.from_list("tr",
        ["#fff7f3", "#fcbba1", "#fc9272", "#de2d26", "#a50f15"])
    im = ax.imshow(trans, cmap=cmap, aspect="auto")
    annotate_cells(ax, trans)
    ax.set_xticks(range(N)); ax.set_xticklabels(LABELS, rotation=30, ha="right")
    ax.set_yticks(range(N)); ax.set_yticklabels(LABELS)
    ax.set_xlabel("Final Predicted", fontweight="bold")
    ax.set_ylabel("Base Predicted", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Count")
    ax.set_title("Figure 4. Prediction Transition: Base → B2-Focused Final\n"
                 "Main change concentrated at C1→C2 boundary",
                 fontweight="bold", pad=12)
    c12 = trans[1, 2]
    ax.annotate(f"C1→C2: {c12}\n(C2 recall gain)",
                xy=(2, 1), xytext=(2.55, 0.4),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.3),
                fontsize=9, color="darkred", fontweight="bold")
    save(fig, "fig_04_transition_matrix.png")

# ════════════════════════════════════════════════════════════════════════════
# 6. Fixed / Harmed waterfall
# ════════════════════════════════════════════════════════════════════════════
def fig_fixed_harmed():
    n_changed  = int(np.sum(base_pred_arr != final_pred_arr))
    n_fixed    = int(np.sum(fixed_arr == 1))
    n_harmed   = int(np.sum(harmed_arr == 1))
    n_unc_corr = int(np.sum((base_pred_arr == final_pred_arr) & (final_pred_arr == y_true_arr)))
    n_unc_wrong= int(np.sum((base_pred_arr == final_pred_arr) & (final_pred_arr != y_true_arr)))

    cats = ["Unchanged\n(Correct)", "Unchanged\n(Wrong)", "Fixed", "Harmed"]
    vals = [n_unc_corr, n_unc_wrong, n_fixed, n_harmed]
    cols = ["#74c476", "#de2d26", "#3182bd", "#fc9272"]
    hatches = ["", "", "", "///"]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(cats))
    bars = ax.bar(x, vals, color=cols, edgecolor="white", width=0.55)
    for bar, hatch in zip(bars, hatches):
        if hatch: bar.set_hatch(hatch)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                str(v), ha="center", va="bottom", fontsize=13, fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels(cats, fontweight="bold")
    ax.set_ylabel("Number of Samples", fontweight="bold")
    net = n_fixed - n_harmed
    ax.set_title(f"Figure 5. Calibration Impact: Fixed vs Harmed\n"
                 f"{n_changed}/{len(y_true_arr)} samples changed | Net gain = +{net} correct",
                 fontweight="bold")
    ax.text(0.5, 0.90, f"Net gain: +{net} correct predictions",
            transform=ax.transAxes, ha="center", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff7bc", edgecolor="#d95f0e"),
            fontweight="bold", color="#d95f0e")
    save(fig, "fig_05_fixed_harmed.png")

# ════════════════════════════════════════════════════════════════════════════
# 7. B2 probability distribution
# ════════════════════════════════════════════════════════════════════════════
def fig_b2_prob():
    prob_vals = prob_c12_arr  # from outer scope
    has_prob  = np.any(~np.isnan(prob_vals))
    # proxy: vote_C2 / sum(votes) — always available
    vc2  = df_pred["vote_C2"].values if "vote_C2" in df_pred.columns else np.zeros(len(df_pred))
    vsum = df_pred[[f"vote_C{c}" for c in range(N)]].sum(axis=1).values
    proxy = np.where(vsum > 0, vc2 / vsum, 0.0)

    mask_c1_base = base_pred_arr == 1
    mask_change  = mask_c1_base & (final_pred_arr == 2)
    mask_stay    = mask_c1_base & (final_pred_arr == 1)

    if has_prob:
        scores_c1_base = prob_vals[mask_c1_base]
        scores_change  = prob_vals[mask_change]
        scores_stay    = prob_vals[mask_stay]
        scores_all     = prob_vals
        xlabel = "B2 Boundary Probability  P(y ≥ Moderate)"
    else:
        scores_c1_base = proxy[mask_c1_base]
        scores_change  = proxy[mask_change]
        scores_stay    = proxy[mask_stay]
        scores_all     = proxy
        xlabel = "Expert Vote Ratio  vote_C2 / total_votes"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: histogram
    ax = axes[0]
    if len(scores_stay) > 0:
        ax.hist(scores_stay, bins=14, alpha=0.75, color="#6baed6",
                label=f"Stayed C1 (n={len(scores_stay)})", edgecolor="white")
    if len(scores_change) > 0:
        ax.hist(scores_change, bins=14, alpha=0.85, color="#08519c",
                label=f"C1→C2 upgraded (n={len(scores_change)})", edgecolor="white")
    ax.set_xlabel(xlabel, fontweight="bold")
    ax.set_ylabel("Count", fontweight="bold")
    ax.set_title("C1-Base Candidates:\nScore Distribution by Outcome", fontweight="bold")
    ax.legend(loc="upper left", framealpha=0.9)

    # Right: boxplot by true class
    ax = axes[1]
    bp_data, bp_labels = [], []
    for c, label in enumerate(LABELS):
        group = scores_all[y_true_arr == c]
        if len(group) > 0:
            bp_data.append(group)
            bp_labels.append(label)
    if bp_data:
        bp = ax.boxplot(bp_data, labels=bp_labels, patch_artist=True,
                        showmeans=True, meanline=True,
                        medianprops=dict(color="red", lw=1.5),
                        meanprops=dict(color="green", lw=1.5, ls="--"))
        for patch, color in zip(bp["boxes"], ["#fee5d9","#fcae91","#fb6a4a","#cb181d"]):
            patch.set_facecolor(color); patch.set_alpha(0.75)
    ax.set_ylabel("B2 Boundary Score", fontweight="bold")
    ax.set_xlabel("True Class", fontweight="bold")
    ax.set_title("B2 Score by True Class\n(higher = closer to Severe)", fontweight="bold")
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([0],[0], color="red", lw=1.5, label="Median"),
        Line2D([0],[0], color="green", lw=1.5, ls="--", label="Mean"),
    ], loc="upper left", framealpha=0.9)

    fig.suptitle("Figure 6. B2 Boundary Score Analysis\n"
                 "Upgraded C1→C2 samples have higher B2 scores than stayed-C1",
                 fontsize=12, fontweight="bold", y=1.02)
    save(fig, "fig_06_b2_prob_distribution.png")

# ════════════════════════════════════════════════════════════════════════════
# 8. Activity-Boundary heatmap
# ════════════════════════════════════════════════════════════════════════════
def fig_activity_heatmap():
    sessions = ["S4", "S7", "S9", "S10", "S11", "S12", "S14"]
    b2_mat = np.zeros((len(sessions), N))
    b3_mat = np.zeros((len(sessions), N))

    for si, s in enumerate(sessions):
        for c in range(N):
            mask = y_true_arr == c
            if mask.sum() == 0: continue
            col_b2 = f"bd_{s}_B2_score"
            col_b3 = f"bd_{s}_B3_score"
            if col_b2 in df_pred.columns:
                v = pd.to_numeric(df_pred.loc[mask, col_b2], errors="coerce")
                v = v[~np.isnan(v)]
                b2_mat[si, c] = v.mean() if len(v) > 0 else 0.0
            if col_b3 in df_pred.columns:
                v = pd.to_numeric(df_pred.loc[mask, col_b3], errors="coerce")
                v = v[~np.isnan(v)]
                b3_mat[si, c] = v.mean() if len(v) > 0 else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    cmap_b2 = LinearSegmentedColormap.from_list("b2", ["#f7fcf5","#74c476","#238b45","#00441b"])
    cmap_b3 = LinearSegmentedColormap.from_list("b3", ["#fff5f0","#fc9272","#de2d26","#7f0000"])

    for ax, mat, title, cmap in zip(axes, [b2_mat, b3_mat],
        ["B2 Boundary Score  (y ≥ 2)", "B3 Boundary Score  (y ≥ 3)"],
        [cmap_b2, cmap_b3]):
        im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=1)
        annotate_cells(ax, mat, fmt="{:.2f}", fs=8)
        ax.set_xticks(range(N)); ax.set_xticklabels(LABELS)
        ax.set_yticks(range(len(sessions))); ax.set_yticklabels(sessions)
        ax.set_xlabel("True Class", fontweight="bold")
        ax.set_ylabel("Activity / Session", fontweight="bold")
        ax.set_title(title, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Mean Score")

    fig.suptitle("Figure 7. Activity-Specific Boundary Evidence Heatmap\n"
                 "B2 provides stronger, more consistent signal than B3 across all classes",
                 fontsize=12, fontweight="bold", y=1.02)
    save(fig, "fig_07_activity_boundary_heatmap.png")

# ════════════════════════════════════════════════════════════════════════════
# 9. B1/B2/B3 boundary ablation (AUC)
# ════════════════════════════════════════════════════════════════════════════
def fig_ablation():
    auc_path = ROOT.parent / "outputs/shimmer/seed42/figures/boundary_clarity/02_boundary_auc_b123.csv"
    df_auc_raw = pd.read_csv(auc_path).fillna(0.0)
    # CSV is long format: stage, boundary, auc → pivot to wide
    df_auc_wide = df_auc_raw.pivot(index="stage", columns="boundary", values="auc").fillna(0.0)
    df_auc_wide.columns = [str(c) for c in df_auc_wide.columns]
    df_auc_wide.index = [str(idx) for idx in df_auc_wide.index]
    df_auc = df_auc_wide.reset_index()
    df_auc.rename(columns={"index": "stage"}, inplace=True)
    # Ensure B1, B2, B3 columns exist
    for col in ["B1", "B2", "B3"]:
        if col not in df_auc.columns:
            df_auc[col] = 0.0
    stages  = [str(s) for s in df_auc["stage"].tolist()]
    b1 = df_auc["B1"].tolist()
    b2 = df_auc["B2"].tolist()
    b3 = df_auc["B3"].tolist()
    print("AUC stages:", stages)
    print("B2 vals:", [f"{v:.3f}" for v in b2])

    x = np.arange(len(stages)); w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (vals, label, color) in enumerate(
        zip([b1, b2, b3], ["B1 (y≥1)", "B2 (y≥2)", "B3 (y≥3)"],
            ["#9ecae1","#3182bd","#08519c"])):
        ax.bar(x + (i-1)*w, vals, w, label=label, color=color,
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(stages, rotation=20, ha="right")
    ax.set_ylim(0, 1.15); ax.set_ylabel("AUC", fontweight="bold")
    ax.set_xlabel("Pipeline Stage", fontweight="bold")
    ax.set_title("Figure 8. Boundary AUC by Stage & Boundary\n"
                 "Final stage achieves highest B2 AUC; B2 is the most discriminative",
                 fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    save(fig, "fig_08_boundary_ablation_auc.png")

# ════════════════════════════════════════════════════════════════════════════
# 10. All 7 metrics grouped bar
# ════════════════════════════════════════════════════════════════════════════
def fig_all_metrics():
    METRICS = [
        ("Acc",           "acc",                  1.0),
        ("Balanced Acc",  "balanced_acc",         1.0),
        ("Macro-F1",      "macro_f1",             1.0),
        ("QWK",           "qwk",                  1.0),
        ("MAE",           "mae",                  0.0),  # lower better
        ("Severe Err ≥2", "severe_error_rate_ge2",0.0),
        ("C2 Recall",     "recall_C2",            1.0),
    ]
    x = np.arange(len(METRICS)); w = 0.25
    fig, ax = plt.subplots(figsize=(14, 5))
    for i, v in enumerate(ORDER):
        vals = [methods[v][k] * inv for (_, k, inv) in METRICS]
        ax.bar(x + (i-1)*w, vals, w, label=DISPLAY[v], color=COLORS[i],
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in METRICS], fontweight="bold")
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title("Figure 9. Seven-Metric Comparison — Base vs KNN Router vs B2-Focused Final\n"
                 "B2-Focused Final leads on all ordinal-quality metrics (C2 recall +52.4 pp, "
                 "QWK 0.851→0.912, Severe error 0.022→0.015)",
                 fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.axhline(y=0.8, color="grey", ls=":", alpha=0.4, lw=0.8)
    save(fig, "fig_09_all_metrics_bar.png")

# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(f"\nOutput: {OUT}\n")
    fig_main_table()
    fig_confusion()
    fig_perclass_recall()
    fig_error_distance()
    fig_transition()
    fig_fixed_harmed()
    fig_b2_prob()
    fig_activity_heatmap()
    fig_ablation()
    fig_all_metrics()
    print("\n✅ Done — all figures saved to", OUT)
