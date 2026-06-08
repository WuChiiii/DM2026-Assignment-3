"""
DM Assignment 3 - Q1 Preliminary Analysis
==========================================
"""

import os, glob, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (f1_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay)
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
TRAIN_DIR   = "./train"
OUTPUT_DIR  = "./q1_figures"
SEQ_LEN     = 300
FEATURE_COLS = ["mean_x", "mean_y", "mean_z", "std_x", "std_y", "std_z"]
LABEL_NAMES  = {
    0: "Label 0", 1: "Label 1", 2: "Label 2",
    3: "Label 3", 4: "Label 4", 5: "Label 5",
}
COLORS = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#EDC948"]

os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "font.size":      12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi":     150,
})


# ─────────────────────────────────────────────
# 1. 載入資料
# ─────────────────────────────────────────────

def load_all(data_dir):
    X_flat, X_stats, X_raw, y = [], [], [], []
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"),
                             recursive=True))
    print(f"[載入] 發現 {len(files)} 個 CSV 檔案...")

    for fpath in files:
        df = pd.read_csv(fpath)
        df[FEATURE_COLS] = df[FEATURE_COLS].interpolate("linear").fillna(0)
        seq = df[FEATURE_COLS].values[:SEQ_LEN].astype(np.float32)
        if len(seq) < SEQ_LEN:
            seq = np.pad(seq, ((0, SEQ_LEN - len(seq)), (0, 0)))

        # Flattened (用於 Naive Baseline)
        X_flat.append(seq.flatten())

        # 手工統計特徵（每個 channel 的 mean/std/min/max）
        feats = []
        for i in range(6):
            ch = seq[:, i]
            feats += [ch.mean(), ch.std(), ch.min(), ch.max()]
        X_stats.append(feats)

        X_raw.append(seq)
        if "label" in df.columns:
            y.append(int(df["label"].iloc[0]))

    return (np.array(X_flat),
            np.array(X_stats, dtype=np.float32),
            X_raw,
            np.array(y))


# ─────────────────────────────────────────────
# 2. 圖 1：Label 分布
# ─────────────────────────────────────────────

def plot_label_distribution(y):
    labels, counts = np.unique(y, return_counts=True)
    total = len(y)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Figure 1: Label Distribution in Training Set", fontsize=15, y=1.02)

    # 左：長條圖
    bars = axes[0].bar(labels, counts,
                       color=[COLORS[l] for l in labels],
                       edgecolor="white", linewidth=0.8)
    for bar, cnt in zip(bars, counts):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 30,
                     f"{cnt:,}\n({cnt/total:.1%})",
                     ha="center", va="bottom", fontsize=10)
    axes[0].set_xlabel("Activity Label")
    axes[0].set_ylabel("Number of Samples")
    axes[0].set_title("Sample Count per Label")
    axes[0].set_xticks(labels)
    axes[0].set_ylim(0, max(counts) * 1.2)
    axes[0].axhline(total / 6, color="red", linestyle="--",
                    alpha=0.5, label=f"Balanced (={total//6:,})")
    axes[0].legend()

    # 右：圓餅圖
    wedges, texts, autotexts = axes[1].pie(
        counts,
        labels=[f"Label {l}" for l in labels],
        colors=COLORS,
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    axes[1].set_title("Proportion of Each Label")

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "fig1_label_distribution.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  [儲存] {out}")

    # 印出統計
    print("\n  Label 分布：")
    for l, c in zip(labels, counts):
        print(f"    Label {l}: {c:4d} ({c/total:.1%})")
    imbalance = max(counts) / min(counts)
    print(f"  最大/最小比例（不平衡程度）：{imbalance:.1f}x")


# ─────────────────────────────────────────────
# 3. 圖 2：各 Label 的 Magnitude 時序比較
# ─────────────────────────────────────────────

def plot_magnitude_timeseries(X_raw, y, n_samples=3):
    """
    針對 Label 1 vs Label 2 的對比，每個 label 各取 n_samples 個典型樣本。
    """
    focus_labels = [0, 1, 2, 3, 4, 5]
    fig, axes = plt.subplots(len(focus_labels), n_samples,
                             figsize=(n_samples * 5, len(focus_labels) * 2.8))
    fig.suptitle("Figure 2: Magnitude Time Series per Label\n"
                 "(Each row = one label, each column = one sample)",
                 fontsize=14)

    for row, lbl in enumerate(focus_labels):
        idxs = np.where(y == lbl)[0]
        # 選最「典型」的樣本（最靠近 magnitude 均值的）
        mags = [np.sqrt(np.sum(X_raw[i][:, :3]**2, axis=1)) for i in idxs]
        mean_profile = np.mean([m.mean() for m in mags])
        diffs = [abs(m.mean() - mean_profile) for m in mags]
        chosen = np.argsort(diffs)[:n_samples]

        for col, ci in enumerate(chosen):
            ax = axes[row][col]
            mag = mags[ci]
            ax.plot(mag, color=COLORS[lbl], linewidth=0.8, alpha=0.9)
            ax.axhline(1.0, color="gray", linestyle="--",
                       linewidth=0.5, alpha=0.5)
            ax.set_ylim(0.5, 2.0)
            ax.set_xlim(0, 299)
            if col == 0:
                ax.set_ylabel(f"Label {lbl}", fontsize=10, color=COLORS[lbl],
                              fontweight="bold")
            if row == len(focus_labels) - 1:
                ax.set_xlabel("Time (s)")
            if row == 0:
                ax.set_title(f"Sample {col+1}", fontsize=10)
            ax.tick_params(labelsize=7)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "fig2_magnitude_timeseries.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  [儲存] {out}")


def plot_label1_vs_label2(X_raw, y):
    """
    重點對比：Label 1 vs Label 2 的 magnitude 和 jerk 分布。
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("Figure 3: Label 1 vs Label 2 Signal Analysis\n"
                 "(Core Classification Challenge)", fontsize=14)

    for lbl, color, name in [(1, COLORS[1], "Label 1"), (2, COLORS[2], "Label 2")]:
        idxs = np.where(y == lbl)[0][:50]   # 取前 50 個樣本

        mags  = [np.sqrt(np.sum(X_raw[i][:, :3]**2, axis=1)) for i in idxs]
        jerks = [np.abs(np.diff(m, prepend=m[0])) for m in mags]

        # 上左：magnitude 時序（均值±std）
        mag_stack = np.stack(mags)
        axes[0][0].fill_between(
            range(300),
            mag_stack.mean(0) - mag_stack.std(0),
            mag_stack.mean(0) + mag_stack.std(0),
            alpha=0.2, color=color
        )
        axes[0][0].plot(mag_stack.mean(0), color=color,
                        label=name, linewidth=1.5)

        # 上右：jerk 時序（均值±std）
        jerk_stack = np.stack(jerks)
        axes[0][1].fill_between(
            range(300),
            jerk_stack.mean(0) - jerk_stack.std(0),
            jerk_stack.mean(0) + jerk_stack.std(0),
            alpha=0.2, color=color
        )
        axes[0][1].plot(jerk_stack.mean(0), color=color,
                        label=name, linewidth=1.5)

        # 下左：magnitude 整體分布（KDE）
        all_mag = np.concatenate(mags)
        axes[1][0].hist(all_mag, bins=80, alpha=0.5, color=color,
                        label=name, density=True)

        # 下右：jerk 分布（KDE，只看 >0.01 的部分，排除靜止）
        all_jerk = np.concatenate(jerks)
        axes[1][1].hist(all_jerk[all_jerk < 0.5], bins=80, alpha=0.5,
                        color=color, label=name, density=True)

    for ax, title, xl in zip(
        axes.flatten(),
        ["Mean Magnitude ± Std Over Time",
         "Mean Jerk ± Std Over Time",
         "Magnitude Value Distribution",
         "Jerk Value Distribution (< 0.5g)"],
        ["Time (s)", "Time (s)", "Magnitude (g)", "Jerk (g/s)"]
    ):
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xl)
        ax.legend(fontsize=10)
        ax.axhline(0, color="gray", linewidth=0.3, alpha=0.3)

    axes[0][0].axhline(1.0, color="gray", linestyle="--",
                       alpha=0.4, linewidth=0.8, label="1g (gravity)")
    axes[0][0].set_ylabel("Magnitude (g)")
    axes[0][1].set_ylabel("Jerk (g/s)")
    axes[1][0].axvline(1.0, color="gray", linestyle="--", alpha=0.4)
    axes[1][0].set_ylabel("Density")
    axes[1][1].set_ylabel("Density")

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "fig3_label1_vs_label2.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  [儲存] {out}")


# ─────────────────────────────────────────────
# 4. 圖 4：各 Label 的特徵分布（箱型圖）
# ─────────────────────────────────────────────

def plot_feature_boxplots(X_raw, y):
    """
    計算每個樣本的 magnitude mean/std，以箱型圖比較各 Label。
    """
    mag_means, mag_stds, std_means = [], [], []
    for seq in X_raw:
        mag = np.sqrt(seq[:, 0]**2 + seq[:, 1]**2 + seq[:, 2]**2)
        mag_means.append(mag.mean())
        mag_stds.append(mag.std())
        # std_xyz 的均值（動作強度指標）
        std_means.append(np.concatenate([seq[:, 3], seq[:, 4], seq[:, 5]]).mean())

    df = pd.DataFrame({
        "label": y,
        "mag_mean": mag_means,
        "mag_std":  mag_stds,
        "std_mean": std_means,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Figure 4: Feature Distribution per Label (Boxplots)", fontsize=14)

    for ax, col, title in zip(
        axes,
        ["mag_mean", "mag_std", "std_mean"],
        ["Magnitude Mean (g)\n(Static: ~1g)",
         "Magnitude Std (g)\n(Activity Variation)",
         "Mean Std_xyz (g)\n(Motion Intensity)"]
    ):
        data = [df[df["label"] == l][col].values for l in range(6)]
        bp = ax.boxplot(data, patch_artist=True, notch=False,
                        medianprops={"color": "white", "linewidth": 2})
        for patch, color in zip(bp["boxes"], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_xticklabels([f"L{l}" for l in range(6)])
        ax.set_xlabel("Label")
        ax.set_title(title)

        # 在 mag_mean 圖上加 1g 水平線
        if col == "mag_mean":
            ax.axhline(1.0, color="red", linestyle="--",
                       alpha=0.5, linewidth=1, label="1g (gravity)")
            ax.legend(fontsize=9)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "fig4_feature_boxplots.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  [儲存] {out}")


# ─────────────────────────────────────────────
# 5. 圖 5：PCA 特徵空間可視化
# ─────────────────────────────────────────────

def plot_pca(X_stats, y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_stats)
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"Figure 5: PCA Visualization of Feature Space\n"
        f"(PC1 explains {pca.explained_variance_ratio_[0]:.1%}, "
        f"PC2 explains {pca.explained_variance_ratio_[1]:.1%})",
        fontsize=14
    )

    # 左：全部 label
    for lbl in range(6):
        mask = y == lbl
        axes[0].scatter(X_2d[mask, 0], X_2d[mask, 1],
                        c=COLORS[lbl], s=8, alpha=0.3, label=f"Label {lbl}")
    axes[0].set_title("All Labels")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(markerscale=3, fontsize=9)

    # 右：只看 Label 1 vs Label 2（核心問題）
    for lbl, alpha in [(0, 0.05), (3, 0.05), (4, 0.05), (5, 0.05)]:
        mask = y == lbl
        axes[1].scatter(X_2d[mask, 0], X_2d[mask, 1],
                        c="lightgray", s=6, alpha=alpha)
    for lbl in [1, 2]:
        mask = y == lbl
        axes[1].scatter(X_2d[mask, 0], X_2d[mask, 1],
                        c=COLORS[lbl], s=12, alpha=0.5,
                        label=f"Label {lbl} (n={mask.sum()})")
    axes[1].set_title("Label 1 vs Label 2 (Core Challenge)\n"
                      "Gray = other labels")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(markerscale=2, fontsize=10)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "fig5_pca_visualization.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  [儲存] {out}")


# ─────────────────────────────────────────────
# 6. 圖 6：Naive Baseline 的 Confusion Matrix
# ─────────────────────────────────────────────

def run_naive_baselines(X_flat, X_stats, y):
    """
    跑兩個 Naive Baseline：
      ① Ridge Classifier（flatten + StandardScaler）
      ② Random Forest（手工統計特徵）
    用 5-fold CV 取 OOF F1。
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, X, clf in [
        ("Ridge (flatten 1800-dim)", X_flat,
         RidgeClassifier(alpha=1.0, class_weight="balanced")),
        ("Random Forest (stats 24-dim)", X_stats,
         RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                random_state=42, n_jobs=-1)),
    ]:
        scaler = StandardScaler()
        all_preds, all_true = [], []
        for tr_idx, va_idx in skf.split(X, y):
            X_tr = scaler.fit_transform(X[tr_idx])
            X_va = scaler.transform(X[va_idx])
            clf.fit(X_tr, y[tr_idx])
            if hasattr(clf, "decision_function"):
                preds = clf.predict(X_va)
            else:
                preds = clf.predict(X_va)
            all_preds.extend(preds)
            all_true.extend(y[va_idx])

        f1 = f1_score(all_true, all_preds, average="macro")
        results[name] = (f1, all_true, all_preds)
        print(f"\n  [{name}] OOF macro F1 = {f1:.4f}")
        print(classification_report(all_true, all_preds, digits=3))

    # 畫兩個 Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Figure 6: Confusion Matrix of Naive Baselines", fontsize=14)

    for ax, (name, (f1, true, pred)) in zip(axes, results.items()):
        cm = confusion_matrix(true, pred, normalize="true")
        disp = ConfusionMatrixDisplay(cm,
                                      display_labels=[f"L{i}" for i in range(6)])
        disp.plot(ax=ax, colorbar=False, cmap="Blues", values_format=".2f")
        ax.set_title(f"{name}\nOOF macro F1 = {f1:.4f}", fontsize=11)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "fig6_confusion_matrix.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"\n  [儲存] {out}")

    return results


# ─────────────────────────────────────────────
# 7. 圖 7：Label 1/2 的 std_x 分布對比
# ─────────────────────────────────────────────

def plot_std_distribution(X_raw, y):
    """
    展示 Label 1 和 Label 2 在 std_x 特徵上的分布重疊。
    這是說明為什麼這個問題困難的關鍵圖表。
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Figure 7: Why Label 1 vs Label 2 is Hard\n"
        "(Feature distribution overlap in key discriminative features)",
        fontsize=13
    )

    features = {
        "std_x (std of mean_x)": 3,
        "std_y (std of mean_y)": 4,
        "mag_std (magnitude std)": None,   # 需要計算
    }

    for ax, (fname, fidx) in zip(axes, features.items()):
        for lbl in [1, 2]:
            idxs = np.where(y == lbl)[0]
            if fidx is not None:
                vals = [X_raw[i][:, fidx].mean() for i in idxs]
            else:
                vals = [np.sqrt(np.sum(X_raw[i][:, :3]**2, axis=1)).std()
                        for i in idxs]
            ax.hist(vals, bins=60, alpha=0.55, color=COLORS[lbl],
                    label=f"Label {lbl} (n={len(idxs)})",
                    density=True, edgecolor="none")

        ax.set_title(fname, fontsize=11)
        ax.set_xlabel("Feature Value")
        ax.set_ylabel("Density")
        ax.legend(fontsize=10)

    # 加上重疊度說明
    fig.text(0.5, -0.03,
             "These overlapping distributions reveal why Label 1 and Label 2 "
             "are the hardest pair to separate.\n"
             "Both show similar global statistics despite fundamentally different "
             "temporal patterns (isolated spikes vs. continuous vibration).",
             ha="center", fontsize=10, style="italic", color="#555555")

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "fig7_label1_label2_overlap.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  [儲存] {out}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  DM Assignment 3 - Q1 Preliminary Analysis")
    print("=" * 55)

    print("\n[Step 1] 載入訓練資料...")
    X_flat, X_stats, X_raw, y = load_all(TRAIN_DIR)
    print(f"  Training samples: {len(y)}")
    print(f"  X_flat shape:     {X_flat.shape}")
    print(f"  X_stats shape:    {X_stats.shape}")

    print("\n[Step 2] 圖 1：Label 分布...")
    plot_label_distribution(y)

    print("\n[Step 3] 圖 2：Magnitude 時序比較...")
    plot_magnitude_timeseries(X_raw, y, n_samples=3)

    print("\n[Step 4] 圖 3：Label 1 vs Label 2 對比分析...")
    plot_label1_vs_label2(X_raw, y)

    print("\n[Step 5] 圖 4：特徵分布箱型圖...")
    plot_feature_boxplots(X_raw, y)

    print("\n[Step 6] 圖 5：PCA 特徵空間可視化...")
    plot_pca(X_stats, y)

    print("\n[Step 7] 圖 6：Naive Baseline + Confusion Matrix...")
    results = run_naive_baselines(X_flat, X_stats, y)

    print("\n[Step 8] 圖 7：Label 1/2 特徵重疊分析...")
    plot_std_distribution(X_raw, y)

    print(f"\n{'='*55}")
    print(f"  所有圖表已儲存至：{OUTPUT_DIR}/")
    print(f"  生成的圖表清單：")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"    - {f}")
    print("=" * 55)

    # 印出 Naive Baseline 總結
    print("\n  Naive Baseline 結果總結：")
    for name, (f1, _, _) in results.items():
        print(f"    {name:40s}: macro F1 = {f1:.4f}")
    print("\n  （對照：Baseline-3 = 0.7088，我們的最佳方法 = 0.8217）")


if __name__ == "__main__":
    main()