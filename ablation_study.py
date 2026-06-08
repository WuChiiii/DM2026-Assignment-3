"""
Ablation Study for HAR Temporal GCN

"""

import os, sys, glob, warnings, time, json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

try:
    from aeon.transformations.collection.convolution_based import MiniRocketMultivariate
    ROCKET_BACKEND = "aeon"
except ImportError:
    from sktime.transformations.panel.rocket import MiniRocketMultivariate
    ROCKET_BACKEND = "sktime"


# ─────────────────────────────────────────────
# Tee: 同時輸出到 terminal 和 log file
# ─────────────────────────────────────────────

class Tee:
    """將 stdout 同步寫入 log file。"""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", buffering=1, encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

TRAIN_DIR    = "./train"
TEST_DIR     = "./test"
LOG_FILE     = "ablation_results.log"
SUMMARY_CSV  = "ablation_summary.csv"

SEED       = 42
N_SPLITS   = 5
N_CLASSES  = 6
FEATURE_COLS = ["mean_x", "mean_y", "mean_z", "std_x", "std_y", "std_z"]
SEQ_LEN    = 300
FS         = 1.0

N_KERNELS           = 10000
N_ROCKET_COMPONENTS = 50

PATCH_SIZE   = 5
N_PATCHES    = SEQ_LEN // PATCH_SIZE   # 60
SIM_TOP_K    = 5
GCN_HIDDEN   = 64
GCN_DROPOUT  = 0.35
GCN_EPOCHS   = 200
GCN_LR       = 5e-4
GCN_BATCH    = 64
GCN_WD       = 1e-4
GCN_N_LAYERS = 3
LABEL_SMOOTH = 0.05
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_counts      = np.array([4560, 4624, 357, 649, 139, 526], dtype=np.float32)
CLASS_WEIGHTS = torch.tensor(_counts.sum() / (_counts * N_CLASSES), dtype=torch.float32)

LGBM_PARAMS = {
    "objective": "multiclass", "num_class": N_CLASSES,
    "metric": "multi_logloss", "n_estimators": 1000,
    "learning_rate": 0.05, "num_leaves": 63, "max_depth": -1,
    "min_child_samples": 10, "subsample": 0.8, "colsample_bytree": 0.8,
    "reg_alpha": 0.1, "reg_lambda": 1.0, "class_weight": "balanced",
    "random_state": SEED, "n_jobs": -1, "verbose": -1,
}
XGB_PARAMS = {
    "objective": "multi:softprob", "num_class": N_CLASSES,
    "n_estimators": 1000, "learning_rate": 0.05, "max_depth": 6,
    "subsample": 0.8, "colsample_bytree": 0.8,
    "reg_alpha": 0.1, "reg_lambda": 1.0, "eval_metric": "mlogloss",
    "early_stopping_rounds": 50, "random_state": SEED,
    "n_jobs": -1, "verbosity": 0,
}


# ─────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────

def extract_features(seq: np.ndarray) -> np.ndarray:
    feats = []
    mx, my, mz = seq[:, 0], seq[:, 1], seq[:, 2]
    sx, sy, sz = seq[:, 3], seq[:, 4], seq[:, 5]
    mag   = np.sqrt(mx**2 + my**2 + mz**2)
    jerk  = np.diff(mag, prepend=mag[0])
    horiz = np.sqrt(mx**2 + my**2)
    channels = {
        "mean_x": mx, "mean_y": my, "mean_z": mz,
        "std_x": sx, "std_y": sy, "std_z": sz,
        "mag": mag, "jerk": jerk, "horiz": horiz,
    }
    for ch in channels.values():
        feats += [ch.mean(), ch.std(), ch.min(), ch.max(),
                  ch.max()-ch.min(),
                  np.percentile(ch, 25), np.percentile(ch, 75),
                  np.percentile(ch, 75)-np.percentile(ch, 25),
                  float(stats.skew(ch)), float(stats.kurtosis(ch)),
                  np.sqrt(np.mean(ch**2)), np.mean(np.abs(ch)),
                  float(np.sum(np.abs(np.diff(np.sign(ch))) != 0)) / len(ch),
                  np.sum(np.abs(np.diff(ch))), np.mean(np.abs(np.diff(ch)))]
    for ch in channels.values():
        N = len(ch); freqs = np.fft.rfftfreq(N, d=1.0/FS)
        fft_v = np.abs(np.fft.rfft(ch)); power = fft_v**2
        total_pwr = power.sum()+1e-8
        dom_idx = np.argmax(fft_v[1:])+1
        low_pwr = power[freqs <= 0.1].sum()/total_pwr
        mid_pwr = power[(freqs > 0.1) & (freqs <= 0.3)].sum()/total_pwr
        hi_pwr  = power[freqs > 0.3].sum()/total_pwr
        p_norm  = power/total_pwr; p_norm = p_norm[p_norm > 0]
        spec_ent = float(-np.sum(p_norm*np.log(p_norm)))
        top5_idx = np.argsort(fft_v)[::-1][1:6]
        feats += [freqs[dom_idx], fft_v[dom_idx], low_pwr, mid_pwr, hi_pwr, spec_ent]
        feats += fft_v[top5_idx].tolist() + freqs[top5_idx].tolist()
    for ch in [mx, my, mz, mag]:
        for lag in [1, 5, 10, 20, 30, 60]:
            if lag < len(ch):
                c = np.corrcoef(ch[:-lag], ch[lag:])[0, 1]
                feats.append(0.0 if np.isnan(c) else float(c))
            else:
                feats.append(0.0)
    for ch in [mx, my, mz, mag, jerk]:
        pos_peaks, pos_props = find_peaks(ch, height=ch.mean(), distance=3)
        neg_peaks, _ = find_peaks(-ch, height=-ch.mean(), distance=3)
        n_pos = len(pos_peaks); n_neg = len(neg_peaks)
        feats += [n_pos, n_neg,
                  np.mean(np.diff(pos_peaks)) if n_pos > 1 else 0.0,
                  np.std(np.diff(pos_peaks)) if n_pos > 2 else 0.0,
                  float(pos_props["peak_heights"].mean()) if n_pos > 0 else 0.0]
    for ch in [mx, my, mz, mag]:
        feats += [np.sum(ch**2), np.sum(ch**2)/len(ch), np.sum(np.abs(np.diff(ch, n=2)))]
    pairs = [("mean_x","mean_y"),("mean_x","mean_z"),("mean_y","mean_z"),
             ("std_x","std_y"),("std_x","std_z"),("std_y","std_z"),
             ("mag","horiz"),("mag","jerk")]
    for a, b in pairs:
        c = np.corrcoef(channels[a], channels[b])[0, 1]
        feats.append(0.0 if np.isnan(c) else float(c))
    for s, e in [(0, 100), (100, 200), (200, 300)]:
        seg = seq[s:e]
        seg_mag = np.sqrt(seg[:,0]**2 + seg[:,1]**2 + seg[:,2]**2)
        feats += [seg_mag.mean(), seg_mag.std(), seg_mag.max()-seg_mag.min(),
                  float(stats.skew(seg_mag)), np.sqrt(np.mean(seg_mag**2))]
    return np.array(feats, dtype=np.float32)


def load_and_extract(data_dir: str):
    X_hand, X_raw, y, file_ids = [], [], [], []
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No CSV files found under: {data_dir}")
    for fpath in files:
        df = pd.read_csv(fpath)
        df[FEATURE_COLS] = df[FEATURE_COLS].interpolate("linear").fillna(0)
        seq = df[FEATURE_COLS].values[:SEQ_LEN].astype(np.float32)
        if len(seq) < SEQ_LEN:
            seq = np.pad(seq, ((0, SEQ_LEN - len(seq)), (0, 0)))
        X_hand.append(extract_features(seq))
        X_raw.append(seq)
        file_ids.append(int(df["file_id"].iloc[0]))
        if "label" in df.columns:
            y.append(int(df["label"].iloc[0]))
    return (np.stack(X_hand), np.stack(X_raw),
            np.array(y) if y else None, file_ids)


# ─────────────────────────────────────────────
# Graph construction
# ─────────────────────────────────────────────

def build_node_features(seq: np.ndarray) -> np.ndarray:
    patches = seq.reshape(N_PATCHES, PATCH_SIZE, 6)
    base = np.concatenate([
        patches.mean(axis=1), patches.std(axis=1),
        patches.max(axis=1),  patches.min(axis=1),
    ], axis=1)
    mx = patches[:, :, 0]; my = patches[:, :, 1]; mz = patches[:, :, 2]
    mag  = np.sqrt(mx**2 + my**2 + mz**2)
    jerk = np.abs(np.diff(mag, axis=1, prepend=mag[:, :1]))
    extra = np.stack([mag.mean(axis=1), mag.std(axis=1),
                      jerk.mean(axis=1), jerk.std(axis=1)], axis=1)
    dom_freqs = np.zeros((N_PATCHES, 4), dtype=np.float32)
    freqs = np.fft.rfftfreq(PATCH_SIZE, d=1.0 / FS)
    for p_idx in range(N_PATCHES):
        for ch_idx, ch in enumerate([mx[p_idx], my[p_idx], mz[p_idx], mag[p_idx]]):
            fft_v = np.abs(np.fft.rfft(ch))
            dom_idx = np.argmax(fft_v[1:]) + 1 if len(fft_v) > 1 else 0
            dom_freqs[p_idx, ch_idx] = freqs[dom_idx] if dom_idx < len(freqs) else 0.0
    return np.concatenate([base, extra, dom_freqs], axis=1).astype(np.float32)


def build_adjacency(
    node_feats: np.ndarray,
    top_k: int = SIM_TOP_K,
    use_decay: bool = True,      # A4: True=衰減邊, False=二值邊
    use_sim: bool = True,        # A5: True=加相似度邊, False=僅時序邊
) -> np.ndarray:
    N   = N_PATCHES
    TAU = 3.0
    A   = np.zeros((N, N), dtype=np.float32)

    for i in range(N):
        for j in range(max(0, i-3), min(N, i+4)):
            if i != j:
                if use_decay:
                    A[i, j] = np.exp(-abs(i-j) / TAU)   # 衰減權重
                else:
                    A[i, j] = 1.0                         # 二值邊（A4 消融）

    if use_sim:
        norm   = np.linalg.norm(node_feats, axis=1, keepdims=True) + 1e-8
        normed = node_feats / norm
        sim    = normed @ normed.T
        for i in range(N):
            sim[i, i] = -1.0
            for j in np.argsort(sim[i])[-top_k:]:
                if A[i, j] == 0:
                    A[i, j] = A[j, i] = float(sim[i, j].clip(0))

    A_hat  = A + np.eye(N, dtype=np.float32)
    degree = A_hat.sum(axis=1)
    D_inv  = np.diag(1.0 / np.sqrt(degree + 1e-8))
    return (D_inv @ A_hat @ D_inv).astype(np.float32)


# ─────────────────────────────────────────────
# GCN 模型
# ─────────────────────────────────────────────

class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, H, A):
        return self.linear(torch.bmm(A, H))


class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, H):
        scores  = self.attention(H)
        weights = torch.softmax(scores, dim=1)
        return (weights * H).sum(dim=1)


class TemporalGCN(nn.Module):
    def __init__(
        self,
        node_feat_dim: int,
        hidden_dim:    int   = GCN_HIDDEN,
        n_classes:     int   = N_CLASSES,
        n_layers:      int   = GCN_N_LAYERS,
        dropout:       float = GCN_DROPOUT,
        use_attn_pool: bool  = True,    # A3: True=Attention, False=Mean
    ):
        super().__init__()
        self.use_attn_pool = use_attn_pool
        self.input_proj = nn.Linear(node_feat_dim, hidden_dim)
        self.gcn_layers = nn.ModuleList([
            GCNLayer(hidden_dim, hidden_dim) for _ in range(n_layers)
        ])
        self.bns = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in range(n_layers)
        ])
        self.dropout   = nn.Dropout(dropout)
        self.attn_pool = AttentionPooling(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_classes),
        )

    def forward(self, node_feats, adj):
        B, N, _ = node_feats.shape
        h = F.gelu(self.input_proj(node_feats))
        for gcn, bn in zip(self.gcn_layers, self.bns):
            residual = h
            h_new = gcn(h, adj)
            h_new = bn(h_new.reshape(B*N, -1)).reshape(B, N, -1)
            h_new = F.gelu(h_new)
            h_new = self.dropout(h_new)
            h = h + h_new
        if self.use_attn_pool:
            h = self.attn_pool(h)       # Attention Pooling
        else:
            h = h.mean(dim=1)           # Mean Pooling（A3 消融）
        return self.head(h)


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

class GraphDataset(Dataset):
    def __init__(self, X_raw, y=None, use_decay=True, use_sim=True):
        self.node_feats_list = []
        self.adjs_list       = []
        self.y               = y
        for seq in X_raw:
            nf  = build_node_features(seq)
            adj = build_adjacency(nf, use_decay=use_decay, use_sim=use_sim)
            self.node_feats_list.append(torch.from_numpy(nf))
            self.adjs_list.append(torch.from_numpy(adj))
        self.node_feats = torch.stack(self.node_feats_list)
        self.adjs       = torch.stack(self.adjs_list)
        if y is not None:
            self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.node_feats)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.node_feats[idx], self.adjs[idx], self.y[idx]
        return self.node_feats[idx], self.adjs[idx]


# ─────────────────────────────────────────────
# Training utilities
# ─────────────────────────────────────────────

def train_gcn_one_fold(train_ds, val_ds, use_attn_pool=True, n_layers=GCN_N_LAYERS):
    node_feat_dim = train_ds.node_feats.shape[-1]
    model = TemporalGCN(
        node_feat_dim=node_feat_dim,
        n_layers=n_layers,
        use_attn_pool=use_attn_pool,
    ).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=GCN_LR, weight_decay=GCN_WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GCN_EPOCHS)
    cw    = CLASS_WEIGHTS.to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=LABEL_SMOOTH)

    train_loader = DataLoader(train_ds, batch_size=GCN_BATCH, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=GCN_BATCH, shuffle=False)

    best_f1 = -1.0; best_state = None; patience_cnt = 0
    PATIENCE_STEPS = 4

    for epoch in range(1, GCN_EPOCHS + 1):
        model.train()
        for nf, adj, labels in train_loader:
            nf, adj, labels = nf.to(DEVICE), adj.to(DEVICE), labels.to(DEVICE)
            loss = criterion(model(nf, adj), labels)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if epoch % 10 == 0 or epoch == GCN_EPOCHS:
            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for nf, adj, labels in val_loader:
                    nf, adj = nf.to(DEVICE), adj.to(DEVICE)
                    all_preds.append(model(nf, adj).argmax(1).cpu().numpy())
                    all_labels.append(labels.numpy())
            val_f1 = f1_score(np.concatenate(all_labels),
                              np.concatenate(all_preds), average="macro")
            if val_f1 > best_f1:
                best_f1 = val_f1; patience_cnt = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_cnt += 1
                if patience_cnt >= PATIENCE_STEPS:
                    break

    model.load_state_dict(best_state)
    return model, best_f1


@torch.no_grad()
def predict_gcn(model, dataset):
    model.eval()
    loader = DataLoader(dataset, batch_size=GCN_BATCH, shuffle=False)
    probas = []
    for batch in loader:
        nf, adj = batch[0].to(DEVICE), batch[1].to(DEVICE)
        probas.append(F.softmax(model(nf, adj), dim=1).cpu().numpy())
    return np.vstack(probas)


def run_gcn_cv(X_raw_train, y_train, use_attn_pool=True, n_layers=GCN_N_LAYERS,
               use_decay=True, use_sim=True):
    skf       = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_proba = np.zeros((len(y_train), N_CLASSES))
    fold_f1s  = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_raw_train, y_train), 1):
        train_ds = GraphDataset(X_raw_train[tr_idx], y_train[tr_idx],
                                use_decay=use_decay, use_sim=use_sim)
        val_ds   = GraphDataset(X_raw_train[va_idx], y_train[va_idx],
                                use_decay=use_decay, use_sim=use_sim)
        model, best_f1 = train_gcn_one_fold(train_ds, val_ds,
                                             use_attn_pool=use_attn_pool,
                                             n_layers=n_layers)
        print(f"    Fold {fold}  best val F1 = {best_f1:.4f}")
        oof_proba[va_idx] = predict_gcn(model, val_ds)
        fold_f1s.append(best_f1)
    oof_f1 = f1_score(y_train, oof_proba.argmax(1), average="macro")
    print(f"    GCN OOF F1 = {oof_f1:.4f}  (fold avg = {np.mean(fold_f1s):.4f})")
    return oof_proba, oof_f1


def run_lgbm_cv(X_train, y_train):
    skf       = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_proba = np.zeros((len(y_train), N_CLASSES))
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train), 1):
        X_tr, X_va = X_train[tr_idx], X_train[va_idx]
        y_tr, y_va = y_train[tr_idx], y_train[va_idx]
        lgbm_clf = lgb.LGBMClassifier(**LGBM_PARAMS)
        lgbm_clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                     callbacks=[lgb.early_stopping(50, verbose=False),
                                lgb.log_evaluation(period=-1)])
        xgb_clf = xgb.XGBClassifier(**XGB_PARAMS)
        xgb_clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        rf_clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                        random_state=SEED, n_jobs=-1)
        rf_clf.fit(X_tr, y_tr)
        p_val = (0.5 * lgbm_clf.predict_proba(X_va) +
                 0.3 * xgb_clf.predict_proba(X_va) +
                 0.2 * rf_clf.predict_proba(X_va))
        oof_proba[va_idx] = p_val
        f1 = f1_score(y_va, p_val.argmax(1), average="macro")
        print(f"    Fold {fold}  F1 = {f1:.4f}")
    oof_f1 = f1_score(y_train, oof_proba.argmax(1), average="macro")
    print(f"    LGBM OOF F1 = {oof_f1:.4f}")
    return oof_proba, oof_f1


def build_rocket_features(X_raw_train):
    X_tr = X_raw_train.transpose(0, 2, 1).astype(np.float32)
    rocket = MiniRocketMultivariate(num_kernels=N_KERNELS, random_state=SEED)
    rocket.fit(X_tr)
    R_train = rocket.transform(X_tr)
    scaler  = StandardScaler()
    R_train = scaler.fit_transform(R_train)
    pca     = PCA(n_components=N_ROCKET_COMPONENTS, random_state=SEED)
    R_train = pca.fit_transform(R_train)
    print(f"    MiniRocket PCA explained variance: {pca.explained_variance_ratio_.sum():.1%}")
    return R_train.astype(np.float32)


def search_blend_weight(oof_lgbm, oof_gcn, y_true, step=0.05):
    best_f1 = -1.0; best_w = 1.0
    for w in np.arange(0.0, 1.0+step, step):
        blend = w * oof_lgbm + (1-w) * oof_gcn
        f1 = f1_score(y_true, blend.argmax(1), average="macro")
        if f1 > best_f1:
            best_f1 = f1; best_w = round(w, 4)
    return best_w, best_f1


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    tee = Tee(LOG_FILE)
    sys.stdout = tee

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    results = []   # 用於最後寫 summary CSV

    def record(name, variant, oof_f1, note=""):
        results.append({
            "ablation": name,
            "variant":  variant,
            "oof_f1":   round(oof_f1, 4),
            "note":     note,
        })
        print(f"  >> RESULT  [{name}]  {variant}  OOF F1 = {oof_f1:.4f}  {note}")

    sep = "=" * 60

    # ── 資料載入（共用）────────────────────────
    print(sep)
    print("Loading data ...")
    print(sep)
    X_hand_train, X_raw_train, y_train, _ = load_and_extract(TRAIN_DIR)
    print(f"  Train samples: {len(y_train)}")
    print(f"  Hand-crafted feature dim: {X_hand_train.shape[1]}")

    # ── MiniRocket 特徵（共用，只 fit 一次）────
    print("\nBuilding MiniRocket features ...")
    X_rocket_train = build_rocket_features(X_raw_train)
    X_lgbm_with_rocket = np.hstack([X_hand_train, X_rocket_train])
    X_lgbm_no_rocket   = X_hand_train   # A1 消融用


    # ══════════════════════════════════════════
    # A1: w/ MiniRocket  vs.  w/o MiniRocket
    # ══════════════════════════════════════════
    print(f"\n{sep}")
    print("A1: MiniRocket Ablation")
    print(f"    [A1-a] LGBM + Hand-crafted features only (no MiniRocket)")
    print(sep)
    _, f1_no_rocket = run_lgbm_cv(X_lgbm_no_rocket, y_train)
    record("A1_MiniRocket", "w/o MiniRocket", f1_no_rocket,
           f"feat_dim={X_lgbm_no_rocket.shape[1]}")

    print(f"\n{sep}")
    print("A1: MiniRocket Ablation")
    print(f"    [A1-b] LGBM + Hand-crafted + MiniRocket PCA=50 (full)")
    print(sep)
    _, f1_with_rocket = run_lgbm_cv(X_lgbm_with_rocket, y_train)
    record("A1_MiniRocket", "w/ MiniRocket PCA=50", f1_with_rocket,
           f"feat_dim={X_lgbm_with_rocket.shape[1]}")


    # ══════════════════════════════════════════
    # A2: LGBM only  vs.  LGBM + GCN
    # ══════════════════════════════════════════
    print(f"\n{sep}")
    print("A2: GCN Branch Contribution")
    print(f"    [A2-a] LGBM only (full features, no GCN)")
    print(sep)
    oof_lgbm, f1_lgbm_only = run_lgbm_cv(X_lgbm_with_rocket, y_train)
    record("A2_GCN_contribution", "LGBM only", f1_lgbm_only)

    print(f"\n{sep}")
    print("A2: GCN Branch Contribution")
    print(f"    [A2-b] GCN only (Temporal GCN, full config)")
    print(sep)
    oof_gcn_full, f1_gcn_only = run_gcn_cv(X_raw_train, y_train)
    record("A2_GCN_contribution", "GCN only", f1_gcn_only)

    print(f"\n{sep}")
    print("A2: GCN Branch Contribution")
    print(f"    [A2-c] LGBM + GCN Ensemble (best blend weight)")
    print(sep)
    best_w, f1_ensemble = search_blend_weight(oof_lgbm, oof_gcn_full, y_train)
    print(f"    Best blend weight: LGBM={best_w:.2f}, GCN={1-best_w:.2f}")
    record("A2_GCN_contribution", f"LGBM+GCN (w={best_w:.2f})", f1_ensemble)


    # ══════════════════════════════════════════
    # A3: Attention Pooling vs. Mean Pooling
    # ══════════════════════════════════════════
    print(f"\n{sep}")
    print("A3: Graph Readout — Attention Pooling vs. Mean Pooling")
    print(f"    [A3-a] Mean Pooling")
    print(sep)
    _, f1_mean_pool = run_gcn_cv(X_raw_train, y_train, use_attn_pool=False)
    record("A3_Pooling", "Mean Pooling", f1_mean_pool)

    print(f"\n{sep}")
    print("A3: Graph Readout — Attention Pooling vs. Mean Pooling")
    print(f"    [A3-b] Attention Pooling (full config)")
    print(sep)
    _, f1_attn_pool = run_gcn_cv(X_raw_train, y_train, use_attn_pool=True)
    record("A3_Pooling", "Attention Pooling", f1_attn_pool)


    # ══════════════════════════════════════════
    # A4: Decay edges vs. Binary edges
    # ══════════════════════════════════════════
    print(f"\n{sep}")
    print("A4: Edge Weight Design — Decay vs. Binary")
    print(f"    [A4-a] Binary temporal edges (w=1 for |i-j|<=3)")
    print(sep)
    _, f1_binary_edge = run_gcn_cv(X_raw_train, y_train, use_decay=False, use_sim=True)
    record("A4_EdgeWeight", "Binary edges", f1_binary_edge)

    print(f"\n{sep}")
    print("A4: Edge Weight Design — Decay vs. Binary")
    print(f"    [A4-b] Exponential decay edges (exp(-|i-j|/3))")
    print(sep)
    _, f1_decay_edge = run_gcn_cv(X_raw_train, y_train, use_decay=True, use_sim=True)
    record("A4_EdgeWeight", "Decay edges (TAU=3)", f1_decay_edge)


    # ══════════════════════════════════════════
    # A5: Temporal+Similarity  vs.  Temporal only
    # ══════════════════════════════════════════
    print(f"\n{sep}")
    print("A5: Edge Type — Temporal only vs. Temporal + Similarity")
    print(f"    [A5-a] Temporal edges only (no cosine sim edges)")
    print(sep)
    _, f1_temp_only = run_gcn_cv(X_raw_train, y_train, use_decay=True, use_sim=False)
    record("A5_EdgeType", "Temporal only", f1_temp_only)

    print(f"\n{sep}")
    print("A5: Edge Type — Temporal only vs. Temporal + Similarity")
    print(f"    [A5-b] Temporal + Similarity edges (full config)")
    print(sep)
    _, f1_temp_sim = run_gcn_cv(X_raw_train, y_train, use_decay=True, use_sim=True)
    record("A5_EdgeType", "Temporal + Sim (Top-5)", f1_temp_sim)


    # ══════════════════════════════════════════
    # A6: GCN depth — 1 / 2 / 3 layers
    # ══════════════════════════════════════════
    for n_layers in [1, 2, 3]:
        label = f"{n_layers}-layer GCN"
        print(f"\n{sep}")
        print(f"A6: GCN Depth — {label}")
        print(sep)
        _, f1_depth = run_gcn_cv(X_raw_train, y_train, n_layers=n_layers)
        record("A6_GCN_depth", label, f1_depth)


    # ══════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════
    print(f"\n{sep}")
    print("ABLATION SUMMARY")
    print(sep)
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    df.to_csv(SUMMARY_CSV, index=False)
    print(f"\nSaved summary → {SUMMARY_CSV}")
    print(f"Saved full log → {LOG_FILE}")
    print(sep)

    sys.stdout = tee.terminal
    tee.close()


if __name__ == "__main__":
    main()