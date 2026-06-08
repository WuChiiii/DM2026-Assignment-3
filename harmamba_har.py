"""
HAR Temporal GCN v3 (v12)
=========================
在 v11 基礎上：
  ① patch_size 10→5（節點數 30→60），更細粒度的時序解析度
  ② 帶權重的邊：時序邊用 exp(-|i-j|) 衰減，相似度邊保留
  ③ dropout 0.3→0.35，稍微加強正則化
  ④ 其餘（3層 GCN + Attention Pooling + Label Smoothing）維持 v11

安裝：pip install lightgbm xgboost scikit-learn pandas numpy scipy aeon torch
"""

import os, glob, warnings, sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report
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

# ─────────────────────────────────────────────
# LOGGING 設定 (將 print 輸出同時導向終端機與 log.txt)
# ─────────────────────────────────────────────
class Logger(object):
    def __init__(self, filename="log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush() # 確保即時寫入檔案，避免中斷時遺失紀錄

    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger("log.txt")

try:
    from aeon.transformations.collection.convolution_based import MiniRocketMultivariate
    ROCKET_BACKEND = "aeon"
except ImportError:
    from sktime.transformations.panel.rocket import MiniRocketMultivariate
    ROCKET_BACKEND = "sktime"

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
TRAIN_DIR  = "./train"
TEST_DIR   = "./test"
OUTPUT_CSV = "./submission_lgbm_v3.csv"
SEED       = 42
N_SPLITS   = 5
N_CLASSES  = 6

FEATURE_COLS = ["mean_x", "mean_y", "mean_z", "std_x", "std_y", "std_z"]
SEQ_LEN      = 300
FS           = 1.0

N_KERNELS            = 10000
N_ROCKET_COMPONENTS  = 50

# ── GCN 設定 ─────────────────────────────────
PATCH_SIZE   = 5                       
N_PATCHES    = SEQ_LEN // PATCH_SIZE   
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

_counts    = np.array([4560, 4624, 357, 649, 139, 526], dtype=np.float32)
CLASS_WEIGHTS = torch.tensor(
    _counts.sum() / (_counts * N_CLASSES), dtype=torch.float32
)


# ─────────────────────────────────────────────
# 1. 手工特徵提取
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
        "std_x":  sx, "std_y":  sy, "std_z":  sz,
        "mag": mag, "jerk": jerk, "horiz": horiz,
    }
    for ch in channels.values():
        feats += [ch.mean(), ch.std(), ch.min(), ch.max(),
                  ch.max()-ch.min(),
                  np.percentile(ch,25), np.percentile(ch,75),
                  np.percentile(ch,75)-np.percentile(ch,25),
                  float(stats.skew(ch)), float(stats.kurtosis(ch)),
                  np.sqrt(np.mean(ch**2)), np.mean(np.abs(ch)),
                  float(np.sum(np.abs(np.diff(np.sign(ch)))!=0))/len(ch),
                  np.sum(np.abs(np.diff(ch))), np.mean(np.abs(np.diff(ch)))]
    for ch in channels.values():
        N = len(ch); freqs = np.fft.rfftfreq(N, d=1.0/FS)
        fft_v = np.abs(np.fft.rfft(ch)); power = fft_v**2
        total_pwr = power.sum()+1e-8
        dom_idx = np.argmax(fft_v[1:])+1
        low_pwr = power[freqs<=0.1].sum()/total_pwr
        mid_pwr = power[(freqs>0.1)&(freqs<=0.3)].sum()/total_pwr
        hi_pwr  = power[freqs>0.3].sum()/total_pwr
        p_norm  = power/total_pwr; p_norm = p_norm[p_norm>0]
        spec_ent = float(-np.sum(p_norm*np.log(p_norm)))
        top5_idx = np.argsort(fft_v)[::-1][1:6]
        feats += [freqs[dom_idx], fft_v[dom_idx], low_pwr, mid_pwr, hi_pwr, spec_ent]
        feats += fft_v[top5_idx].tolist() + freqs[top5_idx].tolist()
    for ch in [mx, my, mz, mag]:
        for lag in [1, 5, 10, 20, 30, 60]:
            if lag < len(ch):
                c = np.corrcoef(ch[:-lag], ch[lag:])[0,1]
                feats.append(0.0 if np.isnan(c) else float(c))
            else:
                feats.append(0.0)
    for ch in [mx, my, mz, mag, jerk]:
        pos_peaks, pos_props = find_peaks(ch, height=ch.mean(), distance=3)
        neg_peaks, _ = find_peaks(-ch, height=-ch.mean(), distance=3)
        n_pos = len(pos_peaks); n_neg = len(neg_peaks)
        feats += [n_pos, n_neg,
                  np.mean(np.diff(pos_peaks)) if n_pos>1 else 0.0,
                  np.std(np.diff(pos_peaks)) if n_pos>2 else 0.0,
                  float(pos_props["peak_heights"].mean()) if n_pos>0 else 0.0]
    for ch in [mx, my, mz, mag]:
        feats += [np.sum(ch**2), np.sum(ch**2)/len(ch), np.sum(np.abs(np.diff(ch,n=2)))]
    pairs = [("mean_x","mean_y"),("mean_x","mean_z"),("mean_y","mean_z"),
             ("std_x","std_y"),("std_x","std_z"),("std_y","std_z"),
             ("mag","horiz"),("mag","jerk")]
    for a, b in pairs:
        c = np.corrcoef(channels[a], channels[b])[0,1]
        feats.append(0.0 if np.isnan(c) else float(c))
    for s, e in [(0,100),(100,200),(200,300)]:
        seg = seq[s:e]
        seg_mag = np.sqrt(seg[:,0]**2+seg[:,1]**2+seg[:,2]**2)
        feats += [seg_mag.mean(), seg_mag.std(), seg_mag.max()-seg_mag.min(),
                  float(stats.skew(seg_mag)), np.sqrt(np.mean(seg_mag**2))]
    return np.array(feats, dtype=np.float32)


# ─────────────────────────────────────────────
# 2. 圖構建（Temporal + Similarity Graph）
# ─────────────────────────────────────────────

def build_node_features(seq: np.ndarray) -> np.ndarray:
    """
    把 (300, 6) 切成 30 個 patch，每個 patch 提取節點特徵。

    特徵組成（32 維）：
      基礎統計 × 6ch：mean+std+max+min = 24 維
      magnitude 統計：mag_mean + mag_std            =  2 維
      jerk 統計：     jerk_mean + jerk_std           =  2 維
      主頻率：        dominant_freq × 4ch（x/y/z/mag）=  4 維（捕捉週期性）
      ─────────────────────────────────────────────────────
      合計：32 維
    """
    patches  = seq.reshape(N_PATCHES, PATCH_SIZE, 6)   

    base = np.concatenate([
        patches.mean(axis=1),   
        patches.std(axis=1),    
        patches.max(axis=1),    
        patches.min(axis=1),    
    ], axis=1)                  

    # Magnitude & Jerk 統計 4 維
    mx = patches[:, :, 0]; my = patches[:, :, 1]; mz = patches[:, :, 2]
    mag  = np.sqrt(mx**2 + my**2 + mz**2)     
    jerk = np.abs(np.diff(mag, axis=1, prepend=mag[:, :1]))  
    extra = np.stack([
        mag.mean(axis=1),   mag.std(axis=1),
        jerk.mean(axis=1),  jerk.std(axis=1),
    ], axis=1)                  # (30, 4)

    # 主頻率 4 維（x/y/z/mag 各 1 個 dominant freq）
    dom_freqs = np.zeros((N_PATCHES, 4), dtype=np.float32)
    freqs = np.fft.rfftfreq(PATCH_SIZE, d=1.0 / FS)
    for p_idx in range(N_PATCHES):
        for ch_idx, ch in enumerate([mx[p_idx], my[p_idx], mz[p_idx], mag[p_idx]]):
            fft_v = np.abs(np.fft.rfft(ch))
            dom_idx = np.argmax(fft_v[1:]) + 1 if len(fft_v) > 1 else 0
            dom_freqs[p_idx, ch_idx] = freqs[dom_idx] if dom_idx < len(freqs) else 0.0

    node_feats = np.concatenate([base, extra, dom_freqs], axis=1)  # (30, 34)
    return node_feats.astype(np.float32)


def build_adjacency(node_feats: np.ndarray, top_k: int = SIM_TOP_K) -> np.ndarray:

    N   = N_PATCHES
    TAU = 3.0   # decay
    A   = np.zeros((N, N), dtype=np.float32)

    # 時序邊（帶指數衰減權重，覆蓋距離 ≤ 3 的 patch）
    for i in range(N):
        for j in range(max(0, i-3), min(N, i+4)):
            if i != j:
                A[i, j] = np.exp(-abs(i-j) / TAU)

    # 相似度邊（cosine similarity Top-K，二值）
    norm   = np.linalg.norm(node_feats, axis=1, keepdims=True) + 1e-8
    normed = node_feats / norm
    sim    = normed @ normed.T
    for i in range(N):
        sim[i, i] = -1.0
        for j in np.argsort(sim[i])[-top_k:]:
            if A[i, j] == 0:   
                A[i, j] = A[j, i] = float(sim[i, j].clip(0))

    # GCN 正規化（加自環後對稱正規化）
    A_hat  = A + np.eye(N, dtype=np.float32)
    degree = A_hat.sum(axis=1)
    D_inv  = np.diag(1.0 / np.sqrt(degree + 1e-8))
    return (D_inv @ A_hat @ D_inv).astype(np.float32)


# ─────────────────────────────────────────────
# 3. GCN 模型
# ─────────────────────────────────────────────

class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, H: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        return self.linear(torch.bmm(A, H))


class AttentionPooling(nn.Module):
    """
    Attention Pooling：對每個節點學習一個重要性分數，
    加權平均後得到圖級表示。

    比 Global Mean Pooling 更強：能自動識別哪些 patch 最有判別性。
    例如：Label 2（持續均勻震動）的所有 patch 都重要；
          Label 1（孤立 spike）只有少數 patch 重要。
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        # H: (B, N, hidden)
        scores  = self.attention(H)          # (B, N, 1)
        weights = torch.softmax(scores, dim=1)  # (B, N, 1)
        return (weights * H).sum(dim=1)      # (B, hidden)


class TemporalGCN(nn.Module):
    """
    3 層 GCN + Residual + Attention Pooling + 分類頭。
    """
    def __init__(
        self,
        node_feat_dim: int,
        hidden_dim:    int   = GCN_HIDDEN,
        n_classes:     int   = N_CLASSES,
        n_layers:      int   = GCN_N_LAYERS,
        dropout:       float = GCN_DROPOUT,
    ):
        super().__init__()
        # 輸入映射
        self.input_proj = nn.Linear(node_feat_dim, hidden_dim)

        # GCN 層（統一維度方便做 Residual）
        self.gcn_layers = nn.ModuleList([
            GCNLayer(hidden_dim, hidden_dim) for _ in range(n_layers)
        ])
        self.bns = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in range(n_layers)
        ])
        self.dropout    = nn.Dropout(dropout)
        self.attn_pool  = AttentionPooling(hidden_dim)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_classes),
        )

    def forward(self, node_feats: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        B, N, _ = node_feats.shape

        h = F.gelu(self.input_proj(node_feats))   

        for i, (gcn, bn) in enumerate(zip(self.gcn_layers, self.bns)):
            residual = h
            h_new = gcn(h, adj)                    
            h_new = h_new.reshape(B*N, -1)
            h_new = bn(h_new).reshape(B, N, -1)
            h_new = F.gelu(h_new)
            h_new = self.dropout(h_new)
            h = h + h_new                          # Residual

        h = self.attn_pool(h)                      
        return self.head(h)                        


# ─────────────────────────────────────────────
# 4. GCN Dataset
# ─────────────────────────────────────────────

class GraphDataset(Dataset):
    """
    預先計算所有樣本的 node_feats 和 adj，存成 tensor。
    """
    def __init__(self, X_raw: np.ndarray, y: np.ndarray = None):
        self.node_feats = []
        self.adjs       = []
        self.y          = y

        for seq in X_raw:
            nf  = build_node_features(seq)     # (30, 24)
            adj = build_adjacency(nf)           # (30, 30)
            self.node_feats.append(torch.from_numpy(nf))
            self.adjs.append(torch.from_numpy(adj))

        self.node_feats = torch.stack(self.node_feats)   # (N, 30, 24)
        self.adjs       = torch.stack(self.adjs)         # (N, 30, 30)
        if y is not None:
            self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.node_feats)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.node_feats[idx], self.adjs[idx], self.y[idx]
        return self.node_feats[idx], self.adjs[idx]


# ─────────────────────────────────────────────
# 5. 資料載入
# ─────────────────────────────────────────────

def load_and_extract(data_dir: str):
    X_hand, X_raw, y, file_ids = [], [], [], []
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No CSV files found under: {data_dir}")

    for fpath in files:
        df  = pd.read_csv(fpath)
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
# 6. MiniRocket
# ─────────────────────────────────────────────

def build_rocket_features(X_raw_train, X_raw_test):
    print(f"\n  [MiniRocket] backend={ROCKET_BACKEND}, "
          f"n_kernels={N_KERNELS}, PCA={N_ROCKET_COMPONENTS}")
    X_tr = X_raw_train.transpose(0, 2, 1).astype(np.float32)
    X_te = X_raw_test.transpose(0, 2, 1).astype(np.float32)
    rocket = MiniRocketMultivariate(num_kernels=N_KERNELS, random_state=SEED)
    rocket.fit(X_tr)
    R_train = rocket.transform(X_tr)
    R_test  = rocket.transform(X_te)
    scaler  = StandardScaler()
    R_train = scaler.fit_transform(R_train)
    R_test  = scaler.transform(R_test)
    pca     = PCA(n_components=N_ROCKET_COMPONENTS, random_state=SEED)
    R_train = pca.fit_transform(R_train)
    R_test  = pca.transform(R_test)
    print(f"  [MiniRocket] PCA explained variance: "
          f"{pca.explained_variance_ratio_.sum():.1%}")
    return R_train.astype(np.float32), R_test.astype(np.float32)


# ─────────────────────────────────────────────
# 7. LightGBM Ensemble
# ─────────────────────────────────────────────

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


def run_lgbm_cv(X_train, y_train, X_test):
    skf        = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_proba  = np.zeros((len(y_train), N_CLASSES))
    test_proba = np.zeros((len(X_test),  N_CLASSES))
    print(f"\n  {'Fold':>4}  {'LGBM':>6}  {'XGB':>6}  {'F1':>8}")
    print(f"  {'─'*30}")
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
        test_proba += (0.5 * lgbm_clf.predict_proba(X_test) +
                       0.3 * xgb_clf.predict_proba(X_test) +
                       0.2 * rf_clf.predict_proba(X_test))
        f1 = f1_score(y_va, p_val.argmax(1), average="macro")
        print(f"  {fold:>4}  {lgbm_clf.best_iteration_:>6}  "
              f"{xgb_clf.best_iteration:>6}  {f1:>8.4f}")
    test_proba /= N_SPLITS
    return oof_proba, test_proba


# ─────────────────────────────────────────────
# 8. GCN 訓練與推論
# ─────────────────────────────────────────────

def train_gcn_one_fold(
    train_ds: GraphDataset,
    val_ds:   GraphDataset,
) -> TemporalGCN:
    """訓練單個 fold 的 GCN，回傳最佳 val F1 對應的模型。"""
    node_feat_dim = train_ds.node_feats.shape[-1]   # 34
    model = TemporalGCN(node_feat_dim=node_feat_dim).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=GCN_LR, weight_decay=GCN_WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GCN_EPOCHS)
    cw    = CLASS_WEIGHTS.to(DEVICE)
    
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=LABEL_SMOOTH)

    train_loader = DataLoader(train_ds, batch_size=GCN_BATCH, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=GCN_BATCH, shuffle=False)

    best_f1 = -1.0; best_state = None; patience_cnt = 0
    PATIENCE_STEPS = 4   # 連續 4 次 10-epoch 沒進步就 early stop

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
                best_f1 = val_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= PATIENCE_STEPS:
                    break   # Early stopping

    model.load_state_dict(best_state)
    return model, best_f1


@torch.no_grad()
def predict_gcn(model: TemporalGCN, dataset: GraphDataset) -> np.ndarray:
    """回傳 softmax 機率 (N, 6)"""
    model.eval()
    loader = DataLoader(dataset, batch_size=GCN_BATCH, shuffle=False)
    probas = []
    for batch in loader:
        if len(batch) == 3:
            nf, adj, _ = batch
        else:
            nf, adj = batch
        nf, adj = nf.to(DEVICE), adj.to(DEVICE)
        logits = model(nf, adj)
        probas.append(F.softmax(logits, dim=1).cpu().numpy())
    return np.vstack(probas)


def run_gcn_cv(X_raw_train, y_train, X_raw_test):
    """5-fold GCN CV，回傳 OOF 和 Test 機率。"""
    skf        = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_proba  = np.zeros((len(y_train), N_CLASSES))
    test_proba = np.zeros((len(X_raw_test), N_CLASSES))

    print(f"  邊：時序衰減權重（TAU=3）+ cosine sim Top-{SIM_TOP_K}")
    print(f"  GCN {GCN_N_LAYERS}層+Attn pooling, hidden={GCN_HIDDEN}, "
          f"dropout={GCN_DROPOUT}, epochs={GCN_EPOCHS}")
    print(f"  {'Fold':>4}  {'Best Val F1':>12}")
    print(f"  {'─'*20}")

    test_ds = GraphDataset(X_raw_test)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_raw_train, y_train), 1):
        train_ds = GraphDataset(X_raw_train[tr_idx], y_train[tr_idx])
        val_ds   = GraphDataset(X_raw_train[va_idx], y_train[va_idx])

        model, best_f1 = train_gcn_one_fold(train_ds, val_ds)
        print(f"  {fold:>4}  {best_f1:>12.4f}")

        oof_proba[va_idx] = predict_gcn(model, val_ds)
        test_proba       += predict_gcn(model, test_ds)

    test_proba /= N_SPLITS
    return oof_proba, test_proba


# ─────────────────────────────────────────────
# 9. thresholds調整
# ─────────────────────────────────────────────

def tune_thresholds(oof_proba, y_true, n_iter=2000):
    best_f1 = 0.0; best_t = np.ones(N_CLASSES)
    rng = np.random.default_rng(SEED)
    for _ in range(n_iter):
        t = rng.uniform(0.5, 1.5, size=N_CLASSES)
        f1 = f1_score(y_true, (oof_proba/t).argmax(1), average="macro")
        if f1 > best_f1:
            best_f1 = f1; best_t = t.copy()
    return best_t, best_f1


# ─────────────────────────────────────────────
# 10. Ensemble 權重搜尋（LGBM vs GCN）
# ─────────────────────────────────────────────

def search_lgbm_gcn_weight(oof_lgbm, oof_gcn, y_true, step=0.05):
    """搜尋 w*LGBM + (1-w)*GCN 的最優 w。"""
    best_f1 = -1.0; best_w = 1.0
    for w in np.arange(0.0, 1.0+step, step):
        blend = w * oof_lgbm + (1-w) * oof_gcn
        f1 = f1_score(y_true, blend.argmax(1), average="macro")
        if f1 > best_f1:
            best_f1 = f1; best_w = round(w, 4)
    return best_w, best_f1


# ─────────────────────────────────────────────
# 11. MAIN
# ─────────────────────────────────────────────

def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # ── Load ──────────────────────────────────
    print("[1/5] Loading & extracting features ...")
    X_hand_train, X_raw_train, y_train, _ = load_and_extract(TRAIN_DIR)
    X_hand_test,  X_raw_test,  _,       test_ids = load_and_extract(TEST_DIR)
    print(f"  Train: {X_hand_train.shape}  Test: {X_hand_test.shape}")

    # ── MiniRocket ────────────────────────────
    print("\n[2/5] MiniRocket 特徵提取 ...")
    X_rocket_train, X_rocket_test = build_rocket_features(X_raw_train, X_raw_test)
    X_lgbm_train = np.hstack([X_hand_train, X_rocket_train])
    X_lgbm_test  = np.hstack([X_hand_test,  X_rocket_test])
    print(f"  LGBM 特徵維度：{X_lgbm_train.shape[1]}")

    # ── LGBM CV（同 v5）────────────────────────
    print("\n[3/5] LightGBM Ensemble CV ...")
    oof_lgbm, test_lgbm = run_lgbm_cv(X_lgbm_train, y_train, X_lgbm_test)
    lgbm_f1 = f1_score(y_train, oof_lgbm.argmax(1), average="macro")
    print(f"\n  LGBM OOF F1 (raw) = {lgbm_f1:.4f}")

    # ── GCN CV ────────────────────────────────
    print("\n[4/5] Temporal GCN CV ...")
    oof_gcn, test_gcn = run_gcn_cv(X_raw_train, y_train, X_raw_test)
    gcn_f1 = f1_score(y_train, oof_gcn.argmax(1), average="macro")
    print(f"\n  GCN OOF F1 (raw) = {gcn_f1:.4f}")
    print(classification_report(y_train, oof_gcn.argmax(1), digits=4))

    # ── Ensemble 權重搜尋 ──────────────────────
    print("\n[5/5] 搜尋最優 Ensemble 權重 (w*LGBM + (1-w)*GCN) ...")
    best_w, blend_f1 = search_lgbm_gcn_weight(oof_lgbm, oof_gcn, y_train)
    print(f"  最優 w = {best_w:.2f}  (LGBM={best_w:.2f}, GCN={1-best_w:.2f})")
    print(f"  Blend OOF F1 (raw) = {blend_f1:.4f}")

    oof_blend  = best_w * oof_lgbm  + (1-best_w) * oof_gcn
    test_blend = best_w * test_lgbm + (1-best_w) * test_gcn

    # ── 閾值調整 ──────────────────────────────
    best_thresh, oof_f1_tuned = tune_thresholds(oof_blend, y_train)
    print(f"  OOF F1 (tuned) = {oof_f1_tuned:.4f}")
    print(f"  Best thresholds: {np.round(best_thresh, 3)}")
    print(classification_report(y_train,
          (oof_blend/best_thresh).argmax(1), digits=4))

    # ── Predict & Save ────────────────────────
    test_preds = (test_blend / best_thresh).argmax(axis=1)
    sub = (pd.DataFrame({"Id": test_ids, "Label": test_preds})
             .sort_values("Id").reset_index(drop=True))
    sub.to_csv(OUTPUT_CSV, index=False)
    print(f"  Saved → {OUTPUT_CSV}")

    print(f"\n{'='*50}")
    print(f"  LGBM OOF F1 (raw)   : {lgbm_f1:.4f}")
    print(f"  GCN  OOF F1 (raw)   : {gcn_f1:.4f}")
    print(f"  Blend OOF F1 (raw)  : {blend_f1:.4f}")
    print(f"  Blend OOF F1 (tuned): {oof_f1_tuned:.4f} ")
    print(f"  GCN 架構            : {GCN_N_LAYERS}層 + Attention Pooling")
    print(f"  節點特徵維度         : 32（24基礎+4mag/jerk+4domfreq）")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()