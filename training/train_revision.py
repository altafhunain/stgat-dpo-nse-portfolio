"""
training/train_revision.py — multi-seed retraining for the JDSA major revision.

One entry point for every STGAT variant, so all variants share identical data, timing, loss weights,
early stopping and evaluation. Corrections relative to train_stgat.py / run_ablations.py:
  * regime label lagged one day (label at rebalance/sample t uses information up to the t-1 close)
    in BOTH training samples and evaluation (R1#8);
  * loss weights passed explicitly (alpha=0.7 on -IR, beta=0.3 on MSE) for every variant;
  * every variant, including ablations, trains its own blind-holdout model on 2018-2025
    (run_ablations.py reused the Fold 9 checkpoint for the ablation blind evaluation);
  * optional embargo between the validation tail and the test start (R2#6).
The HMM detector keeps seed 42 for every model seed, so regime labels are identical across seeds;
only network initialisation and batch order vary with --seed.

Outputs (outputs/revision/runs/<variant>/seed<k>/):
  weights_<fold>.csv  target weights per monthly rebalance (rows = rebalance dates)
  pred_<fold>.npz     predicted mu [R,N], Sigma [R,N,N], lambda [R], regime [R] at each rebalance
  returns_<fold>.csv  daily returns under the ORIGINAL accounting (log-return x target weight) for continuity
  summary.csv         fold IR vs Nifty 50 under the original accounting, epochs, best val loss
Drift-aware / simple-return / TRI accounting is done afterwards from the weights files.

Variants:
  full      regime threshold + regime lambda (STGAT-DPO)
  nohmm     static threshold 0.25 + constant lambda 4.0
  thr_only  regime threshold + constant lambda 4.0
  lam_only  static threshold 0.25 + regime lambda
  nogat     mean aggregation instead of attention, regime threshold + regime lambda
  nograph   LSTM encoder straight to heads (no message passing), regime lambda
  twostage  same network as full, trained on MSE only and early-stopped on validation MSE
            (predict-then-optimise), evaluated through the same portfolio layer
  full_emb  full, with a 21-trading-day embargo between validation tail and test start
Overrides for retraining-based sensitivity: --thr_shift --lam_scale --lookback --alpha --tag
"""
import os, sys, argparse, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from copy import deepcopy

from utils.features import build_feature_tensor, N_FEATURES
from models.gnn.stgat_dpo import (STGATDPOModel, HMMRegimeDetector, build_sector_adj,
                                  combined_loss, information_ratio_loss)

p = argparse.ArgumentParser()
p.add_argument("--variant", required=True,
               choices=["full", "nohmm", "thr_only", "lam_only", "nogat", "nograph", "twostage", "full_emb"])
p.add_argument("--seed", type=int, default=42)
p.add_argument("--folds", default="all", help="comma list e.g. Fold1,Fold5,Blind2025 or 'all'")
p.add_argument("--max_epochs", type=int, default=150)
p.add_argument("--thr_shift", type=float, default=0.0)
p.add_argument("--lam_scale", type=float, default=1.0)
p.add_argument("--lookback", type=int, default=20)
p.add_argument("--alpha", type=float, default=0.7, help="weight on -IR; MSE weight = 1-alpha")
p.add_argument("--tag", default="", help="suffix for sensitivity runs")
p.add_argument("--hmm_label", default="return", choices=["return", "vol"],
               help="how HMM states are named: by mean return (paper) or by volatility (highest vol = bear)")
p.add_argument("--out", default=str(ROOT / "outputs" / "revision" / "runs"))
args = p.parse_args()

# ── fixed settings (as in the paper) ──
CORR_WINDOW, BATCH_SIZE, LR, WD, PATIENCE, GRAD_CLIP, MAX_W = 63, 32, 3e-4, 1e-4, 20, 1.0, 0.15
TC = 10 / 10_000
LOOKBACK = args.lookback
BASE_THR = {0: 0.45, 1: 0.35, 2: 0.25}          # bear, sideways, bull
BASE_LAM = {0: 7.0, 1: 4.0, 2: 2.5}
STATIC_THR, CONST_LAM = 0.25, 4.0
EMBARGO = 21 if args.variant == "full_emb" else 0
ALPHA = 0.0 if args.variant == "twostage" else args.alpha
BETA = 1.0 if args.variant == "twostage" else 1.0 - args.alpha
REGIME_THR = args.variant in ("full", "thr_only", "nogat", "twostage", "full_emb")
REGIME_LAM = args.variant in ("full", "lam_only", "nogat", "nograph", "twostage", "full_emb")
thr_of = (lambda g: BASE_THR[g] + args.thr_shift) if REGIME_THR else (lambda g: STATIC_THR + args.thr_shift)
lam_of = (lambda g: BASE_LAM[g] * args.lam_scale) if REGIME_LAM else (lambda g: CONST_LAM * args.lam_scale)

FOLDS = {
    "Fold1": ("2018-01-01", "2020-12-31", "2021-01-01", "2021-12-31"),
    "Fold2": ("2018-01-01", "2021-06-30", "2021-07-01", "2022-06-30"),
    "Fold3": ("2018-01-01", "2021-12-31", "2022-01-01", "2022-12-31"),
    "Fold4": ("2018-01-01", "2022-06-30", "2022-07-01", "2023-06-30"),
    "Fold5": ("2018-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    "Fold6": ("2018-01-01", "2023-06-30", "2023-07-01", "2024-06-30"),
    "Fold7": ("2018-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
    "Fold8": ("2018-01-01", "2024-06-30", "2024-07-01", "2025-06-30"),
    "Fold9": ("2018-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
    "Blind2025": ("2018-01-01", "2025-12-31", "2026-01-01", "2026-08-28"),
}
run_folds = list(FOLDS) if args.folds == "all" else args.folds.split(",")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
torch.set_num_threads(1); torch.set_num_interop_threads(1)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=False)

vname = args.variant + (f"_{args.tag}" if args.tag else "")
OUT = Path(args.out) / vname / f"seed{args.seed}"; OUT.mkdir(parents=True, exist_ok=True)
json.dump(vars(args) | dict(alpha_used=ALPHA, beta_used=BETA, embargo=EMBARGO, regime_thr=REGIME_THR,
                            regime_lam=REGIME_LAM, device=str(DEVICE)), open(OUT / "config.json", "w"), indent=1)

# ── data (identical to train_stgat.main) ──
PRICES = ROOT / "data" / "raw" / "prices_51.parquet"
feat_arr, tickers, dates = build_feature_tensor(PRICES, verbose=False)
N, T = len(tickers), len(dates)
raw = pd.read_parquet(PRICES)
close = pd.DataFrame({t: raw[(t, t, "Close")].squeeze() for t in tickers}).reindex(dates).ffill(limit=5)
ret_arr = np.log(close / close.shift(1)).iloc[1:].fillna(0).values.astype(np.float32)
first_valid = close.notna().values.argmax(axis=0)
eligible = np.arange(T)[:, None] >= (first_valid + 63)[None, :]
nifty_ser = pd.read_csv(ROOT / "outputs" / "results" / "nifty50_returns.csv", index_col=0, parse_dates=True).iloc[:, 0]
nifty_ser = nifty_ser.reindex(dates[1:]).ffill().fillna(0)
nifty_arr = nifty_ser.values.astype(np.float32)
R = np.zeros((T, N), np.float32); R[1:] = ret_arr          # R[t] = return on dates[t]
BEN = np.zeros(T, np.float32); BEN[1:] = nifty_arr
sector_adj = build_sector_adj(tickers)

# ── causal regimes, cached per fold (HMM seed fixed at 42), lagged one day ──
CACHE = ROOT / "outputs" / "revision" / "regime_cache"; CACHE.mkdir(parents=True, exist_ok=True)
def regimes_for(fold):
    lab = regimes_return(fold)
    if args.hmm_label == "return":
        return lab
    # same fitted HMM (seed 42, same training window); only the naming of its states changes
    tr_s, tr_e = FOLDS[fold][:2]
    m = (dates[1:] >= tr_s) & (dates[1:] <= tr_e)
    hmm = HMMRegimeDetector(n_states=3, seed=42).fit(nifty_arr[m])
    order = np.argsort(-hmm.model.means_[:, 1])               # feature 1 = 21-day volatility; highest first
    vol_map = {int(order[i]): i for i in range(3)}            # 0=bear (high vol), 1=sideways, 2=bull (low vol)
    perm = np.array([vol_map[raw] for raw, _ in sorted(hmm.state_map.items(), key=lambda kv: kv[1])])
    print(f"{fold}: return-label -> vol-label {perm.tolist()}", flush=True)
    return perm[lab].astype(np.int32)

def regimes_return(fold):
    f = CACHE / f"{fold}.npy"
    if f.exists():
        return np.load(f)
    tr_s, tr_e = FOLDS[fold][:2]
    m = (dates[1:] >= tr_s) & (dates[1:] <= tr_e)
    hmm = HMMRegimeDetector(n_states=3, seed=42).fit(nifty_arr[m])
    reg = hmm.predict_causal(nifty_arr)                      # reg[k] uses Nifty returns through dates[k+1]
    orig = np.zeros(T, np.int32); orig[1:] = reg              # orig[t] uses the Nifty close of dates[t]
    lag1 = np.r_[orig[0], orig[:-1]].astype(np.int32)         # lag1[t] uses information through dates[t-1]
    np.save(f, lag1)
    return lag1

def adjacency(t, g):
    win = R[max(0, t - CORR_WINDOW):t]                        # returns through dates[t-1]
    corr = np.nan_to_num(np.corrcoef(win.T), nan=0.0)
    dyn = (np.abs(corr) > thr_of(g)).astype(np.float32) * np.abs(corr).clip(0, 1)
    np.fill_diagonal(dyn, 0.0)
    inel = ~eligible[t]; dyn[inel, :] = 0.0; dyn[:, inel] = 0.0
    adj = (0.7 * dyn + 0.3 * sector_adj).clip(0, 1); np.fill_diagonal(adj, 0.0)
    return adj.astype(np.float32)

# ── models ──
KW = dict(n_stocks=N, n_features=N_FEATURES, lookback=LOOKBACK, lstm_hidden=64, lstm_layers=2,
          gat_hidden=64, gat_heads=2, dropout=0.2, max_weight=MAX_W)

class MeanAgg(nn.Module):  # identical to run_ablations.MeanAggregationLayer
    def __init__(self, i, o, drop=0.2):
        super().__init__(); self.proj = nn.Linear(i, o); self.norm = nn.LayerNorm(o); self.dropout = nn.Dropout(drop)
    def forward(self, h, adj):
        B = h.shape[0]
        if adj.dim() == 2: adj = adj.unsqueeze(0).expand(B, -1, -1)
        deg = adj.sum(-1, keepdim=True).clamp(min=1e-8)
        return self.norm(F.elu(self.proj(h + torch.bmm(adj, h) / deg)))

class NoGATModel(STGATDPOModel):
    def __init__(self, **kw):
        super().__init__(**kw); self.gat1 = MeanAgg(64, 64); self.gat2 = MeanAgg(64, 64)

class NoGraphModel(STGATDPOModel):
    def __init__(self, **kw):
        super().__init__(**kw); del self.gat1, self.gat2
        self.mix = nn.Sequential(nn.Linear(64, 64), nn.ELU(), nn.LayerNorm(64))  # matched depth, no neighbours
    def encode(self, x, adj):
        h = self.temporal_encoder(x)
        return h + self.mix(h)

def make_model():
    if args.variant == "nogat": return NoGATModel(**KW)
    if args.variant == "nograph": return NoGraphModel(**KW)
    return STGATDPOModel(**KW)

# ── dataset: sample t uses features through t-1, adjacency/regime through t-1, target = return on t ──
class DS(Dataset):
    def __init__(self, idx, reg): self.idx, self.reg = idx, reg
    def __len__(self): return len(self.idx)
    def __getitem__(self, k):
        t = self.idx[k]; g = int(self.reg[t])
        x = torch.tensor(feat_arr[t - LOOKBACK:t]).permute(1, 0, 2)
        return x, torch.tensor(adjacency(t, g)), torch.tensor(R[t]), float(BEN[t]), g

def collate(b):
    xs, adjs, rets, bench, gs = zip(*b)
    return torch.stack(xs), torch.stack(adjs), torch.stack(rets), torch.tensor(bench), list(gs)

def run_epoch(model, loader, opt=None):
    train = opt is not None; model.train(train); tot = n = 0
    with torch.set_grad_enabled(train):
        for x, adj, rt, bt, gs in loader:
            x, adj, rt, bt = x.to(DEVICE), adj.to(DEVICE), rt.to(DEVICE), bt.to(DEVICE)
            lam = lam_of(max(set(gs), key=gs.count))          # batch-mode regime, as in the original
            w, mu, _ = model(x, adj, regime_lambda=lam)
            pr = (w * rt).sum(-1)
            if train:
                loss = combined_loss(pr, bt, mu, rt, alpha=ALPHA, beta=BETA)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP); opt.step()
            else:
                loss = F.mse_loss(mu, rt) if args.variant == "twostage" else information_ratio_loss(pr, bt)
            tot += loss.item(); n += 1
    return tot / max(n, 1)

@torch.no_grad()
def evaluate(model, reg, te_s, te_e):
    model.eval()
    tm = (dates >= te_s) & (dates <= te_e); td = dates[tm]
    reb = pd.DatetimeIndex(td.to_series().groupby([td.year, td.month]).first().values)
    W, MU, SIG, LAM, G, rets = [], [], [], [], [], {}
    prev = None
    for i, d in enumerate(reb):
        t = int(np.where(dates == d)[0][0]); g = int(reg[t]); lam = lam_of(g)
        x = torch.tensor(feat_arr[t - LOOKBACK:t]).permute(1, 0, 2).unsqueeze(0).to(DEVICE)
        a = torch.tensor(adjacency(t, g)).unsqueeze(0).to(DEVICE)
        w, mu, cov = model(x, a, regime_lambda=lam)
        w = w.squeeze(0).cpu().numpy().astype(np.float64)
        W.append(w); MU.append(mu.squeeze(0).cpu().numpy()); SIG.append(cov.squeeze(0).cpu().numpy()); LAM.append(lam); G.append(g)
        cost = (np.abs(w - prev).sum() if prev is not None else w.sum()) * TC; prev = w
        nxt = reb[i + 1] if i + 1 < len(reb) else td[-1] + pd.Timedelta(days=1)
        for j, dd in enumerate(dates[(dates >= d) & (dates < nxt)]):
            ti = int(np.where(dates == dd)[0][0])
            rets[dd] = float(R[ti] @ w) - (cost if j == 0 else 0.0)
    return reb, np.array(W), np.array(MU), np.array(SIG), np.array(LAM), np.array(G), pd.Series(rets).sort_index()

summary = []
for fold in run_folds:
    if (OUT / f"weights_{fold}.csv").exists():
        print(f"{fold}: exists, skipping"); continue
    t0 = time.time(); set_seed(args.seed)
    tr_s, tr_e, te_s, te_e = FOLDS[fold]
    reg = regimes_for(fold)
    idx = [t for t in range(max(LOOKBACK, CORR_WINDOW), T) if tr_s <= str(dates[t].date()) <= tr_e]
    cut = int(0.85 * len(idx)); tr_idx, va_idx = idx[:cut], idx[cut:]
    if EMBARGO:   # drop the last EMBARGO trading days of the training window from validation
        va_idx = va_idx[:-EMBARGO]
    g = torch.Generator(); g.manual_seed(args.seed)
    tl = DataLoader(DS(tr_idx, reg), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate, generator=g, num_workers=0)
    vl = DataLoader(DS(va_idx, reg), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate, num_workers=0)
    model = make_model().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.max_epochs, eta_min=1e-5)
    best, state, bad, ep = float("inf"), None, 0, 0
    for ep in range(1, args.max_epochs + 1):
        run_epoch(model, tl, opt); sch.step(); v = run_epoch(model, vl)
        if v < best: best, state, bad = v, deepcopy(model.state_dict()), 0
        else: bad += 1
        if bad >= PATIENCE: break
    model.load_state_dict(state)
    torch.save(state, OUT / f"model_{fold}.pt")
    reb, W, MU, SIG, LAM, G, r = evaluate(model, reg, te_s, te_e)
    pd.DataFrame(W, index=reb, columns=tickers).to_csv(OUT / f"weights_{fold}.csv")
    np.savez_compressed(OUT / f"pred_{fold}.npz", mu=MU, sigma=SIG, lam=LAM, regime=G, dates=reb.values.astype("datetime64[D]").astype(str))
    r.rename("return").rename_axis("date").to_csv(OUT / f"returns_{fold}.csv")
    a = r - nifty_ser.reindex(r.index).ffill().fillna(0)
    rec = dict(variant=vname, seed=args.seed, fold=fold, ir_nifty=a.mean() / a.std(ddof=1) * np.sqrt(252),
               epochs=ep, best_val=best, n_params=sum(q.numel() for q in model.parameters() if q.requires_grad),
               n_train=len(tr_idx), n_val=len(va_idx), secs=round(time.time() - t0, 1))
    summary.append(rec)
    print(f"{vname} seed{args.seed} {fold}: IR={rec['ir_nifty']:.4f} epochs={ep} val={best:.4f} {rec['secs']}s", flush=True)
    pd.DataFrame([rec]).to_csv(OUT / "summary.csv", mode="a", header=not (OUT / "summary.csv").exists(), index=False)
print("FINISHED", vname, args.seed)
