"""
training/eval_regime_lag.py  (revision R1#8 / regime timing check; inference only, no training)
Re-evaluates SAVED checkpoints with the regime label as in the paper (orig: uses Nifty close of day t)
and lagged one day (lag1: label from t-1). STGAT-DPO and STGAT-NoGAT; NoHMM uses no regime at inference.
Writes only to outputs/revision/.
"""
import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np, pandas as pd, torch
from utils.features import build_feature_tensor, N_FEATURES
from models.gnn.stgat_dpo import STGATDPOModel, HMMRegimeDetector, build_sector_adj
from training.train_stgat import (evaluate_portfolio, FOLDS, BLIND, SEED, LOOKBACK, MAX_WEIGHT,
                                  PRICES_FILE, OUT_DIR, CKPT_DIR, DEVICE)
from training.run_ablations import STGATNoGATModel, evaluate_ablation

REV = ROOT / "outputs" / "revision"; REV.mkdir(parents=True, exist_ok=True)
KW = dict(n_stocks=51, n_features=N_FEATURES, lookback=LOOKBACK, lstm_hidden=64, lstm_layers=2,
          gat_hidden=64, gat_heads=2, dropout=0.2, max_weight=MAX_WEIGHT)

def ir(a):
    a = np.asarray(a, dtype=float); return a.mean() / a.std(ddof=1) * np.sqrt(252)

feat_arr, tickers, dates = build_feature_tensor(PRICES_FILE, verbose=False)
N, T = len(tickers), len(dates)
df_raw = pd.read_parquet(PRICES_FILE)
close_df = pd.DataFrame({t: df_raw[(t, t, "Close")].squeeze() for t in tickers}).reindex(dates).ffill(limit=5)
ret_arr = np.log(close_df / close_df.shift(1)).iloc[1:].fillna(0).values.astype(np.float32)
nifty_ser = pd.read_csv(OUT_DIR / "nifty50_returns.csv", index_col=0, parse_dates=True).iloc[:, 0]
nifty_ser = nifty_ser.reindex(dates[1:]).ffill().fillna(0)
nifty_arr = nifty_ser.values.astype(np.float32)
sector_adj = build_sector_adj(tickers)
ret_for_feat = np.zeros((T, N), np.float32); ret_for_feat[1:] = ret_arr
nifty_for_feat = np.zeros(T, np.float32); nifty_for_feat[1:] = nifty_arr

ref = {}
for name, f in [("STGAT-DPO", "stgat_returns_by_fold.csv"), ("STGAT-NoGAT", "ablation_NoGAT_returns_by_fold.csv")]:
    d = pd.read_csv(OUT_DIR / f, parse_dates=["date"])
    ref[name] = {k: g.set_index("date")["return"] for k, g in d.groupby("fold")}

rows, rets, regs = [], [], []
folds = list(FOLDS) + [BLIND[:4]]
names = [f"Fold{i+1}" for i in range(len(FOLDS))] + ["Blind2025"]
for (tr_s, tr_e, te_s, te_e), fold in zip(folds, names):
    dates_ret = dates[1:]
    m = (dates_ret >= tr_s) & (dates_ret <= tr_e)
    hmm = HMMRegimeDetector(n_states=3, seed=SEED).fit(nifty_arr[m])
    reg = hmm.predict_causal(nifty_arr)
    orig = np.zeros(T, np.int32); orig[1:] = reg
    lag1 = np.r_[orig[0], orig[:-1]].astype(np.int32)
    tm = (dates >= te_s) & (dates <= te_e)
    reb = pd.DatetimeIndex(dates[tm].to_series().groupby([dates[tm].year, dates[tm].month]).first().values)
    ri = [int(np.where(dates == d)[0][0]) for d in reb]
    n_changed = int(sum(orig[t] != lag1[t] for t in ri))
    regs.append(pd.DataFrame({"fold": fold, "rebalance": reb, "regime_orig": orig[ri], "regime_lag1": lag1[ri]}))
    for strat in ["STGAT-DPO", "STGAT-NoGAT"]:
        if strat == "STGAT-DPO":
            model = STGATDPOModel(**KW).to(DEVICE)
            ck = CKPT_DIR / ("stgat_blind.pt" if fold == "Blind2025" else f"stgat_{fold.lower()}.pt")
        else:
            model = STGATNoGATModel(**KW).to(DEVICE)
            ck = CKPT_DIR / ("stgat_nogat_fold9.pt" if fold == "Blind2025" else f"stgat_nogat_{fold.lower()}.pt")
        model.load_state_dict(torch.load(ck, map_location=DEVICE)); model.eval()
        for tag, rg in [("orig", orig), ("lag1", lag1)]:
            if strat == "STGAT-DPO":
                r, _ = evaluate_portfolio(model, feat_arr, ret_for_feat, nifty_for_feat, rg, sector_adj, dates, te_s, te_e)
            else:
                r = evaluate_ablation(model, feat_arr, ret_for_feat, nifty_for_feat, rg, sector_adj, dates, te_s, te_e, variant="NoGAT")
            a = r - nifty_ser.reindex(r.index).ffill().fillna(0)
            rec = dict(strategy=strat, fold=fold, timing=tag, ir=ir(a), ann_active=a.mean() * 252,
                       rebalances_with_changed_regime=n_changed, n_rebalances=len(ri))
            if tag == "orig":
                rec["max_abs_diff_vs_released"] = float((r - ref[strat][fold].reindex(r.index)).abs().max())
            rows.append(rec)
            rets.append(r.rename("return").rename_axis("date").reset_index().assign(fold=fold, strategy=strat, timing=tag))
        print(f"{fold}: regime changed at {n_changed}/{len(ri)} rebalances | " +
              "  ".join(f"{x['strategy']} {x['timing']} IR={x['ir']:.4f}" for x in rows[-4:]), flush=True)

res = pd.DataFrame(rows); res.to_csv(REV / "regime_lag_fold_ir.csv", index=False)
pd.concat(rets).to_csv(REV / "regime_lag_returns_by_fold.csv", index=False)
pd.concat(regs).to_csv(REV / "regime_lag_rebalance_labels.csv", index=False)
print("\nReproduction check (orig vs released CPU returns), max |diff|:", res.loc[res.timing == "orig", "max_abs_diff_vs_released"].max())
print("\nMean walk-forward fold IR vs Nifty 50:\n", res[res.fold != "Blind2025"].pivot_table(index="strategy", columns="timing", values="ir", aggfunc="mean").round(4))
print("\nBlind holdout IR:\n", res[res.fold == "Blind2025"].pivot_table(index="strategy", columns="timing", values="ir").round(4))
print("DONE")
