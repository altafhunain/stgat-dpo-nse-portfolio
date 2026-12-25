"""
training/eval_pit.py — point-in-time universe check (R1#3, R2#5). Inference only.

For each fold, the universe is the NIFTY 50 membership on the fold's first test date (rebuilt from NSE's
published index changes), held through the test window. The 10 retrained full models
(outputs/revision/runs/full/seed*/model_<fold>.pt) are applied unchanged: the network is shared across
stocks and has no parameter that depends on the number of stocks. Features are rebuilt on each fold's
universe, so cross-sectional z-scores use that universe. Regime labels: the lagged causal labels in
outputs/revision/regime_cache. HDFC Ltd (delisted July 2023; no Yahoo history) and any other ticker
without price history are dropped and reported. Writes weights only; accounting is done afterwards.
"""
import sys, os, json, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd, torch
from utils.features import build_feature_tensor, N_FEATURES
from models.gnn import stgat_dpo as M

torch.set_num_threads(1)
SNAP = json.loads((ROOT / "outputs" / "revision" / "pit_snapshots.json").read_text())
FOLD_START = {"Fold1": "2021-01-01", "Fold2": "2021-07-01", "Fold3": "2022-01-01", "Fold4": "2022-07-01",
              "Fold5": "2023-01-01", "Fold6": "2023-07-01", "Fold7": "2024-01-01", "Fold8": "2024-07-01",
              "Fold9": "2025-01-01", "Blind2025": "2026-01-01"}
FOLD_END = {"Fold1": "2021-12-31", "Fold2": "2022-06-30", "Fold3": "2022-12-31", "Fold4": "2023-06-30",
            "Fold5": "2023-12-31", "Fold6": "2024-06-30", "Fold7": "2024-12-31", "Fold8": "2025-06-30",
            "Fold9": "2025-12-31", "Blind2025": "2026-08-28"}
EXTRA_SECTOR = {"ADANIENT.NS": "Infrastructure", "APOLLOHOSP.NS": "Pharma", "BAJAJ-AUTO.NS": "Auto", "BEL.NS": "Infrastructure",
                "DIVISLAB.NS": "Pharma", "EICHERMOT.NS": "Auto", "ETERNAL.NS": "Consumer", "GAIL.NS": "Energy",
                "HEROMOTOCO.NS": "Auto", "INDIGO.NS": "Consumer", "IOC.NS": "Energy", "JIOFIN.NS": "Banking",
                "KOTAKBANK.NS": "Banking", "LTIM.NS": "IT", "MAXHEALTH.NS": "Pharma", "SHRIRAMFIN.NS": "Banking",
                "TMPV.NS": "Auto", "TATASTEEL.NS": "Metals", "TRENT.NS": "Consumer", "UPL.NS": "Chemicals"}
for t, s in EXTRA_SECTOR.items():
    if t not in M.SECTOR_MAP[s]: M.SECTOR_MAP[s].append(t)
THR, LAM = {0: 0.45, 1: 0.35, 2: 0.25}, {0: 7.0, 1: 4.0, 2: 2.5}
RUNS = ROOT / "outputs" / "revision" / "runs" / "full"
OUT = ROOT / "outputs" / "revision" / "pit"; OUT.mkdir(parents=True, exist_ok=True)
PIT = pd.read_parquet(ROOT / "data" / "raw" / "prices_pit.parquet")
have = {c[0] for c in PIT.columns if c[2] == "Close" and PIT[c].notna().sum() > 0}   # drops empty downloads (HDFC, LTIM)

# lagged regime labels were cached on the 51-stock date index; map them by date
_, _, dates51 = build_feature_tensor(ROOT / "data" / "raw" / "prices_51.parquet", verbose=False)
seeds = sorted(int(p.name[4:]) for p in RUNS.glob("seed*"))
report = []
for fold, start in FOLD_START.items():
    want = [("TMPV" if s == "TATAMOTORS" else s) + ".NS" for s in SNAP[start]]
    uni = sorted(t for t in want if t in have and PIT[(t, t, "Close")].loc[:start].notna().sum() >= 84)  # needs history before the fold
    dropped = sorted(set(want) - set(uni))
    sub = PIT.loc[:, [c for c in PIT.columns if c[0] in uni]].dropna(how="all")
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f: sub.to_parquet(f.name); tmp = f.name
    feat, tickers, dates = build_feature_tensor(tmp, verbose=False); os.unlink(tmp)
    N, T = len(tickers), len(dates)
    close = pd.DataFrame({t: sub[(t, t, "Close")].squeeze() for t in tickers}).reindex(dates).ffill(limit=5)
    R = np.zeros((T, N), np.float32); R[1:] = np.log(close / close.shift(1)).iloc[1:].fillna(0).values
    first_valid = close.notna().values.argmax(axis=0)
    eligible = np.arange(T)[:, None] >= (first_valid + 63)[None, :]
    reg51 = pd.Series(np.load(ROOT / "outputs" / "revision" / "regime_cache" / f"{fold}.npy"), index=dates51)
    reg = reg51.reindex(dates).ffill().fillna(1).astype(int).values
    sector_adj = M.build_sector_adj(tickers)
    td = dates[(dates >= start) & (dates <= FOLD_END[fold])]
    reb = pd.DatetimeIndex(td.to_series().groupby([td.year, td.month]).first().values)
    for s in seeds:
        ck = RUNS / f"seed{s}" / f"model_{fold}.pt"
        model = M.STGATDPOModel(n_stocks=N, n_features=N_FEATURES, lookback=20, lstm_hidden=64, lstm_layers=2,
                                gat_hidden=64, gat_heads=2, dropout=0.2, max_weight=0.15)
        model.load_state_dict(torch.load(ck, map_location="cpu")); model.eval()
        W = []
        with torch.no_grad():
            for d in reb:
                t = int(np.where(dates == d)[0][0]); g = int(reg[t])
                win = R[max(0, t - 63):t]; corr = np.nan_to_num(np.corrcoef(win.T), nan=0.0)
                dyn = (np.abs(corr) > THR[g]).astype(np.float32) * np.abs(corr).clip(0, 1); np.fill_diagonal(dyn, 0)
                inel = ~eligible[t]; dyn[inel, :] = 0; dyn[:, inel] = 0
                adj = (0.7 * dyn + 0.3 * sector_adj).clip(0, 1); np.fill_diagonal(adj, 0)
                x = torch.tensor(feat[t - 20:t]).permute(1, 0, 2).unsqueeze(0)
                w, _, _ = model(x, torch.tensor(adj, dtype=torch.float32).unsqueeze(0), regime_lambda=LAM[g])
                w = w.squeeze(0).numpy().astype(np.float64)
                w[inel] = 0.0; w = w / w.sum()          # never hold a stock without 63 days of history
                W.append(w)
        pd.DataFrame(W, index=reb, columns=tickers).to_csv(OUT / f"weights_seed{s}_{fold}.csv")
    report.append(dict(fold=fold, n_universe=N, dropped=" ".join(dropped), overlap_with_51=len(set(tickers) & set(
        c[0] for c in pd.read_parquet(ROOT / "data" / "raw" / "prices_51.parquet").columns))))
    print(report[-1], flush=True)
pd.DataFrame(report).to_csv(OUT / "universe_report.csv", index=False)
print("DONE")
