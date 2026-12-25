import pandas as pd, yfinance as yf
NEW = ["ADANIENT","APOLLOHOSP","BAJAJ-AUTO","BEL","DIVISLAB","EICHERMOT","ETERNAL","GAIL","HDFC","HEROMOTOCO","INDIGO",
       "IOC","JIOFIN","KOTAKBANK","LTIM","MAXHEALTH","SHRIRAMFIN","TATAMOTORS","TATASTEEL","TMPV","TRENT","UPL"]
base = pd.read_parquet("data/raw/prices_51.parquet")
frames, report = [base], []
for s in NEW:
    t = s + ".NS"
    try:
        d = yf.download(t, start="2017-10-01", end="2026-09-01", auto_adjust=True, progress=False)
        if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
        d = d[["Close","High","Low","Open","Volume"]].dropna(how="all")
        d.columns = pd.MultiIndex.from_tuples([(t, t, c) for c in d.columns])
        frames.append(d); report.append((t, len(d), str(d.index.min().date()) if len(d) else "-", str(d.index.max().date()) if len(d) else "-"))
    except Exception as e:
        report.append((t, 0, "ERR", str(e)[:60]))
out = pd.concat(frames, axis=1).sort_index()
out.to_parquet("data/raw/prices_pit.parquet")
for r in report: print(*r)
print("saved", out.shape)
