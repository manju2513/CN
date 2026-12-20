"""Phase 5 M3: extract a compact per-run table from a NUWiNS trip pickle (CC BY 4.0,
Zenodo 10.5281/zenodo.23677824).

The pickle is streamed one run at a time through a restricted unpickler
(phase5/safe_pickle.py), which allows only the numpy/pandas reconstructors.
Output: <out>/<trip>_compact.parquet (selected columns, one row per sample, with run id)
and <out>/<trip>_events.json (counts of every event string, per operator).

usage: python -I scripts/phase5_m3_extract_nuwins.py <trip.pkl> <out_dir>
"""
import sys, json, time, pathlib, collections
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from phase5.safe_pickle import stream

KEEP_PREFIX = ("Event ", "Handover_", "MeasurementReport_", "GPS Speed (km/h)")
KEEP = [
    "Timestamp", "Operator", "Lat", "Lon",
    "LTE KPI PCell Serving PCI", "LTE KPI PCell Serving EARFCN(DL)", "LTE KPI PCell Serving RSRP[dBm]",
    "LTE KPI PCell Serving RSRQ[dB]", "LTE KPI PCell SINR[dB]",
    "5G KPI PCell RF Serving PCI", "5G KPI PCell RF NR-ARFCN", "5G KPI PCell RF Serving SS-RSRP [dBm]",
    "5G KPI PCell RF Serving SS-RSRQ [dB]", "5G KPI PCell RF Serving SS-SINR [dB]",
    "5G KPI PCell RF Neighbor Top1 PCI", "5G KPI PCell RF Neighbor Top1 SS-RSRP [dBm]",
    "5G KPI PCell RF Neighbor Top1 SS-RSRQ [dB]", "5G KPI PCell RF Neighbor Top2 PCI",
    "5G KPI PCell RF Neighbor Top2 SS-RSRP [dBm]", "5G KPI PCell RF Neighbor Top2 SS-RSRQ [dB]",
]

def main(src, out):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    trip = pathlib.Path(src).stem.replace("_all_df", "")
    parts, events = [], collections.defaultdict(collections.Counter)
    cols_seen = collections.Counter(); t0 = time.time()

    def cb(i, df):
        cols_seen.update(df.columns)
        op = str(df["Operator"].dropna().iloc[0]) if df["Operator"].notna().any() else "unknown"
        for c in [c for c in df.columns if c.startswith("Event ") and c != "Event Technology"]:
            events[op].update(s.strip() for s in df[c].dropna().astype(str))
        cols = [c for c in df.columns if c in KEEP or c.startswith(KEEP_PREFIX)]
        sub = df[cols].copy()
        for c in sub.columns:
            if sub[c].dtype == object:
                sub[c] = sub[c].map(lambda v: None if v is None or (isinstance(v, float) and v != v) else str(v))
        sub.insert(0, "run", i)
        parts.append(sub)
        if i % 50 == 0:
            print(f"run {i} {df.shape} {time.time() - t0:.0f}s", flush=True)

    error = None
    try:
        n = stream(src, cb)
    except Exception as e:  # keep the runs read so far and record where it stopped
        n, error = len(parts), f"{type(e).__name__}: {e}"
        print(f"stream stopped after {n} runs: {error}", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(out / f"{trip}_compact.parquet", index=False)
    json.dump({"source": str(src), "runs": n, "error": error, "rows": len(df),
               "events": {k: dict(v.most_common()) for k, v in events.items()},
               "columns_seen": dict(cols_seen)}, open(out / f"{trip}_events.json", "w"), indent=1)
    print(f"done: {n} runs, {len(df)} rows, {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
