"""Build data/scene/ais.json from a Danish Maritime Authority daily AIS CSV (aisdk-YYYY-MM-DD.csv or .zip).

For each vessel: take the report closest to the satellite's pass time (+/- window) and move it to
that exact moment using its speed and course. Vessels with no report in the window are left out.
"""
import argparse, json, math, os
from datetime import datetime
import numpy as np, pandas as pd

WANT = {"# Timestamp", "MMSI", "Latitude", "Longitude", "SOG", "COG", "Name", "Type of mobile"}


def terms(c, r):
    c, r = np.asarray(c) / 1e4, np.asarray(r) / 1e4
    return np.stack([np.ones_like(c), c, r, c * c, c * r, r * r], axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--scene-dir", default="data/scene")
    ap.add_argument("--minutes", type=float, default=15)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.scene_dir, "meta.json")))
    t0 = datetime.fromisoformat(meta["time_utc"])
    cx = [meta["x0"], meta["x0"] + meta["w"]] * 2
    cy = [meta["y0"]] * 2 + [meta["y0"] + meta["h"]] * 2
    T = terms(cx, cy)
    lat = T @ np.array(meta["coef_lat"]); lon = T @ np.array(meta["coef_lon"])
    pad = 0.05
    box = (lat.min() - pad, lat.max() + pad, lon.min() - pad, lon.max() + pad)
    print(f"scene time {t0} UTC | AIS box lat {box[0]:.2f}..{box[1]:.2f} lon {box[2]:.2f}..{box[3]:.2f}")

    parts = []
    for ch in pd.read_csv(a.csv, usecols=lambda c: c in WANT, chunksize=500_000, low_memory=False):
        ch["Latitude"] = pd.to_numeric(ch["Latitude"], errors="coerce")
        ch["Longitude"] = pd.to_numeric(ch["Longitude"], errors="coerce")
        ch = ch[ch["Latitude"].between(box[0], box[1]) & ch["Longitude"].between(box[2], box[3])]
        ch = ch[ch["Type of mobile"].isin(["Class A", "Class B"])]
        if len(ch):
            parts.append(ch)
    df = pd.concat(parts) if parts else pd.DataFrame()
    assert len(df), "no AIS rows in this area. Is the CSV from the same day as the scene?"
    df["ts"] = pd.to_datetime(df["# Timestamp"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    df["dt"] = (df["ts"] - pd.Timestamp(t0)).dt.total_seconds()
    df = df[df["dt"].abs() <= a.minutes * 60].copy()
    assert len(df), "AIS rows exist for this area but none within the time window"
    df["adt"] = df["dt"].abs()
    best = df.sort_values("adt").drop_duplicates("MMSI")

    out = []
    for r in best.itertuples():
        sog = float(pd.to_numeric(r.SOG, errors="coerce")); cog = float(pd.to_numeric(r.COG, errors="coerce"))
        d = (sog * 0.514444) * (-r.dt) if 0 <= sog < 40 and 0 <= cog < 360 else 0.0  # metres travelled to scene time
        la, lo = r.Latitude, r.Longitude
        if d:
            la += d * math.cos(math.radians(cog)) / 111_320
            lo += d * math.sin(math.radians(cog)) / (111_320 * math.cos(math.radians(la)))
        out.append({"mmsi": str(r.MMSI), "name": str(r.Name) if isinstance(r.Name, str) else "", "lat": la, "lon": lo,
                    "age_s": int(abs(r.dt))})
    json.dump(out, open(os.path.join(a.scene_dir, "ais.json"), "w"))
    print(f"saved {len(out)} vessels to {a.scene_dir}/ais.json (reports within +/-{a.minutes:g} min, moved to scene time)")


if __name__ == "__main__":
    main()
