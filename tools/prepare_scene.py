"""Turn a Sentinel-1 GRD download (.zip or .SAFE folder) into data/scene/{scene.png, overview.png, meta.json}.

  python tools/prepare_scene.py --safe S1A_IW_GRDH_...zip
  python tools/prepare_scene.py --safe S1A_IW_GRDH_...zip --crop 8000 4000 6400 3840   # x0 y0 w h, full-res pixels
"""
import argparse, glob, json, os, re, zipfile
from datetime import datetime, timedelta
import cv2, numpy as np, rasterio
from rasterio.windows import Window

S, TILE = 1e4, 640


def terms(c, r):
    c, r = np.asarray(c) / S, np.asarray(r) / S
    return np.stack([np.ones_like(c), c, r, c * c, c * r, r * r], axis=-1)


def find_measurement(path, pol):
    if path.lower().endswith(".zip"):
        hits = [n for n in zipfile.ZipFile(path).namelist()
                if "/measurement/" in n and n.lower().endswith(".tiff") and f"-{pol}-" in n.lower()]
        assert hits, f"no {pol} measurement tiff inside {path}"
        return f"/vsizip/{os.path.abspath(path)}/{hits[0]}"
    hits = glob.glob(os.path.join(path, "measurement", f"*-{pol}-*.tiff"))
    assert hits, f"no {pol} measurement tiff in {path}"
    return hits[0]


def scene_time(name):
    t = re.findall(r"(?<=_)(\d{8}T\d{6})(?=_)", os.path.basename(name))
    assert len(t) >= 2, "could not read start/stop time from the file name"
    a, b = (datetime.strptime(x, "%Y%m%dT%H%M%S") for x in t[:2])
    return a + (b - a) / 2  # middle of the acquisition, UTC


def stretch(a, gamma):
    v = a[a > 0]
    hi = np.percentile(v, 99.5) if v.size else 1
    return (np.clip(a.astype(np.float32) / hi, 0, 1) ** gamma * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--safe", required=True)
    ap.add_argument("--pol", default="vv")
    ap.add_argument("--crop", nargs=4, type=int, metavar=("X0", "Y0", "W", "H"))
    ap.add_argument("--gamma", type=float, default=1.0, help="<1 brightens, >1 darkens")
    ap.add_argument("--out", default="data/scene")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    src = find_measurement(a.safe, a.pol)
    with rasterio.open(src) as ds:
        gcps, _ = ds.gcps
        assert gcps, "no GCPs in the tiff; is this a GRD product?"
        rows = np.array([g.row for g in gcps]); cols = np.array([g.col for g in gcps])
        lons = np.array([g.x for g in gcps]); lats = np.array([g.y for g in gcps])
        A = terms(cols, rows)
        cl, *_ = np.linalg.lstsq(A, lats, rcond=None); co, *_ = np.linalg.lstsq(A, lons, rcond=None)
        err = max(np.abs(A @ cl - lats).max(), np.abs(A @ co - lons).max()) * 111_000
        print(f"scene {ds.width}x{ds.height} px | geo-fit max error ~{err:.0f} m")
        if a.crop:
            x0, y0, w, h = a.crop
        else:
            w, h = min(6400, ds.width) // TILE * TILE, min(3840, ds.height) // TILE * TILE
            x0, y0 = (ds.width - w) // 2, (ds.height - h) // 2
        w, h = w // TILE * TILE, h // TILE * TILE
        assert w >= TILE and h >= TILE and x0 + w <= ds.width and y0 + h <= ds.height, "crop outside the scene"
        dec = max(1, ds.width // 1600)
        ov = stretch(ds.read(1, out_shape=(ds.height // dec, ds.width // dec)), 0.5)
        cv2.rectangle(ov, (x0 // dec, y0 // dec), ((x0 + w) // dec, (y0 + h) // dec), 255, 3)
        cv2.imwrite(os.path.join(a.out, "overview.png"), ov)
        crop = ds.read(1, window=Window(x0, y0, w, h))
    cv2.imwrite(os.path.join(a.out, "scene.png"), stretch(crop, a.gamma))
    t = scene_time(a.safe)
    meta = {"w": w, "h": h, "x0": x0, "y0": y0, "scale": S, "coef_lat": cl.tolist(), "coef_lon": co.tolist(),
            "time_utc": t.isoformat(), "raw_mb": round(w * h * 2 / 1e6, 1), "source": os.path.basename(a.safe)}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    cn = terms([x0, x0 + w], [y0, y0 + h])
    print(f"crop x0={x0} y0={y0} {w}x{h} ({w // TILE * (h // TILE)} tiles) | time {t} UTC")
    print(f"crop lat {np.round(cn @ cl, 3)} lon {np.round(cn @ co, 3)}")
    print(f"Open {a.out}/overview.png (white box = crop). Not over water? re-run with --crop.")


if __name__ == "__main__":
    main()
