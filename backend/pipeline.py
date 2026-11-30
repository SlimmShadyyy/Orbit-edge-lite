"""Scenes (demo or real Sentinel-1), tiling, and the ship detector."""
import base64, json, os
from dataclasses import dataclass
from typing import Callable, Optional
import cv2
import numpy as np

TILE = 640
DEMO_BOUNDS = (18.55, 72.45, 18.85, 72.75)  # lat_min, lon_min, lat_max, lon_max (demo footprint)
DEMO_W, DEMO_H, DEMO_RAW_MB = 3200, 1920, 800


@dataclass
class Scene:
    img: np.ndarray
    geo: Callable            # (x_px, y_px) -> (lat, lon)
    bounds: tuple            # lat_min, lon_min, lat_max, lon_max
    raw_mb: float
    real: bool
    label: str
    ships: Optional[list] = None   # demo only: ground truth
    ais: Optional[list] = None     # real only: AIS moved to the scene time

    @property
    def h(self): return self.img.shape[0]
    @property
    def w(self): return self.img.shape[1]


def make_scene(seed):
    """Demo scene: speckled sea with bright ships."""
    rng = np.random.default_rng(seed)
    W, H = DEMO_W, DEMO_H
    lat0, lon0, lat1, lon1 = DEMO_BOUNDS
    geo = lambda x, y: (lat1 - y / H * (lat1 - lat0), lon0 + x / W * (lon1 - lon0))
    img = np.clip(rng.gamma(2.0, 14.0, (H, W)), 0, 255).astype(np.uint8)
    ships = []
    for i in range(int(rng.integers(6, 10))):
        for _ in range(50):
            x, y = int(rng.integers(60, W - 120)), int(rng.integers(60, H - 120))
            long_, short_ = int(rng.integers(28, 70)), int(rng.integers(8, 16))
            w, h = (long_, short_) if rng.random() < 0.5 else (short_, long_)
            if min(x % TILE, TILE - x % TILE, y % TILE, TILE - y % TILE) > 50 + max(w, h) and \
               all(abs(x - s["x"]) > 120 or abs(y - s["y"]) > 120 for s in ships):
                break
        img[y:y + h, x:x + w] = rng.integers(170, 256, (h, w))
        lat, lon = geo(x + w / 2, y + h / 2)
        ships.append({"id": i, "x": x, "y": y, "w": w, "h": h, "lat": lat, "lon": lon,
                      "mmsi": str(int(rng.integers(200000000, 799999999))), "name": f"MV-{int(rng.integers(100, 999))}"})
    return Scene(img, geo, DEMO_BOUNDS, DEMO_RAW_MB, False, "Demo scene (simulated radar and AIS)", ships=ships)


def load_real_scene(d):
    """Scene prepared by tools/prepare_scene.py (+ tools/prepare_ais.py)."""
    meta = json.load(open(os.path.join(d, "meta.json")))
    img = cv2.imread(os.path.join(d, "scene.png"), cv2.IMREAD_GRAYSCALE)
    cl, co, S, x0, y0 = np.array(meta["coef_lat"]), np.array(meta["coef_lon"]), meta["scale"], meta["x0"], meta["y0"]

    def geo(x, y):
        c, r = (x + x0) / S, (y + y0) / S
        t = np.array([1, c, r, c * c, c * r, r * r])
        return float(t @ cl), float(t @ co)

    corners = [geo(x, y) for x in (0, img.shape[1]) for y in (0, img.shape[0])]
    la, lo = [c[0] for c in corners], [c[1] for c in corners]
    ais_path = os.path.join(d, "ais.json")
    ais = json.load(open(ais_path)) if os.path.exists(ais_path) else []
    return Scene(img, geo, (min(la), min(lo), max(la), max(lo)), meta["raw_mb"], True,
                 f"Sentinel-1 {meta['source'][:30]}… {meta['time_utc'][:16].replace('T', ' ')} UTC", ais=ais)


def preview_png(img, width=960):
    small = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    small = cv2.convertScaleAbs(small, alpha=1.6, beta=0)
    _, buf = cv2.imencode(".png", small)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def tiles(img):
    for oy in range(0, img.shape[0] - TILE + 1, TILE):
        for ox in range(0, img.shape[1] - TILE + 1, TILE):
            yield ox, oy, img[oy:oy + TILE, ox:ox + TILE]


class Detector:
    """Uses models/best.onnx if present, otherwise a demo stand-in that finds the generated ships."""

    def __init__(self, path):
        self.sess = None
        if os.path.exists(path):
            import onnxruntime as ort
            self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            self.inp = self.sess.get_inputs()[0].name
        self.mode = "onnx" if self.sess else "demo"

    def detect(self, tile, hint, conf_thr=0.25):
        """Returns [(x, y, w, h, conf)] in tile pixels. `hint` is only used in demo mode."""
        if self.mode == "demo":
            rng = np.random.default_rng(int(tile.sum()) % 2**32)
            return [(x + rng.normal(0, 1.5), y + rng.normal(0, 1.5), w, h, float(rng.uniform(0.82, 0.97)))
                    for x, y, w, h in hint]
        x = np.repeat(tile[None, None].astype(np.float32) / 255.0, 3, axis=1)
        out = self.sess.run(None, {self.inp: x})[0][0].T  # (N, 5) = cx, cy, w, h, score
        out = out[out[:, 4] > conf_thr]
        if len(out) == 0:
            return []
        boxes = [[float(cx - w / 2), float(cy - h / 2), float(w), float(h)] for cx, cy, w, h, _ in out]
        keep = cv2.dnn.NMSBoxes(boxes, out[:, 4].tolist(), conf_thr, 0.45)
        return [(*boxes[i], float(out[i, 4])) for i in np.array(keep).flatten()]
