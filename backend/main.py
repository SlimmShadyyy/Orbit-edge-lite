import asyncio, json, os, random, time, urllib.parse, urllib.request
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from ais import LiveAIS, match_detection, simulate_ais
from pipeline import TILE, Detector, load_real_scene, make_scene, preview_png, tiles

ROOT = Path(__file__).resolve().parent.parent


def load_env(path):
    """Read KEY=value lines from .env (real environment variables win)."""
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env(ROOT / ".env")
detector = Detector(str(ROOT / "models" / "best.onnx"))
SCENE_DIR = ROOT / "data" / "scene"
REAL = load_real_scene(str(SCENE_DIR)) if (SCENE_DIR / "meta.json").exists() else None
live = LiveAIS(os.getenv("AISSTREAM_KEY", ""), REAL.bounds if REAL else (18.55, 72.45, 18.85, 72.75))
app = FastAPI()


@app.on_event("startup")
async def _start():
    asyncio.create_task(live.run())


@app.get("/api/live")
def live_ais():
    return {"status": live.status, "ships": list(live.ships.values())[:300]}


def send_telegram(text):
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (token and chat):
        return None  # not configured
    try:
        data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
        urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data, timeout=10)
        return True
    except Exception as e:
        print("telegram failed:", e)
        return False


async def notify(ws, alert_id, text):
    ok = await asyncio.to_thread(send_telegram, text)
    try:
        await ws.send_json({"t": "telegram", "id": alert_id, "ok": ok})
    except Exception:
        pass


@app.get("/api/info")
def info():
    m = ROOT / "models"
    mb = lambda n: round((m / n).stat().st_size / 1e6, 1) if (m / n).exists() else None
    metrics = json.loads((m / "metrics.json").read_text()) if (m / "metrics.json").exists() else {}
    return {"mode": detector.mode, "metrics": {"fp32_mb": mb("best.onnx"), "int8_mb": mb("best_int8.onnx"), **metrics}}


async def run_pass(ws, seed):
    seed = seed or random.randint(1, 10**6)
    sc = REAL or make_scene(seed)
    if sc.real and detector.mode != "onnx":
        await ws.send_json({"t": "error", "msg": "A real scene needs your trained model. Put best.onnx in the models folder and restart."})
        return
    ais = sc.ais if sc.real else simulate_ais(sc.ships, sc.bounds, random.Random(seed))[0]
    radius = 1.5 if sc.real else 1.0
    await ws.send_json({"t": "scene", "png": preview_png(sc.img), "w": sc.w, "h": sc.h, "tile": TILE,
                        "bounds": sc.bounds, "ais": ais, "mode": detector.mode, "raw_mb": sc.raw_mb,
                        "real": sc.real, "label": sc.label})
    n_tiles = (sc.w // TILE) * (sc.h // TILE)
    lat_ms, n_det, n_dark, alert_bytes = [], 0, 0, 0
    for i, (ox, oy, tile) in enumerate(tiles(sc.img)):
        hint = [(s["x"] - ox, s["y"] - oy, s["w"], s["h"]) for s in (sc.ships or [])
                if ox <= s["x"] + s["w"] / 2 < ox + TILE and oy <= s["y"] + s["h"] / 2 < oy + TILE]
        t0 = time.perf_counter()
        dets = detector.detect(tile, hint)
        ms = (time.perf_counter() - t0) * 1000
        lat_ms.append(ms)
        await ws.send_json({"t": "tile", "i": i, "total": n_tiles, "ox": ox, "oy": oy, "ms": round(ms, 1)})
        for x, y, w, h, conf in dets:
            gx, gy = ox + x, oy + y
            lat, lon = sc.geo(gx + w / 2, gy + h / 2)
            rec, _ = match_detection(lat, lon, ais, radius)
            n_det += 1
            await ws.send_json({"t": "det", "x": gx, "y": gy, "w": w, "h": h, "conf": round(conf, 2),
                                "lat": lat, "lon": lon, "status": "matched" if rec else "dark",
                                "mmsi": rec["mmsi"] if rec else None, "name": rec["name"] if rec else None})
            if not rec:
                n_dark += 1
                payload = {"type": "dark_vessel", "probability": round(conf, 2), "lat": round(lat, 4),
                           "lon": round(lon, 4), "bbox_px": [int(gx), int(gy), int(w), int(h)],
                           "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                size = len(json.dumps(payload, separators=(",", ":")).encode())
                alert_bytes += size
                await ws.send_json({"t": "alert", "id": n_dark, "payload": payload, "bytes": size})
                asyncio.create_task(notify(
                    ws, n_dark, f"Dark vessel detected\nlat {lat:.4f}, lon {lon:.4f}\nconfidence {conf:.2f}"))
        await asyncio.sleep(0.25)
    await ws.send_json({"t": "done", "detections": n_det, "dark": n_dark, "alert_bytes": alert_bytes,
                        "raw_mb": sc.raw_mb, "avg_ms": round(sum(lat_ms) / len(lat_ms), 1)})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("cmd") == "run":
                await run_pass(ws, msg.get("seed"))
    except WebSocketDisconnect:
        pass


app.mount("/", StaticFiles(directory=str(ROOT / "frontend"), html=True), name="frontend")
