# Orbit Edge Lite

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSockets-009688?logo=fastapi&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU_Inference-005CED?logo=onnx&logoColor=white)

**Edge-ready maritime surveillance pipeline for Synthetic Aperture Radar (SAR) ship detection, AIS vessel correlation, and ultra-low-bandwidth dark-vessel alerting.**

Instead of downlinking hundreds of megabytes of raw satellite radar imagery to ground stations, **Orbit Edge Lite** simulates onboard edge processing: it tiles large SAR scenes, runs quantized-ready ONNX ship detection locally on CPU, cross-references detections against AIS transponders, and emits compact JSON alerts (bytes instead of megabytes) for unmatched **"dark" vessels**.

---

## Key Features

- **Tiled Onboard-Style Inference:** Slices large SAR scenes into `640×640` tiles and runs local CPU inference via ONNX Runtime (`models/best.onnx`) with Non-Maximum Suppression (NMS).
- **Dark-Vessel Correlation:** Georeferences pixel detections to `(lat, lon)` coordinates, matches them against live or simulated AIS vessel tracks, and flags vessels without a matching AIS signal as **dark vessels**.
- **Bandwidth-Aware Alerting:** Tracks raw SAR scene size (MB) against compact JSON alert payloads (bytes) and optionally dispatches real-time dark-vessel alerts to **Telegram**.
- **Zero-Setup Demo Mode + Real Sentinel-1 Support:** Works immediately out of the box with a simulated radar + AIS pass, and automatically switches to **Real Scene Mode** when a prepared Sentinel-1 GRD scene is placed in `data/scene/`.
- **Real-Time Web Dashboard:** Streams tile-by-tile inference progress, bounding boxes, latency metrics, live AIS vessels, and alert payloads to the browser over WebSockets.

---

## Model & Quantization Benchmarks

Evaluated on the validation split (`Kaggle CPU, 1 thread`):

| Metric | Value |
| :--- | :--- |
| **mAP@50** | `0.941` |
| **Precision** | `0.915` |
| **Recall** | `0.899` |
| **FP32 Model (`best.onnx`)** | `12.8 MB` · `104.0 ms / tile` |
| **INT8 Model (`best_int8.onnx`)** | `3.6 MB` · `85.2 ms / tile` (`3.5×` smaller, `1.22×` faster) |

> **Note on Demo Mode Confidence:** `best.onnx` was trained on real SAR ship imagery. In the default zero-setup Demo Mode (synthetic speckled sea + drawn vessels), detection confidences are naturally lower than on real Sentinel-1 SAR scenes.

---

## Project Structure

```text
orbit-edge-lite/
├── backend/
│   ├── main.py            # FastAPI server, WebSocket pipeline, Telegram alerts
│   ├── pipeline.py        # Scene loader, 640×640 tiler, ONNX Runtime detector
│   └── ais.py             # Live AISStream client, AIS simulation & matching
├── frontend/
│   └── index.html         # Interactive radar, AIS, and alert dashboard
├── models/
│   ├── best.onnx          # Trained SAR ship detection model (FP32)
│   └── metrics.json       # Validation & quantization benchmark metrics
├── tools/
│   ├── prepare_scene.py   # Convert Sentinel-1 GRD (.zip / .SAFE) to data/scene/
│   └── prepare_ais.py     # Align historical AIS tracks to scene timestamp
├── benchmark_quantize.py  # FP32 vs. INT8 quantization & latency benchmark
├── requirements.txt
└── .env.example
```

---

## Quickstart

### 1. Clone & Install Dependencies

```bash
git clone [https://github.com/<your-username>/<your-repo-name>.git](https://github.com/SlimmShadyyy/Orbit-edge-lite.git)
cd orbit-edge-lite
pip install -r requirements.txt
```

### 2. Configure Environment (Optional)

Copy `.env.example` to `.env` if you want live AIS vessel feeds or Telegram dark-vessel notifications:

```env
AISSTREAM_KEY=your_aisstream_api_key
TELEGRAM_TOKEN=your_telegram_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

### 3. Run the Server

```bash
uvicorn backend.main:app --reload
```

Open **`http://127.0.0.1:8000`** in your browser and trigger a pass from the dashboard.

---


## API & WebSocket Reference

| Endpoint | Protocol | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the interactive frontend dashboard |
| `/api/info` | `GET` | Returns active detector mode (`onnx` / `demo`), model sizes, and validation metrics |
| `/api/live` | `GET` | Returns Live AIS connection status and up to 300 active vessels |
| `/ws` | `WebSocket` | Accepts `{"cmd": "run", "seed": 42}` and streams `scene`, `tile`, `det`, `alert`, `telegram`, and `done` events |
