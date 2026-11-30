"""Benchmark best.onnx on CPU, quantize to INT8, benchmark again.

Usage:
  python benchmark_quantize.py --model models/best.onnx --images path/to/sar-ship-1/valid/images
"""
import argparse, glob, os, time
import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

SIZE = 640


def load(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (SIZE, SIZE))
    return np.repeat(g[None, None].astype(np.float32) / 255.0, 3, axis=1)  # same preprocessing as the dashboard


class Reader(CalibrationDataReader):
    def __init__(self, files, input_name):
        self.it = iter([{input_name: load(f)} for f in files])

    def get_next(self):
        return next(self.it, None)


def bench(path, sample, threads, runs=50):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    for _ in range(5):
        s.run(None, {name: sample})
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        s.run(None, {name: sample})
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(t)), float(np.percentile(t, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best.onnx")
    ap.add_argument("--images", required=True, help="folder of validation images used for calibration")
    ap.add_argument("--n", type=int, default=100, help="calibration images")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.images, "*.*")))[: a.n]
    assert files, f"no images found in {a.images}"
    sample = load(files[0])
    name = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"]).get_inputs()[0].name
    int8 = a.model.replace(".onnx", "_int8.onnx")

    src = a.model
    try:  # optional clean-up pass that helps quantization; skip if it fails
        from onnxruntime.quantization.shape_inference import quant_pre_process
        src = a.model.replace(".onnx", "_prep.onnx")
        quant_pre_process(a.model, src)
    except Exception as e:
        print("pre-process skipped:", e)
        src = a.model

    # Keep the detection head (box + score decoding) in FP32: it mixes values up to 640 with scores in 0..1,
    # and one shared INT8 scale wipes out the scores. Only the Conv layers of backbone and neck are quantized.
    nodes = [n.name for n in onnx.load(src).graph.node]
    head = [n for n in nodes if "/model.22/" in n] or nodes[-100:]
    print(f"keeping {len(head)} head nodes in FP32 (matched by name: {any('/model.22/' in n for n in nodes)})")
    quantize_static(src, int8, Reader(files, name), quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv"],
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                    nodes_to_exclude=head)

    # sanity check: do the INT8 scores still match FP32? (this is what broke before)
    o32 = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"]).run(None, {name: sample})[0][0]
    o8 = ort.InferenceSession(int8, providers=["CPUExecutionProvider"]).run(None, {name: sample})[0][0]
    corr = float(np.corrcoef(o32[4], o8[4])[0, 1])
    print(f"score agreement FP32 vs INT8: correlation {corr:.3f}, max score {o32[4].max():.2f} vs {o8[4].max():.2f}")
    if corr < 0.9:
        print("WARNING: INT8 scores do not match FP32. Do not use this INT8 model.")

    print(f"\n{'model':<14}{'size MB':>9}{'1 thread':>16}{'4 threads':>16}   (mean / p95 ms per 640px tile)")
    for label, p in (("FP32", a.model), ("INT8", int8)):
        row = [bench(p, sample, th) for th in (1, 4)]
        print(f"{label:<14}{os.path.getsize(p) / 1e6:>9.1f}" + "".join(f"{m:>9.1f} /{q:>5.1f}" for m, q in row))
    print(f"\nSaved {int8}. Check accuracy before using it:\n"
          f"  YOLO('{int8}').val(data='<path>/data.yaml', split='test', imgsz=640)")


if __name__ == "__main__":
    main()
