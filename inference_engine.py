"""
User story: Real-Time Computer Vision & Model Inference Link
    "Bind live camera capture stream directly to the ONNX/TFLite model engine
     for real-time evaluation."

This file is the MODEL ENGINE. It gives the live pipeline one simple call,

        engine = InferenceEngine.load("models/cnn_drowsiness_int8.tflite")
        p_drowsy = engine.predict(window)          # window = 30 frames x 8 features

and hides which runtime is underneath:
    .tflite  TFLite float32 or full-INT8 (tflite-runtime, ai-edge-litert or TensorFlow)
    .onnx    ONNX Runtime (CPU)
    .keras   Keras / TensorFlow (development only)

Each call is validated (shape, NaN/inf), timed, and the output is a probability in [0, 1].
Latency statistics are kept so the real-time budget can be checked.

Command line (benchmark / sanity check):
    python inference_engine.py --model models/cnn_drowsiness_int8.tflite
    python inference_engine.py --model models/cnn_drowsiness_int8.tflite --compare models/cnn_drowsiness.keras

How to get an ONNX model (not tested here):
    model.export("saved_model_dir")      # in Python, with the trained Keras model
    python -m tf2onnx.convert --saved-model saved_model_dir --output models/cnn_drowsiness.onnx
"""
import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np

SEQUENCE_LENGTH = 30
NUM_FEATURES = 8


class InferenceEngine:
    """Runs one 30x8 feature window through the model and returns P(drowsy)."""

    def __init__(self, backend, run_fn, window, features, source="callable"):
        self.backend = backend
        self.source = source
        self.window = window
        self.features = features
        self._run = run_fn
        self._latencies = deque(maxlen=500)
        self.last_ms = 0.0
        self.count = 0

    # ---------------------------------------------------------------- build
    @classmethod
    def from_callable(cls, fn, window=SEQUENCE_LENGTH, features=NUM_FEATURES, name="callable"):
        """Wrap any function (1, window, features) -> probability. Handy for tests."""
        return cls(name, lambda x: float(fn(x)), window, features, name)

    @classmethod
    def load(cls, path, window=SEQUENCE_LENGTH, features=NUM_FEATURES, threads=2, from_logits=False):
        """from_logits=True only if the (ONNX) model outputs a raw score instead of a probability."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".tflite":
            backend, run = "tflite", _build_tflite(path, window, features, threads)
        elif suffix == ".onnx":
            backend, run = "onnx", _build_onnx(path, window, features, threads, from_logits)
        elif suffix in (".keras", ".h5"):
            backend, run = "keras", _build_keras(path, window, features)
        else:
            raise ValueError(f"Unsupported model type '{suffix}' (use .tflite, .onnx or .keras)")
        return cls(backend, run, window, features, path.name)

    # -------------------------------------------------------------- predict
    def predict(self, window_array):
        x = np.asarray(window_array, dtype=np.float32)
        if x.shape != (self.window, self.features):
            raise ValueError(f"Expected a ({self.window}, {self.features}) window, got {x.shape}.")
        if not np.isfinite(x).all():
            raise ValueError("Window contains NaN or infinite values.")
        start = time.perf_counter()
        p = float(self._run(x[None, :, :]))
        self.last_ms = (time.perf_counter() - start) * 1000.0
        self._latencies.append(self.last_ms)
        self.count += 1
        if not np.isfinite(p):
            raise RuntimeError("Model returned a non-finite value.")
        return min(max(p, 0.0), 1.0)

    def stats(self):
        if not self._latencies:
            return {"count": 0}
        lat = np.asarray(self._latencies)
        return {"count": self.count, "mean_ms": float(lat.mean()), "p50_ms": float(np.percentile(lat, 50)),
                "p95_ms": float(np.percentile(lat, 95)), "max_ms": float(lat.max())}


# ------------------------------------------------------------------ backends
def _tflite_interpreter_class():
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    try:
        import tensorflow as tf
        return tf.lite.Interpreter
    except ImportError as exc:
        raise ImportError("No TFLite runtime found. Install one:  pip install tflite-runtime "
                          "(or ai-edge-litert, or tensorflow)") from exc


def _build_tflite(path, window, features, threads):
    interp = _tflite_interpreter_class()(model_path=str(path), num_threads=threads)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    shape = tuple(int(v) for v in inp["shape"])
    if shape[1:] != (window, features):
        raise ValueError(f"TFLite model expects input {shape}, but the pipeline provides (1, {window}, {features}).")
    if shape[0] != 1:
        interp.resize_tensor_input(inp["index"], [1, window, features])
        interp.allocate_tensors()
        inp, out = interp.get_input_details()[0], interp.get_output_details()[0]

    def run(x):
        xi = x
        if inp["dtype"] in (np.int8, np.uint8):                    # INT8 input: quantise
            scale, zero = inp["quantization"]
            info = np.iinfo(inp["dtype"])
            xi = np.clip(np.round(x / scale + zero), info.min, info.max).astype(inp["dtype"])
        interp.set_tensor(inp["index"], xi)
        interp.invoke()
        y = interp.get_tensor(out["index"])
        if out["dtype"] in (np.int8, np.uint8):                    # INT8 output: dequantise
            scale, zero = out["quantization"]
            y = (y.astype(np.float32) - zero) * scale
        return float(np.asarray(y).reshape(-1)[0])

    return run


def _build_onnx(path, window, features, threads, from_logits=False):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    dims = list(inp.shape)[1:]
    if len(dims) != 2 or any(isinstance(d, int) and d != want for d, want in zip(dims, (window, features))):
        raise ValueError(f"ONNX model expects input {inp.shape}, but the pipeline provides (1, {window}, {features}).")
    name = inp.name

    def run(x):
        v = float(np.asarray(session.run(None, {name: x})[0]).reshape(-1)[0])
        if from_logits:                                            # model exported without its final sigmoid
            return float(1.0 / (1.0 + np.exp(-v)))
        if v < -1e-3 or v > 1.0 + 1e-3:                            # not a probability: refuse to guess
            raise RuntimeError(f"ONNX output {v:.3f} is not a probability in [0, 1]. "
                               "If the model outputs a raw score, load it with from_logits=True (--from-logits).")
        return v

    return run


def _build_keras(path, window, features):
    from tensorflow import keras
    model = keras.models.load_model(path, compile=False)
    shape = tuple(model.input_shape)
    if shape[1:] != (window, features):
        raise ValueError(f"Keras model expects input {shape}, but the pipeline provides (1, {window}, {features}).")
    return lambda x: float(model(x, training=False).numpy().reshape(-1)[0])


# --------------------------------------------------------------------- CLI
def _test_windows():
    """Real test windows if the project data is available, otherwise random ones."""
    try:
        from train_drowsiness import build_splits, load_frames
        return build_splits(load_frames())["test"][0], "real test windows"
    except Exception:
        rng = np.random.default_rng(0)
        return rng.normal(0.0, 1.0, (50, SEQUENCE_LENGTH, NUM_FEATURES)).astype(np.float32), "random windows"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--compare", type=Path, help="second model to compare predictions with")
    ap.add_argument("--from-logits", action="store_true", help="ONNX model outputs a raw score (no final sigmoid)")
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--budget-ms", type=float, default=100.0, help="per-frame time budget (SRS NFR-01)")
    args = ap.parse_args()

    engine = InferenceEngine.load(args.model, from_logits=args.from_logits)
    windows, kind = _test_windows()
    print(f"Engine: {engine.backend} ({engine.source}), input ({engine.window}, {engine.features}), data: {kind}")

    for w in windows[:10]:                                           # warm-up
        engine.predict(w)
    engine._latencies.clear()
    engine.count = 0
    probs = [engine.predict(windows[i % len(windows)]) for i in range(args.runs)]
    s = engine.stats()
    print(f"{args.runs} predictions: mean {s['mean_ms']:.2f} ms | median {s['p50_ms']:.2f} | "
          f"p95 {s['p95_ms']:.2f} | max {s['max_ms']:.2f}  (about {1000 / s['mean_ms']:.0f} predictions/s)")
    print(f"Budget {args.budget_ms:.0f} ms per frame: " +
          ("OK, the model uses a small part of it." if s["p95_ms"] < args.budget_ms * 0.5 else
           "WARNING: the model alone uses a large part of the frame budget." if s["p95_ms"] < args.budget_ms else
           "FAIL: the model alone is slower than the frame budget."))

    if args.compare:
        other = InferenceEngine.load(args.compare, from_logits=args.from_logits)
        a = np.array([engine.predict(w) for w in windows])
        b = np.array([other.predict(w) for w in windows])
        print(f"\nCompared with {other.source} ({other.backend}) on {len(windows)} windows:")
        print(f"  largest probability difference: {np.max(np.abs(a - b)):.4f}")
        print(f"  same decision at 0.5:           {np.mean((a >= 0.5) == (b >= 0.5)) * 100:.1f}%")


if __name__ == "__main__":
    main()