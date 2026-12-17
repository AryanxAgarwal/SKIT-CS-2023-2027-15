"""
Live Driver Drowsiness and Behaviour Monitoring  (v4 - false-alarm hardened)

Run from the project root:  python live_drowsiness.py [--model models/xxx.tflite]
Keys: Q / ESC = quit,  C = recalibrate

Pipeline
  camera (newest frame only) -> face landmarks -> EAR / MAR / head pose
      -> decision rules (drowsiness_rules.py, unit-tested incl. the recorded clips)
      -> ALERT / CAUTION / DROWSY -> one beep decision per 3 s window -> buzzer
  The CNN (TFLite / ONNX / Keras via inference_engine.py) runs alongside and is shown for
  information. It does not change the state unless you start with --cnn-affects-state.

Why there are far fewer false alarms than before: see the header of drowsiness_rules.py
(strict eyes-closed threshold, glitch and head-turn handling, talking filter, validated
calibration, longer face-lost delay, windowed alarm).

Prototype only - not safety-certified.
"""
import argparse
import csv
import sys
import threading
import time
from collections import deque
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from camera_stream import LatestFrameReader      # live camera -> newest frame only
from drowsiness_rules import AlarmWindow, DrowsinessMonitor, RuleConfig
from inference_engine import InferenceEngine     # one predict() over TFLite / ONNX / Keras

try:
    import winsound  # Windows only
except ImportError:
    winsound = None

sys.path.insert(0, str(Path(__file__).resolve().parent / "Features"))

try:
    from landmarks import LandmarkExtractor
except ImportError as exc:
    raise ImportError(
        "Could not import LandmarkExtractor from landmarks.py. "
        "Run this script from the project root."
    ) from exc

# ----------------------------------------------------------------- settings
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "cnn_drowsiness.keras"
INT8_MODEL_PATH = PROJECT_DIR / "models" / "cnn_drowsiness_int8.tflite"
ONNX_MODEL_PATH = PROJECT_DIR / "models" / "cnn_drowsiness.onnx"
MODEL_PREFERENCE = (INT8_MODEL_PATH, ONNX_MODEL_PATH, MODEL_PATH)   # first one that exists is used
LOG_PATH = PROJECT_DIR / "logs" / "events.csv"

CAMERA_INDEX = 0
FRAME_WIDTH, FRAME_HEIGHT = 640, 480

USE_CNN = True
SEQUENCE_LENGTH = 30
CNN_EVERY_N_FRAMES = 3
CNN_SMOOTHING = 5

# Must match training order exactly.
FEATURE_NAMES = ("ear", "mar", "head_pitch", "head_yaw", "head_roll",
                 "gaze_vertical", "gaze_horizontal", "face_detected")

ALARM_WINDOW_SECONDS = 3.0      # one beep decision per window, based on its worst state (SRS FR-11)

COL_OK, COL_WARN, COL_BAD = (0, 200, 0), (0, 165, 255), (0, 0, 255)
COL_TXT = (230, 230, 230)


# ------------------------------------------------------------------ helpers
def safe_float(value, default=0.0):
    try:
        number = float(value)
        return number if np.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def features_to_vector(face_features):
    values = [safe_float(face_features.get(n, 0.0)) for n in FEATURE_NAMES[:-1]]
    values.append(1.0)
    return np.asarray(values, dtype=np.float32)


def draw_text(frame, text, pos, color=COL_TXT, scale=0.55, thick=1):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)


def cleanup_extractor(extractor):
    for name in ("close", "release"):
        method = getattr(extractor, name, None)
        if callable(method):
            try:
                method()
            except Exception:
                pass
            break


class Alarm:
    """Non-blocking beep (Windows) or terminal bell elsewhere."""

    def __init__(self):
        self._busy = False

    def beep(self):
        if self._busy:
            return
        self._busy = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            if winsound:
                winsound.Beep(1800, 350)
            else:
                print("\a", end="", flush=True)
        finally:
            self._busy = False


class EventLog:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        self._file = open(path, "a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        if new:
            self._writer.writerow(["time", "event", "ear", "mar", "perclos"])

    def write(self, event, ear, mar, perclos):
        self._writer.writerow([datetime.now().isoformat(timespec="seconds"),
                               event, f"{ear:.3f}", f"{mar:.3f}", f"{perclos:.3f}"])
        self._file.flush()

    def close(self):
        self._file.close()


def load_cnn(model_arg=None):
    """Bind the CNN: an INT8 TFLite model if present, else ONNX, else the Keras model."""
    if not USE_CNN:
        return None
    path = model_arg or next((p for p in MODEL_PREFERENCE if p.is_file()), None)
    if path is None:
        print("NOTE: no CNN model found in models/; running rule-based only.")
        return None
    try:
        engine = InferenceEngine.load(path, SEQUENCE_LENGTH, len(FEATURE_NAMES))
    except Exception as exc:
        print(f"NOTE: could not load CNN ({exc}); running rule-based only.")
        return None
    print(f"CNN engine: {engine.backend} ({path.name})")
    return engine


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Live driver drowsiness monitor")
    ap.add_argument("--model", type=Path, help="CNN model (.tflite, .onnx or .keras); default: best one found in models/")
    ap.add_argument("--cnn-affects-state", action="store_true",
                    help="let a sustained high CNN score raise CAUTION (off by default: the CNN is trained on little data)")
    args = ap.parse_args()

    cfg = replace(RuleConfig(), cnn_affects_state=args.cnn_affects_state)
    monitor = DrowsinessMonitor(cfg)
    gate = AlarmWindow(ALARM_WINDOW_SECONDS)
    model = load_cnn(args.model)

    print("Loading facial landmark detector...")
    try:
        extractor = LandmarkExtractor()
    except Exception as exc:
        print(f"ERROR: Could not initialize LandmarkExtractor: {exc}")
        return 1

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    camera = cv2.VideoCapture(CAMERA_INDEX, backend)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        print("ERROR: Could not open webcam. Close other camera apps or change CAMERA_INDEX.")
        cleanup_extractor(extractor)
        return 1
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    camera = LatestFrameReader(camera).start()      # always analyse the newest frame, never a queued old one

    alarm = Alarm()
    log = EventLog(LOG_PATH)

    sequence = deque(maxlen=SEQUENCE_LENGTH)
    cnn_probs = deque(maxlen=CNN_SMOOTHING)
    last_state, was_calibrated, last_msg = "ALERT", False, None
    frame_idx = 0
    fps, prev_t = 0.0, time.time()

    print("Monitoring started. Q/ESC = quit, C = recalibrate.")
    print("Calibration: look straight ahead with your eyes open for 5 seconds.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue
            frame_idx += 1
            now = time.time()
            frame = cv2.flip(frame, 1)
            feats = extractor.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            # ---- CNN (secondary signal)
            if feats is None:
                sequence.append(np.zeros(len(FEATURE_NAMES), dtype=np.float32))
                cnn_probs.clear()
            else:
                sequence.append(features_to_vector(feats))
                if model is not None and len(sequence) == SEQUENCE_LENGTH \
                        and frame_idx % CNN_EVERY_N_FRAMES == 0:
                    cnn_probs.append(safe_float(model.predict(np.asarray(sequence, dtype=np.float32))))
            cnn_smoothed = float(np.mean(cnn_probs)) if cnn_probs else None

            # ---- decision rules
            res = monitor.update(now, feats, cnn_smoothed)
            if res.calibrated and not was_calibrated:
                print(f"Calibrated: eyes-closed threshold EAR < {res.ear_threshold:.3f}")
            was_calibrated = res.calibrated
            if res.calib_message and res.calib_message != last_msg:
                print(res.calib_message)
            last_msg = res.calib_message

            # ---- alarms: one decision per window (worst state), plus the 3rd-and-later yawn
            if res.calibrated and gate.update(now, res.rank):
                alarm.beep()
            if res.new_yawn and res.yawn_count >= cfg.yawn_beep_min_count:
                alarm.beep()
            if res.state != last_state:
                log.write(f"STATE {res.state}: {', '.join(res.reasons) or 'recovered'}", res.ear, res.mar, res.perclos)
                last_state = res.state
            if res.new_yawn:
                log.write("YAWN", res.ear, res.mar, res.perclos)

            # ---- FPS
            dt = now - prev_t
            if dt > 0:
                fps = 1.0 / dt if fps == 0 else 0.9 * fps + 0.1 / dt
            prev_t = now

            # ---- overlay
            color = {"ALERT": COL_OK, "CAUTION": COL_WARN, "DROWSY": COL_BAD}[res.state]
            cv2.rectangle(frame, (0, 0), (FRAME_WIDTH, 40), (0, 0, 0), -1)
            draw_text(frame, f"STATE: {res.state}", (12, 28), color, 0.8, 2)
            if res.reasons:
                draw_text(frame, ", ".join(res.reasons), (230, 28), color, 0.5)

            if not res.calibrated:
                if feats is None:
                    draw_text(frame, "FACE NOT DETECTED", (12, 75), COL_WARN, 0.7, 2)
                elif res.calib_message:
                    draw_text(frame, res.calib_message, (12, 75), COL_BAD, 0.6, 2)
                else:
                    draw_text(frame, f"CALIBRATING {res.calib_left:.0f}s - eyes open, look ahead",
                              (12, 75), (255, 255, 0), 0.6, 2)
            elif feats is None:
                draw_text(frame, f"FACE NOT DETECTED ({res.face_lost_for:.0f}s)", (12, 75), COL_WARN, 0.7, 2)
            else:
                if res.paused:
                    draw_text(frame, f"CHECKS PAUSED ({res.pause_reason})", (12, 70), COL_WARN, 0.55, 2)
                else:
                    draw_text(frame, f"EAR {res.ear:.3f} (closed < {res.ear_threshold:.3f})", (12, 70))
                draw_text(frame, f"MAR {res.mar:.3f} (yawn > {cfg.mar_open:.2f})", (12, 92))
                draw_text(frame, f"Eyes closed: {res.closed_for:.1f}s / {cfg.eye_closed_seconds:.1f}s", (12, 114))
                draw_text(frame, f"Yawns (10 min): {res.yawn_count}   mouth open {res.mouth_open_for:.1f}s/{cfg.yawn_seconds:.1f}s", (12, 136))
                p_txt = f"{res.perclos * 100:.0f}%" if res.perclos_ready else "warming up"
                draw_text(frame, f"PERCLOS (60 s): {p_txt}", (12, 158))
                if model is not None:
                    note = "" if cfg.cnn_affects_state else "  (info only)"
                    if cnn_smoothed is None:
                        draw_text(frame, f"CNN: collecting {len(sequence)}/{SEQUENCE_LENGTH}", (12, 180), (255, 255, 0))
                    else:
                        high = cnn_smoothed >= cfg.cnn_threshold
                        draw_text(frame, f"CNN: {'DROWSY' if high else 'ALERT'} ({cnn_smoothed:.2f}){note}",
                                  (12, 180), COL_WARN if high else COL_OK)
            if res.yawn_active:
                draw_text(frame, "YAWN DETECTED", (330, 80), COL_WARN, 0.9, 2)
            info = f"FPS {fps:.0f}"
            if model is not None and model.count:
                info += f"   CNN {model.backend}: {model.last_ms:.1f} ms"
            info += f"   dropped frames: {camera.dropped_frames}"
            draw_text(frame, info, (12, frame.shape[0] - 14), (200, 200, 200), 0.45)

            cv2.imshow("Driver Drowsiness Monitor", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("c"), ord("C")):
                monitor.reset_calibration()
                was_calibrated = False
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        cleanup_extractor(extractor)
        log.close()
        print("Stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())