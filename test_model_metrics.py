"""
User story: Sprint 2 - Model Unit Testing & Metric Verification

Put this file in the repo's tests/ folder and run from the repo root:
    python -m unittest tests.test_model_metrics -v

Four groups of tests
  1. TestMetricFunctions   metric code vs numbers worked out by hand (no model, no data needed)
  2. TestDataSplits        shapes, labels and leakage between train / val / test (needs the CSV)
  3. TestTrainedModel      the trained model's shape/range/determinism + quality gates
                           (skipped automatically if TensorFlow or the model file is missing)
  4. TestInt8Model         the INT8 TFLite model stays close to the float model (skipped if missing)

Quality gates (TestTrainedModel) follow the SRS: the system must catch at least 90% of staged
drowsiness events (NFR-04), so recall >= 0.90, and we require the same for the other metrics.
The data is from one person, so passing proves the pipeline works, not real-world accuracy.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_model import compute_metrics, roc_points            # noqa: E402
from train_drowsiness import CSV_PATH, FEATURES, MODEL_PATH, WINDOW, build_splits, load_frames  # noqa: E402

INT8_PATH = ROOT / "models" / "cnn_drowsiness_int8.tflite"

GATE_ACCURACY = 0.90
GATE_PRECISION = 0.90
GATE_RECALL = 0.90        # SRS NFR-04
GATE_F1 = 0.90
GATE_AUC = 0.90
MAX_INT8_AUC_DROP = 0.02
MIN_INT8_AGREEMENT = 0.95


def rank_auc(y_true, y_prob):
    """Independent ROC-AUC: share of (drowsy, alert) pairs ranked correctly, ties count half."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    pos, neg = y_prob[y_true == 1], y_prob[y_true == 0]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return wins / (len(pos) * len(neg))


# --------------------------------------------------------------- 1. metrics
class TestMetricFunctions(unittest.TestCase):
    # 4 drowsy + 6 alert windows. At threshold 0.5: TP=3, FN=1, FP=1, TN=5.
    Y = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    P = [0.9, 0.8, 0.7, 0.4, 0.6, 0.3, 0.2, 0.1, 0.2, 0.1]

    def test_confusion_matrix(self):
        m = compute_metrics(self.Y, self.P, 0.5)
        self.assertEqual(m["confusion"], {"tn": 5, "fp": 1, "fn": 1, "tp": 3})

    def test_hand_computed_values(self):
        m = compute_metrics(self.Y, self.P, 0.5)
        self.assertAlmostEqual(m["accuracy"], 0.8)
        self.assertAlmostEqual(m["precision"], 0.75)
        self.assertAlmostEqual(m["recall"], 0.75)
        self.assertAlmostEqual(m["f1"], 0.75)
        self.assertAlmostEqual(m["specificity"], 5 / 6)
        self.assertAlmostEqual(m["roc_auc"], 23 / 24)       # 23 of 24 pairs ranked correctly

    def test_perfect_classifier(self):
        m = compute_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            self.assertAlmostEqual(m[key], 1.0, msg=key)

    def test_inverted_classifier(self):
        m = compute_metrics([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
        self.assertAlmostEqual(m["accuracy"], 0.0)
        self.assertAlmostEqual(m["roc_auc"], 0.0)

    def test_constant_scores_give_auc_half(self):
        m = compute_metrics([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5])
        self.assertAlmostEqual(m["roc_auc"], 0.5)

    def test_threshold_changes_decisions_not_auc(self):
        low = compute_metrics(self.Y, self.P, 0.25)
        high = compute_metrics(self.Y, self.P, 0.75)
        self.assertGreater(low["recall"], high["recall"])        # lower threshold catches more
        self.assertGreater(high["precision"], low["precision"])  # higher threshold: fewer false alarms
        self.assertAlmostEqual(low["roc_auc"], high["roc_auc"])  # AUC ignores the threshold

    def test_no_positive_predictions_does_not_crash(self):
        m = compute_metrics([0, 1, 1], [0.1, 0.2, 0.3], 0.9)
        self.assertEqual(m["precision"], 0.0)
        self.assertEqual(m["recall"], 0.0)
        self.assertEqual(m["f1"], 0.0)

    def test_single_class_auc_is_none(self):
        self.assertIsNone(compute_metrics([1, 1, 1], [0.6, 0.7, 0.8])["roc_auc"])

    def test_matches_independent_auc_implementation(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 300)
        p = np.clip(0.35 * y + rng.normal(0.4, 0.25, 300), 0, 1)
        self.assertAlmostEqual(compute_metrics(y, p)["roc_auc"], rank_auc(y, p), places=10)

    def test_roc_curve_is_valid(self):
        fpr, tpr, _ = roc_points(self.Y, self.P)
        self.assertEqual((fpr[0], tpr[0]), (0.0, 0.0))
        self.assertEqual((fpr[-1], tpr[-1]), (1.0, 1.0))
        self.assertTrue(np.all(np.diff(fpr) >= 0) and np.all(np.diff(tpr) >= 0))
        self.assertAlmostEqual(float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid")
                               else float(np.trapz(tpr, fpr)), 23 / 24)

    def test_bad_inputs_raise(self):
        with self.assertRaises(ValueError):
            compute_metrics([], [])
        with self.assertRaises(ValueError):
            compute_metrics([0, 1], [0.5])
        with self.assertRaises(ValueError):
            compute_metrics([0, 1], [0.5, float("nan")])
        with self.assertRaises(ValueError):
            compute_metrics([0, 2], [0.5, 0.5])


# ----------------------------------------------------------- 2. data splits
@unittest.skipUnless(CSV_PATH.is_file(), f"{CSV_PATH} not found")
class TestDataSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_splits(load_frames())

    def test_shapes(self):
        for name, (x, y, clips) in self.data.items():
            self.assertEqual(x.shape[1:], (WINDOW, len(FEATURES)), name)
            self.assertEqual(len(x), len(y), name)
            self.assertEqual(len(x), len(clips), name)

    def test_labels_are_binary(self):
        for name, (_, y, _) in self.data.items():
            self.assertTrue(set(np.unique(y)) <= {0, 1}, name)

    def test_no_nan_or_inf(self):
        for name, (x, _, _) in self.data.items():
            self.assertTrue(np.isfinite(x).all(), name)

    def test_validation_and_test_contain_both_classes(self):
        # Without both classes ROC-AUC is undefined, so the metrics would mean nothing.
        for name in ("val", "test"):
            self.assertEqual(set(np.unique(self.data[name][1])), {0, 1}, name)

    def test_no_identical_windows_across_splits(self):
        def keys(split):
            x = self.data[split][0]
            return {w.tobytes() for w in x if np.any(w)}        # ignore all-zero "no face" windows
        self.assertFalse(keys("train") & keys("val"), "train/val overlap")
        self.assertFalse(keys("train") & keys("test"), "train/test overlap")
        self.assertFalse(keys("val") & keys("test"), "val/test overlap")

    def test_features_are_in_expected_ranges(self):
        x = self.data["train"][0]
        face = x[:, :, 7]
        self.assertTrue(set(np.unique(face)) <= {0.0, 1.0})
        self.assertLessEqual(float(x[:, :, 0].max()), 0.5 + 1e-6)   # EAR clipped at 0.5


# ---------------------------------------------------------- 3. trained model
def _have_tf():
    try:
        import tensorflow  # noqa: F401
        return True
    except Exception:
        return False


@unittest.skipUnless(_have_tf() and MODEL_PATH.is_file(), "TensorFlow or the trained model is missing")
class TestTrainedModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tensorflow import keras
        cls.model = keras.models.load_model(MODEL_PATH, compile=False)
        cls.x, cls.y, _ = build_splits(load_frames())["test"]
        cls.probs = cls.model(cls.x, training=False).numpy().reshape(-1)
        cls.metrics = compute_metrics(cls.y, cls.probs)

    def test_input_shape(self):
        self.assertEqual(tuple(self.model.input_shape), (None, WINDOW, len(FEATURES)))

    def test_output_shape_and_range(self):
        self.assertEqual(self.probs.shape, (len(self.x),))
        self.assertTrue(np.isfinite(self.probs).all())
        self.assertTrue(((self.probs >= 0) & (self.probs <= 1)).all())

    def test_prediction_is_deterministic(self):
        again = self.model(self.x, training=False).numpy().reshape(-1)
        np.testing.assert_allclose(self.probs, again, atol=1e-6)

    def test_missing_face_window_gives_valid_output(self):
        p = self.model(np.zeros((1, WINDOW, len(FEATURES)), np.float32), training=False).numpy()
        self.assertTrue(np.isfinite(p).all() and 0 <= float(p[0, 0]) <= 1)

    def test_quality_gates(self):
        m = self.metrics
        self.assertGreaterEqual(m["accuracy"], GATE_ACCURACY, "accuracy")
        self.assertGreaterEqual(m["precision"], GATE_PRECISION, "precision")
        self.assertGreaterEqual(m["recall"], GATE_RECALL, "recall (SRS NFR-04)")
        self.assertGreaterEqual(m["f1"], GATE_F1, "f1")
        self.assertIsNotNone(m["roc_auc"])
        self.assertGreaterEqual(m["roc_auc"], GATE_AUC, "roc_auc")


# ------------------------------------------------------------ 4. INT8 model
@unittest.skipUnless(_have_tf() and MODEL_PATH.is_file() and INT8_PATH.is_file(),
                     "TensorFlow, the Keras model or the INT8 model is missing")
class TestInt8Model(unittest.TestCase):
    def test_int8_close_to_float(self):
        from tensorflow import keras
        from quantize_int8 import tflite_predict
        x, y, _ = build_splits(load_frames())["test"]
        p_float = keras.models.load_model(MODEL_PATH, compile=False)(x, training=False).numpy().reshape(-1)
        p_int8, _ = tflite_predict(INT8_PATH, x)
        agreement = float(((p_int8 >= 0.5) == (p_float >= 0.5)).mean())
        self.assertGreaterEqual(agreement, MIN_INT8_AGREEMENT)
        auc_float = compute_metrics(y, p_float)["roc_auc"]
        auc_int8 = compute_metrics(y, p_int8)["roc_auc"]
        self.assertGreaterEqual(auc_int8, auc_float - MAX_INT8_AUC_DROP)


if __name__ == "__main__":
    unittest.main()