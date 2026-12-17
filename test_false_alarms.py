"""
Regression tests for the drowsiness decision rules (drowsiness_rules.py).

Put this file in the repo's tests/ folder and run from the repo root:
    python -m unittest tests.test_false_alarms -v

Part 1  FALSE ALARM tests : normal driving behaviour must NOT raise an alarm
Part 2  DETECTION tests   : real drowsiness MUST still be caught
Part 3  REAL CLIPS        : the recorded project clips are replayed frame by frame
                            (skipped if ayush-labelling/labeled_features.csv is missing)

No camera or model is needed. Time is simulated at 30 frames per second.
"""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drowsiness_rules import AlarmWindow, DrowsinessMonitor, RuleConfig   # noqa: E402

FPS = 30
CSV_PATH = ROOT / "ayush-labelling" / "labeled_features.csv"


# ------------------------------------------------------------------ simulator
def seg(seconds, **over):
    """A stretch of driving. Values may be numbers or functions of the frame number in the segment."""
    return seconds, over


class Run:
    def __init__(self, results, beeps, yawn_beeps):
        self.results, self.beeps, self.yawn_beeps = results, beeps, yawn_beeps

    def states(self, after_calibration=True):
        return {r.state for r in self.results if r.calibrated or not after_calibration}

    @property
    def drowsy(self):
        return any(r.state == "DROWSY" for r in self.results)

    @property
    def caution(self):
        return any(r.state == "CAUTION" for r in self.results)

    @property
    def yawn_seen(self):
        return any(r.yawn_active for r in self.results)

    def total_beeps(self):
        return len(self.beeps) + len(self.yawn_beeps)


def drive(segments, cfg=None, cnn=None, calibrate=True, seed=1):
    cfg = cfg or RuleConfig()
    mon, gate = DrowsinessMonitor(cfg), AlarmWindow(3.0)
    rng = np.random.default_rng(seed)
    results, beeps, yawn_beeps = [], [], []
    t = 1000.0
    plan = ([seg(6.0)] if calibrate else []) + list(segments)
    for seconds, over in plan:
        for k in range(int(seconds * FPS)):
            feats = {"ear": 0.30 + rng.normal(0, 0.008), "mar": abs(rng.normal(0.05, 0.02)),
                     "head_pitch": 19.0, "head_yaw": 0.0, "head_roll": -3.0}
            lost = False
            for name, value in over.items():
                v = value(k) if callable(value) else value
                if name == "face" and v is False:
                    lost = True
                elif name != "face":
                    feats[name] = v
            res = mon.update(t, None if lost else feats, cnn_score=cnn)
            results.append(res)
            if res.calibrated and gate.update(t, res.rank):
                beeps.append(t)
            if res.new_yawn and res.yawn_count >= cfg.yawn_beep_min_count:
                yawn_beeps.append(t)
            t += 1.0 / FPS
    return Run(results, beeps, yawn_beeps)


def blink(period, length, depth=0.06):
    """EAR function: a closure of `length` seconds every `period` seconds."""
    return lambda k: depth if (k / FPS) % period < length else 0.30


# ------------------------------------------------------ part 1: false alarms
class TestNoFalseAlarms(unittest.TestCase):
    def assertQuiet(self, run, msg=""):
        self.assertFalse(run.drowsy, f"false DROWSY. {msg}")
        self.assertEqual(run.total_beeps(), 0, f"false beep. {msg}")

    def test_normal_driving_with_natural_blinks(self):
        run = drive([seg(60, ear=blink(4.0, 0.25))])
        self.assertQuiet(run)
        self.assertEqual(run.states(), {"ALERT"})

    def test_slow_long_blinks_under_one_second(self):
        run = drive([seg(40, ear=blink(6.0, 0.6))])
        self.assertQuiet(run)

    def test_looking_down_at_the_dashboard(self):
        # eyelids lower when the gaze drops: EAR about 0.12 for 2 s, every 10 s
        run = drive([seg(60, ear=lambda k: 0.12 if (k / FPS) % 10 < 2 else 0.30)])
        self.assertQuiet(run)
        self.assertEqual(run.states(), {"ALERT"})

    def test_brief_deep_squint_or_glance(self):
        run = drive([seg(30, ear=blink(8.0, 0.5, depth=0.08))])
        self.assertQuiet(run)

    def test_talking_is_not_yawning(self):
        run = drive([seg(25, mar=lambda k: 0.60 if (k / FPS) % 0.6 < 0.3 else 0.08)])
        self.assertFalse(run.yawn_seen)
        self.assertQuiet(run)

    def test_laugh_or_short_open_mouth(self):
        run = drive([seg(1.0, mar=0.75), seg(20)])
        self.assertFalse(run.yawn_seen)
        self.assertQuiet(run)

    def test_landmark_glitches_are_ignored(self):
        # 5 frames of impossible EAR (as seen when the face tracking fails) every 3 s
        run = drive([seg(40, ear=lambda k: 3.0 if (k % 90) < 5 else 0.30)])
        self.assertQuiet(run)
        self.assertEqual(run.states(), {"ALERT"})

    def test_glitch_during_real_eye_closure_is_bridged(self):
        # one bad frame in the middle of a 2 s closure must not hide the microsleep
        run = drive([seg(2.0, ear=lambda k: 3.0 if k == 30 else 0.06)])
        self.assertTrue(run.drowsy)

    def test_short_face_dropout_mirror_check(self):
        run = drive([seg(10), seg(2.0, face=False), seg(10)])
        self.assertQuiet(run)
        self.assertEqual(run.states(), {"ALERT"})

    def test_head_turned_for_shoulder_check(self):
        # yaw 30 degrees for 3 s, landmarks unreliable (EAR nonsense)
        run = drive([seg(10), seg(3.0, head_yaw=30.0, ear=1.4), seg(10)])
        self.assertQuiet(run)
        self.assertEqual(run.states(), {"ALERT"})

    def test_looking_away_long_is_caution_not_drowsy(self):
        run = drive([seg(10), seg(6.0, head_yaw=30.0, ear=1.4), seg(5)])
        self.assertTrue(run.caution)
        self.assertQuiet(run)

    def test_cnn_noise_does_not_change_state(self):
        run = drive([seg(40)], cnn=0.97)                    # CNN insists "drowsy", everything else normal
        self.assertQuiet(run)
        self.assertEqual(run.states(), {"ALERT"})

    def test_single_yawn_shows_banner_but_does_not_beep(self):
        run = drive([seg(10), seg(3.0, mar=0.8), seg(10)])
        self.assertTrue(run.yawn_seen)
        self.assertTrue(run.caution)
        self.assertFalse(run.drowsy)
        self.assertEqual(run.total_beeps(), 0)

    def test_bad_calibration_is_rejected_and_repeated(self):
        # eyes closed during the first 6 s: must not calibrate to a tiny threshold
        run = drive([seg(6.0, ear=0.06), seg(14.0)], calibrate=False)
        self.assertFalse(any(r.state == "DROWSY" for r in run.results[: 6 * FPS]))
        self.assertTrue(any(r.calib_message and "FAILED" in r.calib_message for r in run.results))
        self.assertTrue(run.results[-1].calibrated)               # a later, good attempt succeeds
        self.assertGreaterEqual(run.results[-1].ear_threshold, 0.07)
        self.assertFalse(run.drowsy)


# -------------------------------------------------------- part 2: detections
class TestStillDetectsDrowsiness(unittest.TestCase):
    def test_eyes_closed_two_seconds_is_drowsy_and_beeps(self):
        run = drive([seg(5), seg(2.0, ear=0.06), seg(5)])
        self.assertTrue(run.drowsy)
        self.assertGreaterEqual(len(run.beeps), 1)

    def test_warning_appears_after_one_second_not_before(self):
        run = drive([seg(2), seg(3.0, ear=0.06)])
        closed = [r for r in run.results if r.closed_for > 0]
        first_warning = next(r.closed_for for r in closed if r.eye_warning)
        self.assertAlmostEqual(first_warning, 1.0, delta=0.1)

    def test_long_closure_keeps_beeping_every_three_seconds(self):
        run = drive([seg(2), seg(10.0, ear=0.06)])
        self.assertGreaterEqual(len(run.beeps), 3)
        gaps = np.diff(run.beeps)
        self.assertTrue((gaps >= 2.9).all(), gaps)

    def test_repeated_long_blinks_raise_perclos(self):
        # 0.9 s closures every 4 s: each one alone is under 1 s, but 22% of the time is closed
        run = drive([seg(80, ear=blink(4.0, 0.9))])
        self.assertTrue(run.drowsy)
        self.assertTrue(any("PERCLOS" in " ".join(r.reasons) for r in run.results))

    def test_driver_out_of_view_for_a_long_time(self):
        run = drive([seg(3), seg(10.0, face=False)])
        self.assertTrue(run.drowsy)
        self.assertGreaterEqual(len(run.beeps), 1)

    def test_frequent_yawns_beep_from_the_third(self):
        run = drive([seg(4), seg(2.5, mar=0.8), seg(10), seg(2.5, mar=0.8), seg(10), seg(2.5, mar=0.8), seg(5)])
        self.assertEqual(len(run.yawn_beeps), 1)
        self.assertEqual(run.results[-1].yawn_count, 3)
        self.assertTrue(run.caution)

    def test_head_nod_with_closed_eyes_still_caught(self):
        run = drive([seg(3), seg(3.0, ear=0.05, head_pitch=33.0)])
        self.assertTrue(run.drowsy)

    def test_cnn_can_be_enabled_and_needs_sustained_high_score(self):
        cfg = replace(RuleConfig(), cnn_affects_state=True)
        self.assertTrue(drive([seg(10)], cfg=cfg, cnn=0.97).caution)
        self.assertFalse(drive([seg(10)], cfg=cfg, cnn=0.60).caution)


# ----------------------------------------------------------- part 3: real clips
def load_clip(name):
    import pandas as pd
    df = pd.read_csv(CSV_PATH)
    df["face_detected"] = df["face_detected"].astype(str).str.lower().eq("true")
    g = df[df.source_clip == name].sort_values("frame")
    frames = []
    for _, row in g.iterrows():
        frames.append({k: row[k] for k in ("ear", "mar", "head_pitch", "head_yaw", "head_roll")}
                      if row.face_detected else None)
    return frames


def replay(clip_frames, calib_frames):
    """Calibrate on the first frames of normal.mp4, then replay a clip. Time = 30 fps."""
    mon, gate = DrowsinessMonitor(), AlarmWindow(3.0)
    results, beeps = [], []
    t = 1000.0
    for feats in calib_frames + clip_frames:
        res = mon.update(t, feats)
        results.append(res)
        if res.calibrated and gate.update(t, res.rank):
            beeps.append(t)
        t += 1.0 / FPS
    return Run(results, beeps, [])


@unittest.skipUnless(CSV_PATH.is_file(), f"{CSV_PATH} not found")
class TestRecordedClips(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        normal = load_clip("normal.mp4")
        cls.calib = normal[:200]
        cls.normal_rest = normal[200:]
        cls.clip = {n: load_clip(n + ".mp4") for n in
                    ("eyes_closed", "phone_glance", "yawn", "head_tilt_left", "head_tilt_right")}

    def test_normal_clip_has_no_warning_at_all(self):
        run = replay(self.normal_rest, self.calib)
        self.assertEqual(run.states(), {"ALERT"})
        self.assertEqual(run.total_beeps(), 0)

    def test_phone_glance_clip_gives_no_drowsy_alarm(self):
        run = replay(self.clip["phone_glance"], self.calib)
        self.assertFalse(run.drowsy)
        self.assertEqual(run.total_beeps(), 0)

    def test_eyes_closed_clip_is_detected(self):
        run = replay(self.clip["eyes_closed"], self.calib)
        self.assertTrue(run.drowsy)
        self.assertGreaterEqual(len(run.beeps), 3)

    def test_yawn_clip_is_flagged_as_yawn_without_alarm(self):
        run = replay(self.clip["yawn"], self.calib)
        self.assertTrue(run.yawn_seen)
        self.assertFalse(run.drowsy)
        self.assertEqual(run.total_beeps(), 0)            # one long open mouth = one yawn

    def test_head_tilt_clips_give_no_drowsy_alarm(self):
        for name in ("head_tilt_left", "head_tilt_right"):
            run = replay(self.clip[name], self.calib)
            self.assertFalse(run.drowsy, name)
            self.assertEqual(run.total_beeps(), 0, name)


if __name__ == "__main__":
    unittest.main()