"""
Drowsiness decision rules, with protection against FALSE ALARMS.

This module has no camera, model or display code, so every rule can be unit-tested with
synthetic data and with the real recorded clips (tests/test_false_alarms.py).

Why the old rules gave false alarms, and what changed
  1. "Eyes closed" threshold was 72% of your open-eye EAR. Looking down at the dashboard or
     phone pushes EAR below that for seconds (96% of the phone-glance frames!).
     NOW: 35% of your open-eye EAR for 1.0 s. Real closed eyes (EAR ~0.06) still trigger it
     every time; looking down (EAR ~0.12) does not.
  2. Bad landmark readings (EAR of 3.0 or 14 when the head is tilted) counted as eye states.
     NOW: impossible values are rejected, EAR/MAR are median-smoothed, and a short glitch
     (<0.3 s) is bridged instead of resetting everything.
  3. Turning the head (mirror, shoulder check) breaks the landmarks.
     NOW: if yaw/roll differ from your calibrated pose by more than 15 degrees, eye and yawn
     checks pause. Looking away for 4 s or more gives a CAUTION, never a drowsy alarm.
  4. Talking, laughing and singing opened the mouth like a yawn.
     NOW: hysteresis (open at 0.50, closed below 0.40), 1.5 s of continuous opening, and
     repeated opening/closing within 4 s is classified as talking and ignored.
  5. One yawn beeped. NOW a yawn shows a banner and CAUTION; it only beeps from the 3rd yawn
     within 10 minutes.
  6. PERCLOS counted looking-down and glitch frames. NOW only reliable, deeply closed frames count.
  7. A brief face dropout (tunnel, glare, mirror check) raised the alarm after 3 s.
     NOW: CAUTION after 3 s, DROWSY only after 8 s.
  8. The CNN (trained on 7 short clips of one person) raised CAUTION on any unusual pose.
     NOW it is shown for information and only affects the state if cnn_affects_state=True,
     and then only for a score >= 0.85 held for 3 s.
  9. A bad calibration (eyes closed, or moving) silently produced bad thresholds.
     NOW calibration is validated and repeated until it is good.
 10. Beeps follow one decision per window of frames (AlarmWindow), 3 s apart (SRS FR-11).
"""
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class RuleConfig:
    # calibration (driver looks at the road with eyes open)
    calib_seconds: float = 5.0
    calib_min_samples: int = 60
    calib_min_open_ear: float = 0.18      # below this the eyes were not open during calibration
    calib_max_ear_std: float = 0.08
    # eye closure
    ear_closed_ratio: float = 0.35        # closed if EAR < 35 % of the calibrated open-eye EAR
    ear_clamp: tuple = (0.07, 0.16)
    default_ear_closed: float = 0.10
    ear_valid: tuple = (0.02, 0.50)       # outside this the landmarks failed
    mar_valid_max: float = 1.5
    ear_smooth: int = 3                   # median over this many reliable frames
    mar_smooth: int = 5
    eye_closed_seconds: float = 1.0       # sustained closure = microsleep
    glitch_tolerance: float = 0.3         # unreliable gaps shorter than this are bridged
    # PERCLOS (share of time eyes DEEPLY closed, last 60 s). Stricter than the 1 s rule so that
    # repeatedly looking down (EAR about 0.12) is not counted as closed eyes (EAR about 0.06).
    perclos_ratio: float = 0.25
    perclos_clamp: tuple = (0.05, 0.12)
    perclos_window: float = 60.0
    perclos_min_coverage: float = 20.0
    perclos_caution: float = 0.12
    perclos_drowsy: float = 0.20
    # yawning
    mar_open: float = 0.50
    mar_close: float = 0.40
    yawn_seconds: float = 1.5
    talking_events: int = 3               # this many mouth openings ...
    talking_window: float = 4.0           # ... within this many seconds = talking, not a yawn
    yawn_min_gap: float = 6.0             # one long open mouth is one yawn, not several
    yawn_window: float = 600.0
    yawns_for_caution: int = 3
    yawn_beep_min_count: int = 3          # beep for a yawn only from the Nth yawn in the window
    # head and face
    head_limit_deg: float = 15.0
    look_away_caution_seconds: float = 4.0
    no_face_caution_seconds: float = 3.0
    no_face_drowsy_seconds: float = 8.0
    # CNN
    cnn_affects_state: bool = False
    cnn_threshold: float = 0.85
    cnn_sustain_seconds: float = 3.0


@dataclass
class Result:
    state: str = "ALERT"                  # ALERT / CAUTION / DROWSY
    reasons: List[str] = field(default_factory=list)
    calibrated: bool = False
    calib_left: float = 0.0
    calib_message: Optional[str] = None
    ear: float = 0.0                      # smoothed
    mar: float = 0.0
    ear_threshold: float = 0.0
    closed_for: float = 0.0
    mouth_open_for: float = 0.0
    eye_warning: bool = False
    yawn_active: bool = False
    new_yawn: bool = False
    yawn_count: int = 0
    perclos: float = 0.0
    perclos_ready: bool = False
    paused: bool = False
    pause_reason: Optional[str] = None
    face_lost_for: float = 0.0
    cnn_sustained: bool = False

    @property
    def rank(self):
        return {"ALERT": 0, "CAUTION": 1, "DROWSY": 2}[self.state]


class DrowsinessMonitor:
    def __init__(self, config: Optional[RuleConfig] = None):
        self.cfg = config or RuleConfig()
        self.reset_calibration()
        self.yawn_times = deque()

    # ------------------------------------------------------------ calibration
    def reset_calibration(self):
        self.calibrated = False
        self.ear_thr = self.cfg.default_ear_closed
        self.perclos_thr = self.cfg.perclos_clamp[1] * 0.75
        self.base_yaw = 0.0
        self.base_roll = 0.0
        self.calib_message = None
        self._calib_start = None
        self._calib = {"ear": [], "yaw": [], "roll": []}
        self._perclos = deque()
        self._cnn_high_since = None
        self._no_face_since = None
        self._bad_since = None
        self._ear_buf = deque(maxlen=self.cfg.ear_smooth)
        self._mar_buf = deque(maxlen=self.cfg.mar_smooth)
        self._last = None
        self._clear_timers()

    def _clear_timers(self):
        self._closed_since = None
        self._mouth_open = False
        self._open_since = None
        self._yawn_counted = False
        self._open_events = deque()

    def _pause(self):
        self._last = None
        self._clear_timers()
        self._ear_buf.clear()
        self._mar_buf.clear()

    def _finish_calibration(self, now):
        c, cal = self.cfg, self._calib
        ears = np.asarray(cal["ear"])
        if len(ears) < c.calib_min_samples:
            self.calib_message = "CALIBRATION FAILED - face the camera"
        elif np.median(ears) < c.calib_min_open_ear:
            self.calib_message = "CALIBRATION FAILED - keep your eyes open"
        elif np.std(ears) > c.calib_max_ear_std:
            self.calib_message = "CALIBRATION FAILED - hold still, look ahead"
        else:
            median = float(np.median(ears))
            self.ear_thr = float(np.clip(median * c.ear_closed_ratio, *c.ear_clamp))
            self.perclos_thr = float(np.clip(median * c.perclos_ratio, *c.perclos_clamp))
            self.base_yaw = float(np.median(cal["yaw"]))
            self.base_roll = float(np.median(cal["roll"]))
            self.calibrated = True
            self.calib_message = None
            self._pause()
            return
        self._calib_start = now                       # try again
        self._calib = {"ear": [], "yaw": [], "roll": []}

    # ----------------------------------------------------------------- update
    def update(self, now, feats, cnn_score=None) -> Result:
        c = self.cfg
        r = Result(calibrated=self.calibrated, ear_threshold=self.ear_thr, calib_message=self.calib_message)
        face_lost_state = 0
        away_caution = False
        reliable = False

        if feats is None:
            if self._no_face_since is None:
                self._no_face_since = now
            r.face_lost_for = now - self._no_face_since
            if r.face_lost_for >= c.no_face_drowsy_seconds:
                face_lost_state = 2
            elif r.face_lost_for >= c.no_face_caution_seconds:
                face_lost_state = 1
            self._mark_bad(now, r, "face lost")
        else:
            self._no_face_since = None
            ear_raw = _num(feats.get("ear"))
            mar_raw = _num(feats.get("mar"))
            yaw = _num(feats.get("head_yaw"))
            roll = _num(feats.get("head_roll"))
            valid = (c.ear_valid[0] <= ear_raw <= c.ear_valid[1]) and (0.0 <= mar_raw <= c.mar_valid_max)
            head_ok = (not self.calibrated) or (abs(yaw - self.base_yaw) <= c.head_limit_deg
                                                and abs(roll - self.base_roll) <= c.head_limit_deg)
            reliable = valid and head_ok
            if not reliable:
                self._mark_bad(now, r, "head turned" if valid else "bad reading")
            else:
                self._bad_since = None

            if not self.calibrated:
                if self._calib_start is None:
                    self._calib_start = now
                if valid:
                    self._calib["ear"].append(ear_raw)
                    self._calib["yaw"].append(yaw)
                    self._calib["roll"].append(roll)
                if now - self._calib_start >= c.calib_seconds:
                    self._finish_calibration(now)
                    r.calibrated, r.ear_threshold, r.calib_message = self.calibrated, self.ear_thr, self.calib_message

            if reliable:
                self._process_reliable(now, ear_raw, mar_raw, r)
            elif self._bad_since is not None and now - self._bad_since >= c.look_away_caution_seconds:
                away_caution = True

        # a short glitch is bridged: keep showing the last reliable verdict instead of flickering
        if not reliable and not r.paused and self._last is not None and self.calibrated:
            r.eye_warning, r.closed_for, r.yawn_active, r.mouth_open_for, r.ear, r.mar = self._last

        # ---------------------------------------------------------- statistics
        while self._perclos and now - self._perclos[0][0] > c.perclos_window:
            self._perclos.popleft()
        while self.yawn_times and now - self.yawn_times[0] > c.yawn_window:
            self.yawn_times.popleft()
        r.yawn_count = len(self.yawn_times)
        if len(self._perclos) > 10:
            coverage = self._perclos[-1][0] - self._perclos[0][0]
            r.perclos_ready = coverage >= c.perclos_min_coverage
            r.perclos = sum(1 for _, closed in self._perclos if closed) / len(self._perclos)
        r.calib_left = max(0.0, c.calib_seconds - (now - self._calib_start)) if (not self.calibrated and self._calib_start) else 0.0

        # CNN: informational unless explicitly allowed to influence the state
        if cnn_score is not None and cnn_score >= c.cnn_threshold:
            self._cnn_high_since = self._cnn_high_since or now
        else:
            self._cnn_high_since = None
        r.cnn_sustained = self._cnn_high_since is not None and now - self._cnn_high_since >= c.cnn_sustain_seconds

        # ---------------------------------------------------------------- state
        if self.calibrated:
            reasons = []
            drowsy = False
            if r.eye_warning:
                drowsy = True; reasons.append("eyes closed")
            if r.perclos_ready and r.perclos >= c.perclos_drowsy:
                drowsy = True; reasons.append("high PERCLOS")
            if face_lost_state == 2:
                drowsy = True; reasons.append("driver not visible")
            if drowsy:
                r.state = "DROWSY"
            else:
                caution = False
                if r.yawn_active:
                    caution = True; reasons.append("yawning")
                if r.yawn_count >= c.yawns_for_caution:
                    caution = True; reasons.append("frequent yawns")
                if r.perclos_ready and r.perclos >= c.perclos_caution:
                    caution = True; reasons.append("elevated PERCLOS")
                if face_lost_state == 1:
                    caution = True; reasons.append("face not visible")
                if away_caution:
                    caution = True; reasons.append("looking away")
                if c.cnn_affects_state and r.cnn_sustained:
                    caution = True; reasons.append("CNN drowsy")
                if caution:
                    r.state = "CAUTION"
            r.reasons = reasons
        return r

    # ---------------------------------------------------------------- helpers
    def _mark_bad(self, now, r, reason):
        if self._bad_since is None:
            self._bad_since = now
        gap = now - self._bad_since
        if gap > self.cfg.glitch_tolerance:
            self._pause()
            r.paused = True
            r.pause_reason = reason

    def _process_reliable(self, now, ear_raw, mar_raw, r):
        c = self.cfg
        self._ear_buf.append(ear_raw)
        self._mar_buf.append(mar_raw)
        ear = float(np.median(self._ear_buf))
        mar = float(np.median(self._mar_buf))
        r.ear, r.mar = ear, mar

        # mouth / yawn (works from the first frame, also during calibration)
        if self._mouth_open:
            if mar < c.mar_close:
                self._mouth_open, self._open_since, self._yawn_counted = False, None, False
        elif mar >= c.mar_open:
            self._mouth_open, self._open_since = True, now
            self._open_events.append(now)
        while self._open_events and now - self._open_events[0] > c.talking_window:
            self._open_events.popleft()
        talking = len(self._open_events) >= c.talking_events
        if self._mouth_open:
            r.mouth_open_for = now - self._open_since
            if not talking and r.mouth_open_for >= c.yawn_seconds:
                r.yawn_active = True
                if not self._yawn_counted:
                    self._yawn_counted = True
                    if not self.yawn_times or now - self.yawn_times[-1] >= c.yawn_min_gap:
                        self.yawn_times.append(now)
                        r.new_yawn = True

        # eyes (only once calibrated)
        if self.calibrated:
            closed = ear < self.ear_thr
            self._perclos.append((now, ear < self.perclos_thr))
            if closed:
                self._closed_since = self._closed_since or now
                r.closed_for = now - self._closed_since
                r.eye_warning = r.closed_for >= c.eye_closed_seconds
            else:
                self._closed_since = None
        self._last = (r.eye_warning, r.closed_for, r.yawn_active, r.mouth_open_for, r.ear, r.mar)


class AlarmWindow:
    """One beep decision per window of frames, based on the MAXIMUM state seen in the window."""

    def __init__(self, seconds=3.0):
        self.seconds = seconds
        self._start = None
        self._max_rank = 0

    def update(self, now, rank):
        """Returns True once, at the end of a window whose worst state was DROWSY."""
        self._max_rank = max(self._max_rank, rank)
        if self._start is None:
            self._start = now
        if now - self._start >= self.seconds:
            fire = self._max_rank == 2
            self._start, self._max_rank = now, 0
            return fire
        return False


def _num(value, default=0.0):
    try:
        v = float(value)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default