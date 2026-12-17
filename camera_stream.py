"""
User story: Real-Time Computer Vision & Model Inference Link  -  the CAMERA side.

A plain cv2.VideoCapture keeps a small queue of old frames. If the model/landmark step is
slower than the camera, the program ends up analysing frames that are already half a second
old. LatestFrameReader fixes that: a background thread reads the camera continuously and
keeps ONLY the newest frame, so every analysis step works on the live picture. Frames the
pipeline was too slow to use are simply skipped (and counted in .dropped_frames).

It looks like a cv2.VideoCapture (isOpened / set / read / release), so it is a drop-in:

    camera = cv2.VideoCapture(0)
    camera = LatestFrameReader(camera).start()
    ok, frame = camera.read()          # waits for a frame newer than the last one returned
    ...
    camera.release()
"""
import threading
import time


class LatestFrameReader:
    def __init__(self, capture, read_timeout=1.0):
        self._cap = capture
        self._timeout = read_timeout
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0                 # frames captured so far
        self._delivered = 0           # frames handed to the pipeline
        self._last_seen = 0
        self._stop = threading.Event()
        self._thread = None
        self.failed_reads = 0

    # ------------------------------------------------------------- lifecycle
    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="camera-reader", daemon=True)
            self._thread.start()
        return self

    def _loop(self):
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self.failed_reads += 1
                time.sleep(0.02)
                continue
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def release(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._cap.release()

    # ----------------------------------------------------- VideoCapture-like
    def isOpened(self):
        return self._cap.isOpened()

    def set(self, *args):
        return self._cap.set(*args)

    def read(self):
        """(True, newest_frame) once a frame newer than the previous one is available,
        otherwise (False, None) after the timeout."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._last_seen, timeout=self._timeout):
                return False, None
            self._last_seen = self._seq
            self._delivered += 1
            return True, self._frame

    # ------------------------------------------------------------- statistics
    @property
    def dropped_frames(self):
        """Frames captured but never used because the pipeline was busy."""
        with self._cond:
            return self._seq - self._delivered