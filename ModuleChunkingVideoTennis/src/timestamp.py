# timestamp.py
import time
import json
from datetime import datetime, timezone

def now_str() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")

def fmt_timecode(sec: float) -> str:
    if sec < 0:
        sec = 0.0
    ms = int(round((sec - int(sec)) * 1000))
    s = int(sec) % 60
    m = (int(sec) // 60) % 60
    h = int(sec) // 3600
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

class Timebase:
    """
    Fixed-FPS timebase (derived from yt_dlp). Same API as your inline class.
    """
    def __init__(self, fps_fixed: float, sync_every_fr: int = 150):
        self.fps_fixed = float(fps_fixed if fps_fixed and fps_fixed > 0 else 25.0)
        self.sync_every_fr = max(1, int(sync_every_fr))
        self.start_wall = None
        self.start_epoch_utc = None
        self.start_frame = 1
        self._sync_points = []

    def start(self):
        now = time.time()
        self.start_wall = now
        self.start_epoch_utc = now

    def update(self, fidx: int):
        if (fidx % self.sync_every_fr) == 0:
            now = time.time()
            self._sync_points.append({
                "frame_idx": fidx,
                "utc_iso": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
                "fps_used": float(self.fps_current())
            })

    def fps_current(self) -> float:
        return float(self.fps_fixed)

    def frames_from_sec(self, sec: float) -> int:
        return int(round(max(0.0, float(sec)) * self.fps_current()))

    def sec_from_frames(self, n_frames: int) -> float:
        fps = self.fps_current()
        return float(n_frames) / fps if fps > 0 else 0.0

    def fidx_to_rel_sec(self, fidx: int) -> float:
        return self.sec_from_frames(fidx - self.start_frame)

    def fidx_to_timecode(self, fidx: int) -> str:
        return fmt_timecode(self.fidx_to_rel_sec(fidx))

    def fidx_to_utc_iso(self, fidx: int) -> str:
        rel = self.fidx_to_rel_sec(fidx)
        epoch = self.start_epoch_utc + rel
        return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()

    def export_syncpoints(self, path: str):
        if not self._sync_points:
            return
        with open(path, "w") as f:
            for sp in self._sync_points:
                f.write(json.dumps(sp) + "\n")
