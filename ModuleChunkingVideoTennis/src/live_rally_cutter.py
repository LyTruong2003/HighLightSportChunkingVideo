# live_rally_cutter.py
import os
import cv2
import time
import json
import yt_dlp
import argparse
import numpy as np
import pandas as pd
from collections import deque
from datetime import datetime, timezone

# Local modules
from scoreboard_detector import ScoreboardDetector
from dhash_processor import HashProcessor
from timestamp import Timebase, now_str

# ======================
# DEFAULT CONFIG
# ======================
YOUTUBE_URL            = "https://www.twitch.tv/lyxuantruong"
YOLO_MODEL_PATH        = r"C:\Users\DELL\PycharmProjects\HighlightSport\ModuleChunkingVideoTennis\models\yolo11n_scoreboard.pt"  # YOLOv11n scoreboard
COURT_POSE_MODEL_PATH  = r"C:\Users\DELL\PycharmProjects\HighlightSport\ModuleChunkingVideoTennis\models\court_keypoints_detection_yolo11n_pose.pt"
# Detection & Hash
YOLO_CONF         = 0.85
YOLO_IOU          = 0.5
YOLO_MAX_DET      = 1
MISS_TOLERANCE    = 0

HASH_SIZE         = 16
ROI_PADDING       = 10
HASH_CROP_RATIO   = 0.9
CROP_RIGHT_FRAC   = 0.0

SMOOTH_WIN        = 7
CALIB_PCTL        = 92
FALLBACK_THRESH   = 12.0

CHANGE_PERSIST_FR = 5
REFRACTORY_SEC    = 4.0
START_AFTER_EVENT_SEC = 0.8
END_AFTER_EVENT_SEC   = 1.0
STABLE_FR_AFTER_SEC   = 2.0

ENFORCE_DURATION_LIMITS = False
MIN_RALLY_SEC           = 5.0
MAX_RALLY_SEC           = 60.0

FRAME_SKIP        = 0       # chỉ skip ở bước detect, KHÔNG skip khi ghi
REMOVE_NO_SCORE   = True
FPS_FALLBACK      = 25.0

# Pose (court) filter
POSE_CONF               = 0.90
POSE_IOU                = 0.50
POSE_MAX_DET            = 1
POSE_PERIOD_FR          = 15
MIN_COURT_KPTS          = 14
KP_CONF_THR             = 0.20
COURT_MIN_HITS_PER_RALLY= 5

# Buffer & runtime
BUFFER_SEC        = 6.0
MAX_RUNTIME_MIN   = 240
RECONNECT_SLEEP   = 2.5

# Output
OUTPUT_DIR        = "./live_outputs"
CUT_CODEC         = "mp4v"
CUT_EXT           = "mp4"

# ---------------------------------
# Small utils
# ---------------------------------
def safe_remove(path: str):
    try:
        if os.path.exists(path): os.remove(path)
    except:
        pass

def _extract_fps_from_info(info, fps_fallback=FPS_FALLBACK):
    # 1) top-level
    if 'fps' in info and info['fps']:
        try:
            return float(info['fps']), 'info.fps'
        except Exception:
            pass
    # 2) requested_formats
    req = info.get('requested_formats') or []
    vid_candidates = []
    for f in req:
        if f and f.get('vcodec') and f['vcodec'] != 'none':
            fps = f.get('fps')
            if fps:
                vid_candidates.append(float(fps))
    if vid_candidates:
        return float(sorted(vid_candidates)[-1]), 'requested_formats.fps'
    # 3) formats
    fmts = info.get('formats') or []
    fps_list = []
    for f in fmts:
        if f and f.get('vcodec') and f['vcodec'] != 'none':
            fps = f.get('fps')
            if fps:
                fps_list.append(float(fps))
    if fps_list:
        return float(sorted(fps_list)[-1]), 'formats.max_fps'
    return float(fps_fallback), 'fallback'

def get_stream_info(youtube_url: str):
    ydl_opts = {"format": "best"}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
        stream_url = info.get("url")
        fps, src = _extract_fps_from_info(info, FPS_FALLBACK)
        dbg = {
            "yt_dlp_source": src,
            "yt_dlp_title": info.get("title"),
            "yt_dlp_id": info.get("id"),
            "yt_dlp_is_live": info.get("is_live"),
            "fps_resolved": float(fps)
        }
        return stream_url, float(fps), dbg

# -------------------------
# YOLO11-pose court checker
# -------------------------
class CourtPoseChecker:
    def __init__(self, model_path, conf=0.4, iou=0.5, max_det=3,
                 min_kpts=14, kp_thr=0.2):
        self.enabled = bool(model_path) and os.path.exists(model_path)
        if self.enabled:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.conf  = conf
            self.iou   = iou
            self.max_det = max_det
            self.min_kpts = min_kpts
            self.kp_thr = kp_thr

    def present(self, frame):
        if not self.enabled:
            return False, {"enabled": False}
        res = self.model.predict(frame, conf=self.conf, iou=self.iou,
                                 max_det=self.max_det, verbose=False)
        r = res[0]
        if r.keypoints is None or len(r.keypoints) == 0:
            return False, {"enabled": True, "detections": 0}
        kps = r.keypoints
        try:
            kp_confs = kps.conf.cpu().numpy() if kps.conf is not None else None
        except Exception:
            kp_confs = None
        N = len(kps)
        ok_any = False
        best_vis = 0
        for i in range(N):
            if kp_confs is not None:
                visible = int((kp_confs[i] > self.kp_thr).sum())
            else:
                visible = self.min_kpts
            best_vis = max(best_vis, visible)
            if visible >= self.min_kpts:
                ok_any = True
                break
        return ok_any, {"enabled": True, "detections": N, "best_visible_kpts": int(best_vis)}

# -----------------------------
# LIVE Pipeline (online cutting)
# -----------------------------
class LiveRallyCutter:
    def __init__(self, youtube_url, yolo_sb_model, pose_model_path,
                 output_dir, codec, ext):
        self.youtube_url = youtube_url
        self.output_dir = output_dir
        self.rally_dir = os.path.join(output_dir, "rallies")
        self.codec = codec
        self.ext = ext

        # imported modules
        self.detector = ScoreboardDetector(
            yolo_sb_model, YOLO_CONF, YOLO_IOU, YOLO_MAX_DET, MISS_TOLERANCE
        )
        self.hasher   = HashProcessor(HASH_SIZE, HASH_CROP_RATIO, CROP_RIGHT_FRAC)
        self.pose     = CourtPoseChecker(
            pose_model_path, POSE_CONF, POSE_IOU, POSE_MAX_DET,
            MIN_COURT_KPTS, KP_CONF_THR
        )

        # runtime state
        self.cap = None
        self.timebase = None
        self.fps_fixed = None
        self.ytdlp_dbg = {}

        self.prev_hash = None
        self.smooth_q  = deque(maxlen=SMOOTH_WIN)
        self.calib_vals= deque(maxlen=2000)
        self.persist_run = 0
        self.last_event_fidx = -10**9

        self.frame_idx = 0
        self.next_start_fidx = None
        self.planned_end_fidx = None

        self.rally_id = 0
        self.writer   = None
        self.writer_path = None
        self.rally_start_fidx = None
        self.court_hits_current_rally = 0

        self.buf = deque()  # (frame, fidx, has_scoreboard)
        self.buf_max_fr = None

        self.event_log = []
        self.rally_log = []

    # --- stream/timebase
    def _open_stream(self):
        stream_url, fps_fixed, dbg = get_stream_info(self.youtube_url)
        self.ytdlp_dbg = dbg
        self.fps_fixed = float(fps_fixed)
        print(f"🔗 Stream URL fetched. Resolved FPS = {self.fps_fixed:.2f} (source: {dbg.get('yt_dlp_source')})")
        cap = cv2.VideoCapture(stream_url)
        return cap

    def _init_timebase(self):
        self.timebase = Timebase(fps_fixed=self.fps_fixed, sync_every_fr=150)
        self.timebase.start()
        self.buf_max_fr = max(10, int(round(BUFFER_SEC * self.timebase.fps_current())))

    def _reconnect(self):
        try:
            time.sleep(RECONNECT_SLEEP)
            stream_url, fps_new, dbg = get_stream_info(self.youtube_url)
            if abs(fps_new - self.fps_fixed) >= 5.0:
                print(f"ℹ️ Reconnect: yt_dlp reports FPS {fps_new:.2f}, keep session FPS {self.fps_fixed:.2f}.")
            cap = cv2.VideoCapture(stream_url)
            return cap
        except Exception as e:
            print(f"[Reconnect] Failed: {e}")
            time.sleep(RECONNECT_SLEEP)
            return None

    # --- helpers for change detection
    def _smooth_push(self, v):
        self.smooth_q.append(v)
        return float(np.mean(self.smooth_q)) if len(self.smooth_q) else float(v)

    def _current_threshold(self):
        if len(self.calib_vals) < 20:
            return FALLBACK_THRESH
        thr = np.percentile(self.calib_vals, CALIB_PCTL)
        return float(np.clip(thr, 8.0, 40.0))

    def _fps_out(self):
        return float(self.timebase.fps_current())

    # --- writer
    def _open_writer(self, frame_shape, start_fidx):
        self.rally_id += 1
        h, w = frame_shape[:2]
        fps_out = self._fps_out()
        fourcc  = cv2.VideoWriter_fourcc(*self.codec)
        fname   = f"rally_{self.rally_id:04d}_f{start_fidx:09d}_{now_str()}.{self.ext}"
        outpath = os.path.join(self.rally_dir, fname)
        safe_remove(outpath)
        wr = cv2.VideoWriter(outpath, fourcc, fps_out, (w, h))
        if not wr.isOpened():
            print("[Writer] Cannot open VideoWriter.")
            return None, None
        self.court_hits_current_rally = 0
        print(f"▶️  Start rally #{self.rally_id} @ frame {start_fidx} → {outpath} (fps_out={fps_out:.2f})")
        return wr, outpath

    def _close_writer(self, end_fidx, keep=True, reason=""):
        if self.writer is None:
            return
        self.writer.release()
        ok = True
        if self.writer_path and os.path.exists(self.writer_path):
            sz = os.path.getsize(self.writer_path)
            if sz < 2048:
                ok = False
        dur_frames = int(max(0, end_fidx - (self.rally_start_fidx or end_fidx) + 1))
        dur_sec = self.timebase.sec_from_frames(dur_frames)
        entry = {
            "rally_id": self.rally_id,
            "start_fidx": int(self.rally_start_fidx or 0),
            "end_fidx": int(end_fidx),
            "duration_frames": dur_frames,
            "duration_sec": float(dur_sec),
            "start_tc": self.timebase.fidx_to_timecode(self.rally_start_fidx or end_fidx),
            "end_tc": self.timebase.fidx_to_timecode(end_fidx),
            "start_utc": self.timebase.fidx_to_utc_iso(self.rally_start_fidx or end_fidx),
            "end_utc": self.timebase.fidx_to_utc_iso(end_fidx),
            "court_hits": int(self.court_hits_current_rally),
            "kept_by_court": bool(keep)
        }
        if ENFORCE_DURATION_LIMITS:
            if entry["duration_sec"] < MIN_RALLY_SEC:
                keep = False
            if entry["duration_sec"] > MAX_RALLY_SEC:
                pass
        self.rally_log.append(entry)

        if keep and ok:
            print(f"⏹️  Close rally #{self.rally_id} @ frame {end_fidx} (court_hits={self.court_hits_current_rally})")
        else:
            if self.writer_path:
                safe_remove(self.writer_path)
            print(f"🗑️  Drop rally #{self.rally_id} ({reason if reason else 'filtered'})")
        self.writer = None
        self.writer_path = None
        self.rally_start_fidx = None

    # --- main loop
    def run(self, max_minutes=0):
        t0 = time.time()
        self.cap = self._open_stream()
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError("Cannot open livestream (maybe blocked by environment).")

        self._init_timebase()
        print("🎬 Live processing started. Stop Kernel to end.")
        self.frame_idx = 0
        self.next_start_fidx = None
        self.planned_end_fidx = None

        os.makedirs(self.rally_dir, exist_ok=True)

        while True:
            if max_minutes > 0 and (time.time() - t0) > max_minutes * 60:
                print("⏰ Reached MAX_RUNTIME_MIN — stopping.")
                break

            ret, frame = self.cap.read()
            if not ret:
                print("⚠️ Stream read failed. Reconnecting ...")
                self.cap.release()
                self.cap = self._reconnect()
                if not self.cap or not self.cap.isOpened():
                    print("❌ Reconnect failed. Exiting.")
                    break
                continue

            self.frame_idx += 1
            if self.frame_idx == 1:
                print(f"🕒 Frame #1 UTC: {datetime.fromtimestamp(self.timebase.start_epoch_utc, tz=timezone.utc).isoformat()}")
            self.timebase.update(self.frame_idx)
            self.buf_max_fr = max(10, int(round(BUFFER_SEC * self.timebase.fps_current())))

            process_this = (FRAME_SKIP == 0) or (self.frame_idx % (FRAME_SKIP + 1) == 0)
            has_scoreboard = False

            if process_this:
                # 1) scoreboard → ROI → dHash → change detection
                bbox, sb_conf = self.detector.detect(frame, self.frame_idx)
                if bbox is not None:
                    has_scoreboard = True
                    roi_gray = self.hasher.extract_roi_gray(frame, bbox, ROI_PADDING)
                    hdata = self.hasher.compute_dual_dhash(roi_gray)

                    if hdata is not None:
                        if self.prev_hash is None:
                            cmpv = {"max_distance": 0.0}
                        else:
                            cmpv = self.hasher.compare(hdata, self.prev_hash)
                        dist_val = float(cmpv["max_distance"])
                        self.prev_hash = hdata

                        sm = self._smooth_push(dist_val)
                        self.calib_vals.append(sm)
                        thr = self._current_threshold()
                        self.persist_run = self.persist_run + 1 if sm >= thr else 0

                        refractory_fr = self.timebase.frames_from_sec(REFRACTORY_SEC)
                        if self.persist_run >= CHANGE_PERSIST_FR and (self.frame_idx - self.last_event_fidx) >= refractory_fr:
                            self.last_event_fidx = self.frame_idx
                            self.persist_run = 0
                            end_after_fr  = self.timebase.frames_from_sec(END_AFTER_EVENT_SEC)
                            start_after_fr= self.timebase.frames_from_sec(START_AFTER_EVENT_SEC)
                            self.planned_end_fidx = self.frame_idx + end_after_fr
                            self.next_start_fidx  = self.frame_idx + start_after_fr
                            self.event_log.append({
                                "event_frame": int(self.frame_idx),
                                "thr": float(thr),
                                "rel_sec": float(self.timebase.fidx_to_rel_sec(self.frame_idx)),
                                "timecode": self.timebase.fidx_to_timecode(self.frame_idx),
                                "utc_iso": self.timebase.fidx_to_utc_iso(self.frame_idx)
                            })
                            print(f"🏁 Score-change @ f{self.frame_idx} → end_current@f{self.planned_end_fidx}, next_start@f{self.next_start_fidx}")

                # 2) court presence (periodic)
                if self.pose.enabled and (self.frame_idx % POSE_PERIOD_FR == 0):
                    court_ok, detail = self.pose.present(frame)
                    if court_ok and self.writer is not None:
                        self.court_hits_current_rally += 1

                # 3) buffer (for pre-roll writing)
                self.buf.append((frame.copy(), self.frame_idx, has_scoreboard))
                while len(self.buf) > self.buf_max_fr:
                    self.buf.popleft()

            # --- writing
            if self.writer is None:
                if self.next_start_fidx is None:
                    self.next_start_fidx = 1 + self.timebase.frames_from_sec(STABLE_FR_AFTER_SEC + START_AFTER_EVENT_SEC)
                if self.frame_idx >= self.next_start_fidx:
                    self.writer, self.writer_path = self._open_writer(frame.shape, self.frame_idx)
                    self.rally_start_fidx = self.frame_idx
                    # pre-roll write from buffer but only frames >= next_start_fidx
                    for fr, fidx_buf, has_sb in list(self.buf):
                        if fidx_buf >= self.next_start_fidx:
                            if (not REMOVE_NO_SCORE) or has_sb:
                                self.writer.write(fr)
            else:
                if (not REMOVE_NO_SCORE) or has_scoreboard:
                    self.writer.write(frame)

                if self.planned_end_fidx is not None and self.frame_idx >= self.planned_end_fidx:
                    end_fidx = self.frame_idx
                    keep_by_court = (not self.pose.enabled) or (self.court_hits_current_rally >= COURT_MIN_HITS_PER_RALLY)
                    self._close_writer(end_fidx, keep=keep_by_court,
                                       reason="no_court_detected" if not keep_by_court else "")
                    self.planned_end_fidx = None

        # graceful shutdown
        if self.writer is not None:
            self._close_writer(self.frame_idx, keep=True)
        self._save_logs()

    def _save_logs(self):
        os.makedirs(self.output_dir, exist_ok=True)
        self.timebase.export_syncpoints(os.path.join(self.output_dir, "live_time_syncpoints.jsonl"))

        if len(self.event_log) > 0:
            pd.DataFrame(self.event_log).to_csv(os.path.join(self.output_dir, "live_score_events.csv"), index=False)
        if len(self.rally_log) > 0:
            pd.DataFrame(self.rally_log).to_csv(os.path.join(self.output_dir, "live_rallies.csv"), index=False)

        stats = {
            "time": now_str(),
            "FRAME_SKIP": FRAME_SKIP,
            "CALIB_PCTL": CALIB_PCTL,
            "CHANGE_PERSIST_FR": CHANGE_PERSIST_FR,
            "REFRACTORY_SEC": REFRACTORY_SEC,
            "START_AFTER_EVENT_SEC": START_AFTER_EVENT_SEC,
            "END_AFTER_EVENT_SEC": END_AFTER_EVENT_SEC,
            "REMOVE_NO_SCORE": REMOVE_NO_SCORE,
            "pose_enabled": bool(self.pose.enabled),
            "POSE_PERIOD_FR": POSE_PERIOD_FR,
            "COURT_MIN_HITS_PER_RALLY": COURT_MIN_HITS_PER_RALLY,
            "duration_limits_enabled": ENFORCE_DURATION_LIMITS,
            "MIN_RALLY_SEC": MIN_RALLY_SEC,
            "MAX_RALLY_SEC": MAX_RALLY_SEC,
            "fps_used": float(self.timebase.fps_current()),
            "yt_dlp_fps_source": self.ytdlp_dbg.get("yt_dlp_source"),
            "yt_dlp_title": self.ytdlp_dbg.get("yt_dlp_title"),
            "yt_dlp_id": self.ytdlp_dbg.get("yt_dlp_id"),
            "yt_dlp_is_live": self.ytdlp_dbg.get("yt_dlp_is_live"),
        }
        with open(os.path.join(self.output_dir, "live_run_stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
        print("💾 Saved logs + syncpoints to live_outputs/")

# ----------------------
# CLI
# ----------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Live Tennis Rally Cutter (YOLO11n + dual dHash + YOLO-Pose)"
    )
    p.add_argument("--url", default=YOUTUBE_URL, help="YouTube/Twitch URL")
    p.add_argument("--yolo", dest="yolo", default=YOLO_MODEL_PATH, help="YOLO11n scoreboard model path")
    p.add_argument("--pose", dest="pose", default=COURT_POSE_MODEL_PATH, help="YOLO-Pose tennis-court model path (optional)")
    p.add_argument("--outdir", default=OUTPUT_DIR, help="Output directory (default: ./live_outputs)")
    p.add_argument("--minutes", type=int, default=MAX_RUNTIME_MIN, help="Max runtime in minutes (0 = unlimited)")
    p.add_argument("--codec", default=CUT_CODEC, help="Video codec fourcc for clips (default: mp4v)")
    p.add_argument("--ext", default=CUT_EXT, help="Clip filename extension (default: mp4)")

    # tolerate unknown args from notebooks
    args, unknown = p.parse_known_args(argv)
    if unknown:
        print(f"⚠️  Ignoring unknown args: {unknown}")
    return args

def main(argv=None):
    args = parse_args(argv)
    print("=" * 70)
    print("🎾 LIVE TENNIS RALLY CUTTER (YouTube/Twitch → Clips)")
    print("• Fixed-FPS timebase (from yt_dlp) for precise retrieval")
    print("• YOLO11n + Dual dHash (no OCR)")
    print("• YOLO-Pose court presence filter (periodic)")
    print("• Cutting by scoreboard; filtering by court")
    print("=" * 70)

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "rallies"), exist_ok=True)

    if not os.path.exists(args.yolo):
        raise FileNotFoundError(f"YOLO model not found: {args.yolo}")
    if args.pose and not os.path.exists(args.pose):
        print(f"ℹ️  Court pose model not found → court filter disabled: {args.pose}")
        args.pose = None

    cutter = LiveRallyCutter(args.url, args.yolo, args.pose, args.outdir, args.codec, args.ext)
    cutter.run(max_minutes=args.minutes)

if __name__ == "__main__":
    main()
