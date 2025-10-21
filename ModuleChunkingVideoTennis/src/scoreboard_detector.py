# scoreboard_detector.py
import os
import numpy as np
from ultralytics import YOLO

class ScoreboardDetector:
    """
    YOLOv11n scoreboard detector with simple 'miss tolerance' fallback to last bbox.
    Mirrored from your inline class to keep behavior 1:1.
    """
    def __init__(self, model_path: str, conf: float = 0.85, iou: float = 0.5,
                 max_det: int = 1, miss_tol: int = 0):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YOLO model not found: {model_path}")
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.max_det = max_det
        self.miss_tol = miss_tol
        self.last_bbox = None
        self.last_seen_fidx = -10**9

    def detect(self, frame, fidx: int):
        """
        Returns (bbox, conf) where bbox = (x1,y1,x2,y2) or None.
        """
        res = self.model.predict(
            frame, conf=self.conf, iou=self.iou, max_det=self.max_det, verbose=False
        )
        bbox, conf = None, 0.0
        if len(res[0].boxes) > 0:
            b = res[0].boxes[0]
            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().astype(int)
            conf = float(b.conf[0].cpu().numpy())
            bbox = (int(x1), int(y1), int(x2), int(y2))
            self.last_bbox = bbox
            self.last_seen_fidx = fidx
        else:
            # Use last bbox within tolerance frames
            if self.miss_tol > 0 and (fidx - self.last_seen_fidx) <= self.miss_tol and self.last_bbox is not None:
                bbox = self.last_bbox
                conf = 0.5
        return bbox, conf
