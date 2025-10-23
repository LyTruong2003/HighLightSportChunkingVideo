"""Utilities for running court, net, and ball detectors on the same clip.

The module exposes :class:`MultiModelPipeline` which stitches together:

* A YOLO pose model that predicts 14 keypoints on the tennis court.
* A YOLO object detector that returns the tennis net bounding box.
* A TrackNet style model (``BallTrackerNet``) that predicts ball positions.

The pipeline loads the three models once, streams the video twice – first to
obtain all ball predictions and then to render the annotated output – and
finally emits two artefacts:

1. A video with court lines, net bounding box, and ball trajectory drawn.
2. A CSV file with frame-by-frame ball positions and their relation to the net.

The code intentionally keeps the public API compact so the rule-based event
module can focus on consuming the exported CSV instead of gluing models.
"""

from __future__ import annotations

import argparse
import csv
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

try:  # Ultralytics is optional during unit tests.
    from ultralytics import YOLO
except Exception as exc:  # pragma: no cover - dependency missing on CI.
    YOLO = None  # type: ignore[assignment]
    _YOLO_IMPORT_ERROR = exc
else:
    _YOLO_IMPORT_ERROR = None

from TennisTracking.model import BallTrackerNet

# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class BallObservation:
    """TrackNet prediction for a single frame."""

    frame_index: int
    x: Optional[float]
    y: Optional[float]
    confidence: float


@dataclass
class PipelineConfig:
    """Runtime configuration for :class:`MultiModelPipeline`."""

    court_weights: str
    net_weights: str
    ball_weights: str
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    court_conf_threshold: float = 0.25
    net_conf_threshold: float = 0.25
    heatmap_conf_threshold: float = 10.0  # TrackNet heatmap threshold


# ---------------------------------------------------------------------------
# Court reference helpers
# ---------------------------------------------------------------------------


class CourtReference:
    """Store reference court geometry used for homography projection."""

    def __init__(self) -> None:
        # Coordinates follow the dataset convention (see original pipeline).
        self.baseline_top = ((286, 561), (1379, 561))
        self.baseline_bottom = ((286, 2935), (1379, 2935))
        self.net = ((286, 1748), (1379, 1748))
        self.left_court_line = ((286, 561), (286, 2935))
        self.right_court_line = ((1379, 561), (1379, 2935))
        self.left_inner_line = ((423, 561), (423, 2935))
        self.right_inner_line = ((1242, 561), (1242, 2935))
        self.middle_line = ((832, 1110), (832, 2386))
        self.top_inner_line = ((423, 1110), (1242, 1110))
        self.bottom_inner_line = ((423, 2386), (1242, 2386))

        self.key_points: List[Tuple[int, int]] = [
            *self.baseline_top,
            *self.baseline_bottom,
            *self.left_inner_line,
            *self.right_inner_line,
            *self.top_inner_line,
            *self.bottom_inner_line,
            *self.middle_line,
        ]

        self.lines: List[Tuple[Tuple[int, int], Tuple[int, int]]] = [
            self.baseline_top,
            self.baseline_bottom,
            self.left_court_line,
            self.right_court_line,
            self.left_inner_line,
            self.right_inner_line,
            self.top_inner_line,
            self.bottom_inner_line,
            self.middle_line,
            self.net,
        ]

        self.net_y = float((self.net[0][1] + self.net[1][1]) / 2)

    @property
    def reference_points(self) -> np.ndarray:
        return np.array(self.key_points, dtype=np.float32).reshape(-1, 1, 2)


class CourtProjector:
    """Compute homography and render court lines."""

    def __init__(self, court: CourtReference) -> None:
        self.court = court

    def compute_homography(
        self, detected_keypoints: Sequence[Tuple[float, float]]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if len(detected_keypoints) < len(self.court.key_points):
            return None, None
        dst = np.array(detected_keypoints[: len(self.court.key_points)], dtype=np.float32).reshape(-1, 1, 2)
        H, _ = cv2.findHomography(self.court.reference_points, dst, method=0)
        if H is None:
            return None, None
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None, None
        return H, H_inv

    def draw_court(self, frame: np.ndarray, H: np.ndarray, color: Tuple[int, int, int] = (0, 160, 255)) -> np.ndarray:
        overlay = frame.copy()
        for start, end in self.court.lines:
            pts = np.array([[start, end]], dtype=np.float32)
            warped = cv2.perspectiveTransform(pts, H)[0]
            p1 = tuple(np.round(warped[0]).astype(int))
            p2 = tuple(np.round(warped[1]).astype(int))
            cv2.line(overlay, p1, p2, color, thickness=2, lineType=cv2.LINE_AA)
        return overlay

    def project_point(self, point: Tuple[float, float], H_inv: np.ndarray) -> Optional[Tuple[float, float]]:
        pts = np.array([[point]], dtype=np.float32)
        projected = cv2.perspectiveTransform(pts, H_inv)
        if projected.size == 0:
            return None
        x, y = projected[0, 0]
        return float(x), float(y)

    def project_bbox(self, bbox: Tuple[float, float, float, float], H_inv: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
        x1, y1, x2, y2 = bbox
        pts = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float32)
        warped = cv2.perspectiveTransform(pts, H_inv)[0]
        x_coords = warped[:, 0]
        y_coords = warped[:, 1]
        return float(x_coords.min()), float(y_coords.min()), float(x_coords.max()), float(y_coords.max())


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------


def _ensure_ultralytics() -> None:
    if YOLO is None:
        raise RuntimeError("ultralytics is required: %s" % _YOLO_IMPORT_ERROR)


def load_tracknet(ball_weights: str, device: str) -> BallTrackerNet:
    model = BallTrackerNet()
    checkpoint = torch.load(ball_weights, map_location=device)
    if isinstance(checkpoint, dict):
        state_dict = (
            checkpoint.get("state_dict")
            or checkpoint.get("model_state_dict")
            or checkpoint
        )
    else:
        state_dict = checkpoint

    cleaned = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(cleaned, strict=False)
    model.to(device)
    model.eval()
    return model


def decode_heatmap(
    heatmap: np.ndarray,
    frame_size: Tuple[int, int],
    min_value: float,
) -> Tuple[Optional[float], Optional[float], float]:
    """Convert TrackNet logits to a pixel coordinate in the original frame."""

    # ``heatmap`` is shaped (360, 640) with values in [0, 255].
    max_value = float(heatmap.max())
    if max_value < min_value:
        return None, None, max_value

    y, x = np.unravel_index(int(heatmap.argmax()), heatmap.shape)
    height, width = frame_size
    scale_x = width / heatmap.shape[1]
    scale_y = height / heatmap.shape[0]
    return x * scale_x, y * scale_y, max_value


def track_ball(
    video_path: str,
    model: BallTrackerNet,
    device: str,
    min_confidence: float,
) -> List[BallObservation]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    buffer: deque[np.ndarray] = deque(maxlen=3)
    observations: List[BallObservation] = []
    frame_index = 0

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            resized = cv2.resize(frame, (640, 360))
            buffer.append(resized)

            if len(buffer) < 3:
                observations.append(BallObservation(frame_index, None, None, 0.0))
                frame_index += 1
                continue

            stacked = np.concatenate((buffer[-1], buffer[-2], buffer[-3]), axis=2)
            stacked = stacked.astype(np.float32) / 255.0
            stacked = np.transpose(stacked, (2, 0, 1))
            input_tensor = torch.from_numpy(stacked).unsqueeze(0).to(device)

            output = model(input_tensor)
            logits = output.argmax(dim=1).detach().cpu().numpy()[0]
            heatmap = logits.reshape(360, 640).astype(np.float32)
            x, y, conf = decode_heatmap(heatmap, (height, width), min_confidence)
            observations.append(BallObservation(frame_index, x, y, conf))
            frame_index += 1

    cap.release()
    return observations


# ---------------------------------------------------------------------------
# Detection utilities
# ---------------------------------------------------------------------------


def _select_best_keypoints(results: Iterable, frame_shape: Tuple[int, int, int]) -> Optional[List[Tuple[float, float]]]:
    best_score = -1.0
    best_points: Optional[List[Tuple[float, float]]] = None

    for result in results:
        keypoints = getattr(result, "keypoints", None)
        if keypoints is None or keypoints.xy is None:
            continue

        xy = keypoints.xy.cpu().numpy()
        conf = keypoints.conf.cpu().numpy() if keypoints.conf is not None else np.ones_like(xy)

        for det_idx in range(xy.shape[0]):
            if xy.shape[1] < 14:
                continue
            score = float(np.nanmean(conf[det_idx][:14]))
            if score > best_score:
                best_score = score
                best_points = [(float(x), float(y)) for x, y in xy[det_idx][:14]]

    return best_points


def _select_best_net_bbox(results: Iterable) -> Optional[Tuple[float, float, float, float, float]]:
    best_conf = -1.0
    best_bbox: Optional[Tuple[float, float, float, float, float]] = None

    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None or boxes.data is None:
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        for idx in range(xyxy.shape[0]):
            score = float(conf[idx])
            if score > best_conf:
                x1, y1, x2, y2 = xyxy[idx]
                best_conf = score
                best_bbox = (float(x1), float(y1), float(x2), float(y2), score)

    return best_bbox


def draw_net(frame: np.ndarray, bbox: Tuple[float, float, float, float, float]) -> None:
    x1, y1, x2, y2, conf = bbox
    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
    label = f"net {conf:.2f}"
    cv2.putText(frame, label, (int(x1), max(int(y1) - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)


def draw_ball(frame: np.ndarray, x: float, y: float, confidence: float) -> None:
    cv2.circle(frame, (int(round(x)), int(round(y))), 6, (0, 255, 255), -1)
    cv2.putText(frame, f"ball {confidence:.0f}", (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class MultiModelPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        _ensure_ultralytics()
        self.config = config
        self.court_model = YOLO(config.court_weights)
        self.net_model = YOLO(config.net_weights)
        self.ball_model = load_tracknet(config.ball_weights, config.device)
        self.court_reference = CourtReference()
        self.projector = CourtProjector(self.court_reference)

    def run(self, video_path: str, output_video: str, output_csv: str) -> None:
        video_path = str(video_path)
        output_video = str(output_video)
        output_csv = str(output_csv)

        Path(output_video).parent.mkdir(parents=True, exist_ok=True)
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)

        tqdm.write("Tracking tennis ball ...")
        ball_observations = track_ball(
            video_path,
            self.ball_model,
            self.config.device,
            self.config.heatmap_conf_threshold,
        )

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = cv2.VideoWriter(
            output_video,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        csv_file = open(output_csv, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            [
                "frame",
                "ball_x",
                "ball_y",
                "ball_confidence",
                "court_x",
                "court_y",
                "net_x1",
                "net_y1",
                "net_x2",
                "net_y2",
                "net_confidence",
                "distance_to_net",
                "ball_side",
            ]
        )

        last_H: Optional[np.ndarray] = None
        last_H_inv: Optional[np.ndarray] = None

        frame_index = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        iterator = tqdm(total=total_frames, desc="Rendering", unit="frame")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            observations = ball_observations[frame_index] if frame_index < len(ball_observations) else BallObservation(frame_index, None, None, 0.0)

            court_results = self.court_model.predict(
                source=frame,
                verbose=False,
                conf=self.config.court_conf_threshold,
                device=self.config.device,
            )
            keypoints = _select_best_keypoints(court_results, frame.shape)
            H, H_inv = (None, None)
            if keypoints is not None:
                H, H_inv = self.projector.compute_homography(keypoints)
                if H is not None and H_inv is not None:
                    last_H, last_H_inv = H, H_inv

            if H is None or H_inv is None:
                H, H_inv = last_H, last_H_inv

            render_frame = frame.copy()
            if H is not None:
                render_frame = self.projector.draw_court(render_frame, H)

            net_results = self.net_model.predict(
                source=frame,
                verbose=False,
                conf=self.config.net_conf_threshold,
                device=self.config.device,
            )
            net_bbox = _select_best_net_bbox(net_results)
            if net_bbox is not None:
                draw_net(render_frame, net_bbox)

            court_x: Optional[float] = None
            court_y: Optional[float] = None
            distance_to_net: Optional[float] = None
            ball_side: Optional[str] = None

            if observations.x is not None and observations.y is not None:
                draw_ball(render_frame, observations.x, observations.y, observations.confidence)
                if H_inv is not None:
                    projected = self.projector.project_point((observations.x, observations.y), H_inv)
                    if projected is not None:
                        court_x, court_y = projected
                        distance_to_net = abs(court_y - self.court_reference.net_y)
                        ball_side = "upper" if court_y < self.court_reference.net_y else "lower"

            net_conf = net_bbox[4] if net_bbox is not None else None
            csv_writer.writerow(
                [
                    frame_index,
                    observations.x if observations.x is not None else "",
                    observations.y if observations.y is not None else "",
                    observations.confidence,
                    court_x if court_x is not None else "",
                    court_y if court_y is not None else "",
                    net_bbox[0] if net_bbox is not None else "",
                    net_bbox[1] if net_bbox is not None else "",
                    net_bbox[2] if net_bbox is not None else "",
                    net_bbox[3] if net_bbox is not None else "",
                    net_conf if net_conf is not None else "",
                    distance_to_net if distance_to_net is not None else "",
                    ball_side if ball_side is not None else "",
                ]
            )

            writer.write(render_frame)
            frame_index += 1
            iterator.update(1)

        iterator.close()
        cap.release()
        writer.release()
        csv_file.close()

        tqdm.write(f"Saved annotated video to {output_video}")
        tqdm.write(f"Saved ball/net CSV to {output_csv}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge court, net and ball detectors into a single pass")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--court-weights", required=True, help="YOLO pose weights for court keypoints")
    parser.add_argument("--net-weights", required=True, help="YOLO weights for tennis net detection")
    parser.add_argument("--ball-weights", required=True, help="TrackNet checkpoint")
    parser.add_argument("--output-video", required=True, help="Annotated output video path")
    parser.add_argument("--output-csv", required=True, help="CSV log output path")
    parser.add_argument("--device", default=None, help="Override inference device (cpu/cuda)")
    parser.add_argument("--court-conf", type=float, default=0.25, help="Confidence threshold for court keypoints")
    parser.add_argument("--net-conf", type=float, default=0.25, help="Confidence threshold for net detection")
    parser.add_argument(
        "--heatmap-threshold",
        type=float,
        default=10.0,
        help="Minimum TrackNet heatmap intensity to accept a prediction",
    )
    return parser


def main(args: Optional[Sequence[str]] = None) -> None:
    parser = build_argparser()
    parsed = parser.parse_args(args=args)

    device = parsed.device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = PipelineConfig(
        court_weights=parsed.court_weights,
        net_weights=parsed.net_weights,
        ball_weights=parsed.ball_weights,
        device=device,
        court_conf_threshold=parsed.court_conf,
        net_conf_threshold=parsed.net_conf,
        heatmap_conf_threshold=parsed.heatmap_threshold,
    )

    pipeline = MultiModelPipeline(config)
    pipeline.run(parsed.video, parsed.output_video, parsed.output_csv)


if __name__ == "__main__":  # pragma: no cover
    main()
