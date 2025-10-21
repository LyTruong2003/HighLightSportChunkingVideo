import os
from pathlib import Path
import cv2
import numpy as np
from math import atan2, pi
from scipy.spatial import distance
from sympy import Line
import sympy


def _ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)


def line_intersection(line1, line2):
    """
    Tính giao điểm (x, y) của 2 đường (x1,y1,x2,y2) theo 'đường thẳng vô hạn' của Sympy.
    Trả về tuple (x, y) dạng float, hoặc None nếu không có giao điểm.
    """
    l1 = Line((line1[0], line1[1]), (line1[2], line1[3]))
    l2 = Line((line2[0], line2[1]), (line2[2], line2[3]))
    inter = l1.intersection(l2)
    if inter and isinstance(inter[0], sympy.geometry.point.Point2D):
        x, y = inter[0].coordinates  # (x, y) theo chuẩn
        return float(x), float(y)
    return None


def _standardize_lines(lines):
    """
    Chuẩn hoá output của HoughLinesP về dạng ndarray shape (N, 4), mỗi dòng là (x1, y1, x2, y2).
    """
    if lines is None:
        return np.empty((0, 4), dtype=np.int32)
    lines = np.asarray(lines)
    lines = lines.reshape(-1, 4)
    return lines.astype(np.int32)


def detect_lines_with_houghlines(image, debug_prefix=None):
    """
    Phát hiện line bằng Canny + HoughLinesP. Trả về ndarray (N, 4).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # edges = cv2.Canny(gray, threshold1=100, threshold2=200, apertureSize=3)

    # Sử dụng threshold để phát hiện biên
    edges = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)[1]

    # Dilate/Erode để làm rõ biên
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=3)
    edges = cv2.erode(edges, kernel, iterations=2)

    if debug_prefix is not None:
        _ensure_dir(Path(debug_prefix).parent.as_posix())
        cv2.imwrite(f"{debug_prefix}_edges.png", edges)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=30,
        minLineLength=10,
        maxLineGap=30
    )
    return _standardize_lines(lines)


def merge_lines(lines, endpoint_dist_thresh=20):
    """
    Gộp các đoạn thẳng có 2 đầu mút gần nhau.
    Input/Output: list/ndarray các dòng (x1,y1,x2,y2).
    """
    if isinstance(lines, np.ndarray):
        lines = lines.tolist()

    lines = sorted(lines, key=lambda item: item[0])
    mask = [True] * len(lines)
    new_lines = []

    for i, line in enumerate(lines):
        if not mask[i]:
            continue
        x1, y1, x2, y2 = line
        for j, s_line in enumerate(lines[i + 1:], start=i + 1):
            if not mask[j]:
                continue
            x3, y3, x4, y4 = s_line
            dist1 = distance.euclidean((x1, y1), (x3, y3))
            dist2 = distance.euclidean((x2, y2), (x4, y4))
            if dist1 < endpoint_dist_thresh and dist2 < endpoint_dist_thresh:
                # Gộp bằng trung bình toạ độ
                x1 = int((x1 + x3) / 2)
                y1 = int((y1 + y3) / 2)
                x2 = int((x2 + x4) / 2)
                y2 = int((y2 + y4) / 2)
                mask[j] = False
        new_lines.append([x1, y1, x2, y2])

    return np.asarray(new_lines, dtype=np.int32)


def _line_angle_deg(line):
    x1, y1, x2, y2 = line
    dx, dy = (x2 - x1), (y2 - y1)
    ang = atan2(dy, dx)  # rad
    # Chuẩn hoá về [0, pi)
    if ang < 0:
        ang += pi
    return ang * 180.0 / pi


def _pick_best_pair_for_corner(lines):
    """
    Nếu có >= 2 line, chọn cặp có độ chênh góc lớn nhất (xấp xỉ vuông góc).
    Trả về 2 dòng (x1,y1,x2,y2) hoặc None nếu không đủ.
    """
    if len(lines) < 2:
        return None
    best = None
    best_diff = -1.0
    for i in range(len(lines)):
        ai = _line_angle_deg(lines[i])
        for j in range(i + 1, len(lines)):
            aj = _line_angle_deg(lines[j])
            diff = abs(ai - aj)
            diff = min(diff, 180 - diff)  # chênh lệch góc trong [0, 90]
            if diff > best_diff and diff > 30:
                best_diff = diff
                best = (lines[i], lines[j])
    return best


def refine_kps(img, x_ct, y_ct, index, crop_size=20, debug_root="C:\\Users\\Admin\\Downloads\\Badminton\\A_TennisCourtDetectionOffical\\outputs\\log_refine"):
    """
    Refine toạ độ điểm góc (x_ct, y_ct) bằng giao điểm 2 đường thẳng trong ảnh crop.
    - img: BGR image (H, W, 3)
    - (x_ct, y_ct): toạ độ theo chuẩn OpenCV (x: cột, y: hàng)
    - crop_size: bán kính crop quanh (x_ct, y_ct)
    - debug_root: thư mục gốc để lưu ảnh debug (tuỳ chọn)

    Trả về: (refined_x, refined_y) theo cùng chuẩn với đầu vào.
    """
    refined_x_ct, refined_y_ct = int(x_ct), int(y_ct)

    h, w = img.shape[:2]

    # Lưu ý: slicing theo ảnh là [y1:y2, x1:x2]
    x_min = max(0, int(x_ct) - crop_size)
    x_max = min(w, int(x_ct) + crop_size)
    y_min = max(0, int(y_ct) - crop_size)
    y_max = min(h, int(y_ct) + crop_size)

    if x_min >= x_max or y_min >= y_max:
        return refined_x_ct, refined_y_ct

    img_crop = img[y_min:y_max, x_min:x_max]

    # Đường dẫn debug
    dbg_prefix = None
    if debug_root is not None:
        crop_dir = Path(debug_root) / "refine_crop"
        line_dir = Path(debug_root) / "refine_crop_line"
        canny_dir = Path(debug_root) / "refine_crop_canny"
        for d in (crop_dir, line_dir, canny_dir):
            _ensure_dir(d.as_posix())
        crop_path = crop_dir / f"cropped_image_{index+1}.png"
        cv2.imwrite(crop_path.as_posix(), img_crop)
        dbg_prefix = (canny_dir / f"edges_{index+1}").as_posix()

    lines = detect_lines_with_houghlines(img_crop, debug_prefix=dbg_prefix)

    if len(lines) >= 1:
        # lines = merge_lines(lines)

        if debug_root is not None and len(lines) > 0:
            image_crop_copy = img_crop.copy()
            for (x1, y1, x2, y2) in lines:
                cv2.line(image_crop_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            merged_path = Path(debug_root) / "refine_crop_line" / f"merged_lines_{index+1}.png"
            cv2.imwrite(merged_path.as_posix(), image_crop_copy)

        # Lấy đúng 2 line: dùng cặp chênh góc lớn nhất
        pair = _pick_best_pair_for_corner(lines)
        if pair is not None:
            l1, l2 = pair
            inter = line_intersection(l1, l2)
            if inter is not None:
                ix, iy = int(round(inter[0])), int(round(inter[1]))  # (x, y)
                # Kiểm tra giao điểm nằm trong ảnh crop
                if 0 <= ix < img_crop.shape[1] and 0 <= iy < img_crop.shape[0]:
                    refined_x_ct = x_min + ix
                    refined_y_ct = y_min + iy

    # Kiểm tra khoảng cách giữa refined và original, nếu khoảng cách lớn hơn crop_size thì không cập nhật
    if abs(refined_x_ct - x_ct) > crop_size or abs(refined_y_ct - y_ct) > crop_size:
        return int(x_ct), int(y_ct)

    return refined_x_ct, refined_y_ct
