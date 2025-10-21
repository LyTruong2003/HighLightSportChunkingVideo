# dhash_processor.py
import cv2
import numpy as np

class HashProcessor:
    """
    Dual dHash (horizontal + vertical) with optional ROI crop and CLAHE, identical to your pipeline.
    """
    def __init__(self, hash_size=16, crop_ratio=0.9, crop_right_frac=0.0):
        self.hash_size = int(hash_size)
        self.crop_ratio = float(crop_ratio)
        self.crop_right_frac = float(crop_right_frac)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def extract_roi_gray(self, frame, bbox, pad=10):
        if bbox is None:
            return None
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad); y2 = min(h, y2 + pad)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return None

        # optional center crop
        if self.crop_ratio < 1.0:
            rh, rw = roi.shape[:2]
            nh, nw = int(rh * self.crop_ratio), int(rw * self.crop_ratio)
            sy = (rh - nh) // 2; sx = (rw - nw) // 2
            roi = roi[sy:sy + nh, sx:sx + nw]

        # optional right-side crop
        if self.crop_right_frac > 0:
            rh, rw = roi.shape[:2]
            sx = int(rw * (1 - self.crop_right_frac))
            roi = roi[:, sx:]

        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        g = self.clahe.apply(g)
        return g

    def compute_dual_dhash(self, roi_gray):
        if roi_gray is None or roi_gray.size == 0:
            return None

        H = self.hash_size

        # Horizontal diff
        r = cv2.resize(roi_gray, (H + 1, H))
        diff_h = r[:, 1:] > r[:, :-1]
        dh_h = 0
        for i in range(H):
            row = diff_h[i]
            for j in range(H):
                if row[j]:
                    dh_h |= (1 << (i * H + j))

        # Vertical diff
        r = cv2.resize(roi_gray, (H, H + 1))
        diff_v = r[1:, :] > r[:-1, :]
        dh_v = 0
        for i in range(H):
            col = diff_v[i]
            for j in range(H):
                if col[j]:
                    dh_v |= (1 << (i * H + j))

        return {"dhash_h": dh_h, "dhash_v": dh_v}

    @staticmethod
    def hamming(a: int, b: int) -> int:
        return (a ^ b).bit_count()

    def compare(self, h1, h2):
        if h1 is None or h2 is None:
            return {"max_distance": float("inf"), "h_dist": float("inf"), "v_dist": float("inf")}
        hd = self.hamming(h1["dhash_h"], h2["dhash_h"])
        vd = self.hamming(h1["dhash_v"], h2["dhash_v"])
        return {"max_distance": max(hd, vd), "h_dist": hd, "v_dist": vd}
