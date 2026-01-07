from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from src.ocr.digits_knn import DigitKNN
from src.tracking.iou_tracker import IOUTracker
from src.utils.roi import roi_from_ratios

try:
    import torch
except Exception:
    torch = None


@dataclass
class SignResult:
    speed_limit: Optional[int] = None
    speed_limit_str: str = "Unknown"
    stop_sign: bool = False
    bbox_speed: Optional[Tuple[float, float, float, float]] = None
    bbox_stop: Optional[Tuple[float, float, float, float]] = None


class SignDetectorV2:
    """
    Signs v2:
    - Stop sign: YOLO COCO class 11 (works out-of-the-box)
    - Speed limit: heuristic circular red-ring proposal + lightweight OCR (DigitKNN)
      (This is a best-effort baseline without custom traffic-sign weights.)
    - Hysteresis: keep last speed limit for N frames (never show None on HUD)
    """

    COCO_STOP_SIGN = 11

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        c = cfg.get("signs", {})
        self.model = YOLO(c.get("model", "yolov8n.pt"))
        self.imgsz = int(c.get("imgsz", 640))
        self.conf = float(c.get("conf", 0.4))
        self.iou = float(c.get("iou", 0.45))
        self.infer_every = int(c.get("infer_every", 3))

        self.device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        self.half = bool(self.device == "cuda")

        self.ocr = DigitKNN()

        # keep last speed limit
        self.last_speed = None
        self.last_speed_ttl = 0
        self.speed_hold_frames = 60  # ~2s @30fps

        self.frame_idx = 0
        self.stop_tracker = IOUTracker(hold_frames=10, iou_match=0.25)
        self.speed_tracker = IOUTracker(hold_frames=15, iou_match=0.2)

    def process(self, frame: np.ndarray) -> SignResult:
        self.frame_idx += 1
        h, w = frame.shape[:2]

        out = SignResult()

        # 1) Stop sign (YOLO every N frames, carry via tracker)
        stop_det = []
        if self.infer_every <= 1 or (self.frame_idx % self.infer_every == 0):
            results = self.model.predict(
                source=frame,
                conf=self.conf,
                iou=self.iou,
                imgsz=self.imgsz,
                device=self.device,
                half=self.half,
                verbose=False,
                classes=[self.COCO_STOP_SIGN],
            )
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                    conf = float(boxes.conf[i].cpu().numpy())
                    stop_det.append({"bbox": (float(x1), float(y1), float(x2), float(y2)), "confidence": conf, "state": "STOP"})

        t = self.stop_tracker.update(stop_det)
        if t is not None:
            out.stop_sign = True
            out.bbox_stop = t.bbox

        # 2) Speed limit heuristic proposal (side regions)
        # road-side signs are often on left/right upper-middle
        left_roi = roi_from_ratios(w, h, (0.00, 0.10, 0.35, 0.60))
        right_roi = roi_from_ratios(w, h, (0.65, 0.10, 1.00, 0.60))

        cand = self._find_speed_limit_candidate(frame, left_roi) or self._find_speed_limit_candidate(frame, right_roi)
        if cand is not None:
            bb, crop = cand
            num = self.ocr.read_number(crop)
            if num is not None:
                self.last_speed = self._snap_speed(num)
                self.last_speed_ttl = self.speed_hold_frames
                out.bbox_speed = bb
                self.speed_tracker.update([{"bbox": bb, "confidence": 0.9, "state": str(self.last_speed)}])

        # tracking hold (if no new candidate)
        if out.bbox_speed is None:
            tt = self.speed_tracker.update([])
            if tt is not None:
                out.bbox_speed = tt.bbox

        if self.last_speed_ttl > 0:
            self.last_speed_ttl -= 1

        if self.last_speed is not None and self.last_speed_ttl > 0:
            out.speed_limit = int(self.last_speed)
            out.speed_limit_str = f\"{self.last_speed} km/h\"
        else:
            out.speed_limit = None
            out.speed_limit_str = \"Unknown\"

        return out

    def _snap_speed(self, value: int) -> int:
        # snap to common limits
        common = [20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130]
        return min(common, key=lambda x: abs(x - value))

    def _find_speed_limit_candidate(self, frame: np.ndarray, roi) -> Optional[Tuple[Tuple[float, float, float, float], np.ndarray]]:
        ys, xs = roi.as_slice()
        img = frame[ys, xs]
        if img.size == 0:
            return None

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # red ring mask
        m1 = cv2.inRange(hsv, (0, 90, 90), (10, 255, 255))
        m2 = cv2.inRange(hsv, (170, 90, 90), (180, 255, 255))
        mask = cv2.bitwise_or(m1, m2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None

        # find best circular-ish contour
        best = None
        best_score = 0.0
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 300:
                continue
            peri = cv2.arcLength(c, True)
            if peri <= 0:
                continue
            circularity = 4 * np.pi * area / (peri * peri)
            if circularity < 0.45:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if h <= 0 or w <= 0:
                continue
            ar = w / float(h)
            if ar < 0.7 or ar > 1.3:
                continue
            score = circularity * area
            if score > best_score:
                best_score = score
                best = (x, y, w, h)

        if best is None:
            return None

        x, y, bw, bh = best
        # map to full frame
        x1 = float(x + roi.x1)
        y1 = float(y + roi.y1)
        x2 = float(x + bw + roi.x1)
        y2 = float(y + bh + roi.y1)

        # crop inside ring (shrink box)
        pad = int(0.18 * bw)
        x0 = max(0, int(x + pad))
        y0 = max(0, int(y + pad))
        x1c = min(img.shape[1], int(x + bw - pad))
        y1c = min(img.shape[0], int(y + bh - pad))
        crop = img[y0:y1c, x0:x1c]
        if crop.size == 0:
            return None

        return (x1, y1, x2, y2), crop


