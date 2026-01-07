from __future__ import annotations

from dataclasses import dataclass
from collections import Counter, deque
from typing import Deque, Dict, Optional, Tuple, List

import cv2
import numpy as np
from ultralytics import YOLO

from src.metrics.latency import LatencyMetric
from src.tracking.iou_tracker import IOUTracker
from src.utils.roi import roi_from_ratios

try:
    import torch
except Exception:
    torch = None


@dataclass
class TrafficLightResult:
    detected: bool = False
    bbox: Optional[Tuple[float, float, float, float]] = None
    conf: float = 0.0
    state_raw: str = "unknown"     # per-frame
    state: str = "unknown"         # stabilized output
    latency_frames: Optional[int] = None


class TrafficLightDetectorV2:
    """
    Traffic light v2 (professional demo):
    - Dynamic ROI: upper-middle + junction band (configurable ratios)
    - Multi-scale inference: run YOLO on ROI twice (imgsz_small/imgsz_large)
    - Recall-first thresholds (especially to not miss RED)
    - Temporal hold: IOUTracker keeps last bbox/state for N frames
    - Robust HSV state classification inside bbox (center crop)
    - Temporal stabilization: majority vote + hysteresis
    - Latency metric: first_candidate vs first_detect (frames)
    """

    COCO_TRAFFIC_LIGHT = 9

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        c = cfg.get("traffic_light", {})

        self.model = YOLO(c.get("model", "yolov8n.pt"))
        self.imgsz_small = int(c.get("imgsz_small", 960))
        self.imgsz_large = int(c.get("imgsz_large", 1280))
        self.conf = float(c.get("conf", 0.25))
        self.iou = float(c.get("iou", 0.5))
        self.infer_every = int(c.get("infer_every", 1))

        self.device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        self.half = bool(self.device == "cuda")

        roi_cfg = c.get("roi", {})
        # Default: "upper-middle + junction band"
        self.roi_focus_box = tuple(roi_cfg.get("focus_box", [0.25, 0.05, 0.75, 0.65]))

        hsv_cfg = c.get("hsv_verify", {})
        self.hsv_enabled = bool(hsv_cfg.get("enabled", True))
        self.min_coverage = float(hsv_cfg.get("min_coverage", 0.03))
        self.sat_min = int(hsv_cfg.get("sat_min", 90))
        self.val_min = int(hsv_cfg.get("val_min", 90))
        # bbox center crop ratio to focus on the lamp area, not the housing
        self.bbox_center_crop = float(hsv_cfg.get("bbox_center_crop", 0.25))  # 0.25 => trim 25% each side

        tr_cfg = c.get("tracking", {})
        self.tracking_enabled = bool(tr_cfg.get("enabled", True))
        self.tracker = IOUTracker(
            hold_frames=int(tr_cfg.get("hold_frames", 15)),
            iou_match=float(tr_cfg.get("iou_match", 0.3)),
        )

        self.state_window = int(tr_cfg.get("state_window", 7))
        self.hysteresis_frames = int(tr_cfg.get("hysteresis_frames", 2))
        self._state_hist: Deque[str] = deque(maxlen=self.state_window)
        self._stable_state: str = "unknown"
        self._pending_state: Optional[str] = None
        self._pending_count: int = 0

        self.frame_idx = 0
        self.latency = LatencyMetric()

        # cheap candidate trigger thresholds
        cand_cfg = c.get("candidate", {})
        self.cand_min_red_coverage = float(cand_cfg.get("min_red_coverage", 0.0025))

    def process(self, frame: np.ndarray) -> TrafficLightResult:
        self.frame_idx += 1
        h, w = frame.shape[:2]

        # Candidate observation: cheap red-ish blob in ROI (latency metric)
        roi = roi_from_ratios(w, h, self.roi_focus_box)
        self._observe_candidate(frame, roi)

        dets: List[dict] = []
        run_det = (self.infer_every <= 1) or (self.frame_idx % self.infer_every == 0)
        if run_det:
            dets.extend(self._infer_roi(frame, roi, self.imgsz_small))
            if self.imgsz_large != self.imgsz_small:
                dets.extend(self._infer_roi(frame, roi, self.imgsz_large))

        # Choose best detection (recall-first, but still prefer higher confidence)
        best = max(dets, key=lambda d: float(d.get("conf", 0.0)), default=None)
        if best is not None:
            self.latency.observe_detect(self.frame_idx)

        # Tracking/hold
        track = None
        if self.tracking_enabled:
            track = self.tracker.update(dets if best is not None else [])
        else:
            track = None

        if track is None and best is None:
            # no detection, no hold
            self._state_hist.append("unknown")
            stable = self._stabilize_state("unknown")
            return TrafficLightResult(
                detected=False,
                bbox=None,
                conf=0.0,
                state_raw="unknown",
                state=stable,
                latency_frames=self.latency.latency_frames(),
            )

        # bbox to use
        bb = tuple(map(float, (track.bbox if track is not None else best["bbox"])))
        conf = float(track.conf if track is not None else best.get("conf", 0.0))

        state_raw = "unknown"
        if self.hsv_enabled:
            state_raw = self._classify_state_hsv(frame, bb)

        self._state_hist.append(state_raw)
        stable = self._stabilize_state(state_raw)

        # update tracker state for continuity
        if track is not None:
            track.state = stable

        return TrafficLightResult(
            detected=True,
            bbox=bb,
            conf=conf,
            state_raw=state_raw,
            state=stable,
            latency_frames=self.latency.latency_frames(),
        )

    def _infer_roi(self, frame: np.ndarray, roi, imgsz: int) -> List[dict]:
        ys, xs = roi.as_slice()
        crop = frame[ys, xs]
        if crop.size == 0:
            return []

        results = self.model.predict(
            source=crop,
            conf=self.conf,
            iou=self.iou,
            imgsz=int(imgsz),
            device=self.device,
            half=self.half,
            verbose=False,
            classes=[self.COCO_TRAFFIC_LIGHT],
        )
        out: List[dict] = []
        if not results or results[0].boxes is None:
            return out

        boxes = results[0].boxes
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
            conf = float(boxes.conf[i].cpu().numpy())
            # map bbox to full-frame coords
            bb = (
                float(x1 + roi.x1),
                float(y1 + roi.y1),
                float(x2 + roi.x1),
                float(y2 + roi.y1),
            )
            out.append({"bbox": bb, "conf": conf})
        return out

    def _classify_state_hsv(self, frame: np.ndarray, bbox: Tuple[float, float, float, float]) -> str:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1i, y1i, x2i, y2i = int(max(0, x1)), int(max(0, y1)), int(min(w - 1, x2)), int(min(h - 1, y2))
        if x2i <= x1i or y2i <= y1i:
            return "unknown"

        roi = frame[y1i:y2i, x1i:x2i]
        if roi.size == 0:
            return "unknown"

        # center crop: focus on the lamp region (reduce housing/background influence)
        ch, cw = roi.shape[:2]
        trim = int(self.bbox_center_crop * min(ch, cw))
        x0 = max(0, trim)
        y0 = max(0, trim)
        x1c = min(cw, cw - trim)
        y1c = min(ch, ch - trim)
        roi2 = roi[y0:y1c, x0:x1c] if (x1c > x0 and y1c > y0) else roi

        hsv = cv2.cvtColor(roi2, cv2.COLOR_BGR2HSV)

        # masks (with S/V gating)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        sv_ok = (sat >= self.sat_min) & (val >= self.val_min)

        # Red: two ranges
        m_r1 = cv2.inRange(hsv, (0, self.sat_min, self.val_min), (10, 255, 255))
        m_r2 = cv2.inRange(hsv, (170, self.sat_min, self.val_min), (180, 255, 255))
        m_red = cv2.bitwise_or(m_r1, m_r2)

        # Yellow & Green
        m_yel = cv2.inRange(hsv, (18, self.sat_min, self.val_min), (35, 255, 255))
        m_grn = cv2.inRange(hsv, (40, self.sat_min, self.val_min), (85, 255, 255))

        # SV gating (extra robustness under flare)
        sv_mask = (sv_ok.astype(np.uint8) * 255)
        m_red = cv2.bitwise_and(m_red, sv_mask)
        m_yel = cv2.bitwise_and(m_yel, sv_mask)
        m_grn = cv2.bitwise_and(m_grn, sv_mask)

        area = float(roi2.shape[0] * roi2.shape[1])
        if area <= 0:
            return "unknown"

        red_cov = float(cv2.countNonZero(m_red)) / area
        yel_cov = float(cv2.countNonZero(m_yel)) / area
        grn_cov = float(cv2.countNonZero(m_grn)) / area

        # normalized score threshold
        best = max([("red", red_cov), ("yellow", yel_cov), ("green", grn_cov)], key=lambda x: x[1])
        if best[1] < self.min_coverage:
            return "unknown"
        return best[0]

    def _stabilize_state(self, state_raw: str) -> str:
        # Majority vote over last N frames
        if len(self._state_hist) == 0:
            voted = "unknown"
        else:
            counts = Counter(self._state_hist)
            voted = counts.most_common(1)[0][0]

        # Hysteresis: require K consecutive frames of a new state to switch
        if voted == self._stable_state:
            self._pending_state = None
            self._pending_count = 0
            return self._stable_state

        if self._pending_state != voted:
            self._pending_state = voted
            self._pending_count = 1
            return self._stable_state

        self._pending_count += 1
        if self._pending_count >= self.hysteresis_frames:
            self._stable_state = voted
            self._pending_state = None
            self._pending_count = 0
        return self._stable_state

    def _observe_candidate(self, frame: np.ndarray, roi) -> None:
        # Cheap "red-ish" presence in ROI: used only for latency measurement.
        ys, xs = roi.as_slice()
        crop = frame[ys, xs]
        if crop.size == 0:
            return
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, (0, 60, 60), (10, 255, 255))
        m2 = cv2.inRange(hsv, (170, 60, 60), (180, 255, 255))
        m = cv2.bitwise_or(m1, m2)
        area = float(crop.shape[0] * crop.shape[1])
        if area <= 0:
            return
        cov = float(cv2.countNonZero(m)) / area
        if cov >= self.cand_min_red_coverage:
            self.latency.observe_candidate(self.frame_idx)


