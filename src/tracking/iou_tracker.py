from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


@dataclass
class Track:
    bbox: Tuple[float, float, float, float]
    ttl: int
    state: Optional[str] = None
    conf: float = 0.0


class IOUTracker:
    """
    Minimal tracker (product-friendly): if detection disappears, hold last bbox/state for N frames.
    Works well for traffic lights/signs to reduce flicker and improve \"early\" continuity.
    """

    def __init__(self, hold_frames: int = 10, iou_match: float = 0.3):
        self.hold_frames = int(hold_frames)
        self.iou_match = float(iou_match)
        self.track: Optional[Track] = None

    def update(self, dets: List[dict]) -> Optional[Track]:
        """
        dets: list of dict with keys: bbox (x1,y1,x2,y2), conf, optional state
        """
        if not dets:
            if self.track is None:
                return None
            self.track.ttl -= 1
            if self.track.ttl <= 0:
                self.track = None
            return self.track

        # pick best detection by confidence
        best = max(dets, key=lambda d: float(d.get("conf", d.get("confidence", 0.0))))
        bb = tuple(map(float, best["bbox"]))
        conf = float(best.get("conf", best.get("confidence", 0.0)))
        state = best.get("state") or best.get("traffic_light_state") or best.get("label")

        if self.track is None:
            self.track = Track(bbox=bb, ttl=self.hold_frames, state=state, conf=conf)
            return self.track

        if iou_xyxy(self.track.bbox, bb) >= self.iou_match:
            # refresh track
            self.track.bbox = bb
            self.track.ttl = self.hold_frames
            self.track.conf = conf
            if state is not None:
                self.track.state = state
            return self.track

        # if it doesn't match, start new track (traffic light might switch position)
        self.track = Track(bbox=bb, ttl=self.hold_frames, state=state, conf=conf)
        return self.track


