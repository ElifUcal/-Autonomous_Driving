from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class ROI:
    x1: int
    y1: int
    x2: int
    y2: int

    def clamp(self, w: int, h: int) -> "ROI":
        x1 = max(0, min(self.x1, w - 1))
        y1 = max(0, min(self.y1, h - 1))
        x2 = max(0, min(self.x2, w))
        y2 = max(0, min(self.y2, h))
        if x2 <= x1:
            x2 = min(w, x1 + 1)
        if y2 <= y1:
            y2 = min(h, y1 + 1)
        return ROI(x1=x1, y1=y1, x2=x2, y2=y2)

    def as_slice(self):
        return slice(self.y1, self.y2), slice(self.x1, self.x2)


def roi_from_ratios(w: int, h: int, box: Tuple[float, float, float, float]) -> ROI:
    rx1, ry1, rx2, ry2 = box
    return ROI(
        x1=int(rx1 * w),
        y1=int(ry1 * h),
        x2=int(rx2 * w),
        y2=int(ry2 * h),
    ).clamp(w, h)


def make_pyramid_rois(w: int, h: int, base: ROI, scales: List[float]) -> List[ROI]:
    """
    Multi-scale ROI pyramid centered around base ROI center.
    scales are multipliers (e.g., [1.0, 1.3, 1.6]).
    """
    cx = (base.x1 + base.x2) / 2.0
    cy = (base.y1 + base.y2) / 2.0
    bw = base.x2 - base.x1
    bh = base.y2 - base.y1

    rois: List[ROI] = []
    for s in scales:
        nw = int(bw * s)
        nh = int(bh * s)
        r = ROI(
            x1=int(cx - nw / 2),
            y1=int(cy - nh / 2),
            x2=int(cx + nw / 2),
            y2=int(cy + nh / 2),
        ).clamp(w, h)
        rois.append(r)
    return rois


