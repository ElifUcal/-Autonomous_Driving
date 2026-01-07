from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class CLAHEConfig:
    enabled: bool = True
    clip_limit: float = 2.0
    tile_grid_size: Tuple[int, int] = (8, 8)


def apply_clahe_l_channel(bgr: np.ndarray, cfg: CLAHEConfig) -> np.ndarray:
    """
    CLAHE on L channel in LAB: robust against shadows / low-light.
    """
    if not cfg.enabled:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(cfg.clip_limit), tileGridSize=tuple(cfg.tile_grid_size))
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def resize_keep_aspect(bgr: np.ndarray, target_width: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    if target_width <= 0 or w == target_width:
        return bgr
    scale = target_width / float(w)
    nh = int(round(h * scale))
    return cv2.resize(bgr, (target_width, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


