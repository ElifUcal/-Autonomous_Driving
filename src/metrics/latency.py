from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class LatencyMetric:
    """
    Measures: first_candidate_frame -> first_detect_frame difference.
    Candidate can be a cheap heuristic trigger (e.g., red blob in upper ROI),
    detect is model + verify output.
    """

    first_candidate_frame: Optional[int] = None
    first_detect_frame: Optional[int] = None

    def observe_candidate(self, frame_idx: int):
        if self.first_candidate_frame is None:
            self.first_candidate_frame = int(frame_idx)

    def observe_detect(self, frame_idx: int):
        if self.first_detect_frame is None:
            self.first_detect_frame = int(frame_idx)

    def latency_frames(self) -> Optional[int]:
        if self.first_candidate_frame is None or self.first_detect_frame is None:
            return None
        return int(self.first_detect_frame - self.first_candidate_frame)


