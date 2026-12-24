"""Uniform rainfall forcing for a simulation event."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RainfallEvent:
    """Constant rainfall intensity applied for a finite duration."""

    intensity_mm_per_hour: float
    duration_s: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.intensity_mm_per_hour):
            raise ValueError("Rainfall intensity must be finite.")
        if not math.isfinite(self.duration_s):
            raise ValueError("Rainfall duration must be finite.")
        if self.intensity_mm_per_hour < 0:
            raise ValueError("Rainfall intensity cannot be negative.")
        if self.duration_s < 0:
            raise ValueError("Rainfall duration cannot be negative.")

    @property
    def intensity_m_per_s(self) -> float:
        """Return rainfall intensity as metres of water per second."""
        return self.intensity_mm_per_hour / 1000.0 / 3600.0

    @property
    def total_rainfall_depth_m(self) -> float:
        """Return the event's total rainfall depth in metres."""
        return self.intensity_m_per_s * self.duration_s

    def intensity_at(self, time_s: float) -> float:
        """Return intensity at time ``time_s`` from the event start."""
        if time_s < 0 or not math.isfinite(time_s):
            raise ValueError("time_s must be finite and non-negative.")
        return self.intensity_m_per_s if time_s < self.duration_s else 0.0
