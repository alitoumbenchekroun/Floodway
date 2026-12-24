"""In-app alert creation with severity-change and expiry deduplication."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import uuid

from urban_flood_twin.analysis.risk_analysis import RiskLevel


@dataclass(frozen=True)
class FloodAlert:
    alert_id: str
    location_id: str
    location_label: str
    level: RiskLevel
    reason: str
    expected_window: str
    precaution: str
    map_url: str
    created_at: datetime
    expires_at: datetime


def create_in_app_alert(
    location_id: str,
    location_label: str,
    level: RiskLevel,
    reason: str,
    expected_window: str,
    history: tuple[FloodAlert, ...],
    map_url: str = "",
    minimum_level: RiskLevel = RiskLevel.MODERATE,
    now: datetime | None = None,
    expiry: timedelta = timedelta(hours=6),
) -> FloodAlert | None:
    """Create one local alert when the monitored location enters a new level."""
    if not location_id.strip() or not location_label.strip():
        raise ValueError("Alert locations need a stable ID and display label.")
    if expiry <= timedelta(0):
        raise ValueError("Alert expiry must be positive.")
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        raise ValueError("Alert timestamp must include a timezone.")
    active_alerts = [
        alert
        for alert in history
        if alert.location_id == location_id
        and alert.expires_at > current_time
    ]
    if level < minimum_level:
        return None
    if active_alerts and max(alert.level for alert in active_alerts) >= level:
        return None
    precautions = {
        RiskLevel.MODERATE: (
            "Monitor official local weather and emergency information."
        ),
        RiskLevel.HIGH: (
            "Review official local emergency instructions and prepare to act."
        ),
        RiskLevel.CRITICAL: (
            "Follow verified official emergency instructions; this app is not an authority."
        ),
    }
    return FloodAlert(
        alert_id=uuid.uuid4().hex,
        location_id=location_id,
        location_label=location_label,
        level=level,
        reason=reason,
        expected_window=expected_window,
        precaution=precautions.get(level, "Check official local instructions."),
        map_url=map_url,
        created_at=current_time,
        expires_at=current_time + expiry,
    )
