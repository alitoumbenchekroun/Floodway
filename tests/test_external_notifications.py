import requests

import pytest

from urban_flood_twin.analysis.external_notifications import (
    NotificationDeliveryError,
    send_email_alert,
    send_telegram_alert,
)
from urban_flood_twin.analysis.notifications import create_in_app_alert
from urban_flood_twin.analysis.risk_analysis import RiskLevel


class MockResponse:
    def __init__(self, payload: object) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return self.payload


def _alert():
    alert = create_in_app_alert(
        "city:point",
        "Home",
        RiskLevel.HIGH,
        "Experimental depth exceeded the configured class.",
        "Next 3 hours",
        (),
        map_url="https://www.openstreetmap.org/?mlat=34&mlon=-6",
    )
    assert alert is not None
    return alert


def test_email_delivery_uses_tls_and_environment_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeSMTP:
        def __init__(self, host: str, port: int, timeout: int) -> None:
            captured.update(host=host, port=port, timeout=timeout)

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def ehlo(self) -> None:
            captured["ehlo"] = True

        def starttls(self, **kwargs: object) -> None:
            captured["tls"] = True

        def login(self, username: str, password: str) -> None:
            captured["credentials"] = (username, password)

        def send_message(self, message: object) -> None:
            captured["message"] = message

    monkeypatch.setenv("URBAN_FLOOD_SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("URBAN_FLOOD_SMTP_SENDER", "alerts@example.test")
    monkeypatch.setenv("URBAN_FLOOD_SMTP_PORT", "587")
    monkeypatch.setenv("URBAN_FLOOD_SMTP_USERNAME", "user")
    monkeypatch.setenv("URBAN_FLOOD_SMTP_PASSWORD", "secret")
    monkeypatch.setattr(
        "urban_flood_twin.analysis.external_notifications.smtplib.SMTP",
        FakeSMTP,
    )

    send_email_alert("resident@example.test", _alert(), _alert().map_url)

    assert captured["tls"] is True
    assert captured["credentials"] == ("user", "secret")
    assert captured["host"] == "smtp.example.test"
    assert captured["message"]["To"] == "resident@example.test"


def test_email_delivery_fails_explicitly_when_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("URBAN_FLOOD_SMTP_HOST", raising=False)
    monkeypatch.delenv("URBAN_FLOOD_SMTP_SENDER", raising=False)

    with pytest.raises(NotificationDeliveryError, match="configuration is missing"):
        send_email_alert("resident@example.test", _alert(), _alert().map_url)


def test_telegram_delivery_reports_provider_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_post(url: str, **kwargs: object) -> MockResponse:
        captured["url"] = url
        captured.update(kwargs)
        return MockResponse({"ok": True})

    monkeypatch.setenv("URBAN_FLOOD_TELEGRAM_BOT_TOKEN", "12345:abc_DEF-789")
    monkeypatch.setenv("URBAN_FLOOD_TELEGRAM_CHAT_ID", "chat-1")
    monkeypatch.setattr(
        "urban_flood_twin.analysis.external_notifications.requests.post",
        fake_post,
    )

    send_telegram_alert(_alert(), _alert().map_url)

    assert str(captured["url"]).endswith("/sendMessage")
    assert captured["json"]["chat_id"] == "chat-1"
    assert "experimental model output" in captured["json"]["text"]
    assert captured["timeout"] == (4.0, 12.0)


def test_telegram_api_failure_does_not_expose_bot_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = "12345:super_secret_token"
    monkeypatch.setenv("URBAN_FLOOD_TELEGRAM_BOT_TOKEN", token)
    monkeypatch.setenv("URBAN_FLOOD_TELEGRAM_CHAT_ID", "chat-1")

    def fail_request(*_args: object, **_kwargs: object) -> None:
        raise requests.Timeout("offline")

    monkeypatch.setattr(
        "urban_flood_twin.analysis.external_notifications.requests.post",
        fail_request,
    )

    with pytest.raises(NotificationDeliveryError) as error:
        send_telegram_alert(_alert(), _alert().map_url)
    assert token not in str(error.value)
