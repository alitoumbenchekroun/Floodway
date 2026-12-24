"""Explicitly opt-in email and Telegram delivery for in-app flood alerts."""

from email.message import EmailMessage
import os
import smtplib
import ssl
import re

import requests

from urban_flood_twin.analysis.notifications import FloodAlert


class NotificationDeliveryError(RuntimeError):
    """Raised when an opted-in external notification cannot be delivered."""


def send_email_alert(
    recipient: str,
    alert: FloodAlert,
    map_url: str,
) -> None:
    """Send an alert through SMTP configured only in the process environment."""
    host = os.environ.get("URBAN_FLOOD_SMTP_HOST", "").strip()
    sender = os.environ.get("URBAN_FLOOD_SMTP_SENDER", "").strip()
    if not host or not sender:
        raise NotificationDeliveryError(
            "Email is opted in, but SMTP host or sender configuration is missing."
        )
    if not recipient.strip() or "@" not in recipient:
        raise ValueError("Enter a valid recipient email address.")
    try:
        port = int(os.environ.get("URBAN_FLOOD_SMTP_PORT", "587"))
    except ValueError as error:
        raise NotificationDeliveryError("SMTP port configuration is invalid.") from error
    if not 1 <= port <= 65535:
        raise NotificationDeliveryError("SMTP port must be between 1 and 65535.")
    username = os.environ.get("URBAN_FLOOD_SMTP_USERNAME", "")
    password = os.environ.get("URBAN_FLOOD_SMTP_PASSWORD", "")
    if bool(username) != bool(password):
        raise NotificationDeliveryError(
            "SMTP username and password must either both be configured or both be empty."
        )

    message = EmailMessage()
    message["Subject"] = f"Urban Flood Twin: {alert.level.name} alert"
    message["From"] = sender
    message["To"] = recipient.strip()
    message.set_content(_alert_message(alert, map_url))
    try:
        if port == 465:
            with smtplib.SMTP_SSL(
                host,
                port,
                timeout=10,
                context=ssl.create_default_context(),
            ) as smtp:
                _smtp_authenticate(smtp, username, password)
                smtp.send_message(message)
        else:
            with smtplib.SMTP(host, port, timeout=10) as smtp:
                smtp.ehlo()
                smtp.starttls(context=ssl.create_default_context())
                smtp.ehlo()
                _smtp_authenticate(smtp, username, password)
                smtp.send_message(message)
    except (OSError, smtplib.SMTPException) as error:
        raise NotificationDeliveryError(
            "SMTP delivery failed. Check the email provider settings and retry."
        ) from error


def send_telegram_alert(
    alert: FloodAlert,
    map_url: str,
) -> None:
    """Send an opted-in message using a Telegram bot configured in environment."""
    token = os.environ.get("URBAN_FLOOD_TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("URBAN_FLOOD_TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise NotificationDeliveryError(
            "Telegram is opted in, but bot token or chat ID configuration is missing."
        )
    if re.fullmatch(r"[A-Za-z0-9:_-]+", token) is None:
        raise NotificationDeliveryError("Telegram bot token format is invalid.")
    endpoint = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        response = requests.post(
            endpoint,
            json={
                "chat_id": chat_id,
                "text": _alert_message(alert, map_url),
                "disable_web_page_preview": True,
            },
            timeout=(4.0, 12.0),
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as error:
        raise NotificationDeliveryError(
            "Telegram delivery failed. Check the bot configuration and connection."
        ) from error
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        raise NotificationDeliveryError(
            "Telegram did not confirm delivery of the alert."
        )


def _smtp_authenticate(
    smtp: smtplib.SMTP,
    username: str,
    password: str,
) -> None:
    if username:
        smtp.login(username, password)


def _alert_message(alert: FloodAlert, map_url: str) -> str:
    return (
        f"{alert.level.name} experimental flood-risk alert\n"
        f"Location: {alert.location_label}\n"
        f"Reason: {alert.reason}\n"
        f"Expected window: {alert.expected_window}\n"
        f"Precaution: {alert.precaution}\n"
        f"Open the affected area: {map_url}\n\n"
        "This is an experimental model output, not an official emergency alert. "
        "Follow verified local authority instructions."
    )
