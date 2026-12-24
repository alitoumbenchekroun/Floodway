from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class _GeocodingResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return {
            "results": [
                {
                    "name": "Example Place",
                    "latitude": 34.03,
                    "longitude": -5.0,
                    "country": "Morocco",
                    "admin1": "Fes-Meknes",
                }
            ]
        }


def test_route_place_suggestions_appear_while_typing() -> None:
    app_path = Path(__file__).resolve().parents[1] / "classic.py"
    with patch("requests.get", return_value=_GeocodingResponse()):
        app_test = AppTest.from_file(str(app_path)).run(timeout=45)
        assert not app_test.exception

        start_input = next(
            item
            for item in app_test.text_input
            if item.label == "Starting place or neighborhood"
        )
        start_input.set_value("Place suggestion regression").run(timeout=45)

    assert not app_test.exception
    assert any(
        item.label == "Starting place suggestions"
        for item in app_test.selectbox
    )
    assert any(
        item.label == "Next map click selects"
        for item in app_test.radio
    )
