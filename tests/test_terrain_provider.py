import pytest
import requests

from urban_flood_twin.environment.data_cache import DataCache
from urban_flood_twin.environment.terrain_provider import (
    TerrainDataError,
    _copernicus_tile_names,
    fetch_global_dem,
    fetch_public_copernicus_dem,
)


class MockResponse:
    content = b"II*\x00mock-geotiff"

    def raise_for_status(self) -> None:
        return None


def test_global_dem_provider_requires_key_and_valid_bounds(tmp_path) -> None:
    cache = DataCache(tmp_path)

    with pytest.raises(TerrainDataError, match="API key"):
        fetch_global_dem((-7.0, 33.0, -6.9, 33.1), cache=cache)
    with pytest.raises(ValueError, match="ordered WGS84"):
        fetch_global_dem((10.0, 10.0, 9.0, 11.0), api_key="test-key", cache=cache)


def test_global_dem_provider_fetches_and_reuses_cached_bytes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    captured: dict[str, object] = {}

    def fake_get(url: str, **kwargs: object) -> MockResponse:
        captured["url"] = url
        captured.update(kwargs)
        return MockResponse()

    monkeypatch.setattr(
        "urban_flood_twin.environment.terrain_provider.requests.get",
        fake_get,
    )
    cache = DataCache(tmp_path)
    bounds = (-7.0, 33.0, -6.9, 33.1)

    download = fetch_global_dem(bounds, api_key="test-secret", cache=cache)
    cached = fetch_global_dem(bounds, cache=cache)

    assert download.geotiff_bytes == MockResponse.content
    assert "Copernicus GLO-30" in cached.source_status
    assert captured["params"]["demtype"] == "COP30"
    assert captured["params"]["API_Key"] == "test-secret"
    assert "test-secret" not in download.source_status


def test_global_dem_provider_uses_explicit_stale_cache_when_refresh_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    cache = DataCache(tmp_path)
    bounds = (-7.0, 33.0, -6.9, 33.1)
    cache.write_bytes(
        "opentopography-cop30-v1:" + ":".join(map(str, ( -7.0, 33.0, -6.9, 33.1))),
        MockResponse.content,
    )

    def fail_request(*_args: object, **_kwargs: object) -> None:
        raise requests.Timeout("offline")

    monkeypatch.setattr(
        "urban_flood_twin.environment.terrain_provider.requests.get",
        fail_request,
    )
    monkeypatch.setattr(
        "urban_flood_twin.environment.terrain_provider._is_fresh",
        lambda *_args: False,
    )

    stale = fetch_global_dem(bounds, api_key="test-key", cache=cache)

    assert "Stale cached" in stale.source_status


def test_copernicus_tile_names_cover_negative_and_positive_degree_edges() -> None:
    names = _copernicus_tile_names((-5.1, 33.9, -4.9, 34.1))

    assert names == (
        "N33_00_W006_00",
        "N33_00_W005_00",
        "N34_00_W006_00",
        "N34_00_W005_00",
    )


def test_public_dem_falls_back_to_glo90_and_caches_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    calls: list[int] = []

    def fake_download(
        _bounds: tuple[float, float, float, float],
        arcseconds: int,
        _bucket: str,
    ) -> bytes:
        calls.append(arcseconds)
        if arcseconds == 10:
            raise TerrainDataError("tile is not public")
        return b"cropped-public-dem"

    monkeypatch.setattr(
        "urban_flood_twin.environment.terrain_provider._download_public_copernicus_window",
        fake_download,
    )
    cache = DataCache(tmp_path)
    bounds = (-7.0, 33.0, -6.9, 33.1)

    downloaded = fetch_public_copernicus_dem(bounds, cache=cache)
    cached = fetch_public_copernicus_dem(bounds, cache=cache)

    assert downloaded.geotiff_bytes == b"cropped-public-dem"
    assert downloaded.dataset == "Copernicus GLO-90 DSM"
    assert "Public AWS Open Data" in downloaded.source_status
    assert "Cached public Copernicus GLO-90 DSM" == cached.source_status
    assert calls == [10, 30]
