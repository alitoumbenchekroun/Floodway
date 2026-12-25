"""Local web planner. Start with python server.py from an installed environment."""

import logging
import secrets
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Literal

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from nicegui import core, ui
from pydantic import BaseModel, Field

from historical_scenarios import load as load_historical
from planner_ui import Planner
from urban_flood_twin.environment.cities import find_places
from urban_flood_twin.environment.global_monitor import (
    GlobalMonitorError,
    fetch_global_alerts,
)
from urban_flood_twin.planner import (
    Scenario,
    build_area,
    compare,
    expired,
    overlay,
)

app = FastAPI(docs_url=None, redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1200, compresslevel=4)
workers = ThreadPoolExecutor(max_workers=2)
lock = Lock()


class Area(BaseModel):
    lat: float = Field(gt=-79, lt=83)
    lon: float = Field(ge=-180, le=180)
    size: Literal[1, 2, 3, 5] = 3
    streets_only: bool = True
    mirror: bool = False
    fallback: bool = True
    hours: Literal[1, 3, 6, 12] = 3
    infiltration: float = Field(default=0, ge=0, le=100)
    source: Literal["live", "bushwick_2025_10_30", "ml_2025_10_30"] = "live"


class Route(BaseModel):
    start: tuple[float, float]
    end: tuple[float, float]
    mode: Literal["walking", "vehicle"]
    threshold: int = Field(ge=1, le=30)
    hour: float = Field(ge=0, le=12)


@dataclass
class Job:
    params: Area
    started: float
    status: str = "Loading roads, terrain and weather…"
    result: Scenario | None = None
    roads: dict | None = None
    geography: Scenario | None = None
    error: str = ""
    cancelled: bool = False

    def check(self):
        if self.cancelled:
            raise ValueError("Analysis cancelled.")
        if monotonic() - self.started > 180:
            raise ValueError(
                "The analysis took too long. Try a smaller area or shorter period."
            )

    def run(self):
        try:
            if self.params.source == "live":
                self.result = build_area(
                    **self.params.model_dump(exclude={"source"}),
                    check=self.check,
                    on_geography=lambda area: setattr(self, "geography", area),
                    on_roads=lambda roads: setattr(self, "roads", roads),
                    report=lambda message: setattr(self, "status", message),
                )
            else:
                self.status = "Loading historical scenario…"
                self.result = load_historical(self.params.source)
        except (ValueError, RuntimeError) as exc:
            self.error = str(exc)
        except Exception:
            logging.getLogger(__name__).exception("Analysis error")
            self.error = "Unable to process the map data. Try a smaller area or another location."


jobs: dict[str, Job] = {}


@app.get("/api/search")
def search(q: str):
    try:
        return [
            {"name": p.display_label, "pos": [p.latitude, p.longitude]}
            for p in find_places(q)
        ]
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/world/alerts")
def world_alerts():
    try:
        feed = fetch_global_alerts()
    except GlobalMonitorError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {
        "sourceStatus": feed.source_status,
        "retrievedAt": feed.retrieved_at.isoformat(),
        "alerts": [
            {
                "eventType": alert.event_type,
                "eventName": alert.event_name,
                "title": alert.title,
                "description": alert.description,
                "country": alert.country,
                "alertLevel": alert.alert_level,
                "latitude": alert.latitude,
                "longitude": alert.longitude,
                "updatedAt": alert.updated_at,
                "url": alert.url,
            }
            for alert in feed.alerts
        ],
    }


@app.post("/api/areas")
def analyze(params: Area):
    with lock:
        for key, job in list(jobs.items()):
            if (
                monotonic() - job.started > 1200
                or job.cancelled
                or (job.result and expired(job.result))
            ):
                del jobs[key]
                overlay.cache_clear()
                compare.cache_clear()
                continue
            if job.params == params and not job.error:
                return {"id": key}
        if sum(not (j.result or j.error) for j in jobs.values()) >= 2:
            raise HTTPException(
                429, "Two analyses are running. Wait a moment and try again."
            )
        if len(jobs) >= 5:
            del jobs[next(k for k, j in jobs.items() if j.result or j.error)]
            overlay.cache_clear()
            compare.cache_clear()
        key = secrets.token_hex(16)
        jobs[key] = job = Job(params, monotonic())
        workers.submit(job.run)
        return {"id": key}


def lookup(key):
    job = jobs.get(key)
    if not job or job.cancelled:
        raise HTTPException(404, "Area no longer available. Load it again.")
    return job


@app.delete("/api/areas/{key}")
def cancel(key: str):
    job = lookup(key)
    if not job.result:
        job.cancelled = True
    return {"cancelled": job.cancelled}


def ready(key):
    job = lookup(key)
    if not job.result:
        raise HTTPException(409, job.error or job.status)
    if expired(job.result):
        raise HTTPException(
            410, "Forecast expired. Refresh the area to compare routes."
        )
    return job.result


@app.get("/api/areas/{key}")
def status(key: str):
    job = lookup(key)
    if not job.result and not job.error:
        return {"progress": job.status}
    area = ready(key)
    return {**area.metadata(), "imageBounds": overlay(area, "depth", 0)[0]}


@app.get("/api/areas/{key}/streets")
def streets(key: str):
    """Lightweight unlabelled context if the basemap tile provider fails."""
    area = ready(key)
    return [
        [[lat, lon] for lon, lat in f["geometry"]["coordinates"]]
        for f in area.roads["features"]
    ]


@app.get("/api/areas/{key}/{layer}/{hour}.png")
def image_layer(key: str, layer: Literal["terrain", "depth"], hour: float):
    area = ready(key)
    if not 0 <= hour <= len(area.depths) - 1:
        raise HTTPException(400, "Hour outside simulation.")
    return Response(
        overlay(area, layer, hour)[1],
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=900"},
    )


@app.post("/api/areas/{key}/routes")
def routes(key: str, query: Route):
    area = ready(key)
    if not 0 <= query.hour <= len(area.depths) - 1:
        raise HTTPException(400, "Hour outside simulation.")
    try:
        return compare(
            area, query.hour, query.mode, query.threshold, query.start, query.end
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


app.mount(
    "/assets", StaticFiles(directory=Path(__file__).parent / "assets"), name="assets"
)


@lru_cache(maxsize=1)
def town_bytes():
    from urban_flood_twin.riverton import illustration

    return illustration().encode()


@app.get("/assets-town.svg")
def town_svg():
    return Response(
        town_bytes(),
        media_type="image/svg+xml",
        headers={"Cache-Control": "private,max-age=86400"},
    )


@ui.page("/demo")
def offline_demo():
    from demo_ui import Demo
    from planner_ui import THEME

    ui.colors(primary="#175bec")
    ui.add_css(THEME)
    demo = Demo(lambda: ui.navigate.to("/"))
    ui.on("demodrag", demo.dragged)


@ui.page("/")
def homepage():
    Planner(Area, analyze, lookup, ready, cancel)


# Start with HTTP long-polling so proxies that block WebSockets still work;
# Socket.IO upgrades to a WebSocket when the host supports it.
core.app.config.socket_io_js_transports = ["polling", "websocket"]

ui.run_with(
    app,
    title="Floodway · Route planner",
    favicon="/assets/mark.svg",
    reconnect_timeout=15,
    show_welcome_message=False,
    gzip_middleware_factory=None,
)


def launch(open_browser=False, demo=False):
    """Keep the selected socket open to avoid a port-check / bind race."""
    import socket
    import threading
    import webbrowser

    import uvicorn

    with socket.socket() as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        for port in [8502, 8503, 8504, 0]:
            try:
                sock.bind(("127.0.0.1", port))
                break
            except OSError:
                if port == 0:
                    raise
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        if demo:
            url += "/demo"
        service = uvicorn.Server(
            uvicorn.Config(app, access_log=False, use_colors=False)
        )

        def open_when_ready():
            import time

            for _ in range(200):
                if service.started:
                    print(f"Open Floodway at {url}", flush=True)
                    if open_browser:
                        webbrowser.open(url)
                    break
                time.sleep(0.1)

        threading.Thread(target=open_when_ready, daemon=True).start()
        service.run(sockets=[sock])


if __name__ == "__main__":
    launch(True)
