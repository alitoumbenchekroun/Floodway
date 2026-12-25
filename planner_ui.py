"""Browser UI. Each connected page owns its own pins, selections and map layers."""

import asyncio
import json
import math
from pathlib import Path
from time import monotonic

from fastapi import HTTPException
from nicegui import ui

from historical_scenarios import HISTORICAL
from historical_scenarios import bounds as scenario_bounds
from historical_scenarios import center as scenario_center
from urban_flood_twin.environment.cities import find_places
from urban_flood_twin.environment.global_monitor import (
    GlobalAlert,
    GlobalMonitorError,
    fetch_global_alerts,
)
from urban_flood_twin.environment.weather import (
    describe_weather_code,
    fetch_weather_forecast,
)
from urban_flood_twin.optimization.road_points import RoadPreview, suggest_road_points
from urban_flood_twin.planner import compare, expired, overlay, window, within

RABAT = (34.01325, -6.83255)
THEME = (Path(__file__).parent / "assets/style.css").read_text(encoding="utf8")


def box(bounds):
    w, s, e, n = bounds
    return [[s, w], [n, e]]


def point_label(p):
    return f"{p[0]:.5f}, {p[1]:.5f}"


def location(value):
    try:
        lat, lon = map(float, value.split(","))
    except ValueError:
        return None
    if not (-79 < lat < 83 and -180 <= lon <= 180):
        raise ValueError(
            "Enter valid latitude and longitude within the terrain coverage."
        )
    return lat, lon


def weather_location(value):
    try:
        lat, lon = map(float, value.split(","))
    except ValueError:
        return None
    if not (
        math.isfinite(lat)
        and math.isfinite(lon)
        and -90 <= lat <= 90
        and -180 <= lon <= 180
    ):
        raise ValueError("Enter finite latitude and longitude coordinates.")
    return lat, lon


def study_area(center, points, minimum):
    """Choose the smallest supported window containing the points plus a margin."""
    if not any(points):
        return center, minimum
    w, s, e, n = window(*center, minimum * 0.88)
    if all(w < p[1] < e and s < p[0] < n for p in points if p):
        return center, minimum
    if all(points):
        center = tuple(round((a + b) / 2, 6) for a, b in zip(*points))
    else:
        center = next(p for p in points if p)
    for size in (1, 2, 3, 5):
        if size < minimum:
            continue
        w, s, e, n = window(*center, size * 0.92)
        if all(w < p[1] < e and s < p[0] < n for p in points if p):
            return center, size
    raise ValueError(
        "The points are too far apart for a 5 km study. Choose closer points."
    )


def action(title, icon, callback, style=""):
    return (
        ui.button(title, icon=icon, on_click=callback, color=None)
        .props("flat no-caps")
        .classes(style)
    )


class Planner:
    def __init__(self, area_type, analyze, lookup, ready, cancel):
        self.area_type, self.analyze, self.lookup, self.ready, self.cancel = (
            area_type,
            analyze,
            lookup,
            ready,
            cancel,
        )
        self.area = None
        self.practice = None
        self.key = None
        self.points = [None, None]
        self.labels = ["Choose start", "Choose destination"]
        self.place = "Rabat"
        self.target = 0
        self.mode = "walking"
        self.cutoff = 15
        self.hours = 3
        self.frames = 3
        self.steps = 1
        self.source = "live"
        self.size = 1
        self.soil = 0
        self.mirror = False
        self.fallback = True
        self.streets_only = True
        self.demo = None
        self.generation = 0
        self.route_rev = 0
        self.job = None
        self.playing = False
        self.live_busy = False
        self.last_tick = 0.0
        self.hour = 0.0
        self.result = None
        self.chosen = 0
        self.lines = []
        self.markers = []
        self.sensor_markers = []
        self.rasters = []
        self.overlay_layer = None
        self.geography = []
        self.tile_failed = False
        self.waiting_tiles = True
        self.offline_lines = None
        self.place_center = RABAT
        self.search_rev = 0
        self.world_alert_status = None
        self.world_alert_list = None
        self.build()

    def build(self):
        ui.colors(primary="#175bec")
        ui.add_css(THEME)
        self.demo_host = ui.element("div").classes("demo-host")
        ui.on("demodrag", self.demo_drag)
        with ui.row().classes("mast") as self.mast:
            with ui.row().classes("brand"):
                ui.image("/assets/mark.svg").classes("logo")
                ui.label("Floodway")
            with ui.row().classes("nav"):
                action("Route planner", "alt_route", self.open_planner, "nav-active")
                action("Forecast", "cloud", self.forecast).props(
                    'aria-label="Forecast"'
                ).tooltip("Forecast")
                action("Model info", "info_outline", self.about).props(
                    'aria-label="Model info"'
                ).tooltip("Model info")
                action("World monitor", "public", self.world_monitor, "world-monitor")
            with ui.row().classes("tight menu-right"):
                action("Flood demo", "science", self.start_demo, "demo-entry")
                self.city = action(self.place, "place", self.search, "city")
        with ui.element("main").classes("layout") as self.main:
            with ui.column().classes("side") as self.side:
                with ui.row().classes("spread"):
                    ui.label("Evacuation route").classes("heading")
                    with ui.row().classes("tight"):
                        action(None, "tune", self.settings, "square").tooltip(
                            "Analysis settings"
                        )
                        action(None, "close", self.close_planner, "square mobile")
                with ui.column().classes("inputs"):
                    self.pins = []
                    for i in range(2):
                        with ui.row().classes("pinrow"):
                            ui.label("AB"[i]).classes(f"letter p{i}")
                            self.pins.append(
                                action(
                                    self.labels[i],
                                    None,
                                    lambda i=i: self.pick(i),
                                    "pick",
                                )
                            )
                            action(
                                None, "search", lambda i=i: self.search(i), "pinsearch"
                            ).tooltip("Search or enter coordinates")
                    action(None, "swap_vert", self.swap, "swap square").tooltip(
                        "Swap points"
                    )
                with ui.row().classes("modes"):
                    self.walk = action(
                        "Walking",
                        "directions_walk",
                        lambda: self.travel("walking"),
                        "selected",
                    )
                    self.drive = action(
                        "Driving", "directions_car", lambda: self.travel("vehicle")
                    )
                self.scenario_btn = action(
                    "Weather · Live forecast",
                    "history",
                    self.scenarios,
                    "bordered scenario",
                )
                self.submit = action("Analyze area", "radar", self.process, "primary")
                self.progress = (
                    ui.linear_progress(show_value=False)
                    .props("indeterminate")
                    .classes("w-full")
                )
                self.progress.set_visibility(False)
                self.note = ui.label(
                    "Pick A and B to analyze automatically. Online services receive the study area."
                ).classes("note")
                self.retry = action(
                    "Retry with alternate server", "sync", self.retry_alternate, "bordered"
                )
                self.retry.set_visibility(False)
                self.here = action(
                    "Simulate a flood here",
                    "water_drop",
                    lambda: self.start_demo(True),
                    "bordered test-here",
                )
                self.here.set_visibility(False)
                ui.separator()
                with ui.row().classes("spread"):
                    ui.label("Route options").classes("subhead")
                    action("Reset", "restart_alt", self.reset, "textbtn")
                self.results = ui.column().classes("options")
                self.show_empty()
                with ui.row().classes("caution"):
                    ui.icon("warning_amber", size="20px")
                    ui.label(
                        "Planning only. Follow local evacuation orders. Never walk or drive through floodwater."
                    )
            with ui.element("section").classes("stage"):
                self.map = ui.leaflet(
                    center=RABAT,
                    zoom=15,
                    options={
                        "zoomControl": False,
                        "zoomSnap": 0.25,
                        "preferCanvas": True,
                        "doubleClickZoom": False,
                    },
                ).classes("geo")
                self.map.clear_layers()
                self.tiles = self.map.tile_layer(
                    url_template="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
                    options={
                        "maxZoom": 19,
                        "attribution": '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
                    },
                )
                self.map.on("map-click", self.map_click)
                self.map.on("map-locationfound", self.located)
                self.map.on(
                    "map-locationerror",
                    lambda: ui.notify(
                        "Location unavailable. Search for a place instead."
                    ),
                )
                self.map.on("init", self.map_init)
                ui.on("pinmoved", self.dragged)
                ui.on("tilefailure", self.tile_error)
                self.wait_message = ui.label("Loading street map…").classes(
                    "mapwait float"
                )
                ui.on("tilesready", self.tiles_ready)
                ui.on("loadingtiles", self.loading_tiles)
                ui.timer(12, self.slow_map, once=True)
                with ui.row().classes("finder float"):
                    action("Search city or coordinates", "search", self.search, "find")
                    action(None, "my_location", self.gps, "locate").tooltip(
                        "Use my location"
                    )
                with ui.column().classes("tools"):
                    action(None, "layers", self.layers, "float").tooltip("Map layers")
                    action(
                        None, "add", lambda: self.map.run_map_method("zoomIn"), "float"
                    ).tooltip("Zoom in")
                    action(
                        None,
                        "remove",
                        lambda: self.map.run_map_method("zoomOut"),
                        "float",
                    ).tooltip("Zoom out")
                    action(None, "center_focus_strong", self.fit, "float").tooltip(
                        "Fit area"
                    )
                with ui.row().classes("prompt float") as self.prompt:
                    ui.icon("touch_app", size="19px")
                    self.prompt_text = ui.label("Tap the map to set your start")
                with ui.column().classes("timeline float") as self.timeline:
                    with ui.row().classes("spread"):
                        self.weather = action(
                            "Forecast", "cloud", self.forecast, "weather"
                        )
                        self.time_label = ui.label().classes("time")
                    with ui.row().classes("track") as self.track:
                        self.play = action(None, "play_arrow", self.play_pause, "round")
                        self.slider = ui.slider(
                            min=0, max=3, step=1, value=3, on_change=self.seek
                        ).props("markers")
                    self.key_label = ui.label(
                        "Modeled floodwater · Darker blue is deeper"
                    ).classes("caption")
                self.timeline.set_visibility(False)
                self.mobile = action(
                    "Route planner",
                    "alt_route",
                    self.open_planner,
                    "mobile primary sheet",
                )
        self.layer_mode = "Flood depth"
        self.alternative = True
        ui.timer(0.1, self.tick)
        ui.timer(10, self.check_expiration)
        ui.timer(300, self.refresh_world_alerts)

    def start_demo(self, here=False):
        from demo_ui import Demo

        if self.demo:
            return
        source = self.area or self.practice
        if here and (not source or not all(self.points)):
            return
        self.pause()
        if self.job:
            self.stop_job()
            self.clear_result()
            self.note.set_text("Analysis stopped. Select Analyze route to restart.")
        self.mast.set_visibility(False)
        self.main.set_visibility(False)
        with self.demo_host:
            self.demo = Demo(
                self.leave_demo,
                source if here else None,
                self.points if here else None,
                self.mode,
            )

    async def demo_drag(self, e):
        if self.demo:
            await self.demo.dragged(e)

    def leave_demo(self):
        self.demo.dispose()
        self.demo = None
        self.demo_host.clear()
        self.main.set_visibility(True)
        self.mast.set_visibility(True)
        self.map.run_map_method("invalidateSize")

    def map_init(self):
        self.tiles.run_method(":on", "'loading'", "()=>emitEvent('loadingtiles')")
        self.tiles.run_method(":on", "'load'", "()=>emitEvent('tilesready')")
        self.tiles.run_method(":once", "'tileerror'", "()=>emitEvent('tilefailure')")

    def slow_map(self):
        if self.waiting_tiles and not self.area and not self.tile_failed:
            self.wait_message.set_text("Slow map · Analyze an area for streets")

    def loading_tiles(self):
        self.waiting_tiles = True
        if self.area:
            ui.timer(1, self.draw_streets, once=True)

    def tiles_ready(self):
        self.waiting_tiles = False
        self.wait_message.set_visibility(False)
        if self.offline_lines and not self.tile_failed:
            self.map.remove_layer(self.offline_lines)
            self.geography.remove(self.offline_lines)
            self.offline_lines = None

    def tile_error(self):
        self.wait_message.set_visibility(False)
        if self.tile_failed:
            return
        self.tile_failed = True
        self.draw_streets()
        ui.notify("Map tiles unavailable. Analyze an area to see its road network.")

    def draw_streets(self):
        if (
            not (self.tile_failed or self.waiting_tiles)
            or not self.area
            or self.offline_lines
        ):
            return
        self.wait_message.set_visibility(False)
        lines = [
            [[lat, lon] for lon, lat in f["geometry"]["coordinates"]]
            for f in self.area.roads["features"]
        ]
        self.offline_lines = self.map.generic_layer(
            name="polyline",
            args=[
                lines,
                {
                    "interactive": False,
                    "color": "#64788e",
                    "opacity": 0.68,
                    "weight": 2,
                },
            ],
        )
        self.offline_lines.run_method("bringToBack")
        self.geography.append(self.offline_lines)

    def draw_sensors(self):
        self.remove(self.sensor_markers)
        if not self.area:
            return
        for sensor in self.area.info.get("sensors", []):
            marker = self.map.marker(
                latlng=(sensor["lat"], sensor["lon"]),
                options={
                    "title": (
                        f"{sensor['name']} · FloodNet observed {sensor['observed_cm']:.0f} cm · "
                        f"modeled peak {sensor['modeled_cm']:.1f} cm"
                    )
                },
            )
            marker.run_method(
                ":setIcon",
                "L.divIcon({className:'obs-pin',html:'%s',iconSize:[40,22],iconAnchor:[20,11]})"
                % f"{sensor['observed_cm']:.0f} cm",
            )
            self.sensor_markers.append(marker)

    def open_planner(self):
        self.side.classes(add="opened")

    def close_planner(self):
        self.side.classes(remove="opened")

    def scenario_description(self, source):
        if source == "live":
            return (
                "Forecast rainfall for the selected place. Choose any two points; "
                "the study square grows to fit them."
            )
        return HISTORICAL[source]["description"]

    def set_source(self, source):
        self.source = source
        self.scenario_btn.set_text(
            "Weather · "
            + ("Live forecast" if source == "live" else HISTORICAL[source]["label"])
        )

    def scenarios(self):
        self.pause()
        with ui.dialog() as dlg, ui.card().classes("popup"):
            self.dialog_title(dlg, "Weather scenario")
            options = {"live": "Live forecast · Open-Meteo"}
            options.update({key: item["title"] for key, item in HISTORICAL.items()})
            description = ui.label(self.scenario_description(self.source)).classes(
                "caption"
            )
            radio = ui.radio(
                options,
                value=self.source,
                on_change=lambda e: description.set_text(
                    self.scenario_description(e.value)
                ),
            )

            async def apply():
                dlg.close()
                await self.use_scenario(radio.value)

            action("Load scenario", "check", apply, "primary")
        dlg.open()

    async def use_scenario(self, source):
        if source == self.source:
            if not self.area:
                await self.process()
            return
        self.set_source(source)
        self.clear_area()
        self.pause()
        if source == "live":
            self.note.set_text(
                "Live forecast selected. Choose two points on the map or analyze the area."
            )
            return
        w, s, e, n = scenario_bounds(source)
        if any(
            p and not (s <= p[0] <= n and w <= p[1] <= e) for p in self.points
        ):
            self.points = [None, None]
            self.labels = ["Choose start", "Choose destination"]
            self.target = 0
        else:
            self.target = (
                None if all(self.points) else self.points.index(None)
            )
        self.place = "Bushwick, Brooklyn"
        self.place_center = scenario_center(source)
        self.city.set_text(self.place)
        self.update_pins()
        self.close_planner()
        await self.process()

    def fit(self):
        if self.result and all(self.points):
            pts = [*self.points, *self.result["options"][self.chosen]["coords"]]
            self.map.run_map_method(
                "fitBounds",
                pts,
                {
                    "paddingTopLeft": [45, 85],
                    "paddingBottomRight": [55, 200],
                    "maxZoom": 17.5,
                    "animate": False,
                },
            )
        elif self.area:
            self.map.run_map_method(
                "fitBounds",
                box(self.area.grid.bounds_wgs84),
                {
                    "paddingTopLeft": [24, 65],
                    "paddingBottomRight": [24, 150],
                    "animate": False,
                },
            )
        elif all(self.points):
            self.map.run_map_method(
                "fitBounds",
                self.points,
                {"padding": [65, 100], "maxZoom": 17, "animate": False},
            )
        else:
            self.map.run_map_method("setView", self.map.center, 15)

    def gps(self):
        self.map.run_map_method("locate", {"timeout": 9000, "enableHighAccuracy": True})

    async def located(self, e):
        p = e.args["latlng"]
        self.place = "My location"
        self.place_center = (p["lat"], p["lng"])
        self.city.set_text(self.place)
        await self.set_point(0, (p["lat"], p["lng"]), "My location", True)

    def search(self, index=None):
        self.pause()
        self.search_rev += 1
        with ui.dialog() as dlg, ui.card().classes("popup"):
            self.dialog_title(
                dlg,
                ["Starting point", "Destination"][index]
                if index is not None
                else "Find an area",
            )
            field = (
                ui.input(placeholder="City, district or latitude, longitude")
                .props("outlined dense autofocus")
                .classes("w-full")
            )
            hint = ui.label(
                "Searches GeoNames locally, then Open-Meteo. Click the map for an exact position."
            ).classes("caption")
            hits = ui.column().classes("hits")

            async def choose(p, name):
                dlg.close()
                self.close_planner()
                if index is not None:
                    await self.set_point(index, p, name, True)
                else:
                    if self.source != "live":
                        self.set_source("live")
                    self.clear_area()
                    self.place = (
                        name.split(",")[0]
                        if name != point_label(p)
                        else "Map selection"
                    )
                    self.place_center = p
                    self.city.set_text(self.place)
                    self.reset()
                    self.map.run_map_method("setView", p, 15)
                    self.note.set_text(
                        "Pick two points or analyze the area around the map center."
                    )

            async def go():
                self.search_rev += 1
                rev = self.search_rev
                hits.clear()
                value = (field.value or "").strip()
                hint.set_text("Searching…")
                try:
                    coords = location(value)
                    matches = (
                        [(coords, point_label(coords))]
                        if coords
                        else [
                            ((r.latitude, r.longitude), r.display_label)
                            for r in await asyncio.to_thread(find_places, value)
                        ]
                    )
                    if rev != self.search_rev:
                        return
                    hint.set_text(
                        "Choose a result"
                        if matches
                        else "No match. Try city and country or coordinates."
                    )
                    with hits:
                        for p, name in matches:
                            action(
                                name,
                                "place",
                                lambda p=p, name=name: choose(p, name),
                                "hit",
                            )
                except (RuntimeError, ValueError) as exc:
                    hint.set_text(str(exc))

            field.on("keydown.enter", go)
            action("Search", "search", go, "primary")
            if index is None:
                action(
                    "Use my location",
                    "my_location",
                    lambda: (dlg.close(), self.gps()),
                    "bordered",
                )
        dlg.open()

    def dialog_title(self, dlg, title):
        with ui.row().classes("spread"):
            ui.label(title).classes("subhead")
            action(None, "close", dlg.close, "square")

    def pick(self, index):
        if self.job:
            self.stop_job()
            self.clear_result()
        self.target = index
        self.close_planner()
        self.update_pins()

    async def map_click(self, e):
        p = e.args["latlng"]
        if self.target is None:
            with ui.dialog() as dlg, ui.card().classes("popup"):
                self.dialog_title(dlg, "Move a point here")

                async def change(i):
                    dlg.close()
                    await self.set_point(i, (p["lat"], p["lng"]))

                action("Set start", "trip_origin", lambda: change(0), "primary")
                action("Set destination", "flag", lambda: change(1), "bordered")
            dlg.open()
        else:
            await self.set_point(self.target, (p["lat"], p["lng"]))

    async def dragged(self, e):
        data = e.args
        if data.get("id") in (0, 1):
            await self.set_point(data["id"], (data["lat"], data["lng"]))

    def update_place(self, p):
        nearby = all(abs(a - b) < 0.065 for a, b in zip(p, self.place_center))
        self.city.set_text(self.place if nearby else "Map selection")

    async def set_point(self, index, p, name=None, pan=False):
        if not all(map(math.isfinite, p)) or not (
            -79 < p[0] < 83 and -180 <= p[1] <= 180
        ):
            ui.notify("Outside supported map bounds.")
            self.update_pins()
            return
        if self.area and self.source != "live" and not within(self.area, p):
            ui.notify("Choose points inside the historical scenario square.")
            self.update_pins()
            return
        self.stop_job()
        self.pause()
        self.clear_result()
        if self.area and not within(self.area, p):
            self.clear_area()
        self.update_place(p)
        self.points[index] = tuple(p)
        self.labels[index] = name or point_label(p)
        self.target = None if all(self.points) else self.points.index(None)
        self.update_pins()
        if pan:
            if all(self.points):
                self.fit()
            else:
                self.map.run_map_method("setView", p, 16, {"animate": False})
        if all(self.points):
            if self.area:
                await self.route()
            else:
                self.note.set_text("Checking the area around A and B…")
                self.mobile.set_text("Analyzing route…")
                gen = self.generation
                await asyncio.sleep(0.25)
                if gen == self.generation and not self.demo and not self.job:
                    await self.process()
        else:
            self.note.set_text(
                "Select the other point. Online analysis starts when both pins are set."
            )

    def remove(self, group):
        for layer in group:
            self.map.remove_layer(layer)
        group.clear()

    def update_pins(self):
        self.remove(self.markers)
        for i, p in enumerate(self.points):
            self.pins[i].set_text(self.labels[i])
            self.pins[i].classes(
                add="active" if i == self.target else "",
                remove="" if i == self.target else "active",
            )
            if p:
                m = self.map.marker(
                    latlng=p, options={"draggable": True, "title": "AB"[i]}
                )
                m.run_method(
                    ":setIcon",
                    f"L.divIcon({{className:'map-pin p{i}',html:'{'AB'[i]}',iconSize:[34,34],iconAnchor:[17,17]}})",
                )
                m.run_method(
                    ":on",
                    "'dragend'",
                    f"e=>emitEvent('pinmoved',{{id:{i},...e.target.getLatLng()}})",
                )
                self.markers.append(m)
        self.prompt.set_visibility(self.target is not None)
        if self.target is not None:
            self.prompt_text.set_text(
                "Tap the map to set your "
                + ("start" if self.target == 0 else "destination")
            )
        self.submit.set_text(
            ("Compare routes" if self.area else "Analyze route")
            if all(self.points)
            else "Analyze area"
        )

    def stop_job(self):
        self.retry.set_visibility(False)
        self.generation += 1
        if self.job:
            try:
                self.cancel(self.job)
            except HTTPException:
                pass
        self.job = None
        self.progress.set_visibility(False)
        self.submit.set_text(
            ("Compare routes" if self.area else "Analyze route")
            if all(self.points)
            else "Analyze area"
        )

    def clear_result(self):
        self.here.set_visibility(False)
        self.practice = None
        self.route_rev += 1
        self.result = None
        self.remove(self.lines)
        self.show_empty()
        self.mobile.set_text("Route planner")

    def clear_area(self):
        self.stop_job()
        self.pause()
        self.clear_result()
        self.remove(self.geography)
        self.remove(self.sensor_markers)
        self.remove(self.rasters)
        self.overlay_layer = None
        self.area = self.key = self.offline_lines = None
        self.update_pins()
        self.timeline.set_visibility(False)

    def reset(self):
        self.stop_job()
        self.pause()
        self.points = [None, None]
        self.target = 0
        self.labels = ["Choose start", "Choose destination"]
        self.clear_result()
        self.update_pins()
        self.note.set_text("Choose two points on the map.")
        self.close_planner()

    async def swap(self):
        self.stop_job()
        self.clear_result()
        self.points.reverse()
        self.labels.reverse()
        self.target = None if all(self.points) else self.points.index(None)
        self.update_pins()
        if self.area and all(self.points):
            await self.route()

    async def travel(self, mode):
        self.mode = mode
        if self.job and self.lines:
            self.clear_result()
        self.pause()
        for btn, key in [(self.walk, "walking"), (self.drive, "vehicle")]:
            btn.classes(
                add="selected" if mode == key else "",
                remove="" if mode == key else "selected",
            )
        if self.area and all(self.points):
            await self.route()

    def show_empty(self):
        self.results.clear()
        with self.results:
            for title, desc, icon in [
                ("Flood-aware", "Balances distance and modeled depth", "shield"),
                ("Shortest", "Minimizes accessible road length", "alt_route"),
            ]:
                with ui.row().classes("empty"):
                    ui.icon(icon, size="21px")
                    with ui.column().classes("stack"):
                        ui.label(title).classes("bold")
                        ui.label(desc).classes("caption")

    async def retry_alternate(self):
        await self.process(use_alternate=True)

    async def process(self, use_alternate=False):
        if self.job:
            self.stop_job()
            self.clear_result()
            self.note.set_text("Analysis cancelled.")
            return
        if self.area and all(self.points) and not expired(self.area):
            await self.route()
            self.close_planner()
            return
        self.clear_area()
        gen = self.generation
        offer_retry = False
        try:
            # Keep the same area key after zooming or fitting a route. If the
            # pins are far from the selected place, study_area uses their midpoint.
            anchor = self.place_center if all(self.points) else tuple(self.map.center)
            if self.source == "live":
                center, size = study_area(anchor, self.points, self.size)
                self.update_place(center)
            else:
                center, size = scenario_center(self.source), 5
                self.place = "Bushwick, Brooklyn"
                self.place_center = center
                self.city.set_text(self.place)
            params = self.area_type(
                lat=center[0],
                lon=center[1],
                size=size,
                hours=self.hours,
                infiltration=self.soil,
                streets_only=self.streets_only,
                mirror=self.mirror or use_alternate,
                fallback=self.fallback,
                source=self.source,
            )
            self.job = self.analyze(params)["id"]
            job = self.lookup(self.job)
            self.progress.set_visibility(True)
            self.submit.set_text("Cancel analysis")
            previewed = False
            while not job.result and not job.error:
                if gen != self.generation:
                    return
                job.check()
                elapsed = int(monotonic() - job.started)
                self.note.set_text(f"{size} km square · {job.status} {elapsed} s")
                self.mobile.set_text(f"{job.status} {elapsed} s")
                if job.geography and all(self.points) and self.practice is None:
                    self.practice = job.geography
                    self.here.set_visibility(True)
                if job.roads and all(self.points) and not previewed:
                    previewed = True
                    await self.preview(job, center, gen)
                await asyncio.sleep(0.14)
            if gen != self.generation:
                return
            if job.error:
                if job.geography and all(self.points) and self.practice is None:
                    self.practice = job.geography
                    self.here.set_visibility(True)
                if job.roads and all(self.points) and not previewed:
                    await self.preview(job, center, gen)
                    if gen != self.generation:
                        return
                raise ValueError(job.error)
            self.area = self.ready(self.job)
            self.key = self.job
            self.job = None
            if (
                self.source == "live"
                and not self.mirror
                and self.area.info.get("road_source") not in (None, "", "Overpass")
            ):
                # Remember the service that answered so later analyses skip the failing primary.
                self.mirror = True
            self.frames = int(self.area.info.get("hours", self.hours))
            self.steps = 4 if self.area.info.get("replay") and self.frames else 1
            ticks = self.frames * self.steps
            start = 0 if self.steps > 1 else self.frames
            self.hour = float(start)
            self.slider.props(f"max={ticks} step=1")
            if self.steps > 1:
                self.slider.props(remove="markers")
            else:
                self.slider.props("markers")
            self.slider.set_value(start)
            self.track.set_visibility(self.frames > 0)
            self.timeline.set_visibility(True)
            self.geography.append(
                self.map.generic_layer(
                    name="rectangle",
                    args=[
                        box(self.area.grid.bounds_wgs84),
                        {
                            "color": "#2268d2",
                            "weight": 2,
                            "dashArray": "6 6",
                            "fill": False,
                            "interactive": False,
                        },
                    ],
                )
            )
            self.draw_streets()
            self.draw_sensors()
            if not all(self.points):
                self.fit()
            self.update_pins()
            if self.steps > 1:
                tasks = [asyncio.to_thread(self.warm_frames)]
                if all(self.points):
                    tasks.append(asyncio.to_thread(self.warm_route))
                await asyncio.gather(*tasks)
                self.preload_frames()
            self.draw_depth()
            self.summary()
            self.close_planner()
            self.mobile.set_text("Route planner")
            if self.steps > 1:
                self.start_play()
            elif all(self.points):
                await self.route()
        except (ValueError, RuntimeError, HTTPException) as exc:
            self.mobile.set_text("Review analysis")
            self.note.set_text(str(getattr(exc, "detail", exc)))
            self.open_planner()
            if (
                "OpenStreetMap" in self.note.text or "road service" in self.note.text
            ) and not (self.mirror or use_alternate):
                offer_retry = True
                self.note.set_text(
                    "Road service unavailable. Retrying sends the study area to the alternate server."
                )
        finally:
            if gen == self.generation:
                self.stop_job()
                self.retry.set_visibility(offer_retry)

    async def preview(self, job, center, gen):
        try:
            mode = self.mode
            path = await asyncio.to_thread(
                RoadPreview(job.roads, center).path, mode, *self.points
            )
        except (ValueError, RuntimeError):
            return
        if not path or gen != self.generation or job.result or mode != self.mode:
            return
        self.results.clear()
        with self.results:
            ui.label("Road preview only").classes("bold")
            ui.label(
                "Dashed line · Flood conditions unassessed. Do not use for evacuation."
            ).classes("alert")
        for weight, color in [(8, "white"), (5, "#626879")]:
            self.lines.append(
                self.map.generic_layer(
                    name="polyline",
                    args=[
                        path,
                        {
                            "weight": weight,
                            "color": color,
                            "dashArray": "8 7",
                            "interactive": False,
                        },
                    ],
                )
            )
        self.map.run_map_method(
            "fitBounds",
            [*self.points, *path],
            {"padding": [55, 100], "maxZoom": 17, "animate": False},
        )

    def summary(self):
        info = self.area.info
        if info.get("replay"):
            self.note.set_text(
                f"{info['event']} · {info['roads']:,} mapped roads · 30 m terrain. "
                "Pick A and B anywhere inside the square; labels are FloodNet observed maximum depths."
            )
        elif info.get("ml"):
            self.note.set_text(
                f"{info['event']} · cells at risk (P ≥ {info['ml']['risk_prob_cutoff']}) carry predicted depth. "
                "Pick A and B anywhere inside the square."
            )
        else:
            buildings = (
                f"{info['buildings']:,} building footprints"
                if info["buildings"]
                else (
                    "Building layer off"
                    if info.get("streets_only")
                    else "Building obstructions unavailable"
                )
            )
            self.note.set_text(
                f"{info['roads']:,} mapped roads · {self.area.grid.cell_size_m:.0f} m terrain. {buildings}."
            )
        if all(self.points):
            self.submit.set_text("Compare routes")

    def clock_time(self):
        stamps = self.area.info.get("hours_local") if self.area else None
        if not stamps:
            return None
        index = int(self.hour)
        minutes = int(round((self.hour - index) * 60))
        if minutes >= 60:
            index, minutes = index + 1, 0
        if index >= len(stamps):
            return None
        return int(stamps[index]), minutes

    def time_text(self):
        clock = self.clock_time()
        if clock:
            hour, minutes = clock
            suffix = (
                " dry start"
                if self.hour == 0 and not self.area.info.get("ml")
                else " EDT"
            )
            return f"{hour:02d}:{minutes:02d}{suffix}"
        return "Dry initial state" if self.hour == 0 else f"+{self.hour:g} h"

    def snapshot(self):
        clock = self.clock_time()
        if clock:
            hour, minutes = clock
            return f"{hour:02d}:{minutes:02d}, {self.area.info.get('day_label', '')}"
        return f"+{self.hour:g} h"

    def rain_total(self):
        rain = self.area.info["rain"]
        index = min(int(self.hour), len(rain))
        fraction = min(self.hour - index, 1.0)
        total = sum(rain[:index])
        if index < len(rain):
            total += fraction * rain[index]
        return total

    def frame_url(self, layer, hour):
        return f"/api/areas/{self.key}/{layer}/{hour:g}.png"

    def warm_frames(self):
        for tick in range(self.frames * self.steps + 1):
            overlay(self.area, "depth", tick / self.steps)

    def warm_route(self):
        # Parse the road network once so the first playback step routes quickly.
        try:
            compare(self.area, self.hour, self.mode, self.cutoff, *self.points)
        except (ValueError, RuntimeError):
            pass

    def preload_frames(self):
        if not self.key or self.steps <= 1:
            return
        urls = [
            self.frame_url("depth", tick / self.steps)
            for tick in range(self.frames * self.steps + 1)
        ]
        ui.run_javascript(
            "(" + json.dumps(urls) + ").forEach((u) => { new Image().src = u; });"
        )

    def draw_depth(self):
        if not self.area:
            self.remove(self.rasters)
            self.overlay_layer = None
            return
        d = self.area.info
        if self.layer_mode != "Streets":
            layer = "depth" if self.layer_mode == "Flood depth" else "terrain"
            hour = self.hour if layer == "depth" else 0
            limits, _ = overlay(self.area, layer, hour)
            url = self.frame_url(layer, hour)
            if self.overlay_layer is None:
                self.overlay_layer = self.map.image_overlay(
                    url=url,
                    bounds=box(limits),
                    options={"interactive": False, "opacity": 0.85},
                )
                self.rasters.append(self.overlay_layer)
            else:
                self.overlay_layer.run_method("setUrl", url)
        else:
            self.remove(self.rasters)
            self.overlay_layer = None
        caption = {
            "Streets": "Street map · Water layer hidden",
            "Elevation": "Green to brown · Lower to higher elevation",
            "Flood depth": (
                "Predicted depth on at-risk cells · Darker blue is deeper"
                if d.get("ml")
                else "Floodwater pools from modeled depth · Darker blue is deeper · Gray is unmodeled"
            ),
        }[self.layer_mode]
        self.key_label.set_text(caption)
        self.time_label.set_text(self.time_text())
        rain = self.rain_total()
        if d.get("replay"):
            self.weather.set_text(f"30 Oct 2025 replay · {rain:.1f} mm total")
        elif d.get("ml"):
            self.weather.set_text("ML flood risk · 15:00 EDT")
        else:
            self.weather.set_text(f"{d['condition']} · {rain:.1f} mm total")

    async def route(self):
        self.clear_result()
        rev = self.route_rev
        if not self.area or not all(self.points):
            return
        if expired(self.area):
            self.check_expiration()
            return
        self.here.set_visibility(self.source == "live")
        self.note.set_text("Checking road segments…")
        try:
            result = await asyncio.to_thread(
                compare, self.area, self.hour, self.mode, self.cutoff, *self.points
            )
            if rev != self.route_rev:
                return
            if not result["options"]:
                raise ValueError(
                    f"No connected path at {self.snapshot()}. {result['blocked']} road segments exceed the cutoff and {result['unknown']} have missing depth. Try another hour or check the points and coverage."
                )
            self.result = result
            self.summary()
            self.choose(0)
        except ValueError as exc:
            if rev != self.route_rev:
                return
            self.fit()
            self.note.set_text(str(exc))
            self.mobile.set_text(f"No route · {self.snapshot()}")
            self.results.clear()
            with self.results:
                ui.label("No route available").classes("bold")
                hint = (
                    "Try another forecast hour"
                    if self.source == "live"
                    else "Try another hour"
                )
                ui.label(
                    f"{hint} or verify the pins and road coverage. Raising the modeled depth cutoff does not establish that a route is safe."
                ).classes("caption")

            if (
                self.source == "live"
                and not any(self.area.info["rain"])
                and self.points[0] != self.points[1]
            ):
                suggestion = await asyncio.to_thread(
                    suggest_road_points, self.area, self.mode, tuple(self.points)
                )
                if rev != self.route_rev:
                    return
                if suggestion:
                    pins, gaps = suggestion

                    async def use():
                        if rev != self.route_rev:
                            return
                        self.points = pins
                        self.labels = [point_label(p) for p in pins]
                        self.update_pins()
                        await self.route()

                    with self.results:
                        ui.label(
                            f"Nearby connected streets require moving A by {gaps[0]} m and B by {gaps[1]} m. Verify both new locations."
                        ).classes("alert")
                        action(
                            "Move pins to connected streets",
                            "edit_location_alt",
                            use,
                            "bordered",
                        )

    async def follow(self):
        """Refresh the displayed route for the hour on the clock."""
        if self.live_busy or not self.area or not all(self.points):
            return
        if expired(self.area):
            self.check_expiration()
            return
        self.live_busy = True
        try:
            while True:
                hour = self.hour
                area = self.area
                rev = self.route_rev
                try:
                    result = await asyncio.to_thread(
                        compare, area, hour, self.mode, self.cutoff, *self.points
                    )
                except ValueError as exc:
                    result = None
                    message = str(exc)
                else:
                    message = (
                        None
                        if result["options"]
                        else f"No connected path at {self.snapshot()}. {result['blocked']} road segments exceed the cutoff and {result['unknown']} have missing depth. Try another hour or check the points and coverage."
                    )
                if rev != self.route_rev or area is not self.area:
                    return
                if abs(hour - self.hour) > 1e-9:
                    continue
                if message is not None:
                    self.show_live_none(message)
                    return
                current = (
                    self.result["options"][self.chosen]["title"]
                    if self.result and self.chosen < len(self.result["options"])
                    else None
                )
                self.result = result
                titles = [option["title"] for option in result["options"]]
                self.chosen = titles.index(current) if current in titles else 0
                self.summary()
                self.choose(self.chosen, fit=False)
                return
        finally:
            self.live_busy = False

    def show_live_none(self, message):
        self.result = None
        self.remove(self.lines)
        self.note.set_text(message)
        self.mobile.set_text(f"No route · {self.snapshot()}")
        self.results.clear()
        with self.results:
            ui.label("No route at this hour").classes("bold")
            ui.label(
                "Playback continues. The route returns when the clock reaches a passable hour."
            ).classes("caption")

    def choose(self, index, fit=True):
        self.chosen = index
        opts = self.result["options"]
        active = opts[index]
        self.remove(self.lines)

        def line(r, color, weight, dashes=None):
            self.lines.append(
                self.map.generic_layer(
                    name="polyline",
                    args=[
                        r["coords"],
                        {
                            "weight": weight,
                            "color": color,
                            "dashArray": dashes,
                            "interactive": False,
                        },
                    ],
                )
            )

        if len(opts) > 1 and self.alternative:
            line(opts[1 - index], "white", 8)
            line(opts[1 - index], "#455674", 5, "8 9")
        line(active, "white", 10)
        line(active, "#175bef", 6)
        if fit:
            self.fit()
        self.results.clear()
        with self.results:
            for i, r in enumerate(opts):
                with (
                    ui.column()
                    .classes("option" + (" current" if i == index else ""))
                    .props("tabindex=0 role=button")
                    .on("click", lambda i=i: self.choose(i))
                    .on("keydown.enter", lambda i=i: self.choose(i))
                ):
                    with ui.row().classes("spread"):
                        ui.label(r["title"]).classes("bold")
                        ui.label(f"{r['minutes']} min").classes("bold")
                    ui.label(
                        f"{r['meters']:,} m · {r['depth']:.1f} cm peak modeled depth"
                    ).classes("caption")
            if len(opts) == 1:
                ui.label("Both methods chose the same roads.").classes("caption")
            if max(active["gaps"]) > 1:
                ui.label(
                    f"Unrouted distances at A and B are {active['gaps'][0]} m and {active['gaps'][1]} m."
                ).classes("caption")
            a, b = self.result["elevations"]
            if a is not None and b is not None:
                ui.label(f"Surface elevation · A {a} m → B {b} m").classes("caption")
            if self.result["unsampled"]:
                ui.label(
                    "Unknown depth at "
                    + " and ".join(self.result["unsampled"])
                    + ". Only mapped road sections are assessed."
                ).classes("alert")
            action(
                "View directions", "format_list_numbered", self.directions, "bordered"
            )
        self.mobile.set_text(
            f"{active['title']} · {active['minutes']} min · {active['meters']} m"
        )

    def directions(self):
        self.pause()
        if not self.result:
            return
        r = self.result["options"][self.chosen]
        with ui.dialog() as dlg, ui.card().classes("popup"):
            self.dialog_title(dlg, r["title"] + " · Directions")
            ui.label(
                f"{r['meters']} m · {r['minutes']} min · {self.snapshot()} snapshot"
            ).classes("bold")
            ui.label(
                "Planning only. Street closures and destination safety are unverified."
            ).classes("alert")
            for i, step in enumerate(r["directions"], 1):
                ui.label(f"{i}. {step}")
                ui.separator()
        dlg.open()

    def layers(self):
        with ui.dialog() as dlg, ui.card().classes("popup"):
            self.dialog_title(dlg, "Map layers")
            if not self.area:
                ui.label("Analyze an area to see elevation or modeled depth.")

            def change(e):
                self.layer_mode = e.value
                self.draw_depth()

            ui.radio(
                ["Streets", "Flood depth", "Elevation"],
                value=self.layer_mode,
                on_change=change,
            )

            def alternative(e):
                self.alternative = e.value
                if self.result:
                    self.choose(self.chosen)

            ui.switch(
                "Show alternative route", value=self.alternative, on_change=alternative
            )
            action("Done", "check", dlg.close, "primary")
        dlg.open()

    def forecast(self):
        self.pause()
        with ui.dialog() as dlg, ui.card().classes("popup"):
            self.dialog_title(dlg, "Weather forecast" if self.source == "live" else "Scenario details")
            if self.area:
                d = self.area.info
                m = self.area.metadata()
                if d.get("ml"):
                    ml = d["ml"]
                    p10, p50, p90 = ml["flagged_depth_cm_p10_p50_p90"]
                    ui.label("ML flood-risk prediction").classes("heading")
                    ui.label(
                        f"{ml['feature_time_local']} · model trained through {ml['trained_through']} (out-of-sample)"
                    ).classes("caption")
                    ui.label(
                        f"P(flood) ≥ {ml['risk_prob_cutoff']} flags {ml['flagged_cells']:,} of "
                        f"{ml['active_cells']:,} active 30 m cells. Predicted depth on flagged "
                        f"cells: median {p50:g} cm (10–90th percentile {p10:g}–{p90:g} cm)."
                    )
                    ui.label("Model · " + ml["model"]).classes("caption")
                    ui.label(
                        f"Surface elevation · {m['minimum']} to {m['maximum']} m"
                    ).classes("caption")
                    ui.label(d["source"]).classes("caption")
                    ui.label("Road source · " + d["road_source"]).classes("caption")
                elif d.get("replay"):
                    ui.label(d["event"]).classes("heading")
                    ui.label(
                        f"Archive rainfall · {d['valid'].replace('T', ' ')} start · {d['timezone']}"
                    ).classes("caption")
                    ui.label(
                        "Hourly precipitation near "
                        + point_label(d["center"])
                        + " (hour ending)"
                    )
                    stamps = d.get("hours_local") or []
                    for h, rain in enumerate(d["rain"], 1):
                        with ui.row().classes("spread"):
                            clock = (
                                f"{int(stamps[h]):02d}:00"
                                if h < len(stamps)
                                else f"+{h} h"
                            )
                            action(
                                clock,
                                None,
                                lambda h=h: (self.slider.set_value(h * self.steps), dlg.close()),
                                "textbtn",
                            )
                            ui.linear_progress(
                                value=rain / max(1, *d["rain"]), show_value=False
                            ).classes("grow")
                            ui.label(f"{rain:g} mm")
                    v = d.get("validation")
                    if v:
                        ui.label(
                            f"FloodNet check · {v['n_sensors']} sensors · observed mean "
                            f"{v['observed_mean_cm']} cm vs modeled {v['modeled_mean_cm']} cm · "
                            f"Spearman {v['spearman_rho']}"
                        ).classes("caption")
                    ui.label(
                        f"Surface elevation · {m['minimum']} to {m['maximum']} m"
                    ).classes("caption")
                    ui.label(d["source"]).classes("caption")
                    ui.label("Road source · " + d["road_source"]).classes("caption")
                else:
                    temperature = d["temperature"]
                    ui.label(
                        d["condition"]
                        + (
                            f" · {temperature:.1f} °C"
                            if temperature is not None
                            else ""
                        )
                    ).classes("heading")
                    ui.label(
                        f"Open-Meteo · {d['valid'].replace('T', ' ')} · {d['timezone']}"
                    ).classes("caption")
                    ui.label("Hourly precipitation near " + point_label(d["center"]))
                    for h, rain in enumerate(d["rain"], 1):
                        with ui.row().classes("spread"):
                            action(
                                f"+{h} h",
                                None,
                                lambda h=h: (self.slider.set_value(h * self.steps), dlg.close()),
                                "textbtn",
                            )
                            ui.linear_progress(
                                value=rain / max(1, *d["rain"]), show_value=False
                            ).classes("grow")
                            ui.label(f"{rain:g} mm")
                    if not sum(d["rain"]):
                        ui.label(
                            "No precipitation in this forecast window. River flooding and existing water are outside the model."
                        ).classes("alert")
                    ui.label(
                        f"Surface elevation · {m['minimum']} to {m['maximum']} m"
                    ).classes("caption")
                    ui.label(d["source"]).classes("caption")
                    ui.label("Road source · " + d["road_source"]).classes("caption")
                action(
                    "Change weather scenario",
                    "history",
                    lambda: (dlg.close(), self.scenarios()),
                    "bordered",
                )
            else:
                ui.label(
                    "Analyze an area to fetch a forecast for its center and model rainfall on its terrain."
                )
                action(
                    "Open planner",
                    "alt_route",
                    lambda: (dlg.close(), self.open_planner()),
                    "primary",
                )
        dlg.open()

    def world_monitor(self):
        self.pause()
        with ui.dialog() as dlg, ui.card().classes("popup world-monitor"):
            self.dialog_title(dlg, "Worldwide hazards and weather")
            ui.label(
                "GDACS provides a global disaster-alert overview. It is not a local warning, flood-depth, road-closure or shelter feed."
            ).classes("caption")
            self.world_alert_status = ui.label("Loading global alerts…").classes(
                "caption"
            )
            self.world_alert_list = ui.column().classes("options")
            action("Refresh alerts", "sync", self.refresh_world_alerts, "bordered")

            ui.separator()
            ui.label("Current weather by place").classes("subhead")
            ui.label(
                "Search any supported city or enter latitude, longitude. Conditions are model data, not necessarily station observations."
            ).classes("caption")
            weather_query = ui.input(
                placeholder="City, country or latitude, longitude"
            ).classes("w-full")
            weather_hint = ui.label().classes("caption")
            weather_matches = ui.column()
            weather_result = ui.column()

            async def show_weather(latitude, longitude, name):
                weather_matches.clear()
                weather_result.clear()
                with weather_result:
                    ui.label("Loading forecast…").classes("caption")
                try:
                    forecast = await asyncio.to_thread(
                        fetch_weather_forecast, latitude, longitude
                    )
                except (RuntimeError, ValueError) as exc:
                    weather_result.clear()
                    with weather_result:
                        ui.label(str(exc)).classes("alert")
                    return
                weather_result.clear()
                with weather_result:
                    ui.label(name).classes("bold")
                    ui.label(
                        f"{forecast.current_valid_time} · {forecast.timezone_name} · {forecast.source_status}"
                    ).classes("caption")
                    current = forecast.current
                    conditions = [
                        describe_weather_code(
                            int(current.get("weather_code", -1))
                        )
                    ]
                    if "temperature_2m" in current:
                        conditions.append(f"{current['temperature_2m']:.1f} °C")
                    if "rain" in current:
                        conditions.append(f"{current['rain']:.1f} mm rain")
                    if (
                        "precipitation" in current
                        and current.get("precipitation") != current.get("rain")
                    ):
                        conditions.append(
                            f"{current['precipitation']:.1f} mm total precipitation"
                        )
                    ui.label(" · ".join(conditions))
                    upcoming = [
                        hour
                        for hour in forecast.hourly
                        if hour.valid_time > forecast.current_valid_time
                    ]
                    for hour in upcoming[:4]:
                        ui.label(
                            f"{hour.valid_time} · {hour.precipitation_mm:g} mm forecast precipitation"
                        ).classes("caption")
                    if not upcoming:
                        ui.label("No future hourly values are available.").classes(
                            "caption"
                        )
                    ui.label(forecast.source_note).classes("caption")

            async def search_weather():
                weather_matches.clear()
                weather_result.clear()
                query = (weather_query.value or "").strip()
                if not query:
                    weather_hint.set_text("Enter a city or coordinates.")
                    return
                weather_hint.set_text("Searching…")
                try:
                    coords = weather_location(query)
                    if coords:
                        choices = [(coords, point_label(coords))]
                    else:
                        places = await asyncio.to_thread(find_places, query)
                        choices = [
                            ((place.latitude, place.longitude), place.display_label)
                            for place in places
                        ]
                except (RuntimeError, ValueError) as exc:
                    weather_hint.set_text(str(exc))
                    return
                weather_hint.set_text(
                    "Choose a location" if choices else "No matching place found."
                )
                with weather_matches:
                    for (latitude, longitude), name in choices:
                        action(
                            name,
                            "place",
                            lambda lat=latitude, lon=longitude, label=name: show_weather(
                                lat, lon, label
                            ),
                            "hit",
                        )

            weather_query.on("keydown.enter", search_weather)
            action("Search weather", "search", search_weather, "primary")

        dlg.open()
        ui.timer(0.1, self.refresh_world_alerts, once=True)

    async def refresh_world_alerts(self):
        if self.world_alert_status is None or self.world_alert_list is None:
            return
        self.world_alert_status.set_text("Refreshing GDACS alerts…")
        try:
            feed = await asyncio.to_thread(fetch_global_alerts)
        except GlobalMonitorError as exc:
            self.world_alert_status.set_text(str(exc))
            self.world_alert_list.clear()
            return
        self.world_alert_status.set_text(
            f"{feed.source_status} · retrieved {feed.retrieved_at:%Y-%m-%d %H:%M UTC}"
        )
        self.world_alert_list.clear()
        if not feed.alerts:
            with self.world_alert_list:
                ui.label(
                    "No current events in this feed. This does not mean there are no local hazards."
                ).classes("caption")
            return
        with self.world_alert_list:
            for alert in feed.alerts[:25]:
                with ui.column().classes("option"):
                    ui.label(
                        f"{alert.alert_level} · {alert.event_name or alert.event_type}"
                    ).classes("bold")
                    ui.label(alert.title).classes("caption")
                    if alert.country:
                        ui.label(alert.country).classes("caption")
                    if alert.description:
                        ui.label(alert.description[:360]).classes("caption")
                    ui.label(
                        f"Reference point {alert.latitude:.3f}, {alert.longitude:.3f} · updated {alert.updated_at}"
                    ).classes("caption")
                    with ui.row().classes("spread"):
                        action(
                            "Use map location",
                            "public",
                            lambda alert=alert: self.select_global_alert(alert),
                            "textbtn",
                        )
                        if alert.url:
                            ui.link("GDACS report", alert.url)

    def select_global_alert(self, alert: GlobalAlert):
        if not -79 < alert.latitude < 83:
            ui.notify("This alert is outside the planner's supported terrain coverage.")
            return
        self.clear_area()
        if self.source != "live":
            self.set_source("live")
        self.reset()
        self.place = alert.event_name or alert.country or "Global alert"
        self.place_center = (alert.latitude, alert.longitude)
        self.city.set_text(self.place[:32])
        self.map.run_map_method(
            "setView",
            self.place_center,
            12,
            {"animate": False},
        )
        self.note.set_text(
            "Alert reference point selected. It is not a flood boundary or safe destination. Choose A and B on the map to analyze this area."
        )

    def settings(self):
        self.pause()
        with ui.dialog() as dlg, ui.card().classes("popup"):
            self.dialog_title(dlg, "Analysis settings")
            if self.source != "live":
                ui.label(
                    "This is a cached historical scenario: study size, forecast window, infiltration and road service apply to live forecasts only. The depth cutoff still applies."
                ).classes("caption")
            size = ui.select(
                {n: f"{n} × {n} km" for n in (1, 2, 3, 5)},
                value=self.size,
                label="Minimum study area",
            )
            hours = ui.select(
                {n: f"{n} h" for n in (1, 3, 6, 12)},
                value=self.hours,
                label="Forecast window",
            )
            cutoff = ui.number(
                "Modeled cutoff (cm)", value=self.cutoff, min=1, max=30, step=1
            )
            soil = ui.number(
                "Assumed infiltration (mm/h)", value=self.soil, min=0, max=100
            )
            detail = ui.switch(
                "Include building footprints", value=not self.streets_only
            )
            ui.label(
                "Optional, slower. Coarse building masks can hide narrow streets."
            ).classes("caption")
            source = ui.select(
                {
                    0: "Default Overpass",
                    1: "Alternate · Overpass mirrors",
                    2: "Default, then alternate on error",
                },
                value=1 if self.mirror else 2 if self.fallback else 0,
                label="Road service",
            )
            ui.label(
                "The selected services receive area bounds. The forecast uses the center point. The cutoff is experimental."
            ).classes("caption")

            async def apply():
                if (
                    cutoff.value is None
                    or soil.value is None
                    or not 1 <= cutoff.value <= 30
                    or not 0 <= soil.value <= 100
                ):
                    ui.notify(
                        "Enter a cutoff from 1 to 30 cm and infiltration from 0 to 100 mm/h."
                    )
                    return
                if self.source != "live":
                    self.cutoff = int(cutoff.value)
                    dlg.close()
                    if self.area and all(self.points):
                        await self.route()
                    return
                config = (
                    size.value,
                    hours.value,
                    float(soil.value),
                    source.value == 1,
                    source.value == 2,
                    not detail.value,
                )
                if config != (
                    self.size,
                    self.hours,
                    self.soil,
                    self.mirror,
                    self.fallback,
                    self.streets_only,
                ):
                    self.clear_area()
                    (
                        self.size,
                        self.hours,
                        self.soil,
                        self.mirror,
                        self.fallback,
                        self.streets_only,
                    ) = config
                    self.note.set_text(
                        "Settings saved. Analyze the area to refresh the model."
                    )
                self.cutoff = int(cutoff.value)
                dlg.close()
                if self.area and all(self.points):
                    await self.route()

            action("Apply settings", "check", apply, "primary")
        dlg.open()

    def about(self):
        self.pause()
        with ui.dialog() as dlg, ui.card().classes("popup"):
            self.dialog_title(dlg, "How Floodway works")
            for title, detail in [
                (
                    "Location",
                    "Search for a city or coordinates, use your device location, or click two points. The analysis square grows to fit the pins, up to 5 km.",
                ),
                (
                    "Terrain and rain",
                    "A single Open-Meteo forecast drives uniform rainfall over Copernicus GLO-30 surface elevations. The grid starts dry and has closed boundaries. The optional building layer excludes mapped building cells where available.",
                ),
                (
                    "Historical scenarios",
                    "Weather scenario switches between the live forecast and two cached 30 Oct 2025 Bushwick maps: a six-hour physics replay driven by ERA5 archive rainfall (labels mark FloodNet observed maximum depths), and an out-of-sample ML flood-risk prediction trained only through 29 Oct 2025. Pins, hours, travel mode and cutoff work the same way.",
                ),
                (
                    "Road comparison",
                    "Dijkstra minimizes road length. A* penalizes modeled water depth along the path. Both exclude missing and above-cutoff samples. The route is computed for the selected hour and refreshes as the clock plays.",
                ),
                (
                    "Uncertainty",
                    "This model omits river overflow, coastal surges, existing floods, sewer capacity and live closures. Bridges and underpasses may be misrepresented. Travel times assume 4.5 km/h walking and 30 km/h driving.",
                ),
                (
                    "Privacy",
                    "The browser loads OpenStreetMap tiles. Unmatched GeoNames searches go to Open-Meteo. Analysis shares the study area with weather, terrain and selected road services. Device location requires your permission.",
                ),
            ]:
                ui.label(title).classes("bold")
                ui.label(detail)
        dlg.open()

    def pause(self):
        self.playing = False
        self.play.props("icon=play_arrow")

    def show_tick(self, tick):
        self.hour = tick / self.steps
        self.slider.set_value(tick)
        self.draw_depth()

    def start_play(self):
        if not self.area or self.frames <= 0:
            return
        ticks = self.frames * self.steps
        if self.hour * self.steps >= ticks - 1e-9:
            self.show_tick(0)
        self.playing = True
        self.last_tick = monotonic()
        self.play.props("icon=pause")
        if all(self.points):
            self.clear_result()

    async def play_pause(self):
        if self.playing:
            self.pause()
            if self.area and all(self.points):
                await self.route()
        else:
            self.start_play()

    async def tick(self):
        if not self.playing or not self.area or self.frames <= 0:
            return
        now = monotonic()
        if now - self.last_tick < (0.45 if self.steps > 1 else 1.8):
            return
        self.last_tick = now
        ticks = self.frames * self.steps
        nxt = int(round(self.hour * self.steps)) + 1
        if nxt > ticks:
            if not (self.steps > 1 and not all(self.points)):
                self.pause()
                if all(self.points):
                    await self.route()
                return
            nxt = 0
        self.show_tick(nxt)
        final = nxt >= ticks and not (self.steps > 1 and not all(self.points))
        if all(self.points):
            if final:
                self.pause()
                await self.route()
            else:
                await self.follow()
        elif final:
            self.pause()

    async def seek(self, e):
        if not self.area:
            return
        hour = int(round(e.value or 0)) / self.steps
        if abs(hour - self.hour) < 1e-9:
            return
        self.hour = hour
        self.draw_depth()
        if self.playing:
            self.last_tick = monotonic()
            return
        self.clear_result()
        rev = self.route_rev
        await asyncio.sleep(0.1)
        if rev == self.route_rev and all(self.points):
            await self.route()

    def check_expiration(self):
        if self.area and expired(self.area):
            self.clear_area()
            self.note.set_text(
                "Weather expired. Analyze again to refresh the forecast."
            )
            self.mobile.set_text("Refresh forecast")
