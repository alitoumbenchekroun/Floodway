"""Practice mode. Isolated from forecast state and live map overlays."""

import asyncio

from nicegui import ui

from planner_ui import action, box, point_label
from urban_flood_twin.experiment import (
    Storm,
    center_on_route,
    dry_route,
    experiment,
    practice_map,
)
from urban_flood_twin.planner import within


class Demo:
    def __init__(self, leave, area=None, points=None, mode="walking"):
        self.leave = leave
        self.local = area is None
        self.area = area or practice_map()
        self.places = self.area.info.get("places", [])
        self.initial = (
            [tuple(p["pos"]) for p in self.places[:2]] if self.local else list(points)
        )
        self.points = self.initial.copy()
        self.mode = mode
        self.radius = 300 if self.local else 120
        self.center = None
        self.target = None
        self.markers = []
        self.graphics = []
        self.revision = 0
        self.route = None
        self.original = None
        self.closed = False
        self.playing = False
        self.ready = False
        self.cutoff = 15
        self.build()

    def build(self):
        with ui.row().classes("mast test-head"):
            with ui.row().classes("brand"):
                ui.image("/assets/mark.svg").classes("logo")
                ui.label("Floodway")
            ui.label("Flood demo").classes("demo-tag")
            action("Live planner", "arrow_back", self.leave, "city")
        with ui.element("main").classes("layout practice"):
            with ui.column().classes("side") as self.side:
                with ui.row().classes("spread"):
                    ui.label("Flood simulation").classes("heading")
                    with ui.row().classes("tight"):
                        action("Reset", "restart_alt", self.reset, "textbtn")
                        action(None, "close", self.close_panel, "mobile square")
                with ui.column().classes("inputs"):
                    self.pins = []
                    for i in range(2):
                        with ui.row().classes("pinrow"):
                            ui.label("AB"[i]).classes(f"letter p{i}")
                            self.pins.append(
                                action(
                                    "Start" if i == 0 else "Destination",
                                    None,
                                    lambda i=i: self.pick(i),
                                    "pick",
                                )
                            )
                            action(
                                None, "search", lambda i=i: self.search(i), "pinsearch"
                            ).tooltip("Choose a point")
                    action(None, "swap_vert", self.swap, "swap square")
                with ui.row().classes("modes"):
                    self.walk = action(
                        "Walking", "directions_walk", lambda: self.travel("walking")
                    )
                    self.drive = action(
                        "Driving", "directions_car", lambda: self.travel("vehicle")
                    )
                ui.separator()
                with ui.row().classes("spread"):
                    ui.label("Flood conditions").classes("subhead")
                    action("Move flood", "my_location", lambda: self.pick(2), "textbtn")
                with ui.row().classes("levels"):
                    self.peak = ui.number(
                        "Peak depth (cm)",
                        value=55,
                        min=0,
                        max=200,
                        step=5,
                        on_change=self.changed,
                    ).props("dense outlined")
                    self.range = ui.number(
                        "Radius (m)",
                        value=self.radius,
                        min=30,
                        max=1500,
                        step=10,
                        on_change=self.changed,
                    ).props("dense outlined")
                with ui.row().classes("presets"):
                    for label, depth, ratio in [
                        ("Dry", 0, 1),
                        ("Moderate", 25, 0.65),
                        ("Severe", 55, 1),
                    ]:
                        action(
                            label,
                            None,
                            lambda depth=depth, ratio=ratio: self.preset(depth, ratio),
                            "bordered",
                        )
                self.run = action(
                    "Simulate flood", "alt_route", self.run_storm, "primary"
                )
                self.results = ui.column().classes("options")
                ui.label(
                    "Practice only. The simulation prefers dry streets and excludes segments above 15 cm."
                ).classes("caption")
            with ui.element("section").classes("stage"):
                self.map = ui.leaflet(
                    center=self.area.info["center"],
                    zoom=15,
                    options={
                        "zoomControl": False,
                        "doubleClickZoom": False,
                        "zoomSnap": 0.25,
                        "preferCanvas": False,
                        "maxZoom": 19,
                        "minZoom": 13 if self.local else 11,
                        "maxBounds": box(self.area.grid.bounds_wgs84),
                    },
                ).classes("geo sim-map")
                self.map.clear_layers()
                if self.local:
                    self.map.image_overlay(
                        url="/assets-town.svg",
                        bounds=box(self.area.grid.bounds_wgs84),
                        options={"interactive": False},
                    )
                else:
                    self.map.tile_layer(
                        url_template="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
                        options={
                            "attribution": '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                        },
                    )
                    self.map.generic_layer(
                        name="polyline",
                        args=[
                            [
                                [
                                    [lat, lon]
                                    for lon, lat in f["geometry"]["coordinates"]
                                ]
                                for f in self.area.roads["features"]
                            ],
                            {
                                "interactive": False,
                                "weight": 1.8,
                                "opacity": 0.48,
                                "color": "#64748b",
                            },
                        ],
                    )
                self.map.on("init", self.init)
                self.map.on("map-click", self.map_click)
                with ui.row().classes("float map-title"):
                    ui.icon("science", size="20px")
                    ui.label(
                        "Riverton · Fictional city"
                        if self.local
                        else "Artificial flood · Real streets"
                    )
                with ui.column().classes("tools"):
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
                        "Fit both routes"
                    )
                    action(None, "water_drop", lambda: self.pick(2), "float").tooltip(
                        "Move flood center"
                    )
                self.prompt = ui.label().classes("prompt float")
                self.prompt.set_visibility(False)
                with ui.column().classes("timeline float"):
                    with ui.row().classes("spread"):
                        self.time = ui.label("After 60 min").classes("bold")
                        self.level = ui.label().classes("time")
                    with ui.row().classes("track"):
                        self.play = action(None, "play_arrow", self.toggle, "round")
                        self.slider = ui.slider(
                            min=0, max=60, step=5, value=60, on_change=self.changed
                        ).props("markers")
                    with ui.row().classes("legend"):
                        ui.label("Flood-aware").classes("swatch")
                        ui.label("Dry route").classes("swatch baseline")
                        ui.label("Flood zone").classes("swatch water")
                self.mobile = action(
                    "Edit simulation",
                    "tune",
                    lambda: self.side.classes(add="opened"),
                    "mobile primary sheet",
                )
        ui.timer(0.85, self.tick)
        self.sync()

    def sync(self):
        for i, p in enumerate(self.points):
            label = next(
                (item["name"] for item in self.places if tuple(item["pos"]) == p), None
            )
            self.pins[i].set_text(
                label
                or (
                    ("Custom start", "Custom destination")[i]
                    if self.local
                    else point_label(p)
                )
            )
        for btn, mode in [(self.walk, "walking"), (self.drive, "vehicle")]:
            if mode == self.mode:
                btn.classes(add="selected")
            else:
                btn.classes(remove="selected")

    async def init(self):
        self.ready = True
        await self.refresh(fit=True)

    def dispose(self):
        self.closed = True
        self.revision += 1

    def close_panel(self):
        self.side.classes(remove="opened")

    def pick(self, i):
        self.pause()
        self.target = i
        self.prompt.set_text(
            ("Tap the new start", "Tap the new destination", "Tap to move the flood")[i]
        )
        self.prompt.set_visibility(True)
        self.close_panel()

    def search(self, i):
        self.pause()
        with ui.dialog() as dlg, ui.card().classes("popup"):
            with ui.row().classes("spread"):
                ui.label(("Starting point", "Destination")[i]).classes("subhead")
                action(None, "close", dlg.close, "square")

            async def choose(p):
                dlg.close()
                await self.set_pos(i, p, True)

            if self.local:
                for item in self.places:
                    action(
                        item["name"],
                        "place",
                        lambda p=item["pos"]: choose(tuple(p)),
                        "hit",
                    )
            else:
                field = ui.input(
                    "Latitude, longitude", value=point_label(self.points[i])
                ).props("outlined dense")

                async def accept():
                    try:
                        a, b = map(float, field.value.split(","))
                    except ValueError:
                        ui.notify(
                            "Enter a latitude and longitude separated by a comma."
                        )
                        return
                    await choose((a, b))

                action("Use coordinates", "place", accept, "bordered")
            action(
                "Choose on map",
                "touch_app",
                lambda: (dlg.close(), self.pick(i)),
                "primary",
            )
        dlg.open()

    async def map_click(self, e):
        p = e.args["latlng"]
        pos = p["lat"], p["lng"]
        if self.target is not None:
            await self.set_pos(self.target, pos)
            return
        with ui.dialog() as dlg, ui.card().classes("popup"):
            with ui.row().classes("spread"):
                ui.label("Place here").classes("subhead")
                action(None, "close", dlg.close, "square")

            async def choose(i):
                dlg.close()
                await self.set_pos(i, pos)

            for i, (label, icon) in enumerate(
                [
                    ("Set start", "trip_origin"),
                    ("Set destination", "flag"),
                    ("Move flood here", "water_drop"),
                ]
            ):
                action(label, icon, lambda i=i: choose(i), "bordered")
        dlg.open()

    async def dragged(self, e):
        data = e.args
        if not self.closed and data.get("id") in (0, 1, 2):
            await self.set_pos(data["id"], (data["lat"], data["lng"]))

    async def set_pos(self, i, p, fit=False):
        if not within(self.area, p):
            ui.notify("Choose a point inside the study area.")
            self.draw_markers()
            return
        self.pause()
        self.prompt.set_visibility(False)
        self.target = None
        if i == 2:
            self.center = p
        else:
            self.points[i] = tuple(p)
        self.close_panel()
        self.sync()
        await self.refresh(fit=fit)

    async def swap(self):
        self.points.reverse()
        self.sync()
        await self.refresh()

    async def travel(self, mode):
        self.pause()
        self.mode = mode
        self.sync()
        await self.refresh()

    def draw_markers(self):
        for layer in self.markers:
            self.map.remove_layer(layer)
        self.markers.clear()
        for i, p in enumerate([*self.points, self.center]):
            if p is None:
                continue
            marker = self.map.marker(
                latlng=p,
                options={
                    "title": ("Start", "Destination", "Flood center")[i],
                    "draggable": True,
                    "zIndexOffset": -100 if i == 2 else 50,
                },
            )
            marker.run_method(
                ":setIcon",
                f"L.divIcon({{className:'map-pin p{i}',html:'{'AB+'[i]}',iconSize:[34,34],iconAnchor:[17,17]}})",
            )
            marker.run_method(
                ":on",
                "'dragend'",
                f"e=>emitEvent('demodrag',{{id:{i},...e.target.getLatLng()}})",
            )
            self.markers.append(marker)

    def fit(self):
        pts = [*self.points]
        if self.center:
            pts.append(self.center)
        for r in (self.original, self.route):
            if r:
                pts.extend(r["coords"])
        self.map.run_map_method(
            "fitBounds",
            pts,
            {
                "paddingTopLeft": [46, 93],
                "paddingBottomRight": [55, 215],
                "maxZoom": 17,
                "animate": False,
            },
        )

    def pause(self):
        self.playing = False
        self.play.props("icon=play_arrow")

    def toggle(self):
        if self.playing:
            self.pause()
        else:
            self.playing = True
            self.play.props("icon=pause")
            self.tick()

    def tick(self):
        if not self.playing or self.closed:
            return
        self.slider.set_value((self.slider.value + 5) % 65)
        if self.slider.value >= 60:
            self.pause()

    async def preset(self, depth, ratio):
        self.pause()
        self.ready = False
        self.peak.set_value(depth)
        self.range.set_value(max(30, round(self.radius * ratio)))
        self.slider.set_value(60)
        self.ready = True
        await self.refresh(fit=True)

    async def run_storm(self):
        self.pause()
        self.close_panel()
        await self.refresh(fit=True)

    async def reset(self):
        self.center = None
        self.points = self.initial.copy()
        self.target = None
        self.prompt.set_visibility(False)
        self.sync()
        await self.preset(55, 1)

    def changed(self):
        if self.ready and not self.closed:
            return self.refresh(debounce=True)

    def clear_graphics(self):
        for layer in self.graphics:
            self.map.remove_layer(layer)
        self.graphics.clear()

    async def refresh(self, fit=False, debounce=False):
        if not self.ready or self.closed:
            return
        self.revision += 1
        rev = self.revision
        if debounce:
            await asyncio.sleep(0.1)
            if rev != self.revision:
                return
        pts = tuple(self.points)
        mode = self.mode
        self.draw_markers()
        self.clear_graphics()
        self.results.clear()
        self.original = self.route = None
        self.time.set_text(
            "Before flooding"
            if not self.slider.value or not self.peak.value
            else f"After {self.slider.value} min"
        )
        self.level.set_text("Calculating…")
        try:
            if self.peak.value is None or self.range.value is None:
                raise ValueError("Enter both a peak depth and a radius.")
            if self.center is None:
                try:
                    baseline = await asyncio.to_thread(dry_route, self.area, pts, mode)
                    if rev != self.revision:
                        return
                    center = center_on_route(baseline)
                    if not self.local:
                        self.radius = max(
                            30, min(420, round(baseline["meters"] * 0.17))
                        )
                        self.ready = False
                        self.range.set_value(self.radius)
                        self.ready = True
                except ValueError:
                    center = tuple((a + b) / 2 for a, b in zip(*pts))
                if rev != self.revision:
                    return
                self.center = center
                self.draw_markers()
            storm = Storm(
                self.center, self.peak.value, self.range.value, self.slider.value
            )
            original, route, blocked, image, error = await asyncio.to_thread(
                experiment, self.area, pts, mode, storm, self.cutoff
            )
            if rev != self.revision:
                return
            self.original, self.route = original, route
            self.level.set_text(
                f"{round(storm.depth_cm * storm.minutes / 60, 1):g} cm peak"
            )
            bounds, url = image
            self.graphics.append(
                self.map.image_overlay(
                    url=url,
                    bounds=box(bounds),
                    options={"interactive": False, "className": "water-pixels"},
                )
            )
            if original and (not route or original["coords"] != route["coords"]):
                self.line(original, "white", 8)
                self.line(original, "#ac5018", 5, "9 8")
            if route:
                self.line(route, "white", 10)
                self.line(route, "#164fe3", 6)
            self.summary(blocked, error)
            if fit:
                self.fit()
        except ValueError as exc:
            if rev != self.revision:
                return
            self.level.set_text("Check settings")
            self.summary(None, str(exc))

    def line(self, route, color, weight, dashes=None):
        self.graphics.append(
            self.map.generic_layer(
                name="polyline",
                args=[
                    route["coords"],
                    {
                        "weight": weight,
                        "color": color,
                        "opacity": 1,
                        "dashArray": dashes,
                        "interactive": False,
                    },
                ],
            )
        )

    def summary(self, blocked, error):
        self.results.clear()
        with self.results:
            if error:
                ui.label("No simulated route").classes("bold alert")
                ui.label(error).classes("alert")
                if self.original:
                    ui.label("The dashed line shows the dry route only.").classes(
                        "caption"
                    )
                self.mobile.set_text("No route · Edit simulation")
            else:
                r = self.route
                delta = r["meters"] - self.original["meters"]
                different = r["coords"] != self.original["coords"]
                title = "Flood detour" if different else "Same route"
                with ui.column().classes("option current fixed-result"):
                    with ui.row().classes("spread"):
                        ui.label(title).classes("bold")
                        ui.label(f"{r['minutes']} min · {r['meters']:,} m").classes(
                            "bold"
                        )
                    ui.label(
                        f"{blocked} blocked segments · {r['depth']:.1f} cm max on route"
                    ).classes("caption")
                self.mobile.set_text(f"{title} · {r['meters']:,} m · Edit")
                if r.get("wet"):
                    ui.label(
                        "No fully dry path. The modeled route crosses water."
                    ).classes("alert")
                if different:
                    ui.label(
                        f"Dry route {self.original['meters']:,} m · Detour {delta:+,} m"
                    ).classes("caption")
                else:
                    ui.label(
                        "Select Moderate or Severe to compare with flood conditions."
                        if not self.peak.value or not self.slider.value
                        else "The route is unchanged. Try moving the flood onto the road."
                    ).classes("caption")
                if max(r["gaps"]) > 1:
                    ui.label(
                        f"Unrouted gaps · A {r['gaps'][0]} m · B {r['gaps'][1]} m"
                    ).classes("caption")
                action(
                    "View directions",
                    "format_list_numbered",
                    self.directions,
                    "bordered",
                )
            action(
                "Center flood on dry route",
                "center_focus_strong",
                self.recenter,
                "textbtn",
            )

    async def recenter(self):
        self.center = None
        await self.run_storm()

    def directions(self):
        self.pause()
        if not self.route:
            return
        with ui.dialog() as dlg, ui.card().classes("popup"):
            with ui.row().classes("spread"):
                ui.label("Demo directions").classes("subhead")
                action(None, "close", dlg.close, "square")
            ui.label("Artificial flood · For practice only").classes("alert")
            for i, s in enumerate(self.route["directions"], 1):
                ui.label(f"{i}. {s}")
        dlg.open()
