# Floodway

Floodway is a local web app for exploring how forecast rain could affect a road route. The map opens in Rabat, Morocco. You can search for other cities, use GPS with permission, pan the map or enter decimal coordinates. The live planner uses real map data and forecast inputs. The separate **Flood demo** lets you control an artificial flood on a built-in map or a neighborhood you have loaded.

**For planning and coursework only.** The water model is experimental. A displayed route does not establish that a street or destination is safe. Follow local emergency instructions.

## Open on Windows

1. Right-click the ZIP, choose **Extract All** and select a fresh folder. Open the folder containing this README.
2. Double-click **Start-Floodway.bat** for the live planner or **Start-Flood-Demo.bat** for the practice map. You need 64-bit Python 3.10 to 3.12 and an internet connection. The first launch creates a private environment and installs packages, which can take several minutes.
3. A browser tab opens when the server is ready. If it doesn't, copy the address after **Open Floodway at** into Chrome or Edge. Leave the terminal open while using the app. Press Ctrl+C there to stop it.

The launcher tries port 8502, then 8503 and 8504, then a free local port. An older Streamlit project can keep running on 8501. Use the address printed by the new window. Look for **Flood demo** in the top bar. If you still see the older version, press Ctrl+C in its terminal and start the new copy from its own folder.

If double-clicking fails, open the extracted folder in File Explorer. Type `cmd` in its address bar and press Enter. Run the following commands in that window.

```bat
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

If Windows cannot find `py`, use `python` for the first command. In PyCharm, select the extracted folder's .venv interpreter and run app.py. On macOS or Linux use `python3 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python app.py`.

To launch the practice map directly from the terminal, add `--demo` after `app.py`. You can also open `/demo` at the address printed by the launcher.

## Try an artificial flood

1. Select **Flood demo** or launch it directly. The built-in fictional city, Riverton, works offline after setup.
2. Select **Dry** and then **Severe**. With the default walking pins from Market Square to Hillcrest School, the dry route is 2,113 m and the detour is 2,345 m. Blue shows the calculated route. Dashed orange shows where the dry route differs. **Reset** restores the default pins and flood.
3. Drag A and B, use the search icons to choose places, or click the map and choose which point to set. Choose **Walking** or **Driving**. After changing the pins, use **Center flood on dry route** to test an obstruction halfway along the route.
4. Drag the plus marker or click **Move flood** and tap the map. Enter peak depth (0–200 cm) and radius (30–1,500 m), then click **Simulate flood**. Use the slider or play button to compare 0–60 minutes. Depth increases with time and tapers with distance, adjusted by local elevation. This is a hypothetical water field independent of forecast rainfall.
5. The algorithm prefers a completely dry road path. If none exists, it may show a path with shallow water and an explicit warning. Segments over 15 cm or with unknown depth are excluded. If a pin exceeds the cutoff or no path remains, **No simulated route** appears. Any dashed line is only the original comparison route.

To try the same controls on real streets, open **Live planner** and set A and B. Choose **Simulate a flood here** once roads and terrain load. You can enter coordinates within that area. Simulated depths are kept separate from the live forecast, so you can return to the live planner without changing its data.

## Plan a live route

1. Choose a city. Use the map to place **A** at your start and **B** at a destination you have selected. The search icons beside A and B accept coordinates in latitude, longitude order. The app does not choose or certify a shelter.
2. Choose **Walking** or **Driving**. Analysis starts automatically once both pins are set. Press **Cancel analysis** to stop a request or **Analyze route** to retry. To inspect terrain before choosing points, use **Analyze area** at the map center. The initial 1 km square can grow to 5 km. For a longer detour, increase the minimum area in settings.
3. Compare the routes. **Shortest** minimizes mapped road distance. **Flood-aware** gives extra weight to segments with greater modeled depth. A **Shared route** means they agree. Unrouted gaps between pins and streets are shown separately and excluded from totals.
4. Open **Forecast** for hourly rainfall and source details. Use the time slider to compare hours. Open the layers button to see elevation, modeled water depth or the street map. Drag a marker to update the comparison. On a narrow screen the bottom button opens route details.

To reproduce a real-location check, leave Rabat centered, choose **Analyze area**, and enter `34.01325, -6.83255` at A and `34.01425, -6.83155` at B. Road coverage and weather can change. A dry forecast can produce zero modeled water.

## Test a U.S. location and compare with a flood response

1. In **Live planner**, search for **Kerrville, United States** and select the Texas result. Analyze a 1–3 km area, then place A and B on mapped streets. Choose a travel mode and compare the routes at the initial and later forecast hours. If no path is available, check the selected pins, study-area coverage and displayed blocked or unknown road segments; do not treat a higher depth cutoff as proof of safety.
2. Record the date and time shown for the forecast, its source, the selected hour, the two route times and distances, peak modeled depth and any no-route message. The live planner uses a current weather forecast, not rainfall observed during a past flood.
3. For a case-study comparison, FEMA records the July 2025 Texas disaster as [**DR-4879-TX**](https://www.fema.gov/disaster/4879), covering severe storms, straight-line winds and flooding from July 2–18, with Kerr County among the designated areas. FEMA's [declaration data](https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries?$filter=disasterNumber%20eq%204879) records Individual and Households assistance and Public Assistance for Kerr County. Compare the app's assumptions and output with official response records and road/flood observations for the same place and time.

This procedure tests a current U.S. forecast near a location affected by that event; it does **not** replay the July 2025 flood. A historical replay needs archived rainfall, such as [Open-Meteo's historical reanalysis](https://open-meteo.com/en/docs/historical-weather-api), plus observed water levels or inundation and contemporaneous road closures. Reanalysis is not a substitute for local gauge observations. The app does not currently import those historical observations.

## Worldwide monitor

Open **World monitor** to view current GDACS global disaster alerts. The list refreshes when opened and every five minutes while the planner page remains open; a cached feed is labelled with its age, and provider failures are shown rather than replaced with synthetic alerts. Select **Use map location** to center the planner on an event reference point. This point is not an inundation boundary. Search any city or coordinates in the same panel for current and hourly Open-Meteo weather.

The monitor does not issue official warnings or automatically choose an evacuation route. To compare a route, verify local instructions, place A and B yourself, and analyze the selected area. GDACS event coverage, local warnings, road closures, flood depth and shelter status are not interchangeable data.

## What affects availability

- The GeoNames index searches over 34,000 cities locally. Unmatched searches go to Open-Meteo. Panning and coordinate entry work without geocoding.
- The app requests roads, terrain and weather concurrently. To reduce waiting, the default query loads streets only. Turn on **Include building footprints** in settings to model mapped buildings. This increases download size and may take longer. The browser loads OpenStreetMap tiles. If tiles fail, an analyzed area's road geometry can still be displayed. Public services can time out or limit requests.
- When the primary Overpass server is unavailable, the app automatically tries alternate Overpass mirrors (including maps.mail.ru) and remembers that choice for the session. Settings can force either mode. Both receive the analysis bounds when failover is used. A smaller roads-only request may omit buildings. The panel reports missing building information.
- The weather provider receives the study center. Terrain requests use the intersecting Copernicus tiles. Requests can reveal your selected area. Cached input files are in %LOCALAPPDATA%\UrbanFloodTwin\cache on Windows or ~/.cache/urban_flood_twin on Linux. Set URBAN_FLOOD_CACHE_DIR to change this location.
- Weather is reused for up to 15 minutes, road data for a day and terrain for a year. Refresh expired analyses using the main button. If roads arrive first, the app can show a dashed gray road preview, with flood exposure unassessed. Missing required inputs stop the live comparison. If weather is unavailable, the artificial simulation still works once roads and terrain load.
- If you see no route, verify the pins and try a larger study area. In dry conditions the app may offer nearby connected points. Review the distances before accepting the move. A missing route may indicate disconnected streets, travel restrictions, incomplete data or a modeled depth over the cutoff.

## Model and scope

The Python model projects Copernicus GLO-30 surface elevations onto a local metric grid. It starts dry, applies uniform hourly forecast precipitation and moves surface water between grid cells. The settings allow a 1, 3, 6 or 12 hour window and constant assumed infiltration. The model has closed boundaries. Mapped buildings can mask cells. Each depth layer represents one modeled hour. The first hourly total may include part of the current hour.

The routing graph uses OpenStreetMap node IDs, access tags and one-way rules. Dijkstra minimizes distance and A* minimizes distance weighted by modeled depth. Both discard edges with missing depth or above the chosen cutoff. The router projects pins onto eligible street segments up to 120 m away and splits those segments before examining water depth. It can route between points on the same long street. Approximate travel times use 4.5 km/h walking and 30 km/h driving.

This is a neighborhood-scale scenario. The model does not account for existing floodwater, river overflow, tides, sewer capacity, real-time road closures, changing water during a trip, all turn restrictions or shelter status. The roughly 30 m elevation grid cannot resolve individual curbs, bridges or underpasses. The default 15 cm cutoff is a software parameter with no validated safety meaning.

## Development

Python handles UI construction and events in planner_ui.py and demo_ui.py, the FastAPI server in server.py, and analysis in urban_flood_twin. NiceGUI and Leaflet supply the browser components. The custom style sheet and a few browser callbacks support map interaction. No Node build is required.

Run `python measure_source.py` to reproduce the Python percentage by authored source bytes. It counts the listed live and demo modules, CSS, SVG, Windows launchers and Dockerfile. Entire lines containing custom JavaScript expressions count as JavaScript. The map illustration function counts entirely as non-Python. It excludes data, fonts, dependencies, documentation, tests, measurement code and the optional legacy workspace.

For all automated tests, install requirements-classic.txt into the environment and run `python -m pytest -q`. The tests use isolated fixtures for repeatable flood and route checks. The previous Streamlit workspace is preserved separately in classic.py and CLASSIC.md.

For private container use, run `docker build -t floodway .` then `docker run --rm -p 127.0.0.1:8080:8080 floodway`. Use one server worker, since jobs and page state live in memory. Public hosting would require access controls, rate limits, HTTPS, WebSocket support and service capacity appropriate for traffic. The supplied launcher only listens on your computer.

## Data credits

- [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) supply roads, building data and base maps. Features are queried through Overpass.
- [Open-Meteo](https://open-meteo.com/) supplies weather forecasts and online place search.
- [GDACS](https://www.gdacs.org/) supplies the worldwide disaster-alert overview.
- [GeoNames](https://www.geonames.org/) supplies the local city data through geonamescache.
- [Copernicus DEM](https://registry.opendata.aws/copernicus-dem/) supplies surface elevation through AWS Open Data.
- The Inter font license is in assets/Inter-license.txt.
