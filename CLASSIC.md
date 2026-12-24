# Urban Flood Twin — classic Streamlit workspace

A Python-first, map-centered prototype for acquiring city-specific geographic
data, viewing weather forecasts, exploring terrain, running a transparent
experimental rainfall scenario, and comparing flood-aware road routes when the
necessary data is available. The project is **not** an official warning system,
a validated hydraulic forecast, or a guarantee of safe travel.

## Run the application

From the project directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-classic.txt
.\.venv\Scripts\python.exe -m streamlit run classic.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

### Start with a real city

1. In **City dashboard**, submit a city name. Searches use OpenStreetMap
   Nominatim only after submission; there is no autocomplete.
2. Select the matching polygonal OSM administrative boundary. A geocoded point
   is not treated as a city boundary.
3. Select **Load this city's data** to request mapped roads, buildings,
   waterways, tagged facilities, and a point forecast.
4. Terrain is fetched automatically from public Copernicus Cloud Optimized
   GeoTIFF tiles; no DEM upload or API key is required.
5. In **Route places**, type at least three characters and select a live
   Open-Meteo place suggestion, or choose whether the next map click sets the
   start or destination and click inside the loaded city's map bounds. The
   start-specific forecast is retrieved automatically and both locations are
   shown on the map.
6. Run the experimental forecast-driven flood scenario and choose its horizon
   and timeline. Then calculate the shortest and lower-modeled-exposure routes
   and inspect the road-name-based direction steps.

The map includes toggleable OSM, terrain, relative low-lying terrain,
point-weather, experimental depth, and route layers. The relative terrain
layer ranks elevations within the loaded DEM; it is not a flood-depth or
flood-probability map. The weather forecast is for one model grid point; it is
not displayed as a fabricated city-wide rainfall raster.

Use **Flood simulation demo** for the deterministic synthetic neighborhood.
It is a separate, explicitly labeled educational mode. **Import local GIS**
continues to support user-provided DEM and road/building GeoJSON for map display.

## Data sources and caching

- **Boundaries and city features:** OpenStreetMap Nominatim and Overpass. OSM
  coverage varies; missing features are not inferred. Public endpoints may be
  unavailable or overloaded. Results are attributed to OpenStreetMap and are
  subject to its [ODbL license](https://www.openstreetmap.org/copyright).
- **Weather:** Open-Meteo Forecast API. “Current” values are model-derived and
  not necessarily station observations. Forecast values have valid times and
  provider retrieval times. The default model selection does not identify a
  specific model member in this app.
- **Terrain:** Cropped Copernicus GLO-30 public Cloud Optimized GeoTIFF tiles
  are retrieved anonymously from the AWS Open Data bucket; GLO-90 is tried
  when a GLO-30 tile is unavailable. These are digital surface models that
  include buildings, infrastructure, and vegetation, not bare-earth terrain.
  Their 30 m / 90 m resolution is suitable only for coarse screening. See the
  [Copernicus DEM AWS Open Data listing](https://registry.opendata.aws/copernicus-dem/).
- **Hydrology and emergency locations:** No river gauges, drainage capacities,
  historical flood observations, or official shelter inventory are assumed to
  exist. OSM facility tags are shown as mapped facilities, not verified
  shelters, and are not routing destinations.

Provider responses are cached outside the source tree, normally under
`%LOCALAPPDATA%\UrbanFloodTwin\cache`. Configure `URBAN_FLOOD_CACHE_DIR` to use
another location. Open-Meteo forecast responses are cached for 15 minutes,
OSM data for one day, city search responses for seven days, and DEM files for
one year. If a provider fails and an expired cache is used, the interface
labels it as stale. If no cache is available, the provider failure is shown;
the application does not silently substitute synthetic real-world data.

Nominatim is user-triggered and rate-limited to one request per second in this
process. Set `URBAN_FLOOD_USER_AGENT` to a descriptive application identifier
with contact information when deploying. The default public Overpass endpoint
can be replaced with `OVERPASS_URL`. Public service availability is not
guaranteed. Automatic OSM acquisition is limited to city boundaries with a
bounding box no larger than 1,000 km².

Automatic terrain retrieval is bounded by area, tile-count, and file-size
limits and cached outside the source tree. If public tiles cannot be retrieved,
the app reports the failure and does not invent terrain.

## Calculations and scientific limits

### Terrain screening

The DEM is reprojected to a local UTM CRS with metre units, coarsened to at
least 5 m cells, and capped at 120,000 analysis cells. No-data cells stay
masked. Elevation values are converted to metres using GeoTIFF band units;
when units are missing or unsupported, the user must explicitly identify
metres or feet before analysis. The app derives slope, a relative
low-elevation ranking, and unfilled D8 steepest-neighbor flow accumulation.
The D8 indicator follows local downhill neighbors without depression filling,
so sinks and flat areas can interrupt or misdirect its paths. These are
topographic screening indicators, not inundation probabilities or authoritative
hydrologic flow networks.

### Experimental flood scenario

The simulation uses water depth \(h\) and water-surface elevation \(H=z+h\).
It applies forecast hourly precipitation as a spatially uniform hourly-average
rainfall rate and uses the existing conservative Manning-like inter-cell flux
solver. The current real-city scenario:

- starts with zero surface water;
- uses a user-selected constant infiltration capacity, defaulting to zero
  because no local soil measurement is assumed;
- assumes no drainage capacity unless later backed by local data;
- uses closed outer boundaries and excludes DEM no-data cells;
- excludes mapped OSM building footprints from active surface-water cells when
  footprint data are available (OSM coverage may be incomplete);
- does not include river/coastal inflows, sewer surcharge, building-roof
  runoff, or calibrated local roughness;
- is not a momentum-conserving, calibrated, or validated hydraulic solver.

The depth thresholds and displayed Safe/Moderate/High/Critical classes are
illustrative and user-configurable. The app does not claim a calibrated flood
probability, accuracy, or arrival time. A coarse DSM can create misleading
street-level depths; its results are shown only as experimental screening.

### Evacuation routing

Road features are converted to a graph using OSM node identifiers and metric
distances. Dijkstra computes the shortest-distance route; A* computes a
risk-weighted alternative. Direction steps use OSM road names when mapped and
otherwise identify the road by its OSM class. Road segments above the user-selected illustrative
depth threshold—or without valid DEM/depth samples—are excluded.

Routing is suppressed unless road, scenario, and terrain inputs are available:

- a city road network and weather forecast have loaded, and the forecast-driven
  scenario has been run;
- the selected boundary is small enough to retain an analysis grid of about
  30 m or finer using GLO-30 terrain; and
- the user selects both a start and destination, using place suggestions or
  map-picked points.

Geocoded points are approximate and are not verified shelters. The route uses
OpenStreetMap road geometry and rainfall from the selected
Open-Meteo forecast scenario; its water depths are experimental model estimates,
not observed road conditions. OSM may omit roads and closures, and travel-time
estimates use simple fixed speeds. The lower-modeled-exposure route is only a
scenario-based option, not a confirmed safest route or official evacuation
instruction. Follow current local emergency authorities.

## Alerts

In-app alerts are generated only for a selected, monitored map point when its
simulated illustrative risk class reaches the configured threshold. Duplicate
alerts at the same or lower active severity are suppressed; alerts expire
after six hours. In-app alert history is held in the current Streamlit session.

Email and Telegram delivery are optional and default off. The user must
explicitly opt in in the sidebar. Configure credentials only through process
environment variables:

```text
URBAN_FLOOD_SMTP_HOST
URBAN_FLOOD_SMTP_PORT       (default 587; port 465 uses implicit TLS)
URBAN_FLOOD_SMTP_SENDER
URBAN_FLOOD_SMTP_USERNAME   (optional)
URBAN_FLOOD_SMTP_PASSWORD   (optional)
URBAN_FLOOD_TELEGRAM_BOT_TOKEN
URBAN_FLOOD_TELEGRAM_CHAT_ID
```

Only newly generated alerts are sent; delivery errors are surfaced in the
interface. The app does not implement browser push notifications. External
messages identify themselves as experimental and link to the affected map
location; they are not emergency alerts.

## Project structure

```text
classic.py
urban_flood_twin/
  analysis/       terrain indicators, forecast simulation, risk, alerts
  environment/    city/OSM, weather, DEM, cache, synthetic city, GIS imports
  optimization/   flood-aware Dijkstra/A* road routing
  simulation/     rainfall, infiltration, drainage, numerical solver
  visualization/  Folium city map and Plotly simulation views
data/sample/      synthetic demo configuration
tests/            provider, GIS, simulation, risk, route, and notification tests
```

The classic workspace uses Python. Streamlit and Folium provide the interface and
map rendering; the new Floodway interface is described in README.md.

## Tests

Run all tests in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Provider tests use mocked responses and do not require live services. Tests
cover cache behavior, input validation, forecast processing, terrain
reprojection, non-negative depths, mass accounting, risk thresholds,
impassable/unknown road segments, Dijkstra/A* route comparison, and
notification deduplication and delivery failures.

## Known gaps

The application does not yet ingest authoritative historical flood maps,
rain-gauge observations, river stages, soil measurements, drainage inventories,
live road closures, or a verified shelter registry. It does not run continuous
background updates while the browser is closed. These inputs require
city-specific data agreements or validated public services; their absence is
displayed rather than filled with fabricated values.
