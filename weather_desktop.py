from __future__ import annotations

import json
import math
import os
import threading
import time
import customtkinter as ctk
import numpy as np
import requests
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle

try:
    import geonamescache
    HAS_GEONAMES = True
except ImportError:
    HAS_GEONAMES = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

ctk.set_appearance_mode("System")  # "System", "Dark", or "Light"
ctk.set_default_color_theme("blue")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "globe_cache")
FAVORITES_FILE = os.path.join(BASE_DIR, "favorites.json")
DEFAULT_FAVORITES = [
    "Nazaré, Portugal",
    "Miami, United States",
    "Tokyo, Japan",
    "Sydney, Australia",
    "Kyrenia, Cyprus",
]

# Public-domain Earth imagery & Natural Earth borders (downloaded once and cached locally)
TEXTURE_URL = "https://cdn.jsdelivr.net/npm/three-globe/example/img/earth-blue-marble.jpg"
TOPO_URL = "https://cdn.jsdelivr.net/npm/three-globe/example/img/earth-topology.png"
BORDERS_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson"

# Zoom sequence thresholds for Provinces -> Smaller Counterparts handoff
COUNTERPART_FADE_START = 3.2   # Below this: ONLY provinces visible; counterparts 100% invisible
PROVINCE_DISAPPEAR_ZOOM = 4.6  # At/above this: Provinces 100% hidden; ONLY smaller counterparts visible

WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Moderate drizzle",
    55: "Dense drizzle", 56: "Freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Freezing rain", 67: "Heavy freezing rain", 71: "Slight snow",
    73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm w/ hail", 99: "Thunderstorm w/ heavy hail",
}

# Fallback cities (mix of provinces & smaller counterparts) used only if geonamescache is absent
FALLBACK_CITIES = [
    # (Full name, Short name, lat, lon, pop, is_province)
    ("Tokyo, Japan", "Tokyo", 35.676, 139.650, 37_000_000, True),
    ("Yokohama, Japan", "Yokohama", 35.444, 139.638, 3_750_000, False),
    ("Kamakura, Japan", "Kamakura", 35.319, 139.547, 172_000, False),
    ("New York, United States", "New York", 40.713, -74.006, 19_000_000, True),
    ("Yonkers, United States", "Yonkers", 40.931, -73.899, 211_000, False),
    ("London, United Kingdom", "London", 51.507, -0.128, 9_500_000, True),
    ("Brighton, United Kingdom", "Brighton", 50.822, -0.137, 290_000, False),
    ("Lisbon, Portugal", "Lisbon", 38.722, -9.139, 2_900_000, True),
    ("Nazaré, Portugal", "Nazaré", 39.601, -9.071, 15_000, False),
    ("Cascais, Portugal", "Cascais", 38.697, -9.422, 214_000, False),
    ("Nicosia, Cyprus", "Nicosia", 35.185, 33.382, 330_000, True),
    ("Kyrenia, Cyprus", "Kyrenia", 35.336, 33.319, 33_000, False),
    ("Limassol, Cyprus", "Limassol", 34.678, 33.041, 183_000, False),
    ("Istanbul, Turkey", "Istanbul", 41.008, 28.978, 15_500_000, True),
    ("İzmir, Turkey", "İzmir", 38.424, 27.143, 4_400_000, True),
    ("Çeşme, Turkey", "Çeşme", 38.323, 26.306, 48_000, False),
    ("Miami, United States", "Miami", 25.762, -80.192, 460_000, True),
    ("Key West, United States", "Key West", 24.555, -81.780, 26_000, False),
    ("Sydney, Australia", "Sydney", -33.869, 151.209, 5_300_000, True),
    ("Wollongong, Australia", "Wollongong", -34.427, 150.893, 305_000, False),
    ("Paris, France", "Paris", 48.857, 2.352, 11_000_000, True),
    ("Versailles, France", "Versailles", 48.805, 2.120, 85_000, False),
    ("Cairo, Egypt", "Cairo", 30.044, 31.236, 21_000_000, True),
    ("Rio de Janeiro, Brazil", "Rio de Janeiro", -22.907, -43.173, 13_600_000, True),
    ("Cape Town, South Africa", "Cape Town", -33.925, 18.424, 4_700_000, True),
    ("Honolulu, United States", "Honolulu", 21.307, -157.858, 350_000, True),
]

# High-resolution global wind grid: 13 latitudes x 24 longitudes = 312 live Open-Meteo points
# Fetched in 4 polite batches of 78 points each (well under Open-Meteo's 100/request batch cap)
WIND_GRID_LATS = np.linspace(-72.0, 72.0, 13, dtype=np.float64)    # 12-deg steps
WIND_GRID_LONS = np.linspace(-172.5, 172.5, 24, dtype=np.float64)  # 15-deg steps

# Representative ocean basin points for global live wave simulation (1 batched API call)
GLOBAL_OCEAN_STATIONS = [
    (52.0, -30.0), (40.0, -45.0), (38.0, -14.0), (26.0, -65.0), (24.0, -90.0),
    (12.0, -42.0), (-15.0, -25.0), (-36.0, -40.0), (-42.0, 5.0), (36.0, 18.0),
    (56.0, 4.0), (66.0, 2.0), (45.0, -155.0), (34.0, -130.0), (22.0, -162.0),
    (5.0, -135.0), (-18.0, -145.0), (-38.0, -110.0), (-44.0, -165.0),
    (36.0, 152.0), (22.0, 132.0), (14.0, 115.0), (-16.0, 162.0), (-34.0, 160.0),
    (-35.0, 110.0), (14.0, 62.0), (12.0, 88.0), (-14.0, 75.0), (-36.0, 55.0),
    (-50.0, 95.0), (34.5, 32.0), (43.0, 34.0),
]

# Offline fallback continent outlines (used only before Natural Earth GeoJSON caches)
FALLBACK_COASTS = [
    [(70, -162), (70, -140), (68, -105), (58, -94), (52, -80), (62, -74), (52, -56), (41, -70), (30, -81), (25, -80), (29, -90), (21, -97), (15, -84), (8, -78), (19, -105), (32, -117), (48, -124), (60, -145), (70, -162)],
    [(11, -75), (10, -62), (0, -50), (-5, -35), (-23, -43), (-38, -58), (-54, -68), (-50, -75), (-33, -72), (-15, -75), (-5, -81), (11, -75)],
    [(36, -6), (43, -9), (48, -5), (54, 8), (59, 11), (71, 26), (66, 42), (50, 55), (45, 35), (40, 26), (37, 23), (45, 14), (38, 15), (43, 5), (36, -6)],
    [(35, -6), (37, 10), (31, 32), (20, 37), (11, 51), (-5, 39), (-25, 35), (-35, 20), (-25, 15), (-5, 12), (6, 2), (5, -8), (15, -17), (28, -13), (35, -6)],
    [(42, 27), (50, 55), (72, 80), (72, 135), (66, 178), (52, 157), (40, 129), (31, 122), (21, 110), (10, 106), (1, 104), (16, 98), (22, 90), (8, 77), (24, 68), (27, 56), (13, 45), (31, 34), (42, 27)],
    [(-12, 131), (-17, 141), (-25, 153), (-38, 149), (-35, 136), (-35, 118), (-21, 115), (-12, 131)],
]


def _build_graticule() -> tuple[np.ndarray, np.ndarray]:
    lat_parts, lon_parts = [], []
    lon_sweep = np.radians(np.linspace(-180, 180, 97))
    for lat_deg in range(-60, 90, 30):
        lat_parts.append(np.append(np.full_like(lon_sweep, math.radians(lat_deg)), np.nan))
        lon_parts.append(np.append(lon_sweep, np.nan))
    lat_sweep = np.radians(np.linspace(-90, 90, 73))
    for lon_deg in range(-180, 180, 30):
        lat_parts.append(np.append(lat_sweep, np.nan))
        lon_parts.append(np.append(np.full_like(lat_sweep, math.radians(lon_deg)), np.nan))
    return np.concatenate(lat_parts), np.concatenate(lon_parts)


GRAT_LAT_CAT, GRAT_LON_CAT = _build_graticule()


def parse_geojson_borders(geojson_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Flatten Natural Earth GeoJSON rings into NaN-separated (lat_rad, lon_rad) arrays."""
    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    lat_parts = []
    lon_parts = []

    def add_ring(ring):
        if len(ring) < 2:
            return
        arr = np.asarray(ring, dtype=np.float64)
        lon_parts.append(np.append(np.radians(arr[:, 0]), np.nan))
        lat_parts.append(np.append(np.radians(arr[:, 1]), np.nan))

    for feat in data.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates") or []
        if gtype == "Polygon":
            for ring in coords:
                add_ring(ring)
        elif gtype == "MultiPolygon":
            for poly in coords:
                for ring in poly:
                    add_ring(ring)

    if not lat_parts:
        return np.array([]), np.array([])
    return np.concatenate(lat_parts), np.concatenate(lon_parts)


def fallback_borders_arrays() -> tuple[np.ndarray, np.ndarray]:
    lat_parts, lon_parts = [], []
    for ring in FALLBACK_COASTS:
        lats, lons = [], []
        for (la1, lo1), (la2, lo2) in zip(ring[:-1], ring[1:]):
            steps = max(1, int(math.hypot(la2 - la1, lo2 - lo1) / 3.0))
            for s in range(steps):
                t = s / steps
                lats.append(la1 + (la2 - la1) * t)
                lons.append(lo1 + (lo2 - lo1) * t)
        lats.append(ring[-1][0])
        lons.append(ring[-1][1])
        lat_parts.append(np.append(np.radians(lats), np.nan))
        lon_parts.append(np.append(np.radians(lons), np.nan))
    return np.concatenate(lat_parts), np.concatenate(lon_parts)


def load_world_cities() -> dict:
    """
    Load world cities and split into two distinct tiers:
      1. Provinces / States / Capitals (primary city per country+admin1code)
      2. Smaller Counterparts (secondary cities, districts, and towns)
    """
    records = []  # (full_name, short_name, lat, lon, pop, is_province)

    if HAS_GEONAMES:
        gc = None
        for pop_min in (5000, 15000):
            try:
                candidate = geonamescache.GeonamesCache(min_city_population=pop_min)
                _ = candidate.get_cities()
                gc = candidate
                break
            except (FileNotFoundError, OSError):
                continue
        if gc is None:
            gc = geonamescache.GeonamesCache()

        countries = gc.get_countries()
        raw_cities = list(gc.get_cities().values())

        # Determine the highest-population hub for each (countrycode, admin1code) province
        province_hub_id: dict[tuple[str, str], tuple[int, str]] = {}
        capital_names = {
            (cc, (info.get("capital") or "").strip().lower())
            for cc, info in countries.items()
            if info.get("capital")
        }

        for c in raw_cities:
            cc = c.get("countrycode", "")
            adm1 = str(c.get("admin1code", "") or "00")
            pop = int(c.get("population", 0))
            gid = str(c.get("geonameid", ""))
            key = (cc, adm1)
            if key not in province_hub_id or pop > province_hub_id[key][0]:
                province_hub_id[key] = (pop, gid)

        hub_gids = {gid for _, gid in province_hub_id.values()}

        for c in raw_cities:
            name = c.get("name", "")
            if not name:
                continue
            cc = c.get("countrycode", "")
            country = countries.get(cc, {}).get("name", cc)
            full_name = f"{name}, {country}" if country else name
            gid = str(c.get("geonameid", ""))
            is_prov = (gid in hub_gids) or ((cc, name.strip().lower()) in capital_names)
            records.append((
                full_name,
                name,
                float(c["latitude"]),
                float(c["longitude"]),
                int(c.get("population", 0)),
                is_prov,
            ))
    else:
        records = list(FALLBACK_CITIES)

    records.sort(key=lambda r: r[4], reverse=True)

    return {
        "names": [r[0] for r in records],
        "short_names": [r[1] for r in records],
        "search_keys": [r[0].lower() for r in records],
        "lats_deg": np.array([r[2] for r in records], dtype=np.float64),
        "lons_deg": np.array([r[3] for r in records], dtype=np.float64),
        "lats_rad": np.radians([r[2] for r in records]),
        "lons_rad": np.radians([r[3] for r in records]),
        "pops": np.array([r[4] for r in records], dtype=np.int64),
        "is_province": np.array([r[5] for r in records], dtype=bool),
        "count": len(records),
    }


def ortho_project(lat_rad: np.ndarray, lon_rad: np.ndarray, lat0_rad: float, lon0_rad: float):
    dlon = lon_rad - lon0_rad
    cos_lat = np.cos(lat_rad)
    sin_lat = np.sin(lat_rad)
    sin_lat0 = math.sin(lat0_rad)
    cos_lat0 = math.cos(lat0_rad)
    x = cos_lat * np.sin(dlon)
    y = cos_lat0 * sin_lat - sin_lat0 * cos_lat * np.cos(dlon)
    cos_c = sin_lat0 * sin_lat + cos_lat0 * cos_lat * np.cos(dlon)
    return x, y, cos_c


def ortho_inverse_vec(
    rx: np.ndarray,
    ry: np.ndarray,
    lat0_rad: float,
    lon0_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Singularity-free vectorized orthographic inverse projection for points inside unit disk."""
    pz = np.sqrt(np.maximum(0.0, 1.0 - rx * rx - ry * ry))
    sin_lat0 = math.sin(lat0_rad)
    cos_lat0 = math.cos(lat0_rad)
    sin_lat = pz * sin_lat0 + ry * cos_lat0
    proj_eq = pz * cos_lat0 - ry * sin_lat0
    lats = np.degrees(np.arcsin(np.clip(sin_lat, -1.0, 1.0)))
    lons = ((math.degrees(lon0_rad) + np.degrees(np.arctan2(rx, proj_eq)) + 180.0) % 360.0) - 180.0
    return lats, lons


def ortho_inverse(x: float, y: float, lat0_rad: float, lon0_rad: float) -> tuple[float, float] | None:
    if x * x + y * y > 1.0:
        return None
    la, lo = ortho_inverse_vec(np.array([x]), np.array([y]), lat0_rad, lon0_rad)
    return float(la[0]), float(lo[0])


def degrees_to_compass(deg) -> str:
    if deg is None:
        return "—"
    dirs = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
    ]
    return f"{round(deg)}° ({dirs[round((deg % 360) / 22.5) % 16]})"


def douglas_sea_state(wave_m: float) -> str:
    if wave_m <= 0.0:
        return "Calm (glassy)"
    if wave_m <= 0.1:
        return "Calm (rippled)"
    if wave_m <= 0.5:
        return "Smooth"
    if wave_m <= 1.25:
        return "Slight"
    if wave_m <= 2.5:
        return "Moderate"
    if wave_m <= 4.0:
        return "Rough"
    if wave_m <= 6.0:
        return "Very Rough"
    if wave_m <= 9.0:
        return "High"
    if wave_m <= 14.0:
        return "Very High"
    return "Phenomenal"


def wind_speed_to_rgba(speeds: np.ndarray) -> np.ndarray:
    """Meteorological wind speed color ramp (km/h): calm teal -> breeze green -> strong gold -> gale coral-magenta."""
    s = np.clip(speeds / 75.0, 0.0, 1.0)
    rgba = np.empty((len(s), 4), dtype=np.float32)

    # Piecewise smooth gradient
    # 0.0: (0.20, 0.78, 0.96)  0.35: (0.30, 0.95, 0.65)  0.65: (0.99, 0.82, 0.20)  1.0: (0.98, 0.25, 0.45)
    rgba[:, 0] = np.interp(s, [0.0, 0.35, 0.65, 1.0], [0.22, 0.30, 0.99, 0.98])
    rgba[:, 1] = np.interp(s, [0.0, 0.35, 0.65, 1.0], [0.80, 0.96, 0.82, 0.28])
    rgba[:, 2] = np.interp(s, [0.0, 0.35, 0.65, 1.0], [0.98, 0.66, 0.22, 0.52])
    rgba[:, 3] = np.clip(0.42 + 0.52 * s, 0.42, 0.95)
    return rgba


def wave_height_to_rgba(h_m: float, is_swell: bool = False) -> tuple[float, float, float, float]:
    if is_swell:
        return (0.99, 0.78, 0.22, min(0.95, 0.58 + 0.12 * h_m))
    if h_m < 0.6:
        return (0.28, 0.80, 0.99, 0.75)
    if h_m < 1.6:
        return (0.18, 0.90, 0.98, 0.86)
    if h_m < 3.0:
        return (0.62, 0.96, 1.00, 0.92)
    return (0.95, 0.86, 1.00, 0.97)


def make_procedural_earth_texture(width: int = 720, height: int = 360) -> np.ndarray:
    """Fallback bathymetry/biome equirectangular texture if offline or Pillow is missing."""
    lats = np.linspace(90.0, -90.0, height, dtype=np.float32)[:, None]
    lons = np.linspace(-180.0, 180.0, width, dtype=np.float32)[None, :]
    lat_r = np.radians(lats)
    lon_r = np.radians(lons)

    # Subtle bathymetry waves + polar ice caps
    pattern = (
        0.5
        + 0.25 * np.sin(lon_r * 3.0 + np.cos(lat_r * 2.0))
        + 0.25 * np.cos(lat_r * 4.0 - lon_r * 2.0)
    )
    img = np.zeros((height, width, 3), dtype=np.float32)
    img[..., 0] = 0.04 + 0.05 * pattern
    img[..., 1] = 0.17 + 0.11 * pattern
    img[..., 2] = 0.32 + 0.16 * pattern

    polar = np.clip((np.abs(lats) - 68.0) / 14.0, 0.0, 1.0)
    img = img * (1.0 - polar[..., None]) + np.array([0.82, 0.88, 0.93], dtype=np.float32) * polar[..., None]
    return np.clip(img, 0.0, 1.0)


def make_procedural_mars_texture(width: int = 720, height: int = 360) -> np.ndarray:
    """Create a deterministic, equirectangular Mars-like texture without external assets."""
    lats = np.linspace(90.0, -90.0, height, dtype=np.float32)[:, None]
    lons = np.linspace(-180.0, 180.0, width, dtype=np.float32)[None, :]
    lat_r = np.radians(lats)
    lon_r = np.radians(lons)

    terrain = (
        0.52 * np.sin(lon_r * 2.0 + lat_r * 3.0)
        + 0.31 * np.sin(lon_r * 5.0 - lat_r * 2.0)
        + 0.17 * np.cos(lon_r * 9.0 + lat_r * 7.0)
        + 0.11 * np.sin(lon_r * 17.0 - lat_r * 11.0)
    )
    basin = np.sin(lon_r * 1.35 + 0.8) * np.cos(lat_r * 2.2 - 0.4)
    dust = np.clip(terrain + basin * 0.35, -1.0, 1.0)

    img = np.zeros((height, width, 3), dtype=np.float32)
    img[..., 0] = 0.58 + 0.17 * dust
    img[..., 1] = 0.25 + 0.10 * dust
    img[..., 2] = 0.13 + 0.055 * dust

    # Dark volcanic plains and bright polar caps.
    dark_plain = np.clip(-terrain - 0.18, 0.0, 1.0)
    img[..., 0] -= dark_plain * 0.16
    img[..., 1] -= dark_plain * 0.10
    img[..., 2] -= dark_plain * 0.07
    polar = np.clip((np.abs(lats) - 66.0) / 14.0, 0.0, 1.0)
    img = img * (1.0 - polar[..., None]) + np.array([0.88, 0.82, 0.76], dtype=np.float32) * polar[..., None]
    return np.clip(img, 0.0, 1.0)


class WeatherGlobeApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Textured Global Weather, Wind & Wave Globe")
        self.geometry("1400x890")
        self.minsize(1040, 690)
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        os.makedirs(CACHE_DIR, exist_ok=True)

        # --- World Cities Database (Provinces vs. Smaller Counterparts) ---
        self.cities = load_world_cities()
        self.favorites = self.load_favorites()

        # --- Earth Texture & Natural Earth Borders ---
        self.earth_tex: np.ndarray = make_procedural_earth_texture()
        self.mars_tex: np.ndarray = make_procedural_mars_texture()
        self.planet_mode = "Earth"
        self.earth_topo: np.ndarray | None = None
        self.has_satellite_tex = False
        self.borders_lat, self.borders_lon = fallback_borders_arrays()
        self.has_hd_borders = False
        self._load_cached_assets_sync()

        # --- Globe Camera & Interaction State ---
        self.globe_lat0 = 35.2
        self.globe_lon0 = 26.0
        self.zoom = 1.0
        self.min_zoom = 1.0
        self.max_zoom = 24.0
        self.selected_loc: dict | None = None
        self.hovered_idx: int | None = None
        self.visible_city_screen: list[tuple[float, float, int]] = []

        self.dragging = False
        self.drag_moved = False
        self.drag_start_px: tuple[float, float] | None = None
        self.drag_last_data: tuple[float, float] | None = None
        self.drag_after_id: str | None = None
        self.globe_bg = None
        self.sidebar_visible = True
        self._sidebar_visible_before_mars = True
        self._sphere_geometry_cache: dict[
            tuple[int, float],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ] = {}

        # --- Dense Live Wind Field State (312-pt Global + Dynamic 49-pt Regional Mesh) ---
        self.wind_lock = threading.Lock()
        self.wind_u = np.zeros((len(WIND_GRID_LATS), len(WIND_GRID_LONS)), dtype=np.float64)
        self.wind_v = np.zeros((len(WIND_GRID_LATS), len(WIND_GRID_LONS)), dtype=np.float64)
        self._init_fallback_wind_grid()
        self.regional_wind: dict | None = None
        self.local_wind_override: tuple[float, float, float, float] | None = None
        self.regional_fetch_after_id: str | None = None
        self.regional_fetch_seq = 0
        self.last_regional_view: tuple[float, float, float] | None = None

        # High-density vectorized wind particles (spawned right on the visible hemisphere/viewport)
        self.rng = np.random.default_rng(19)
        self.n_wind = 1150
        self.trail_len = 6
        self.p_lat = np.zeros(self.n_wind, dtype=np.float64)
        self.p_lon = np.zeros(self.n_wind, dtype=np.float64)
        self.p_age = np.zeros(self.n_wind, dtype=np.int32)
        self.p_max_age = np.zeros(self.n_wind, dtype=np.int32)
        self.trail_lat = np.zeros((self.n_wind, self.trail_len), dtype=np.float64)
        self.trail_lon = np.zeros((self.n_wind, self.trail_len), dtype=np.float64)
        self._reset_all_wind_particles()

        # --- Live Wave Field State ---
        self.wave_lock = threading.Lock()
        self.global_wave_patches: list[dict] = []
        self.local_wave_patches: list[dict] = []
        self.sim_time = 0.0
        self.sim_paused = False
        self.show_wind = True
        self.show_waves = True
        self.anim_after_id: str | None = None

        # Animated blitted Matplotlib layers
        self.wind_lc = LineCollection([], linewidths=1.25, capstyle="round", zorder=10, animated=True)
        self.wave_lc = LineCollection([], linewidths=2.1, capstyle="round", zorder=11, animated=True)

        # --- Build Layout ---
        self._build_top_bar()
        self._build_favorites_bar()
        self._build_main_workspace()

        self.render_globe_static(capture_bg=False, fast=True)
        self.after(120, self._bootstrap_data)

    # =========================================================================
    # Earth Texture & Borders Caching
    # =========================================================================
    def _load_cached_assets_sync(self):
        tex_path = os.path.join(CACHE_DIR, "earth_blue_marble.jpg")
        mars_tex_path = os.path.join(CACHE_DIR, "mars_texture.jpg")
        topo_path = os.path.join(CACHE_DIR, "earth_topology.png")
        borders_path = os.path.join(CACHE_DIR, "ne_110m_admin_0_countries.geojson")

        if HAS_PIL and os.path.exists(tex_path):
            try:
                img = Image.open(tex_path).convert("RGB")
                if img.width > 2048:
                    img = img.resize((2048, 1024), Image.Resampling.BILINEAR)
                self.earth_tex = np.asarray(img, dtype=np.float32) / 255.0
                self.has_satellite_tex = True
            except Exception:
                pass

        if HAS_PIL and os.path.exists(mars_tex_path):
            try:
                img = Image.open(mars_tex_path).convert("RGB")
                if img.width > 2048:
                    img = img.resize((2048, 1024), Image.Resampling.BILINEAR)
                self.mars_tex = np.asarray(img, dtype=np.float32) / 255.0
            except Exception:
                pass

        if HAS_PIL and os.path.exists(topo_path):
            try:
                topo = Image.open(topo_path).convert("L")
                if topo.width > 2048:
                    topo = topo.resize((2048, 1024), Image.Resampling.BILINEAR)
                self.earth_topo = np.asarray(topo, dtype=np.float32) / 255.0
            except Exception:
                pass

        if os.path.exists(borders_path):
            try:
                blat, blon = parse_geojson_borders(borders_path)
                if len(blat) > 0:
                    self.borders_lat, self.borders_lon = blat, blon
                    self.has_hd_borders = True
            except Exception:
                pass

    def _download_missing_assets_worker(self):
        changed = False
        tex_path = os.path.join(CACHE_DIR, "earth_blue_marble.jpg")
        topo_path = os.path.join(CACHE_DIR, "earth_topology.png")
        borders_path = os.path.join(CACHE_DIR, "ne_110m_admin_0_countries.geojson")

        if HAS_PIL and not self.has_satellite_tex:
            try:
                r = requests.get(TEXTURE_URL, timeout=25)
                if r.ok and len(r.content) > 20_000:
                    with open(tex_path, "wb") as f:
                        f.write(r.content)
                    img = Image.open(tex_path).convert("RGB")
                    if img.width > 2048:
                        img = img.resize((2048, 1024), Image.Resampling.BILINEAR)
                    self.earth_tex = np.asarray(img, dtype=np.float32) / 255.0
                    self.has_satellite_tex = True
                    changed = True
            except Exception:
                pass

        if HAS_PIL and self.earth_topo is None:
            try:
                r = requests.get(TOPO_URL, timeout=25)
                if r.ok and len(r.content) > 10_000:
                    with open(topo_path, "wb") as f:
                        f.write(r.content)
                    topo = Image.open(topo_path).convert("L")
                    if topo.width > 2048:
                        topo = topo.resize((2048, 1024), Image.Resampling.BILINEAR)
                    self.earth_topo = np.asarray(topo, dtype=np.float32) / 255.0
                    changed = True
            except Exception:
                pass

        if not self.has_hd_borders:
            try:
                r = requests.get(BORDERS_URL, timeout=25)
                if r.ok and len(r.content) > 50_000:
                    with open(borders_path, "wb") as f:
                        f.write(r.content)
                    blat, blon = parse_geojson_borders(borders_path)
                    if len(blat) > 0:
                        self.borders_lat, self.borders_lon = blat, blon
                        self.has_hd_borders = True
                        changed = True
            except Exception:
                pass

        if changed:
            self.after(0, lambda: self.render_globe_static(capture_bg=True))

    # =========================================================================
    # UI Construction
    # =========================================================================
    def _build_top_bar(self):
        top = ctk.CTkFrame(
            self,
            fg_color="#111827",
            corner_radius=14,
            border_width=1,
            border_color="#1e293b",
        )
        top.pack(fill="x", padx=12, pady=(10, 4))

        title_block = ctk.CTkFrame(top, fg_color="transparent")
        title_block.pack(side="left", padx=(14, 18), pady=10)
        ctk.CTkLabel(
            title_block,
            text="MERGEN WEATHER",
            font=ctk.CTkFont(size=17, weight="bold"),
            text_color="#f8fafc",
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_block,
            text="Global live weather, wind & waves",
            font=ctk.CTkFont(size=11),
            text_color="#94a3b8",
        ).pack(anchor="w")

        controls = ctk.CTkFrame(top, fg_color="transparent")
        controls.pack(side="left", fill="x", expand=True, padx=(0, 10), pady=8)

        self.location_entry = ctk.CTkEntry(
            controls,
            placeholder_text=f"Search any of {self.cities['count']:,} cities or enter lat, lon...",
            fg_color="#0f172a",
            border_color="#334155",
            text_color="#e2e8f0",
            height=34,
        )
        self.location_entry.insert(0, "Nazaré, Portugal")
        self.location_entry.pack(side="left", padx=(10, 6), pady=7, fill="x", expand=True)
        self.location_entry.bind("<Return>", lambda _: self.start_fetch())

        self.unit_selector = ctk.CTkSegmentedButton(
            controls,
            values=["Metric", "US"],
            fg_color="#0f172a",
            selected_color="#2563eb",
            selected_hover_color="#1d4ed8",
            unselected_color="#1e293b",
            unselected_hover_color="#334155",
            command=lambda _: self.start_fetch(
                preset_loc=(
                    self.selected_loc["name"],
                    self.selected_loc["latitude"],
                    self.selected_loc["longitude"],
                ) if self.selected_loc else None
            ),
        )
        self.unit_selector.set("Metric")
        self.unit_selector.pack(side="left", padx=4, pady=7)

        self.fav_toggle_btn = ctk.CTkButton(
            controls,
            text="☆ Save",
            width=88,
            height=34,
            fg_color="#2563eb",
            hover_color="#1d4ed8",
            command=self.toggle_favorite,
        )
        self.fav_toggle_btn.pack(side="left", padx=4, pady=7)

        self.fetch_btn = ctk.CTkButton(
            controls,
            text="Search",
            width=92,
            height=34,
            fg_color="#0ea5e9",
            hover_color="#0284c7",
            command=self.start_fetch,
        )
        self.fetch_btn.pack(side="left", padx=4, pady=7)

        self.panel_toggle_btn = ctk.CTkButton(
            controls,
            text="Hide details ▸",
            width=118,
            height=34,
            fg_color="#1e293b",
            hover_color="#334155",
            command=self.toggle_sidebar,
        )
        self.panel_toggle_btn.pack(side="right", padx=(6, 10), pady=7)

    def _build_favorites_bar(self):
        bar_row = ctk.CTkFrame(self, fg_color="transparent")
        bar_row.pack(fill="x", padx=12, pady=(0, 4))

        self.fav_bar = ctk.CTkFrame(bar_row, fg_color="transparent")
        self.fav_bar.pack(side="left", fill="x", expand=True)
        self.render_favorites_bar()

        self.status_label = ctk.CTkLabel(
            bar_row,
            text="Downloading satellite texture & live wind grid...",
            text_color="#94a3b8",
            font=ctk.CTkFont(size=12),
            fg_color="#111827",
            corner_radius=8,
            wraplength=500,
            anchor="e",
        )
        self.status_label.pack(side="right", padx=8, pady=3, ipadx=10, ipady=5)

    def _build_main_workspace(self):
        self.workspace = ctk.CTkFrame(self, fg_color="transparent")
        self.workspace.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self.workspace.grid_rowconfigure(0, weight=1)
        self.workspace.grid_columnconfigure(0, weight=4)
        self.workspace.grid_columnconfigure(1, weight=0)

        # --- LEFT: Large Textured Zoomable 3D Globe ---
        self.globe_panel = ctk.CTkFrame(
            self.workspace,
            fg_color="#050b16",
            corner_radius=12,
            border_width=1,
            border_color="#1e293b",
        )
        self.globe_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        # Top HUD: Simulation Toggles, Active Tier Badge, Zoom Controls
        hud_top = ctk.CTkFrame(
            self.globe_panel,
            fg_color="#111827",
            corner_radius=10,
            border_width=1,
            border_color="#1e293b",
        )
        hud_top.pack(fill="x", padx=10, pady=(8, 2))

        self.wind_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            hud_top, text="💨 Wind Sim", variable=self.wind_var,
            checkbox_width=18, checkbox_height=18, width=102,
            command=self.on_sim_toggle,
        ).pack(side="left", padx=(10, 6), pady=6)

        self.wave_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            hud_top, text="🌊 Wave Sim", variable=self.wave_var,
            checkbox_width=18, checkbox_height=18, width=106,
            command=self.on_sim_toggle,
        ).pack(side="left", padx=6, pady=6)

        self.pause_btn = ctk.CTkButton(
            hud_top, text="⏸ Pause", width=76, height=26,
            fg_color="#1e3a5f", command=self.toggle_sim_pause,
        )
        self.pause_btn.pack(side="left", padx=6, pady=6)

        ctk.CTkLabel(
            hud_top,
            text="Planet:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#94a3b8",
        ).pack(side="left", padx=(10, 3), pady=6)
        self.planet_selector = ctk.CTkSegmentedButton(
            hud_top,
            values=["Earth", "Mars"],
            width=112,
            height=26,
            fg_color="#0f172a",
            selected_color="#b45309",
            selected_hover_color="#92400e",
            unselected_color="#1e293b",
            unselected_hover_color="#334155",
            command=self.set_planet_mode,
        )
        self.planet_selector.set("Earth")
        self.planet_selector.pack(side="left", padx=(0, 8), pady=6)

        # Live Tier Indicator (Shows Provinces -> Counterparts zoom sequence)
        self.tier_badge = ctk.CTkLabel(
            hud_top,
            text="🟠 Provinces  (Zoom ≥ 3.2x for local towns)",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#fb923c",
        )
        self.tier_badge.pack(side="left", padx=14)

        # Zoom Controls
        ctk.CTkButton(hud_top, text="Reset", width=54, height=26, fg_color="#1e293b", command=self.reset_zoom).pack(side="right", padx=(4, 8), pady=6)
        ctk.CTkButton(hud_top, text="+", width=30, height=26, fg_color="#1e293b", command=lambda: self.adjust_zoom(1.38)).pack(side="right", padx=2, pady=6)
        self.zoom_label = ctk.CTkLabel(hud_top, text="1.0x", width=46, font=ctk.CTkFont(size=12, weight="bold"))
        self.zoom_label.pack(side="right", padx=2)
        ctk.CTkButton(hud_top, text="−", width=30, height=26, fg_color="#1e293b", command=lambda: self.adjust_zoom(1.0 / 1.38)).pack(side="right", padx=2, pady=6)

        # Big Matplotlib Globe Canvas
        self.globe_fig = Figure(figsize=(8.8, 7.6), dpi=100, facecolor="#050b16")
        self.globe_ax = self.globe_fig.add_subplot(111)
        self.globe_canvas = FigureCanvasTkAgg(self.globe_fig, master=self.globe_panel)
        self.globe_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=2)

        self.globe_canvas.mpl_connect("button_press_event", self.on_globe_press)
        self.globe_canvas.mpl_connect("motion_notify_event", self.on_globe_motion)
        self.globe_canvas.mpl_connect("button_release_event", self.on_globe_release)
        self.globe_canvas.mpl_connect("scroll_event", self.on_globe_scroll)
        self.globe_canvas.mpl_connect("resize_event", self.on_globe_resize)

        # Bottom HUD: Region Jumps + Wind/Dot Legend
        hud_bot = ctk.CTkFrame(
            self.globe_panel,
            fg_color="#111827",
            corner_radius=10,
            border_width=1,
            border_color="#1e293b",
        )
        hud_bot.pack(fill="x", padx=10, pady=(2, 8))

        for label, lat, lon in [
            ("Americas", 22.0, -90.0),
            ("Europe/Med", 39.0, 18.0),
            ("Asia/Oceania", 14.0, 118.0),
            ("Pacific", 8.0, -155.0),
        ]:
            ctk.CTkButton(
                hud_bot, text=label, height=24, width=88,
                fg_color="#1e293b", hover_color="#334155",
                font=ctk.CTkFont(size=11),
                command=lambda la=lat, lo=lon: self.jump_globe_to(la, lo),
            ).pack(side="left", padx=3, pady=5)

        self.wind_res_label = ctk.CTkLabel(
            hud_bot,
            text="Wind: Loading 312-pt Global Grid...  •  🟠 Provinces → 🔵 Local Towns  •  Teal→Green→Gold→Red: Wind",
            text_color="#94a3b8",
            font=ctk.CTkFont(size=11),
        )
        self.wind_res_label.pack(side="right", padx=10)

        # --- RIGHT: Compact Scrollable Weather, Wave Details & City Finder ---
        self.sidebar = ctk.CTkScrollableFrame(
            self.workspace,
            width=365,
            fg_color="#0f172a",
            corner_radius=12,
            border_width=1,
            border_color="#1e293b",
            scrollbar_button_color="#334155",
            scrollbar_button_hover_color="#475569",
        )
        self.sidebar.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        sidebar_header = ctk.CTkFrame(
            self.sidebar,
            fg_color="#111827",
            corner_radius=12,
            border_width=1,
            border_color="#1e293b",
        )
        sidebar_header.pack(fill="x", pady=(2, 8))
        ctk.CTkLabel(
            sidebar_header,
            text="Weather details",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color="#f8fafc",
        ).pack(anchor="w", padx=12, pady=(10, 1))
        ctk.CTkLabel(
            sidebar_header,
            text="Live conditions, marine telemetry and 7-day outlook",
            font=ctk.CTkFont(size=11),
            text_color="#94a3b8",
        ).pack(anchor="w", padx=12, pady=(0, 10))

        w_card = ctk.CTkFrame(
            self.sidebar,
            fg_color="#111827",
            corner_radius=12,
            border_width=1,
            border_color="#1e293b",
        )
        w_card.pack(fill="x", pady=(2, 6))

        self.city_label = ctk.CTkLabel(w_card, text="—", font=ctk.CTkFont(size=18, weight="bold"), wraplength=330, justify="left")
        self.city_label.pack(anchor="w", padx=12, pady=(10, 1))

        self.coords_label = ctk.CTkLabel(w_card, text="", text_color="gray", font=ctk.CTkFont(size=11))
        self.coords_label.pack(anchor="w", padx=12, pady=(0, 6))

        temp_row = ctk.CTkFrame(w_card, fg_color="transparent")
        temp_row.pack(fill="x", padx=12)
        self.temp_label = ctk.CTkLabel(temp_row, text="--°", font=ctk.CTkFont(size=36, weight="bold"))
        self.temp_label.pack(side="left")
        self.conditions_label = ctk.CTkLabel(temp_row, text="", font=ctk.CTkFont(size=14), wraplength=180, justify="left")
        self.conditions_label.pack(side="left", padx=(12, 0))

        self.feels_humidity_label = ctk.CTkLabel(w_card, text="Feels Like: --  |  Humidity: --", font=ctk.CTkFont(size=12))
        self.feels_humidity_label.pack(anchor="w", padx=12, pady=(4, 2))

        self.wind_label = ctk.CTkLabel(w_card, text="💨 Wind: --", font=ctk.CTkFont(size=12, weight="bold"))
        self.wind_label.pack(anchor="w", padx=12, pady=2)

        self.gust_label = ctk.CTkLabel(w_card, text="Gusts: --", text_color="gray", font=ctk.CTkFont(size=11))
        self.gust_label.pack(anchor="w", padx=12, pady=(0, 10))

        # Sea & Wave Card
        m_card = ctk.CTkFrame(
            self.sidebar,
            fg_color="#111827",
            corner_radius=12,
            border_width=1,
            border_color="#1e293b",
        )
        m_card.pack(fill="x", pady=6)

        ctk.CTkLabel(m_card, text="🌊 Sea & Wave Telemetry", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=12, pady=(10, 2))
        self.marine_status_label = ctk.CTkLabel(m_card, text="Checking coastal wave data...", text_color="gray", font=ctk.CTkFont(size=11), wraplength=325, justify="left")
        self.marine_status_label.pack(anchor="w", padx=12, pady=(0, 4))

        self.wave_height_label = ctk.CTkLabel(m_card, text="--", font=ctk.CTkFont(size=24, weight="bold"), text_color="#38bdf8")
        self.wave_height_label.pack(anchor="w", padx=12)

        self.wave_details_label = ctk.CTkLabel(m_card, text="Direction: --  |  Period: --", font=ctk.CTkFont(size=12), justify="left")
        self.wave_details_label.pack(anchor="w", padx=12, pady=2)

        self.swell_sst_label = ctk.CTkLabel(m_card, text="Swell: --  |  Sea Temp: --", text_color="gray", font=ctk.CTkFont(size=11), justify="left")
        self.swell_sst_label.pack(anchor="w", padx=12, pady=(0, 10))

        # 7-Day Temperature Chart
        c_card = ctk.CTkFrame(
            self.sidebar,
            fg_color="#111827",
            corner_radius=12,
            border_width=1,
            border_color="#1e293b",
        )
        c_card.pack(fill="x", pady=6)
        ctk.CTkLabel(c_card, text="7-Day Temperature", font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=12, pady=(8, 0))
        self.chart_fig = Figure(figsize=(3.4, 1.75), dpi=96)
        self.chart_ax = self.chart_fig.add_subplot(111)
        self.chart_canvas = FigureCanvasTkAgg(self.chart_fig, master=c_card)
        self.chart_canvas.get_tk_widget().pack(fill="x", padx=6, pady=(2, 8))

        # 7-Day Forecast Rows
        self.forecast_container = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.forecast_container.pack(fill="x", pady=4)

        # Offline All-Cities Quick Search
        dir_card = ctk.CTkFrame(
            self.sidebar,
            fg_color="#111827",
            corner_radius=12,
            border_width=1,
            border_color="#1e293b",
        )
        dir_card.pack(fill="x", pady=(6, 4))

        n_prov = int(np.sum(self.cities["is_province"]))
        n_sub = self.cities["count"] - n_prov
        ctk.CTkLabel(
            dir_card,
            text=f"World Directory ({n_prov:,} 🟠 Prov • {n_sub:,} 🔵 Local)",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(anchor="w", padx=10, pady=(8, 4))

        self.city_filter_entry = ctk.CTkEntry(dir_card, placeholder_text="Filter any province or town...")
        self.city_filter_entry.pack(fill="x", padx=10, pady=(0, 6))
        self.city_filter_entry.bind("<KeyRelease>", lambda _: self.render_city_directory())

        self.city_list_frame = ctk.CTkFrame(dir_card, fg_color="transparent")
        self.city_list_frame.pack(fill="x", padx=8, pady=(0, 8))
        self.render_city_directory()

        ctk.CTkLabel(
            self.sidebar,
            text="Weather & marine data: Open-Meteo.com (CC BY 4.0). Earth: NASA Blue Marble & Natural Earth.",
            text_color="gray",
            font=ctk.CTkFont(size=10),
            wraplength=330,
        ).pack(pady=(4, 6))

    def toggle_sidebar(self):
        if self.planet_mode == "Mars":
            return
        self._set_sidebar_visible(not self.sidebar_visible)

    def _set_sidebar_visible(self, visible: bool):
        self.sidebar_visible = visible
        if visible:
            self.sidebar.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
            self.panel_toggle_btn.configure(text="Hide details ▸")
        else:
            self.sidebar.grid_remove()
            self.panel_toggle_btn.configure(text="◂ Show details")
        self.globe_bg = None

    # =========================================================================
    # Startup Bootstrap & High-Accuracy Global + Regional Wind Fetching
    # =========================================================================
    def _bootstrap_data(self):
        self.render_globe_static(capture_bg=True)
        self.schedule_anim_tick()
        threading.Thread(target=self._download_missing_assets_worker, daemon=True).start()
        threading.Thread(target=self.fetch_global_fields_worker, daemon=True).start()
        self.start_fetch(preset_loc=("Nazaré, Portugal", 39.601, -9.071), recenter=True)

    def _init_fallback_wind_grid(self):
        """Temporary trade winds & westerlies shown only for the ~2s while live Open-Meteo grid downloads."""
        for i, lat in enumerate(WIND_GRID_LATS):
            u_base = -20.0 if abs(lat) < 25 else 28.0
            for j, lon in enumerate(WIND_GRID_LONS):
                self.wind_u[i, j] = u_base + 6.0 * math.cos(math.radians(lon * 2.0 + lat))
                self.wind_v[i, j] = 7.0 * math.sin(math.radians(lon * 3.0 - lat))

    def fetch_global_fields_worker(self):
        """
        Fetch high-resolution live global wind grid (312 points in 4 polite batches of 78)
        and 32 global ocean wave stations (1 batch).
        """
        n_lats = len(WIND_GRID_LATS)
        n_lons = len(WIND_GRID_LONS)
        coords = [(i, j, WIND_GRID_LATS[i], WIND_GRID_LONS[j]) for i in range(n_lats) for j in range(n_lons)]
        batch_size = 78  # 312 / 4 = 78 (strictly below Open-Meteo's 100/request limit)

        loaded_pts = 0
        for start in range(0, len(coords), batch_size):
            batch = coords[start : start + batch_size]
            try:
                resp = requests.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": ",".join(f"{c[2]:.2f}" for c in batch),
                        "longitude": ",".join(f"{c[3]:.2f}" for c in batch),
                        "current": "wind_speed_10m,wind_direction_10m",
                        "wind_speed_unit": "kmh",
                    },
                    timeout=20,
                )
                if resp.ok:
                    raw = resp.json()
                    items = raw if isinstance(raw, list) else [raw]
                    if len(items) == len(batch):
                        with self.wind_lock:
                            for (i, j, _, _), item in zip(batch, items):
                                cur = item.get("current", {})
                                spd = cur.get("wind_speed_10m") or 0.0
                                d = cur.get("wind_direction_10m") or 0.0
                                rad = math.radians(d)
                                self.wind_u[i, j] = -spd * math.sin(rad)
                                self.wind_v[i, j] = -spd * math.cos(rad)
                        loaded_pts += len(batch)
                        self.after(0, self._update_wind_status_label, f"Live 312-pt Global ({loaded_pts}/312)")
            except requests.RequestException:
                pass
            time.sleep(0.16)  # Polite spacing for Open-Meteo single-concurrency limit

        if loaded_pts == len(coords):
            self.after(0, self._update_wind_status_label, "Live 312-pt Global Grid")

        # Global Ocean Wave Basins (1 batch)
        try:
            o_lats = [p[0] for p in GLOBAL_OCEAN_STATIONS]
            o_lons = [p[1] for p in GLOBAL_OCEAN_STATIONS]
            m_resp = requests.get(
                "https://marine-api.open-meteo.com/v1/marine",
                params={
                    "latitude": ",".join(f"{v:.2f}" for v in o_lats),
                    "longitude": ",".join(f"{v:.2f}" for v in o_lons),
                    "current": "wave_height,wave_direction,wave_period",
                    "length_unit": "metric",
                    "cell_selection": "sea",
                },
                timeout=20,
            )
            if m_resp.ok:
                raw = m_resp.json()
                items = raw if isinstance(raw, list) else [raw]
                patches = []
                for idx, item in enumerate(items):
                    cur = item.get("current", {})
                    wh = cur.get("wave_height")
                    wp = cur.get("wave_period")
                    wd = cur.get("wave_direction")
                    if wh is not None and wh > 0.05:
                        patches.append({
                            "lat": item.get("latitude", o_lats[idx]),
                            "lon": item.get("longitude", o_lons[idx]),
                            "H": float(wh),
                            "T": float(wp if wp and wp > 1.0 else 7.0),
                            "dir": float(wd if wd is not None else 0.0),
                            "is_swell": False,
                            "local": False,
                        })
                with self.wave_lock:
                    self.global_wave_patches = patches
        except requests.RequestException:
            pass

    def _update_wind_status_label(self, wind_tag: str):
        self.wind_res_label.configure(
            text=f"Wind: {wind_tag}  •  🟠 Provinces → 🔵 Local Towns  •  Teal→Green→Gold→Red: Speed"
        )

    def schedule_regional_wind_refresh(self):
        """When zoomed in (>= 2.0x), debounce a live 7x7 (49-point) regional wind mesh fetch."""
        if self.regional_fetch_after_id is not None:
            try:
                self.after_cancel(self.regional_fetch_after_id)
            except Exception:
                pass
            self.regional_fetch_after_id = None

        if self.zoom < 2.0:
            return

        # Skip redundant refetch if view barely moved
        if self.last_regional_view is not None:
            prev_lat, prev_lon, prev_z = self.last_regional_view
            span = 52.0 / self.zoom
            dlon = abs(((self.globe_lon0 - prev_lon + 180.0) % 360.0) - 180.0)
            if abs(self.globe_lat0 - prev_lat) < span * 0.25 and dlon < span * 0.25 and abs(self.zoom - prev_z) / prev_z < 0.32:
                return

        self.regional_fetch_after_id = self.after(650, self._trigger_regional_wind_fetch)

    def _trigger_regional_wind_fetch(self):
        self.regional_fetch_after_id = None
        if self.zoom < 2.0:
            return
        self.regional_fetch_seq += 1
        seq = self.regional_fetch_seq
        lat_c, lon_c, z = self.globe_lat0, self.globe_lon0, self.zoom
        self.last_regional_view = (lat_c, lon_c, z)
        threading.Thread(target=self._fetch_regional_wind_worker, args=(seq, lat_c, lon_c, z), daemon=True).start()

    def _fetch_regional_wind_worker(self, seq: int, lat_c: float, lon_c: float, zoom_lvl: float):
        """Fetch a live 7x7 (49-point) high-resolution Open-Meteo wind grid for the zoomed viewport."""
        half_lat = max(1.8, min(28.0, 56.0 / zoom_lvl))
        cos_c = max(0.28, math.cos(math.radians(lat_c)))
        half_lon = max(2.2, min(42.0, half_lat / cos_c))

        lat_min = max(-80.0, lat_c - half_lat)
        lat_max = min(80.0, lat_c + half_lat)
        if lat_max - lat_min < 1.0:
            return

        grid_n = 7
        lats = np.linspace(lat_min, lat_max, grid_n)
        dlons = np.linspace(-half_lon, half_lon, grid_n)

        req_lats = []
        req_lons = []
        for la in lats:
            for dlo in dlons:
                req_lats.append(la)
                req_lons.append(((lon_c + dlo + 180.0) % 360.0) - 180.0)

        try:
            resp = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": ",".join(f"{v:.3f}" for v in req_lats),
                    "longitude": ",".join(f"{v:.3f}" for v in req_lons),
                    "current": "wind_speed_10m,wind_direction_10m",
                    "wind_speed_unit": "kmh",
                },
                timeout=18,
            )
            if not resp.ok or seq != self.regional_fetch_seq:
                return
            raw = resp.json()
            items = raw if isinstance(raw, list) else [raw]
            if len(items) != grid_n * grid_n:
                return

            reg_u = np.zeros((grid_n, grid_n), dtype=np.float64)
            reg_v = np.zeros((grid_n, grid_n), dtype=np.float64)
            idx = 0
            for i in range(grid_n):
                for j in range(grid_n):
                    cur = items[idx].get("current", {})
                    spd = cur.get("wind_speed_10m") or 0.0
                    d = cur.get("wind_direction_10m") or 0.0
                    rad = math.radians(d)
                    reg_u[i, j] = -spd * math.sin(rad)
                    reg_v[i, j] = -spd * math.cos(rad)
                    idx += 1

            with self.wind_lock:
                self.regional_wind = {
                    "lat_min": float(lat_min),
                    "lat_max": float(lat_max),
                    "lon_center": float(lon_c),
                    "half_lon": float(half_lon),
                    "n": grid_n,
                    "u": reg_u,
                    "v": reg_v,
                }
            res_deg = (lat_max - lat_min) / (grid_n - 1)
            self.after(0, self._update_wind_status_label, f"HD Regional Wind ({res_deg:.1f}° mesh)")
        except requests.RequestException:
            pass

    # =========================================================================
    # Favorites & City Directory
    # =========================================================================
    def load_favorites(self) -> list:
        if os.path.exists(FAVORITES_FILE):
            try:
                with open(FAVORITES_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
            except (OSError, json.JSONDecodeError):
                pass
        return DEFAULT_FAVORITES.copy()

    def save_favorites(self):
        try:
            with open(FAVORITES_FILE, "w", encoding="utf-8") as f:
                json.dump(self.favorites, f, indent=2)
        except OSError:
            pass

    def render_favorites_bar(self):
        for w in self.fav_bar.winfo_children():
            w.destroy()
        ctk.CTkLabel(self.fav_bar, text="Favorites:", text_color="gray", font=ctk.CTkFont(size=12)).pack(side="left", padx=(2, 5))
        for city in self.favorites:
            ctk.CTkButton(
                self.fav_bar, text=city, height=22, width=20,
                font=ctk.CTkFont(size=11),
                fg_color=("gray80", "gray25"), text_color=("black", "white"),
                hover_color=("gray70", "gray35"),
                command=lambda c=city: self.select_favorite(c),
            ).pack(side="left", padx=2)
        self.update_fav_button_label()

    def update_fav_button_label(self):
        current = self.location_entry.get().strip()
        if current in self.favorites:
            self.fav_toggle_btn.configure(text="★ Saved", fg_color="#2e7d32")
        else:
            self.fav_toggle_btn.configure(text="☆ Save", fg_color="#3b5998")

    def toggle_favorite(self):
        city = self.location_entry.get().strip()
        if not city:
            return
        if city in self.favorites:
            self.favorites.remove(city)
        else:
            self.favorites.append(city)
        self.save_favorites()
        self.render_favorites_bar()

    def select_favorite(self, city: str):
        self.location_entry.delete(0, "end")
        self.location_entry.insert(0, city)
        idx = self.find_local_city_index(city)
        if idx is not None:
            self.start_fetch(
                preset_loc=(self.cities["names"][idx], float(self.cities["lats_deg"][idx]), float(self.cities["lons_deg"][idx])),
                recenter=True,
            )
        else:
            self.start_fetch(recenter=True)

    def find_local_city_index(self, query: str) -> int | None:
        q = query.strip().lower()
        if not q:
            return None
        for i, key in enumerate(self.cities["search_keys"]):
            if key == q or self.cities["short_names"][i].lower() == q:
                return i
        for i, key in enumerate(self.cities["search_keys"]):
            if key.startswith(q):
                return i
        return None

    def render_city_directory(self):
        q = self.city_filter_entry.get().strip().lower()
        for w in self.city_list_frame.winfo_children():
            w.destroy()

        matches = []
        for i, key in enumerate(self.cities["search_keys"]):
            if not q or q in key:
                matches.append(i)
                if len(matches) >= 16:
                    break

        if not matches:
            ctk.CTkLabel(
                self.city_list_frame,
                text="No offline match — press Enter in top bar to geocode.",
                text_color="gray",
                font=ctk.CTkFont(size=11),
            ).pack(pady=4)
            return

        for i in matches:
            name = self.cities["names"][i]
            lat = float(self.cities["lats_deg"][i])
            lon = float(self.cities["lons_deg"][i])
            is_prov = bool(self.cities["is_province"][i])
            dot = "🟠 " if is_prov else "🔵 "
            ctk.CTkButton(
                self.city_list_frame,
                text=f"{dot}{name}",
                anchor="w",
                height=26,
                font=ctk.CTkFont(size=12),
                fg_color=("gray84", "gray24"),
                text_color=("black", "white"),
                hover_color=("gray72", "gray34"),
                command=lambda n=name, la=lat, lo=lon, p=is_prov: self.select_city_and_focus(n, la, lo, p),
            ).pack(fill="x", pady=1)

    def select_city_and_focus(self, name: str, lat: float, lon: float, is_prov: bool):
        self.location_entry.delete(0, "end")
        self.location_entry.insert(0, name)
        # Zoom directly to the matching tier so the dot is visible
        target_zoom = 2.4 if is_prov else max(self.zoom, 5.5)
        self.zoom = max(self.min_zoom, min(self.max_zoom, target_zoom))
        self.zoom_label.configure(text=f"{self.zoom:.1f}x")
        self.start_fetch(preset_loc=(name, lat, lon), recenter=True)

    # =========================================================================
    # Textured 3D Orthographic Sphere Renderer + Province/Counterpart Sequence
    # =========================================================================
    def _render_textured_sphere_image(
        self,
        view_half: float,
        lat0: float,
        lon0: float,
        fast: bool,
        texture: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Inverse-project the equirectangular Earth satellite texture onto the 3D orthographic sphere
        with directional solar lighting, optional terrain bump shading, and atmospheric limb glow.
        """
        res = 200 if fast else 520
        rgba = np.zeros((res, res, 4), dtype=np.float32)
        geometry_key = (res, float(view_half))
        geometry = self._sphere_geometry_cache.get(geometry_key)
        if geometry is None:
            lin = np.linspace(-view_half, view_half, res, dtype=np.float32)
            xx, yy = np.meshgrid(lin, lin)
            r2 = xx * xx + yy * yy
            inside = r2 <= 1.0
            px = xx[inside]
            py = yy[inside]
            pz = np.sqrt(np.maximum(0.0, 1.0 - r2[inside]))

            ndotl = np.clip(-0.32 * px + 0.34 * py + 0.88 * pz, 0.0, 1.0)
            shade = (0.36 + 0.74 * ndotl)[:, None]
            rim = np.power(np.clip(1.0 - pz, 0.0, 1.0), 3.4)[:, None]
            r_dist = np.sqrt(r2[inside])
            edge_px = (1.0 - r_dist) * (res / (2.0 * view_half))
            geometry = (inside, px, py, pz, shade, rim, edge_px, r2[inside])
            if len(self._sphere_geometry_cache) >= 2:
                self._sphere_geometry_cache.clear()
            self._sphere_geometry_cache[geometry_key] = geometry

        inside, px, py, pz, shade, rim, edge_px, _ = geometry
        if not np.any(inside):
            return rgba

        sin_lat0 = math.sin(lat0)
        cos_lat0 = math.cos(lat0)
        sin_lat = pz * sin_lat0 + py * cos_lat0
        proj_eq = pz * cos_lat0 - py * sin_lat0
        lat = np.arcsin(np.clip(sin_lat, -1.0, 1.0))
        lon = ((lon0 + np.arctan2(px, proj_eq) + math.pi) % (2.0 * math.pi)) - math.pi

        tex = self.earth_tex if texture is None else texture
        h_tex, w_tex = tex.shape[:2]
        u = ((lon + math.pi) / (2.0 * math.pi)) * (w_tex - 1)
        v = ((math.pi * 0.5 - lat) / math.pi) * (h_tex - 1)

        if fast:
            ui = np.clip(np.rint(u).astype(np.int32), 0, w_tex - 1)
            vi = np.clip(np.rint(v).astype(np.int32), 0, h_tex - 1)
            rgb = tex[vi, ui]
        else:
            # Smooth bilinear texture filtering for crisp high-zoom detail
            u0 = np.floor(u).astype(np.int32)
            v0 = np.floor(v).astype(np.int32)
            u1 = (u0 + 1) % w_tex
            v1 = np.minimum(v0 + 1, h_tex - 1)
            du = (u - u0)[:, None]
            dv = (v - v0)[:, None]
            rgb = (
                (1.0 - du) * (1.0 - dv) * tex[v0, u0]
                + du * (1.0 - dv) * tex[v0, u1]
                + (1.0 - du) * dv * tex[v1, u0]
                + du * dv * tex[v1, u1]
            )

        # Optional topography relief shading (mountains & ocean trenches)
        if texture is None and self.earth_topo is not None and not fast:
            th, tw = self.earth_topo.shape
            tu = np.clip(np.rint(((lon + math.pi) / (2.0 * math.pi)) * (tw - 1)).astype(np.int32), 0, tw - 1)
            tv = np.clip(np.rint(((math.pi * 0.5 - lat) / math.pi) * (th - 1)).astype(np.int32), 0, th - 1)
            tu_e = (tu + 1) % tw
            tv_s = np.minimum(tv + 1, th - 1)
            grad_e = self.earth_topo[tv, tu_e] - self.earth_topo[tv, tu]
            grad_s = self.earth_topo[tv_s, tu] - self.earth_topo[tv, tu]
            relief = np.clip(1.0 + 1.35 * (grad_e - grad_s), 0.72, 1.32)[:, None]
            rgb = rgb * relief

        rgb = rgb * shade

        # Subtle Atmospheric Fresnel Limb Glow
        atmo = np.array([0.24, 0.68, 0.98], dtype=np.float32)
        rgb = np.clip(rgb * (1.0 - 0.55 * rim) + atmo * (0.62 * rim), 0.0, 1.0)

        # Anti-aliased outer sphere edge
        alpha = np.clip(edge_px, 0.0, 1.0)

        rgba[inside, :3] = rgb
        rgba[inside, 3] = alpha
        return rgba

    def _compute_tier_alphas(self) -> tuple[float, float]:
        """
        Zoom sequence:
          - zoom < COUNTERPART_FADE_START (3.2x): Provinces = 1.0, Counterparts = 0.0 (invisible)
          - 3.2x <= zoom < PROVINCE_DISAPPEAR_ZOOM (4.6x): Smooth handoff (Provinces fade out, Counterparts fade in)
          - zoom >= PROVINCE_DISAPPEAR_ZOOM (4.6x): Provinces = 0.0 (disappeared), Counterparts = 1.0
        """
        if self.zoom < COUNTERPART_FADE_START:
            return 1.0, 0.0
        if self.zoom >= PROVINCE_DISAPPEAR_ZOOM:
            return 0.0, 1.0
        t = (self.zoom - COUNTERPART_FADE_START) / (PROVINCE_DISAPPEAR_ZOOM - COUNTERPART_FADE_START)
        return 1.0 - t, t

    def _update_tier_badge(self, prov_alpha: float, sub_alpha: float):
        if sub_alpha <= 0.01:
            self.tier_badge.configure(
                text=f"🟠 Provinces  (Zoom ≥ {COUNTERPART_FADE_START:.1f}x for local towns)",
                text_color="#fb923c",
            )
        elif prov_alpha <= 0.01:
            self.tier_badge.configure(
                text="🔵 Local Cities & Towns  (Provinces hidden)",
                text_color="#22d3ee",
            )
        else:
            self.tier_badge.configure(
                text="🟠→🔵 Switching: Provinces fading out, Local Towns appearing...",
                text_color="#facc15",
            )

    def jump_globe_to(self, lat: float, lon: float):
        self.globe_lat0 = lat
        self.globe_lon0 = lon
        self._respawn_offscreen_wind()
        self.render_globe_static(capture_bg=True)
        self.schedule_regional_wind_refresh()

    def adjust_zoom(self, factor: float):
        self.zoom = max(self.min_zoom, min(self.max_zoom, self.zoom * factor))
        self.zoom_label.configure(text=f"{self.zoom:.1f}x")
        self._respawn_offscreen_wind()
        self.render_globe_static(capture_bg=True)
        self.schedule_regional_wind_refresh()

    def reset_zoom(self):
        self.zoom = 1.0
        self.zoom_label.configure(text="1.0x")
        self._respawn_offscreen_wind()
        self.render_globe_static(capture_bg=True)

    def render_globe_static(self, capture_bg: bool = True, fast: bool = False):
        ax = self.globe_ax
        ax.clear()
        self.globe_fig.patch.set_facecolor("#050b16")
        ax.set_facecolor("#050b16")

        lat0 = math.radians(self.globe_lat0)
        lon0 = math.radians(self.globe_lon0)
        view_half = 1.06 / self.zoom
        is_mars = self.planet_mode == "Mars"

        # Outer space atmospheric halo
        ax.add_patch(Circle((0, 0), 1.038, facecolor="#38bdf8", alpha=0.10, edgecolor="none", zorder=0))

        # 1. Textured 3D Earth Sphere
        sphere_rgba = self._render_textured_sphere_image(
            view_half,
            lat0,
            lon0,
            fast=fast,
            texture=self.mars_tex if is_mars else None,
        )
        ax.imshow(
            sphere_rgba,
            extent=(-view_half, view_half, -view_half, view_half),
            origin="lower",
            interpolation="bilinear",
            zorder=1,
        )

        # 2. Subtle Lat/Lon Graticule
        if not is_mars:
            gx, gy, gcos = ortho_project(GRAT_LAT_CAT, GRAT_LON_CAT, lat0, lon0)
            gx = np.where(gcos >= 0.02, gx, np.nan)
            gy = np.where(gcos >= 0.02, gy, np.nan)
            ax.plot(gx, gy, color="#93c5fd", alpha=0.12, linewidth=0.55, zorder=2)

        # 3. Crisp Natural Earth Country Borders & Coastlines
        if not is_mars:
            bx, by, bcos = ortho_project(self.borders_lat, self.borders_lon, lat0, lon0)
            bx = np.where(bcos >= 0.0, bx, np.nan)
            by = np.where(bcos >= 0.0, by, np.nan)
            border_alpha = 0.42 if self.has_satellite_tex else 0.72
            ax.plot(bx, by, color="#d1fae5", linewidth=0.65 if self.zoom < 3.0 else 0.85, alpha=border_alpha, zorder=3)

        # 4. Two-Tier City Dots: Provinces (Orange-Amber) vs. Smaller Counterparts (Electric Cyan)
        prov_alpha, sub_alpha = (0.0, 0.0) if is_mars else self._compute_tier_alphas()
        is_drag_frame = fast and self.dragging
        if not is_drag_frame:
            if is_mars:
                self.tier_badge.configure(
                    text="🔴 Mars Texture Preview",
                    text_color="#fb923c",
                )
            else:
                self._update_tier_badge(prov_alpha, sub_alpha)

        all_x, all_y, all_cos = ortho_project(
            self.cities["lats_rad"], self.cities["lons_rad"], lat0, lon0
        )
        in_view = (
            (all_cos > 0.08)
            & (all_x >= -view_half) & (all_x <= view_half)
            & (all_y >= -view_half) & (all_y <= view_half)
        )
        is_prov = self.cities["is_province"]
        pops = self.cities["pops"]

        self.visible_city_screen = []
        placed_labels: list[tuple[float, float]] = []
        min_label_dist = 0.16 / self.zoom
        label_offset = 0.017 / self.zoom

        # --- Tier A: PROVINCES (Vivid Coral-Orange #f97316, White Halo) — Disappear when zoomed in ---
        if prov_alpha > 0.02:
            if self.zoom < 1.45:
                prov_min_pop = 900_000
            elif self.zoom < 2.3:
                prov_min_pop = 250_000
            else:
                prov_min_pop = 0

            p_idx = np.flatnonzero(in_view & is_prov & (pops >= prov_min_pop))[:240]
            if len(p_idx) > 0:
                px = all_x[p_idx]
                py = all_y[p_idx]
                psizes = np.clip(16.0 + np.log10(np.maximum(pops[p_idx], 10_000)) * 4.5, 20.0, 46.0)
                ax.scatter(
                    px, py, s=psizes,
                    color="#f97316", edgecolors="#ffffff", linewidths=0.85,
                    alpha=0.94 * prov_alpha, zorder=6,
                )
                for idx, xv, yv in zip(p_idx, px, py):
                    self.visible_city_screen.append((float(xv), float(yv), int(idx)))

                if prov_alpha >= 0.35 and not is_drag_frame:
                    for idx, xv, yv in zip(p_idx, px, py):
                        if len(placed_labels) >= 18:
                            break
                        if all(math.hypot(xv - lx, yv - ly) >= min_label_dist for lx, ly in placed_labels):
                            placed_labels.append((float(xv), float(yv)))
                            ax.text(
                                float(xv) + label_offset, float(yv) + label_offset * 0.7,
                                self.cities["short_names"][int(idx)],
                                fontsize=8.0, fontweight="bold",
                                color="#ffedd5", alpha=0.92 * prov_alpha, zorder=7,
                            )

        # --- Tier B: SMALLER COUNTERPARTS (Electric Cyan #22d3ee) — Invisible until zoomed in enough ---
        if sub_alpha > 0.02:
            if self.zoom < 5.5:
                sub_min_pop = 80_000
            elif self.zoom < 8.5:
                sub_min_pop = 25_000
            else:
                sub_min_pop = 0

            s_idx = np.flatnonzero(in_view & (~is_prov) & (pops >= sub_min_pop))[:340]
            if len(s_idx) > 0:
                sx = all_x[s_idx]
                sy = all_y[s_idx]
                ssizes = np.clip(9.0 + np.log10(np.maximum(pops[s_idx], 5_000)) * 2.8, 11.0, 26.0)
                ax.scatter(
                    sx, sy, s=ssizes,
                    color="#22d3ee", edgecolors="#082f49", linewidths=0.65,
                    alpha=0.94 * sub_alpha, zorder=6,
                )
                # Prepend counterparts when they dominate so clicks prioritize local towns
                sub_pts = [(float(xv), float(yv), int(idx)) for idx, xv, yv in zip(s_idx, sx, sy)]
                self.visible_city_screen = sub_pts + self.visible_city_screen

                if sub_alpha >= 0.35 and not is_drag_frame:
                    max_sub_labels = 26 if self.zoom >= 6.0 else 18
                    for idx, xv, yv in zip(s_idx, sx, sy):
                        if len(placed_labels) >= max_sub_labels:
                            break
                        if all(math.hypot(xv - lx, yv - ly) >= min_label_dist for lx, ly in placed_labels):
                            placed_labels.append((float(xv), float(yv)))
                            ax.text(
                                float(xv) + label_offset, float(yv) + label_offset * 0.65,
                                self.cities["short_names"][int(idx)],
                                fontsize=7.8,
                                color="#cffafe", alpha=0.94 * sub_alpha, zorder=7,
                            )

        # Hover Highlight
        if self.hovered_idx is not None and not is_drag_frame and not is_mars:
            is_hov_prov = bool(self.cities["is_province"][self.hovered_idx])
            hov_allowed = (is_hov_prov and prov_alpha > 0.05) or ((not is_hov_prov) and sub_alpha > 0.05)
            if hov_allowed:
                hx, hy, hcos = ortho_project(
                    np.array([self.cities["lats_rad"][self.hovered_idx]]),
                    np.array([self.cities["lons_rad"][self.hovered_idx]]),
                    lat0, lon0,
                )
                if hcos[0] > 0.05:
                    h_col = "#fdba74" if is_hov_prov else "#67e8f9"
                    tag = "Province" if is_hov_prov else "Local"
                    ax.scatter([hx[0]], [hy[0]], s=84, facecolors="none", edgecolors=h_col, linewidths=1.7, zorder=8)
                    ax.text(
                        float(hx[0]) + 0.022 / self.zoom,
                        float(hy[0]) - 0.028 / self.zoom,
                        f"{self.cities['names'][self.hovered_idx]} ({tag})",
                        fontsize=8.6, fontweight="bold", color=h_col, zorder=9,
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="#09111f", edgecolor=h_col, alpha=0.90),
                    )

        # Selected Location Pin
        if self.selected_loc is not None and not is_drag_frame and not is_mars:
            sx, sy, scos = ortho_project(
                np.array([math.radians(self.selected_loc["latitude"])]),
                np.array([math.radians(self.selected_loc["longitude"])]),
                lat0, lon0,
            )
            if scos[0] >= 0:
                ax.scatter([sx[0]], [sy[0]], s=155, facecolors="none", edgecolors="#f43f5e", linewidths=2.2, zorder=8)
                ax.scatter([sx[0]], [sy[0]], s=46, color="#f43f5e", edgecolors="white", linewidths=0.9, zorder=9)
                ax.text(
                    float(sx[0]) + 0.026 / self.zoom,
                    float(sy[0]) + 0.024 / self.zoom,
                    self.selected_loc["name"].split(",")[0],
                    fontsize=9.2, fontweight="bold", color="#fda4af", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#09111f", edgecolor="#f43f5e", alpha=0.88),
                )

        # Re-attach animated blitted layers
        ax.add_collection(self.wind_lc)
        ax.add_collection(self.wave_lc)

        ax.set_xlim(-view_half, view_half)
        ax.set_ylim(-view_half, view_half)
        ax.set_aspect("equal")
        ax.axis("off")
        self.globe_fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)

        if capture_bg:
            self.globe_canvas.draw()
            if ax.bbox.width > 10 and ax.bbox.height > 10:
                self.globe_bg = self.globe_canvas.copy_from_bbox(ax.bbox)
                self._draw_animated_overlays(advance=False)
            else:
                self.globe_bg = None
        else:
            self.globe_bg = None
            self.globe_canvas.draw_idle()

    def on_globe_resize(self, _event):
        self.globe_bg = None

    # =========================================================================
    # Mouse Controls (Drag Spin, Wheel Zoom, Click City/Ocean, Hover)
    # =========================================================================
    def on_globe_scroll(self, event):
        if event.inaxes != self.globe_ax:
            return
        zoom_in = (event.button == "up") or (getattr(event, "step", 0) > 0)
        self.adjust_zoom(1.24 if zoom_in else (1.0 / 1.24))

    def on_globe_press(self, event):
        if event.inaxes != self.globe_ax or event.button != 1:
            return
        self.dragging = True
        self.drag_moved = False
        self.drag_start_px = (event.x, event.y)
        self.drag_last_data = (event.xdata, event.ydata)

    def on_globe_motion(self, event):
        if event.inaxes != self.globe_ax or event.xdata is None or event.ydata is None:
            return

        if self.dragging and self.drag_start_px and self.drag_last_data:
            px_dist = math.hypot(event.x - self.drag_start_px[0], event.y - self.drag_start_px[1])
            if px_dist > 4:
                self.drag_moved = True
                dx = event.xdata - self.drag_last_data[0]
                dy = event.ydata - self.drag_last_data[1]
                scale = 88.0 / max(1.0, self.zoom * 0.85)
                self.globe_lon0 = ((self.globe_lon0 - dx * scale + 180.0) % 360.0) - 180.0
                self.globe_lat0 = max(-84.0, min(84.0, self.globe_lat0 - dy * scale))
                self.drag_last_data = (event.xdata, event.ydata)

                if self.drag_after_id is None:
                    self.drag_after_id = self.after(16, self._render_drag_frame)
            return

        if self.planet_mode == "Mars":
            return

        pick_r = 0.055 / self.zoom
        nearest = None
        best_d = pick_r
        for cx, cy, idx in self.visible_city_screen:
            d = math.hypot(event.xdata - cx, event.ydata - cy)
            if d < best_d:
                best_d = d
                nearest = idx
        if nearest != self.hovered_idx:
            self.hovered_idx = nearest
            self.render_globe_static(capture_bg=True)

    def _render_drag_frame(self):
        self.drag_after_id = None
        if self.dragging:
            self.render_globe_static(capture_bg=False, fast=True)

    def on_globe_release(self, event):
        if not self.dragging:
            return
        was_click = not self.drag_moved
        self.dragging = False
        if self.drag_after_id is not None:
            self.after_cancel(self.drag_after_id)
            self.drag_after_id = None

        if self.planet_mode == "Mars":
            self.render_globe_static(capture_bg=True, fast=False)
            return

        if not was_click:
            self._respawn_offscreen_wind()
            self.render_globe_static(capture_bg=True, fast=False)
            self.schedule_regional_wind_refresh()
            return

        if event.inaxes != self.globe_ax or event.xdata is None or event.ydata is None:
            return

        pick_r = 0.065 / self.zoom
        best_idx = None
        best_d = pick_r
        for cx, cy, idx in self.visible_city_screen:
            d = math.hypot(event.xdata - cx, event.ydata - cy)
            if d < best_d:
                best_d = d
                best_idx = idx

        if best_idx is not None:
            name = self.cities["names"][best_idx]
            lat = float(self.cities["lats_deg"][best_idx])
            lon = float(self.cities["lons_deg"][best_idx])
            self.location_entry.delete(0, "end")
            self.location_entry.insert(0, name)
            self.start_fetch(preset_loc=(name, lat, lon), recenter=False)
            return

        coords = ortho_inverse(
            event.xdata, event.ydata,
            math.radians(self.globe_lat0), math.radians(self.globe_lon0),
        )
        if coords is not None:
            lat, lon = coords
            label = f"{lat:.2f}, {lon:.2f}"
            self.location_entry.delete(0, "end")
            self.location_entry.insert(0, label)
            self.start_fetch(preset_loc=(f"Point ({label})", lat, lon), recenter=False)

    # =========================================================================
    # Dense, Accurate On-Globe Wind (RK2 Advection) & Live Wave Simulation
    # =========================================================================
    def _spawn_wind_particles(self, indices: np.ndarray):
        """Spawn particles directly inside the visible orthographic viewport (zero wasted back-side particles)."""
        count = len(indices)
        if count == 0:
            return

        view_half = 1.04 / self.zoom
        lat0 = math.radians(self.globe_lat0)
        lon0 = math.radians(self.globe_lon0)

        # Rejection-free sampling inside the intersection of the unit disk and viewport square
        if view_half >= 0.98:
            ang = self.rng.uniform(0.0, 2.0 * math.pi, count)
            rad = np.sqrt(self.rng.uniform(0.0, 0.96, count))
            rx = rad * np.cos(ang)
            ry = rad * np.sin(ang)
        else:
            rx = self.rng.uniform(-view_half, view_half, count)
            ry = self.rng.uniform(-view_half, view_half, count)
            r2 = rx * rx + ry * ry
            outside = r2 > 0.97
            if np.any(outside):
                scale = np.sqrt(0.95 / r2[outside])
                rx[outside] *= scale
                ry[outside] *= scale

        new_lat, new_lon = ortho_inverse_vec(rx, ry, lat0, lon0)
        self.p_lat[indices] = np.clip(new_lat, -82.0, 82.0)
        self.p_lon[indices] = new_lon
        self.p_age[indices] = 0
        self.p_max_age[indices] = self.rng.integers(28, 68, count)
        self.trail_lat[indices, :] = self.p_lat[indices, None]
        self.trail_lon[indices, :] = self.p_lon[indices, None]

    def _reset_all_wind_particles(self):
        self._spawn_wind_particles(np.arange(self.n_wind))
        self.p_age = self.rng.integers(0, self.p_max_age)

    def _respawn_offscreen_wind(self):
        lat0 = math.radians(self.globe_lat0)
        lon0 = math.radians(self.globe_lon0)
        px, py, pcos = ortho_project(np.radians(self.p_lat), np.radians(self.p_lon), lat0, lon0)
        vh = 1.08 / self.zoom
        off = (pcos < 0.04) | (np.abs(px) > vh) | (np.abs(py) > vh)
        idxs = np.flatnonzero(off)
        if len(idxs) > 0:
            self._spawn_wind_particles(idxs)

    def _sample_wind_field(self, lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Bilinear interpolation of the 312-point global Open-Meteo wind grid,
        smoothly blended with the live 7x7 high-resolution regional mesh when zoomed in.
        """
        with self.wind_lock:
            u_grid = self.wind_u
            v_grid = self.wind_v
            reg = self.regional_wind

        # 1. Global 13 x 24 grid (-72..+72 in 12-deg steps; -172.5..+172.5 in 15-deg steps)
        lat_f = np.clip((lats + 72.0) / 12.0, 0.0, len(WIND_GRID_LATS) - 1.0001)
        i0 = lat_f.astype(np.int32)
        i1 = i0 + 1
        wy = lat_f - i0

        lon_f = ((lons + 172.5) % 360.0) / 15.0
        j0 = lon_f.astype(np.int32) % len(WIND_GRID_LONS)
        j1 = (j0 + 1) % len(WIND_GRID_LONS)
        wx = lon_f - np.floor(lon_f)

        u = (
            (1.0 - wy) * (1.0 - wx) * u_grid[i0, j0]
            + (1.0 - wy) * wx * u_grid[i0, j1]
            + wy * (1.0 - wx) * u_grid[i1, j0]
            + wy * wx * u_grid[i1, j1]
        )
        v = (
            (1.0 - wy) * (1.0 - wx) * v_grid[i0, j0]
            + (1.0 - wy) * wx * v_grid[i0, j1]
            + wy * (1.0 - wx) * v_grid[i1, j0]
            + wy * wx * v_grid[i1, j1]
        )

        # 2. High-resolution 7x7 regional Open-Meteo mesh (seamless smoothstep feathering)
        if reg is not None:
            fy = (lats - reg["lat_min"]) / (reg["lat_max"] - reg["lat_min"])
            dlon = ((lons - reg["lon_center"] + 180.0) % 360.0) - 180.0
            fx = (dlon + reg["half_lon"]) / (2.0 * reg["half_lon"])
            inside = (fx > 0.0) & (fx < 1.0) & (fy > 0.0) & (fy < 1.0)
            if np.any(inside):
                n_m1 = reg["n"] - 1
                gx = np.clip(fx[inside] * n_m1, 0.0, n_m1 - 1e-4)
                gy = np.clip(fy[inside] * n_m1, 0.0, n_m1 - 1e-4)
                ri0 = gy.astype(np.int32)
                rj0 = gx.astype(np.int32)
                rwy = gy - ri0
                rwx = gx - rj0
                ru_g = reg["u"]
                rv_g = reg["v"]

                ru = (
                    (1.0 - rwy) * (1.0 - rwx) * ru_g[ri0, rj0]
                    + (1.0 - rwy) * rwx * ru_g[ri0, rj0 + 1]
                    + rwy * (1.0 - rwx) * ru_g[ri0 + 1, rj0]
                    + rwy * rwx * ru_g[ri0 + 1, rj0 + 1]
                )
                rv = (
                    (1.0 - rwy) * (1.0 - rwx) * rv_g[ri0, rj0]
                    + (1.0 - rwy) * rwx * rv_g[ri0, rj0 + 1]
                    + rwy * (1.0 - rwx) * rv_g[ri0 + 1, rj0]
                    + rwy * rwx * rv_g[ri0 + 1, rj0 + 1]
                )

                # Smooth feather near edges of regional box
                edge_x = np.minimum(fx[inside], 1.0 - fx[inside]) / 0.16
                edge_y = np.minimum(fy[inside], 1.0 - fy[inside]) / 0.16
                blend = np.clip(np.minimum(edge_x, edge_y), 0.0, 1.0)
                blend = blend * blend * (3.0 - 2.0 * blend)

                u[inside] = u[inside] * (1.0 - blend) + ru * blend
                v[inside] = v[inside] * (1.0 - blend) + rv * blend

        # 3. Exact local station override near selected point
        if self.local_wind_override is not None:
            l_lat, l_lon, lu, lv = self.local_wind_override
            dlat = lats - l_lat
            dlon = ((lons - l_lon + 180.0) % 360.0) - 180.0
            sigma2 = max(1.5, 24.0 / (self.zoom * self.zoom))
            w = np.exp(-(dlat * dlat + dlon * dlon) / sigma2)
            u = u * (1.0 - w) + lu * w
            v = v * (1.0 - w) + lv * w

        return u, v

    def _compute_wind_segments(self, advance: bool) -> tuple[list, np.ndarray]:
        u1, v1 = self._sample_wind_field(self.p_lat, self.p_lon)
        spd = np.hypot(u1, v1)

        if advance:
            # 2nd-order Runge-Kutta (midpoint) advection for curved cyclone/jet-stream trails
            step = 0.0135 / (self.zoom ** 0.72)
            cos1 = np.maximum(0.20, np.cos(np.radians(self.p_lat)))
            mid_lat = np.clip(self.p_lat + 0.5 * v1 * step, -82.0, 82.0)
            mid_lon = ((self.p_lon + 0.5 * (u1 * step) / cos1 + 180.0) % 360.0) - 180.0

            u2, v2 = self._sample_wind_field(mid_lat, mid_lon)
            cos2 = np.maximum(0.20, np.cos(np.radians(mid_lat)))
            self.p_lat = np.clip(self.p_lat + v2 * step, -82.0, 82.0)
            self.p_lon = ((self.p_lon + (u2 * step) / cos2 + 180.0) % 360.0) - 180.0

            self.trail_lat[:, 1:] = self.trail_lat[:, :-1]
            self.trail_lon[:, 1:] = self.trail_lon[:, :-1]
            self.trail_lat[:, 0] = self.p_lat
            self.trail_lon[:, 0] = self.p_lon
            self.p_age += 1

        lat0 = math.radians(self.globe_lat0)
        lon0 = math.radians(self.globe_lon0)
        tx, ty, tcos = ortho_project(np.radians(self.trail_lat), np.radians(self.trail_lon), lat0, lon0)
        vh = 1.08 / self.zoom

        out_of_view = (tcos[:, 0] < 0.03) | (np.abs(tx[:, 0]) > vh * 1.06) | (np.abs(ty[:, 0]) > vh * 1.06)
        if advance:
            expired = np.flatnonzero((self.p_age >= self.p_max_age) | (spd < 0.35) | out_of_view)
            if len(expired) > 0:
                self._spawn_wind_particles(expired)

        dx = tx[:, 0] - tx[:, -1]
        dy = ty[:, 0] - ty[:, -1]
        trail_dist = np.hypot(dx, dy)
        valid = (
            (~out_of_view)
            & (tcos[:, -1] > 0.02)
            & (trail_dist > 1e-4)
            & (trail_dist < 0.25 / max(1.0, self.zoom * 0.45))
        )
        idxs = np.flatnonzero(valid)
        if len(idxs) == 0:
            return [], np.empty((0, 4))

        pts = np.stack([tx[idxs], ty[idxs]], axis=2)
        colors = wind_speed_to_rgba(spd[idxs])
        return pts, colors

    def _compute_wave_segments(self) -> tuple[list, list]:
        with self.wave_lock:
            patches = list(self.global_wave_patches) + list(self.local_wave_patches)
        if not patches:
            return [], []

        lat0 = math.radians(self.globe_lat0)
        lon0 = math.radians(self.globe_lon0)
        vh = 1.12 / self.zoom

        segments = []
        colors = []
        s_vals = np.linspace(-1.0, 1.0, 9)

        for p in patches:
            lat_c = p["lat"]
            lon_c = p["lon"]
            cx, cy, ccos = ortho_project(np.array([math.radians(lat_c)]), np.array([math.radians(lon_c)]), lat0, lon0)
            if ccos[0] < 0.06 or abs(cx[0]) > vh * 1.15 or abs(cy[0]) > vh * 1.15:
                continue

            h_m = p["H"]
            period = max(2.0, p["T"])
            travel_rad = math.radians((p["dir"] + 180.0) % 360.0)
            p_east = math.sin(travel_rad)
            p_north = math.cos(travel_rad)
            c_east = math.cos(travel_rad)
            c_north = -math.sin(travel_rad)

            is_local = p["local"]
            base_span = (3.0 if is_local else 4.8) / max(1.0, self.zoom ** 0.74)
            crest_half_w = base_span * (0.95 if is_local else 0.78)
            n_crests = 5 if is_local else 3

            phase_speed = 0.22 + 0.032 * period
            phase = (self.sim_time * phase_speed) % 1.0
            cos_lat = max(0.22, math.cos(math.radians(lat_c)))
            base_rgba = wave_height_to_rgba(h_m, is_swell=p["is_swell"])
            ripple_amp = min(0.32, 0.08 + 0.055 * h_m) * base_span

            for k in range(n_crests):
                frac = ((k + phase) / n_crests) - 0.5
                edge_fade = math.sin(math.pi * ((k + phase) / n_crests))
                alpha = max(0.08, base_rgba[3] * edge_fade)

                along_deg = frac * base_span * 1.85
                bow = ripple_amp * np.cos(s_vals * math.pi * 1.5 + self.sim_time * 1.8 + k)

                d_north = (along_deg + bow) * p_north + (s_vals * crest_half_w) * c_north
                d_east = (along_deg + bow) * p_east + (s_vals * crest_half_w) * c_east

                seg_lats = np.clip(lat_c + d_north, -85.0, 85.0)
                seg_lons = lon_c + d_east / cos_lat

                sx, sy, scos = ortho_project(np.radians(seg_lats), np.radians(seg_lons), lat0, lon0)
                if np.all(scos > 0.03):
                    segments.append(np.column_stack([sx, sy]))
                    colors.append((base_rgba[0], base_rgba[1], base_rgba[2], alpha))

        return segments, colors

    def _draw_animated_overlays(self, advance: bool = True):
        if self.dragging or self.globe_bg is None or self.planet_mode == "Mars":
            return
        try:
            self.globe_canvas.restore_region(self.globe_bg)

            if self.show_wind:
                w_segs, w_cols = self._compute_wind_segments(advance=advance)
                self.wind_lc.set_segments(w_segs)
                self.wind_lc.set_colors(w_cols)
                self.globe_ax.draw_artist(self.wind_lc)

            if self.show_waves:
                if advance:
                    self.sim_time += 0.04
                v_segs, v_cols = self._compute_wave_segments()
                self.wave_lc.set_segments(v_segs)
                self.wave_lc.set_colors(v_cols)
                self.globe_ax.draw_artist(self.wave_lc)

            self.globe_canvas.blit(self.globe_ax.bbox)
        except Exception:
            self.globe_bg = None

    def schedule_anim_tick(self):
        if self.anim_after_id is None:
            self.anim_after_id = self.after(34, self._anim_tick)

    def _anim_tick(self):
        self.anim_after_id = None
        if not self.sim_paused and (self.show_wind or self.show_waves):
            if not self.dragging:
                if self.globe_bg is None and self.globe_ax.bbox.width > 10:
                    self.render_globe_static(capture_bg=True)
                else:
                    self._draw_animated_overlays(advance=True)
        self.schedule_anim_tick()

    def on_sim_toggle(self):
        self.show_wind = self.wind_var.get()
        self.show_waves = self.wave_var.get()
        if self.globe_bg is not None:
            self._draw_animated_overlays(advance=False)

    def toggle_sim_pause(self):
        self.sim_paused = not self.sim_paused
        self.pause_btn.configure(text="▶ Play" if self.sim_paused else "⏸ Pause")

    def set_planet_mode(self, mode: str):
        mode = "Mars" if mode == "Mars" else "Earth"
        if mode == self.planet_mode:
            return
        self.planet_mode = mode
        self.globe_bg = None
        self.render_globe_static(capture_bg=True)
        if mode == "Mars":
            self._sidebar_visible_before_mars = self.sidebar_visible
            self._set_sidebar_visible(False)
            self.location_entry.configure(state="disabled")
            self.unit_selector.configure(state="disabled")
            self.fetch_btn.configure(state="disabled", text="Mars view")
            self.fav_toggle_btn.configure(state="disabled")
            self.panel_toggle_btn.configure(state="disabled", text="Mars globe")
            self.status_label.configure(
                text="Mars globe — Earth weather hidden",
                text_color="#f59e0b",
            )
        else:
            self._set_sidebar_visible(self._sidebar_visible_before_mars)
            self.location_entry.configure(state="normal")
            self.unit_selector.configure(state="normal")
            self.fetch_btn.configure(state="normal", text="Search")
            self.fav_toggle_btn.configure(state="normal")
            self.panel_toggle_btn.configure(state="normal")
            self.status_label.configure(
                text="Earth view restored",
                text_color="#2ecc71",
            )

    # =========================================================================
    # Selected Location Weather & Marine Fetching
    # =========================================================================
    def start_fetch(self, preset_loc: tuple[str, float, float] | None = None, recenter: bool = False):
        if self.planet_mode == "Mars":
            return
        query = preset_loc[0] if preset_loc else self.location_entry.get().strip()
        units = self.unit_selector.get()
        if not query:
            self.show_error("Enter a city name or click the globe.")
            return

        if preset_loc is None:
            idx = self.find_local_city_index(query)
            if idx is not None:
                preset_loc = (
                    self.cities["names"][idx],
                    float(self.cities["lats_deg"][idx]),
                    float(self.cities["lons_deg"][idx]),
                )
                recenter = True

        self.update_fav_button_label()
        self.fetch_btn.configure(state="disabled", text="Searching...")
        self.status_label.configure(text=f"Searching for {query}...", text_color="#94a3b8")

        threading.Thread(target=self.fetch_worker, args=(query, units, preset_loc, recenter), daemon=True).start()

    def resolve_location(self, query: str) -> dict:
        parts = [p.strip() for p in query.split(",")]
        if len(parts) == 2:
            try:
                lat, lon = float(parts[0]), float(parts[1])
                return {"name": f"Point ({lat:.2f}, {lon:.2f})", "latitude": lat, "longitude": lon}
            except ValueError:
                pass

        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": query, "count": 1, "language": "en", "format": "json"},
            timeout=15,
        )
        geo_resp.raise_for_status()
        results = geo_resp.json().get("results")
        if not results:
            raise ValueError(f"Location '{query}' not found.")

        place = results[0]
        label_parts = [place.get("name", query)]
        if place.get("country"):
            label_parts.append(place["country"])
        return {
            "name": ", ".join(label_parts),
            "latitude": place["latitude"],
            "longitude": place["longitude"],
        }

    def fetch_worker(self, query: str, units: str, preset_loc: tuple[str, float, float] | None, recenter: bool):
        try:
            if preset_loc is not None:
                loc = {"name": preset_loc[0], "latitude": preset_loc[1], "longitude": preset_loc[2]}
            else:
                loc = self.resolve_location(query)

            lat, lon = loc["latitude"], loc["longitude"]
            is_metric = units == "Metric"

            w_resp = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": (
                        "temperature_2m,relative_humidity_2m,apparent_temperature,"
                        "weather_code,wind_speed_10m,wind_direction_10m,wind_gusts_10m"
                    ),
                    "daily": (
                        "weather_code,temperature_2m_max,temperature_2m_min,"
                        "precipitation_probability_max,wind_speed_10m_max,wind_direction_10m_dominant"
                    ),
                    "temperature_unit": "celsius" if is_metric else "fahrenheit",
                    "wind_speed_unit": "kmh" if is_metric else "mph",
                    "timezone": "auto",
                    "forecast_days": 7,
                },
                timeout=15,
            )
            w_resp.raise_for_status()
            weather_data = w_resp.json()

            marine_data = None
            try:
                m_resp = requests.get(
                    "https://marine-api.open-meteo.com/v1/marine",
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "current": (
                            "wave_height,wave_direction,wave_period,"
                            "wind_wave_height,wind_wave_direction,wind_wave_period,"
                            "swell_wave_height,swell_wave_direction,swell_wave_period,"
                            "sea_surface_temperature"
                        ),
                        "daily": "wave_height_max",
                        "length_unit": "metric",
                        "cell_selection": "sea",
                        "timezone": "auto",
                        "forecast_days": 7,
                    },
                    timeout=15,
                )
                if m_resp.ok:
                    marine_data = m_resp.json()
            except requests.RequestException:
                marine_data = None

            self.after(0, self.update_ui, loc, weather_data, marine_data, units, recenter)

        except ValueError as e:
            self.after(0, self.show_error, str(e))
        except requests.RequestException as e:
            self.after(0, self.show_error, f"Network/API error: {e}")

    def update_ui(self, loc: dict, weather_data: dict, marine_data: dict | None, units: str, recenter: bool):
        if self.planet_mode == "Mars":
            self.status_label.configure(
                text="Mars globe — Earth weather hidden",
                text_color="#f59e0b",
            )
            return
        self.fetch_btn.configure(state="normal", text="Search")
        self.status_label.configure(text=f"Live — {loc['name']}", text_color="#2ecc71")

        self.selected_loc = loc
        if recenter:
            self.globe_lat0 = max(-80.0, min(80.0, loc["latitude"]))
            self.globe_lon0 = loc["longitude"]
            self._respawn_offscreen_wind()
            self.schedule_regional_wind_refresh()

        is_metric = units == "Metric"
        temp_u = "°C" if is_metric else "°F"
        speed_u = "km/h" if is_metric else "mph"
        wave_u = "m" if is_metric else "ft"
        wave_scale = 1.0 if is_metric else 3.28084

        cur = weather_data.get("current", {})
        wind_spd = cur.get("wind_speed_10m")
        wind_dir = cur.get("wind_direction_10m")

        self.city_label.configure(text=loc["name"])
        self.coords_label.configure(text=f"Lat {loc['latitude']:.3f}, Lon {loc['longitude']:.3f}")
        self.temp_label.configure(text=f"{cur.get('temperature_2m', '--')}{temp_u}")
        self.conditions_label.configure(text=WMO_CODES.get(cur.get("weather_code"), "Unknown"))
        self.feels_humidity_label.configure(
            text=f"Feels Like: {cur.get('apparent_temperature', '--')}{temp_u}  |  Humidity: {cur.get('relative_humidity_2m', '--')}%"
        )
        self.wind_label.configure(
            text=f"💨 Wind: {wind_spd if wind_spd is not None else '--'} {speed_u}  •  From {degrees_to_compass(wind_dir)}"
        )
        self.gust_label.configure(text=f"Wind Gusts: {cur.get('wind_gusts_10m', '--')} {speed_u}")

        if wind_spd is not None and wind_dir is not None:
            spd_kmh = float(wind_spd) if is_metric else float(wind_spd) * 1.60934
            rad = math.radians(float(wind_dir))
            self.local_wind_override = (
                loc["latitude"], loc["longitude"],
                -spd_kmh * math.sin(rad), -spd_kmh * math.cos(rad),
            )

        # Sea & Wave Card + Local On-Globe Waves
        m_cur = (marine_data or {}).get("current", {})
        wave_m = m_cur.get("wave_height")
        has_sea = wave_m is not None

        new_local_waves = []
        if has_sea:
            sea_lat = float((marine_data or {}).get("latitude", loc["latitude"]))
            sea_lon = float((marine_data or {}).get("longitude", loc["longitude"]))
            wave_disp = wave_m * wave_scale
            sea_state = douglas_sea_state(wave_m)
            period = m_cur.get("wave_period")
            w_dir = m_cur.get("wave_direction")
            swell_m = m_cur.get("swell_wave_height")
            sst = m_cur.get("sea_surface_temperature")

            self.marine_status_label.configure(text=f"Coastal sea cell ({sea_lat:.2f}, {sea_lon:.2f}) — waves live on globe.", text_color="#38bdf8")
            self.wave_height_label.configure(text=f"{wave_disp:.2f} {wave_u}  ({sea_state})", text_color="#38bdf8")
            p_txt = f"{period:.1f}s" if period is not None else "—"
            self.wave_details_label.configure(text=f"From: {degrees_to_compass(w_dir)}  |  Period: {p_txt}")

            sw_txt = f"{swell_m * wave_scale:.2f} {wave_u}" if swell_m is not None else "—"
            if sst is not None:
                sst_disp = sst if is_metric else sst * 9.0 / 5.0 + 32.0
                sst_txt = f"{sst_disp:.1f}{temp_u}"
            else:
                sst_txt = "—"
            self.swell_sst_label.configure(text=f"Swell: {sw_txt}  |  Sea Temp: {sst_txt}")

            ww_h = m_cur.get("wind_wave_height")
            ww_p = m_cur.get("wind_wave_period")
            ww_d = m_cur.get("wind_wave_direction")
            if ww_h and ww_h > 0.05:
                new_local_waves.append({
                    "lat": sea_lat, "lon": sea_lon,
                    "H": float(ww_h), "T": float(ww_p or period or 5.0),
                    "dir": float(ww_d if ww_d is not None else (w_dir or 0.0)),
                    "is_swell": False, "local": True,
                })
            sw_h = m_cur.get("swell_wave_height")
            sw_p = m_cur.get("swell_wave_period")
            sw_d = m_cur.get("swell_wave_direction")
            if sw_h and sw_h > 0.05:
                new_local_waves.append({
                    "lat": sea_lat, "lon": sea_lon,
                    "H": float(sw_h), "T": float(sw_p or period or 10.0),
                    "dir": float(sw_d if sw_d is not None else (w_dir or 0.0)),
                    "is_swell": True, "local": True,
                })
            if not new_local_waves:
                new_local_waves.append({
                    "lat": sea_lat, "lon": sea_lon,
                    "H": float(wave_m), "T": float(period or 7.0),
                    "dir": float(w_dir or 0.0),
                    "is_swell": False, "local": True,
                })
        else:
            self.marine_status_label.configure(text="Inland location — no sea/ocean waves here.", text_color="gray")
            self.wave_height_label.configure(text="Inland", text_color="gray")
            self.wave_details_label.configure(text="Direction: —  |  Period: —")
            self.swell_sst_label.configure(text="Swell: —  |  Sea Temp: —")

        with self.wave_lock:
            self.local_wave_patches = new_local_waves

        # Update 7-Day Temp Chart & Rows
        daily = weather_data.get("daily", {})
        dates = daily.get("time", [])
        highs = daily.get("temperature_2m_max", [])
        lows = daily.get("temperature_2m_min", [])
        self.update_temp_chart(dates, highs, lows, temp_u)

        for w in self.forecast_container.winfo_children():
            w.destroy()

        codes = daily.get("weather_code", [])
        w_max = daily.get("wind_speed_10m_max", [])
        w_dir_d = daily.get("wind_direction_10m_dominant", [])
        wave_d_max = (marine_data or {}).get("daily", {}).get("wave_height_max", [])

        for i, dt in enumerate(dates):
            row = ctk.CTkFrame(self.forecast_container)
            row.pack(fill="x", pady=2)
            row.grid_columnconfigure(1, weight=1)

            ctk.CTkLabel(row, text=dt[5:], font=ctk.CTkFont(size=12, weight="bold"), width=46, anchor="w").grid(row=0, column=0, padx=(8, 4), pady=5)
            cond = WMO_CODES.get(codes[i], "—") if i < len(codes) else "—"
            ctk.CTkLabel(row, text=cond, font=ctk.CTkFont(size=11), anchor="w").grid(row=0, column=1, padx=2, pady=5, sticky="ew")

            w_txt = f"{round(w_max[i])}{speed_u[0]} {degrees_to_compass(w_dir_d[i]).split(' ')[-1].strip('()')}" if i < len(w_max) else ""
            ctk.CTkLabel(row, text=w_txt, font=ctk.CTkFont(size=11), text_color="gray", width=62, anchor="e").grid(row=0, column=2, padx=2, pady=5)

            if has_sea and i < len(wave_d_max) and wave_d_max[i] is not None:
                wv_txt = f"🌊{wave_d_max[i] * wave_scale:.1f}{wave_u}"
            else:
                wv_txt = ""
            ctk.CTkLabel(row, text=wv_txt, font=ctk.CTkFont(size=11), text_color="#38bdf8", width=52, anchor="e").grid(row=0, column=3, padx=2, pady=5)

            hi = round(highs[i]) if i < len(highs) else "--"
            lo = round(lows[i]) if i < len(lows) else "--"
            ctk.CTkLabel(row, text=f"{lo}/{hi}{temp_u}", font=ctk.CTkFont(size=12, weight="bold"), width=68, anchor="e").grid(row=0, column=4, padx=(2, 8), pady=5)

        self.render_globe_static(capture_bg=True)

    def update_temp_chart(self, dates: list, highs: list, lows: list, temp_u: str):
        self.chart_ax.clear()
        is_dark = ctk.get_appearance_mode().lower() == "dark"
        bg = "#2b2b2b" if is_dark else "#f3f3f3"
        fg = "#e5e7eb" if is_dark else "#1f2937"
        grid_c = "#404040" if is_dark else "#d1d5db"

        self.chart_fig.patch.set_facecolor(bg)
        self.chart_ax.set_facecolor(bg)
        if dates and highs and lows:
            xs = [d[5:] for d in dates]
            self.chart_ax.plot(xs, highs, marker="o", markersize=3.5, color="#ef4444", linewidth=1.8)
            self.chart_ax.plot(xs, lows, marker="o", markersize=3.5, color="#3b82f6", linewidth=1.8)
            self.chart_ax.fill_between(xs, lows, highs, color="#60a5fa", alpha=0.16)
        self.chart_ax.grid(True, linestyle="--", alpha=0.45, color=grid_c)
        self.chart_ax.tick_params(colors=fg, labelsize=7.5)
        for spine in self.chart_ax.spines.values():
            spine.set_color(grid_c)
        self.chart_ax.set_ylabel(temp_u, color=fg, fontsize=8)
        self.chart_fig.tight_layout(pad=0.6)
        self.chart_canvas.draw_idle()

    def show_error(self, message: str):
        if self.planet_mode == "Mars":
            self.status_label.configure(
                text="Mars globe — Earth weather hidden",
                text_color="#f59e0b",
            )
            return
        self.fetch_btn.configure(state="normal", text="Search")
        self.status_label.configure(text=message, text_color="#ff6b6b")

    def on_closing(self):
        for aid in (self.anim_after_id, self.regional_fetch_after_id, self.drag_after_id):
            if aid is not None:
                try:
                    self.after_cancel(aid)
                except Exception:
                    pass
        self.destroy()


if __name__ == "__main__":
    app = WeatherGlobeApp()
    app.mainloop()