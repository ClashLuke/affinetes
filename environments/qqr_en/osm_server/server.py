"""
OSM MCP Server — open-source replacement for AMap in the English QQR environment.

Uses Nominatim (geocoding), Overpass (POI), OSRM (routing), and Open-Meteo (weather).
No API keys required.
"""

import asyncio
import math

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("OSM", log_level="WARNING")

_USER_AGENT = "QQR-EN-TravelPlanner/1.0"
_nominatim_lock = asyncio.Lock()


async def _nominatim_get(client: httpx.AsyncClient, url: str, params: dict) -> httpx.Response:
    async with _nominatim_lock:
        resp = await client.get(url, params=params)
        await asyncio.sleep(1)
    return resp


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _json2md(data) -> str:
    if isinstance(data, list):
        blocks = []
        for i, item in enumerate(data, 1):
            if isinstance(item, dict):
                lines = [f"### {i}"]
                for k, v in item.items():
                    lines.append(f"- **{k}**: {v}")
                blocks.append("\n".join(lines))
            else:
                blocks.append(f"{i}. {item}")
        return "\n\n".join(blocks)
    if isinstance(data, dict):
        return "\n".join(f"- **{k}**: {v}" for k, v in data.items())
    return str(data)


def _truncate_text(text: str, max_chars: int = 8000) -> str:
    if len(text) <= max_chars:
        return text
    idx = text.rfind("\n", 0, max_chars)
    if idx == -1:
        idx = max_chars
    return text[:idx]


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371000
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _parse_lonlat(s: str) -> tuple[float, float]:
    """Parse 'lon,lat' string. Returns (lon, lat)."""
    parts = s.strip().split(",")
    return float(parts[0]), float(parts[1])


def _format_duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes >= 60:
        return f"{minutes // 60}h {minutes % 60}min"
    return f"{minutes} min"


# ---------------------------------------------------------------------------
# WMO weather code mapping
# ---------------------------------------------------------------------------

_WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Fog",
    51: "Drizzle", 53: "Drizzle", 55: "Drizzle",
    56: "Freezing drizzle", 57: "Freezing drizzle",
    61: "Rain", 63: "Rain", 65: "Rain",
    66: "Freezing rain", 67: "Freezing rain",
    71: "Snow", 73: "Snow", 75: "Snow", 77: "Snow grains",
    80: "Rain showers", 81: "Rain showers", 82: "Rain showers",
    85: "Snow showers", 86: "Snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with hail",
}


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@mcp.tool()
async def poi_search(address: str, region: str | None = None) -> str:
    """
    Search for a place by name or address using Nominatim.

    Args:
        address: Text to search (place name, address, or landmark).
        region: Region/city to narrow search scope (e.g. "Paris"). Optional.
    """
    q = f"{address}, {region}" if region else address
    params = {"q": q, "format": "json", "addressdetails": 1, "limit": 10}
    async with httpx.AsyncClient(headers={"User-Agent": _USER_AGENT}) as client:
        resp = await _nominatim_get(client, "https://nominatim.openstreetmap.org/search", params)
        resp.raise_for_status()
        data = resp.json()

    if not data:
        raise Exception(f"No results found for '{address}'.")

    pois = []
    for item in data:
        addr = item.get("address", {})
        addr_parts = [addr.get("road", ""), addr.get("city", addr.get("town", addr.get("village", ""))),
                      addr.get("state", ""), addr.get("country", "")]
        pois.append({
            "name": item.get("display_name", "").split(",")[0],
            "address": ", ".join(p for p in addr_parts if p),
            "lat": item.get("lat"),
            "lon": item.get("lon"),
            "type": item.get("type", item.get("class", "")),
        })

    return _truncate_text(_json2md(pois))


@mcp.tool()
async def around_search(
    location: str,
    radius: int = 5000,
    keyword: str | None = None,
    region: str | None = None,
) -> str:
    """
    Search for points of interest within a radius of a location using Overpass.

    Args:
        location: Center point coordinates ("longitude,latitude").
        radius: Search radius in meters (default 5000).
        keyword: Filter results by keyword in name or type. Optional.
        region: Unused, kept for API compatibility. Optional.
    """
    lon, lat = _parse_lonlat(location)

    query = f"""[out:json][timeout:25];
(
  node(around:{radius},{lat},{lon})["tourism"];
  node(around:{radius},{lat},{lon})["amenity"~"restaurant|cafe|bar|hotel|museum|theatre|library"];
);
out body 20;"""

    async with httpx.AsyncClient(headers={"User-Agent": _USER_AGENT}, timeout=30) as client:
        resp = await client.post("https://overpass-api.de/api/interpreter", data={"data": query})
        resp.raise_for_status()
        data = resp.json()

    elements = data.get("elements", [])

    pois = []
    for el in elements:
        tags = el.get("tags", {})
        name = tags.get("name", tags.get("name:en", ""))
        poi_type = tags.get("tourism", tags.get("amenity", ""))
        if not name:
            continue
        if keyword and keyword.lower() not in name.lower() and keyword.lower() not in poi_type.lower():
            continue
        elat, elon = el.get("lat", 0), el.get("lon", 0)
        dist = _haversine(lat, lon, elat, elon)
        pois.append({
            "name": name,
            "type": poi_type,
            "lat": elat,
            "lon": elon,
            "distance_m": round(dist),
        })

    pois.sort(key=lambda p: p["distance_m"])

    if not pois:
        raise Exception("No POI data available.")

    return _truncate_text(_json2md(pois))


@mcp.tool()
async def direction(
    origin: str, destination: str, mode: str = "driving", waypoints: str | None = None
) -> str:
    """
    Route planning via OSRM. Supports driving, walking, bicycling, transit (falls back to walking).

    Args:
        origin: Origin coordinates ("longitude,latitude").
        destination: Destination coordinates ("longitude,latitude").
        mode: Route type. One of: "driving", "walking", "bicycling", "transit".
        waypoints: Via points, semicolon-separated "lon,lat" pairs. Optional.
    """
    profile_map = {"driving": "car", "walking": "foot", "bicycling": "bike", "transit": "foot"}
    profile = profile_map.get(mode, "car")

    olon, olat = _parse_lonlat(origin)
    dlon, dlat = _parse_lonlat(destination)

    coords = [f"{olon},{olat}"]
    if waypoints:
        for wp in waypoints.split(";"):
            wlon, wlat = _parse_lonlat(wp.strip())
            coords.append(f"{wlon},{wlat}")
    coords.append(f"{dlon},{dlat}")

    coord_str = ";".join(coords)
    url = f"http://router.project-osrm.org/route/v1/{profile}/{coord_str}?overview=false&steps=true&geometries=geojson"

    async with httpx.AsyncClient(headers={"User-Agent": _USER_AGENT}, timeout=30) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        data = resp.json()

    if data.get("code") != "Ok" or not data.get("routes"):
        raise Exception(f"No route available (OSRM code: {data.get('code', 'unknown')}).")

    route = data["routes"][0]
    total_dist = route["distance"] / 1000
    total_dur = route["duration"]

    lines = [
        f"## Route ({mode})",
        f"- **Total distance**: {total_dist:.1f} km",
        f"- **Total duration**: {_format_duration(total_dur)}",
        "",
        "### Steps",
    ]

    step_num = 0
    for leg in route.get("legs", []):
        for step in leg.get("steps", []):
            maneuver = step.get("maneuver", {})
            instruction = maneuver.get("type", "")
            modifier = maneuver.get("modifier", "")
            name = step.get("name", "")
            sdist = step["distance"] / 1000
            sdur = step["duration"]
            if instruction == "depart" or instruction == "arrive" or sdist < 0.001:
                label = f"{instruction.capitalize()} {modifier}".strip()
                if name:
                    label += f" on {name}"
            else:
                label = f"{instruction.capitalize()} {modifier}".strip()
                if name:
                    label += f" onto {name}"
            step_num += 1
            lines.append(f"{step_num}. {label} ({sdist:.1f} km, {_format_duration(sdur)})")

    if mode == "transit":
        lines.append("\n*Note: OSRM does not support public transit. Showing walking route as fallback.*")

    return "\n".join(lines)


@mcp.tool()
async def weather(city: str) -> str:
    """
    Query 7-day weather forecast for a city using Open-Meteo.

    Args:
        city: City name in English (e.g. "Paris", "New York").
    """
    # Step 1: geocode via Nominatim
    async with httpx.AsyncClient(headers={"User-Agent": _USER_AGENT}, timeout=15) as client:
        resp = await _nominatim_get(
            client, "https://nominatim.openstreetmap.org/search",
            {"q": city, "format": "json", "limit": 1},
        )
        resp.raise_for_status()
        geo = resp.json()

    if not geo:
        raise Exception(f"Could not geocode city '{city}'.")

    lat, lon = float(geo[0]["lat"]), float(geo[0]["lon"])
    display = geo[0].get("display_name", city)

    # Step 2: Open-Meteo forecast
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,wind_speed_10m_max,precipitation_sum",
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "timezone": "auto",
        "forecast_days": 7,
    }
    async with httpx.AsyncClient(headers={"User-Agent": _USER_AGENT}, timeout=15) as client:
        resp = await client.get("https://api.open-meteo.com/v1/forecast", params=params)
        resp.raise_for_status()
        data = resp.json()

    daily = data.get("daily", {})
    dates = daily.get("time", [])
    codes = daily.get("weather_code", [])
    t_max = daily.get("temperature_2m_max", [])
    t_min = daily.get("temperature_2m_min", [])
    wind = daily.get("wind_speed_10m_max", [])
    precip = daily.get("precipitation_sum", [])

    lines = [f"## 7-Day Forecast for {display}", ""]
    for i, date in enumerate(dates):
        code = codes[i] if i < len(codes) else None
        condition = _WMO_CODES.get(code, f"Code {code}")
        hi = t_max[i] if i < len(t_max) else "?"
        lo = t_min[i] if i < len(t_min) else "?"
        w = wind[i] if i < len(wind) else "?"
        p = precip[i] if i < len(precip) else 0
        lines.append(
            f"**{date}**: {condition} | High {hi}\u00b0F / Low {lo}\u00b0F | "
            f"Wind {w} mph | Precip {p} mm"
        )

    return "\n".join(lines)
