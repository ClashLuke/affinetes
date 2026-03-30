"""
Deterministic mock transport server.

Generates flight and train data algorithmically from a seed derived from
(date, from_city, to_city). Same inputs always produce the same outputs.

No LLM dependency - pure algorithmic generation.
"""
import hashlib
import json
import logging
import os
import random
import time
from typing import List

from mcp.server.fastmcp import FastMCP

logger = logging.getLogger(__name__)

mcp = FastMCP("MockTransport", log_level="WARNING")

# Anti-memorization: epoch salt changes weekly so transport data can't be memorized
# Set via TRANSPORT_SALT env var, or auto-generated from current week
TRANSPORT_SALT = os.getenv("TRANSPORT_SALT", "")


# ============================================================================
# City Data
# ============================================================================

CITY_AIRPORTS = {
    # US — Major Metros
    "New York": ["JFK International", "LaGuardia", "Newark Liberty"],
    "Los Angeles": ["LAX International"],
    "Chicago": ["O'Hare International", "Midway"],
    "San Francisco": ["SFO International"],
    "Miami": ["Miami International"],
    "Las Vegas": ["Harry Reid International"],
    "Washington DC": ["Dulles International", "Reagan National"],
    "Boston": ["Logan International"],
    "Seattle": ["Seattle-Tacoma International"],
    "New Orleans": ["Louis Armstrong International"],
    "Nashville": ["Nashville International"],
    "Austin": ["Austin-Bergstrom International"],
    "Denver": ["Denver International"],
    "Portland OR": ["Portland International"],
    "Philadelphia": ["Philadelphia International"],
    "San Diego": ["San Diego International"],
    "Orlando": ["Orlando International"],
    "Honolulu": ["Daniel K. Inouye International"],
    # US — Tourist / Small Cities
    "Savannah": ["Savannah/Hilton Head International"],
    "Charleston": ["Charleston International"],
    "Asheville": ["Asheville Regional"],
    "Santa Fe": ["Santa Fe Regional"],
    "Sedona": [],  # Fly into Phoenix
    "Key West": ["Key West International"],
    "Napa Valley": [],  # Fly into SFO/Oakland
    "Memphis": ["Memphis International"],
    "San Antonio": ["San Antonio International"],
    "Scottsdale": ["Phoenix Sky Harbor"],
    "Williamsburg": [],  # Fly into Norfolk/Richmond
    "Bar Harbor": [],  # Fly into Bangor
    "Jackson Hole": ["Jackson Hole Airport"],
    "Monterey": ["Monterey Regional"],
    "Annapolis": [],  # Use BWI
    "Park City": [],  # Use SLC
    "Moab": [],  # No commercial airport
    # Europe — Major Cities
    "London": ["Heathrow", "Gatwick", "Stansted"],
    "Paris": ["Charles de Gaulle", "Orly"],
    "Rome": ["Fiumicino", "Ciampino"],
    "Barcelona": ["El Prat"],
    "Amsterdam": ["Schiphol"],
    "Berlin": ["Berlin Brandenburg"],
    "Prague": ["Vaclav Havel"],
    "Vienna": ["Vienna International"],
    "Lisbon": ["Humberto Delgado"],
    "Dublin": ["Dublin Airport"],
    "Edinburgh": ["Edinburgh Airport"],
    "Copenhagen": ["Copenhagen Airport"],
    "Stockholm": ["Arlanda"],
    "Athens": ["Eleftherios Venizelos"],
    "Istanbul": ["Istanbul Airport"],
    "Budapest": ["Budapest Ferenc Liszt"],
    "Munich": ["Munich Airport"],
    "Florence": ["Amerigo Vespucci"],
    "Venice": ["Marco Polo"],
    # Europe — Small / Tourist Cities
    "Bruges": [],  # Use Brussels
    "Dubrovnik": ["Dubrovnik Airport"],
    "Santorini": ["Santorini Airport"],
    "Reykjavik": ["Keflavik International"],
    "Porto": ["Francisco Sa Carneiro"],
    "Zurich": ["Zurich Airport"],
    "Nice": ["Nice Cote d'Azur"],
    "Seville": ["Seville Airport"],
    "Krakow": ["John Paul II International"],
    "Tallinn": ["Lennart Meri"],
    "Bergen": ["Bergen Flesland"],
    "Salzburg": ["Salzburg Airport"],
    "Lucerne": [],  # Use Zurich
    "Cinque Terre": [],  # No airport
    "Hallstatt": [],  # No airport
    "Colmar": [],  # No airport
}

CITY_TRAIN_STATIONS = {
    # US — Major Metros
    "New York": ["Penn Station", "Grand Central Terminal"],
    "Los Angeles": ["Union Station"],
    "Chicago": ["Union Station"],
    "San Francisco": ["Emeryville Station"],
    "Miami": ["Miami Station"],
    "Las Vegas": [],  # No Amtrak
    "Washington DC": ["Union Station"],
    "Boston": ["South Station", "Back Bay"],
    "Seattle": ["King Street Station"],
    "New Orleans": ["Union Passenger Terminal"],
    "Nashville": [],  # No Amtrak service
    "Austin": ["Austin Station"],
    "Denver": ["Union Station"],
    "Portland OR": ["Union Station"],
    "Philadelphia": ["30th Street Station"],
    "San Diego": ["Santa Fe Depot"],
    "Orlando": ["Orlando Station"],
    "Honolulu": [],  # No trains
    # US — Tourist / Small Cities
    "Savannah": ["Savannah Station"],
    "Charleston": ["Charleston Station"],
    "Asheville": [],  # No Amtrak
    "Santa Fe": ["Lamy Station"],
    "Sedona": [],  # No trains
    "Key West": [],  # No trains
    "Napa Valley": ["Martinez Station"],
    "Memphis": ["Memphis Central Station"],
    "San Antonio": ["San Antonio Station"],
    "Scottsdale": [],  # No trains
    "Williamsburg": ["Williamsburg Station"],
    "Bar Harbor": [],  # No trains
    "Jackson Hole": [],  # No trains
    "Monterey": [],  # No trains
    "Annapolis": ["BWI Rail Station"],
    "Park City": ["Salt Lake Central"],
    "Moab": [],  # No trains
    # Europe — Major Cities
    "London": ["King's Cross St Pancras", "Paddington", "Euston", "Waterloo"],
    "Paris": ["Gare du Nord", "Gare de Lyon", "Gare Montparnasse"],
    "Rome": ["Roma Termini", "Roma Tiburtina"],
    "Barcelona": ["Barcelona Sants", "Passeig de Gracia"],
    "Amsterdam": ["Amsterdam Centraal"],
    "Berlin": ["Berlin Hauptbahnhof"],
    "Prague": ["Praha hlavni nadrazi"],
    "Vienna": ["Wien Hauptbahnhof"],
    "Lisbon": ["Santa Apolonia", "Oriente"],
    "Dublin": ["Heuston", "Connolly"],
    "Edinburgh": ["Edinburgh Waverley"],
    "Copenhagen": ["Copenhagen Central"],
    "Stockholm": ["Stockholm Central"],
    "Athens": ["Athens Station"],
    "Istanbul": ["Halkali", "Pendik"],
    "Budapest": ["Budapest Keleti"],
    "Munich": ["Munchen Hauptbahnhof"],
    "Florence": ["Firenze Santa Maria Novella"],
    "Venice": ["Venezia Santa Lucia"],
    # Europe — Small / Tourist Cities
    "Bruges": ["Brugge Station"],
    "Dubrovnik": [],  # No trains
    "Santorini": [],  # No trains (island)
    "Reykjavik": [],  # No trains
    "Porto": ["Porto Campanha", "Porto Sao Bento"],
    "Zurich": ["Zurich HB"],
    "Nice": ["Nice Ville"],
    "Seville": ["Sevilla Santa Justa"],
    "Krakow": ["Krakow Glowny"],
    "Tallinn": ["Tallinn Balti jaam"],
    "Bergen": ["Bergen Station"],
    "Salzburg": ["Salzburg Hauptbahnhof"],
    "Lucerne": ["Luzern Station"],
    "Cinque Terre": ["La Spezia Centrale"],
    "Hallstatt": [],  # No direct train service
    "Colmar": ["Colmar Station"],
}

# Approximate distances between city pairs (km)
CITY_DISTANCES = {
    # ----- short pairs from config -----
    ("New York", "Philadelphia"): 150,
    ("New York", "Boston"): 340,
    ("San Francisco", "Monterey"): 190,
    ("Los Angeles", "San Diego"): 195,
    ("Washington DC", "Annapolis"): 50,
    ("London", "Edinburgh"): 630,
    ("Paris", "Amsterdam"): 500,
    ("Rome", "Florence"): 280,
    ("Munich", "Salzburg"): 150,
    ("Vienna", "Budapest"): 250,
    ("Barcelona", "Nice"): 510,
    ("Prague", "Vienna"): 330,
    ("Lisbon", "Porto"): 310,
    ("Dublin", "Edinburgh"): 420,
    ("Copenhagen", "Stockholm"): 660,
    ("Austin", "San Antonio"): 130,
    ("Denver", "Park City"): 480,
    ("Berlin", "Prague"): 350,
    ("Amsterdam", "Bruges"): 260,
    ("Florence", "Venice"): 260,
    ("Zurich", "Lucerne"): 55,
    # ----- medium pairs from config -----
    ("New York", "Washington DC"): 360,
    ("Boston", "Philadelphia"): 480,
    ("Chicago", "Nashville"): 760,
    ("San Francisco", "Las Vegas"): 920,
    ("Miami", "Orlando"): 380,
    ("Seattle", "Portland OR"): 280,
    ("London", "Paris"): 460,
    ("Paris", "Barcelona"): 1040,
    ("Rome", "Venice"): 530,
    ("Berlin", "Munich"): 590,
    ("Amsterdam", "Berlin"): 660,
    ("London", "Amsterdam"): 560,
    ("Paris", "Rome"): 1420,
    ("Barcelona", "Seville"): 1000,
    ("Athens", "Istanbul"): 870,
    ("Budapest", "Krakow"): 400,
    ("Munich", "Prague"): 380,
    ("Vienna", "Krakow"): 460,
    ("Copenhagen", "Berlin"): 680,
    ("Lisbon", "Seville"): 460,
    ("Denver", "Austin"): 1500,
    ("Chicago", "Philadelphia"): 1200,
    ("New Orleans", "Memphis"): 620,
    # ----- long pairs from config -----
    ("New York", "Los Angeles"): 3940,
    ("New York", "Miami"): 2000,
    ("Boston", "San Francisco"): 4350,
    ("Chicago", "Los Angeles"): 2800,
    ("New York", "Seattle"): 3870,
    ("Miami", "Las Vegas"): 3640,
    ("New York", "New Orleans"): 1900,
    ("Los Angeles", "Honolulu"): 4100,
    ("Chicago", "Miami"): 2200,
    ("London", "Rome"): 1900,
    ("London", "Istanbul"): 2500,
    ("Paris", "Athens"): 2400,
    ("London", "Barcelona"): 1500,
    ("Amsterdam", "Rome"): 1650,
    ("Berlin", "Istanbul"): 2200,
    ("London", "Reykjavik"): 1890,
    ("Paris", "Istanbul"): 2250,
    ("Barcelona", "Athens"): 2100,
    ("New York", "Honolulu"): 8000,
    ("Boston", "Miami"): 2500,
    ("Seattle", "Austin"): 3100,
    ("Denver", "Miami"): 2750,
    ("Philadelphia", "San Francisco"): 4100,
    ("London", "Athens"): 2400,
    # ----- extra distances for coverage -----
    ("New York", "Chicago"): 1140,
    ("New York", "San Francisco"): 4130,
    ("New York", "Denver"): 2620,
    ("New York", "Nashville"): 1330,
    ("New York", "Orlando"): 1610,
    ("Los Angeles", "San Francisco"): 615,
    ("Los Angeles", "Las Vegas"): 435,
    ("Los Angeles", "Seattle"): 1800,
    ("Los Angeles", "Phoenix"): 595,
    ("Los Angeles", "Denver"): 1630,
    ("Chicago", "Boston"): 1370,
    ("Chicago", "Washington DC"): 1120,
    ("Chicago", "Denver"): 1480,
    ("Chicago", "Seattle"): 2780,
    ("San Francisco", "Seattle"): 1300,
    ("San Francisco", "Portland OR"): 970,
    ("Miami", "New Orleans"): 1320,
    ("Miami", "Washington DC"): 1710,
    ("Washington DC", "Philadelphia"): 220,
    ("Washington DC", "Boston"): 630,
    ("Washington DC", "Chicago"): 1120,
    ("Denver", "Las Vegas"): 1060,
    ("Denver", "Seattle"): 2100,
    ("Nashville", "Memphis"): 340,
    ("Nashville", "New Orleans"): 800,
    ("Nashville", "Austin"): 1350,
    ("Portland OR", "Las Vegas"): 1460,
    ("Orlando", "New Orleans"): 860,
    ("Savannah", "Charleston"): 170,
    ("London", "Dublin"): 560,
    ("London", "Copenhagen"): 960,
    ("London", "Berlin"): 930,
    ("London", "Munich"): 1150,
    ("Paris", "London"): 460,
    ("Paris", "Berlin"): 1060,
    ("Paris", "Nice"): 690,
    ("Paris", "Lisbon"): 1740,
    ("Paris", "Munich"): 850,
    ("Paris", "Prague"): 1030,
    ("Rome", "Barcelona"): 1360,
    ("Rome", "Munich"): 780,
    ("Rome", "Vienna"): 1120,
    ("Rome", "Athens"): 1050,
    ("Amsterdam", "London"): 560,
    ("Amsterdam", "Paris"): 500,
    ("Berlin", "Amsterdam"): 660,
    ("Berlin", "Vienna"): 680,
    ("Berlin", "Copenhagen"): 680,
    ("Vienna", "Munich"): 440,
    ("Vienna", "Rome"): 1120,
    ("Vienna", "Prague"): 330,
    ("Stockholm", "Berlin"): 1100,
    ("Stockholm", "Oslo"): 520,
    ("Istanbul", "Athens"): 870,
    ("Budapest", "Vienna"): 250,
    ("Budapest", "Prague"): 530,
    ("Edinburgh", "London"): 630,
    ("Seville", "Barcelona"): 1000,
    ("Porto", "Lisbon"): 310,
    ("Nice", "Rome"): 720,
    ("Nice", "Barcelona"): 510,
    ("Salzburg", "Vienna"): 300,
    ("Salzburg", "Munich"): 150,
    ("Zurich", "Munich"): 310,
    ("Zurich", "Paris"): 610,
    ("Krakow", "Prague"): 540,
    ("Krakow", "Vienna"): 460,
    ("Bergen", "Stockholm"): 900,
    ("Tallinn", "Stockholm"): 400,
    ("Tallinn", "Copenhagen"): 1050,
    ("Dubrovnik", "Rome"): 600,
    ("Reykjavik", "Copenhagen"): 2300,
    ("Santorini", "Athens"): 250,
}

AIRLINE_CODES = [
    "AA", "UA", "DL", "WN", "B6", "NK", "F9",
    "BA", "AF", "LH", "KL", "IB", "AZ", "SK", "EI", "TP", "OS",
]

# Train type config: (prefix, speed_kmh, price_per_km_usd)
TRAIN_TYPES = [
    ("ACE", 240, 0.35),   # Acela Express (US high-speed)
    ("NER", 160, 0.22),   # Northeast Regional (US)
    ("EUR", 300, 0.40),   # Eurostar
    ("TGV", 300, 0.38),   # TGV (France)
    ("ICE", 280, 0.36),   # ICE (Germany)
    ("AVE", 270, 0.34),   # AVE (Spain)
    ("FRC", 280, 0.36),   # Frecciarossa (Italy)
    ("REG", 120, 0.15),   # Regional (slow, cheap)
]


# ============================================================================
# Deterministic Generation Logic
# ============================================================================

def _make_seed(date: str, from_city: str, to_city: str) -> int:
    """Create deterministic seed from input parameters.

    Incorporates TRANSPORT_SALT for anti-memorization: same inputs produce
    different data across evaluation epochs (weekly rotation).
    """
    salt = TRANSPORT_SALT
    if not salt:
        salt = str(int(time.time()) // (7 * 86400))
    key = f"{salt}|{date}|{from_city}|{to_city}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _get_distance(from_city: str, to_city: str) -> int:
    """Get approximate distance between two cities in km."""
    pair = (from_city, to_city)
    if pair in CITY_DISTANCES:
        return CITY_DISTANCES[pair]
    reverse = (to_city, from_city)
    if reverse in CITY_DISTANCES:
        return CITY_DISTANCES[reverse]
    # Default estimate: salt-independent, symmetric hash for unlisted pairs
    cities_sorted = tuple(sorted([from_city, to_city]))
    key = f"distance|{cities_sorted[0]}|{cities_sorted[1]}"
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    return 500 + (seed % 2000)


def _generate_flights(
    date: str, from_city: str, to_city: str
) -> List[str]:
    """Generate deterministic flight data."""
    seed = _make_seed(date, from_city, to_city)
    rng = random.Random(seed)

    distance = _get_distance(from_city, to_city)

    from_airports = CITY_AIRPORTS.get(from_city, [])
    to_airports = CITY_AIRPORTS.get(to_city, [])
    if not from_airports or not to_airports:
        return []

    num_flights = rng.randint(8, 15)

    num_redeye = rng.randint(1, 2)
    num_normal = num_flights - num_redeye
    normal_deps = sorted(rng.sample(range(300, 1380), min(num_normal, 1080)))
    redeye_deps = [rng.randint(1380, 1500) for _ in range(num_redeye)]
    dep_minutes = sorted(normal_deps + redeye_deps)

    flights = []
    used_flight_numbers = set()

    for i, dep_min in enumerate(dep_minutes):
        airline = rng.choice(AIRLINE_CODES)

        flight_id = None
        for _ in range(10):
            flight_num = rng.randint(100, 9999)
            candidate = f"{airline}{flight_num}"
            if candidate not in used_flight_numbers:
                flight_id = candidate
                used_flight_numbers.add(flight_id)
                break
        if flight_id is None:
            continue

        dep_airport = rng.choice(from_airports)
        arr_airport = rng.choice(to_airports)

        flight_hours = distance / 750
        flight_hours *= (0.9 + rng.random() * 0.2)
        flight_minutes = int(flight_hours * 60)
        flight_minutes = max(60, flight_minutes)

        arr_min = dep_min + flight_minutes
        dep_h, dep_m = divmod(dep_min, 60)
        arr_h, arr_m = divmod(arr_min, 60)

        next_day = ""
        if arr_h >= 24:
            arr_h -= 24
            next_day = " (next day)"

        display_dep_h = dep_h % 24 if dep_h >= 24 else dep_h

        base_price = distance * 0.15 + 50
        is_redeye = dep_min >= 1380 or dep_min < 300
        if rng.random() < 0.3:
            price_variation = rng.uniform(0.55, 0.85)
        else:
            price_variation = rng.uniform(1.1, 1.7)
        price = round(base_price * price_variation)
        if is_redeye:
            price = int(price * rng.uniform(0.6, 0.8))
        price = max(50, min(800, price))

        dur_h = flight_minutes // 60
        dur_m = flight_minutes % 60
        duration_str = f"{dur_h}h {dur_m}min" if dur_m > 0 else f"{dur_h}h"

        record = (
            f"Flight {flight_id}, price ${price}, "
            f"departs {display_dep_h:02d}:{dep_m:02d} from {dep_airport}, "
            f"arrives {arr_h:02d}:{arr_m:02d}{next_day} at {arr_airport}, "
            f"flight duration {duration_str}"
        )
        flights.append(record)

    return flights


def _generate_trains(
    date: str, from_city: str, to_city: str
) -> List[str]:
    """Generate deterministic train data."""
    seed = _make_seed(date, from_city, to_city)
    rng = random.Random(seed)

    distance = _get_distance(from_city, to_city)

    from_stations = CITY_TRAIN_STATIONS.get(from_city, [])
    to_stations = CITY_TRAIN_STATIONS.get(to_city, [])
    if not from_stations or not to_stations:
        return []

    available_types = []
    if distance <= 500:
        available_types = [("ACE", 240, 0.35), ("NER", 160, 0.22), ("EUR", 300, 0.40), ("REG", 120, 0.15)]
    elif distance <= 1500:
        available_types = [("ACE", 240, 0.35), ("TGV", 300, 0.38), ("ICE", 280, 0.36), ("AVE", 270, 0.34), ("FRC", 280, 0.36), ("REG", 120, 0.15)]
    else:
        available_types = TRAIN_TYPES[:]

    num_trains = rng.randint(8, 15)
    dep_minutes = sorted(rng.sample(range(360, 1380), num_trains))

    trains = []
    used_train_numbers = set()

    for i, dep_min in enumerate(dep_minutes):
        train_type = rng.choice(available_types)
        prefix, speed, price_per_km = train_type

        train_id = None
        for _ in range(10):
            if prefix in ("ACE", "EUR", "TGV", "ICE", "AVE", "FRC"):
                train_num = rng.randint(1, 9999)
            else:
                train_num = rng.randint(1, 999)
            candidate = f"{prefix}{train_num}"
            if candidate not in used_train_numbers:
                train_id = candidate
                used_train_numbers.add(train_id)
                break
        if train_id is None:
            continue

        dep_station = rng.choice(from_stations)
        arr_station = rng.choice(to_stations)

        travel_hours = distance / speed
        travel_hours *= (0.9 + rng.random() * 0.3)
        travel_minutes = int(travel_hours * 60)
        travel_minutes = max(30, travel_minutes)

        arr_min = dep_min + travel_minutes
        dep_h, dep_m = divmod(dep_min, 60)
        arr_h, arr_m = divmod(arr_min, 60)

        if arr_h >= 24:
            if prefix in ("NER", "REG"):
                arr_h = arr_h % 24
            else:
                continue

        # Price — skewed distribution for high-speed trains
        base_price = distance * price_per_km
        if prefix in ("ACE", "EUR", "TGV", "ICE", "AVE", "FRC"):
            if rng.random() < 0.3:
                price_variation = rng.uniform(0.55, 0.85)
            else:
                price_variation = rng.uniform(1.1, 1.7)
        else:
            price_variation = rng.uniform(0.85, 1.15)
        price = round(base_price * price_variation)
        price = max(15, min(500, price))

        dur_h = travel_minutes // 60
        dur_m = travel_minutes % 60
        if dur_h > 0:
            duration_str = f"{dur_h}h {dur_m}min" if dur_m > 0 else f"{dur_h}h"
        else:
            duration_str = f"{dur_m} min"

        record = (
            f"Direct train {train_id}, price ${price}, "
            f"departs {dep_h:02d}:{dep_m:02d} from {dep_station}, "
            f"arrives {arr_h:02d}:{arr_m:02d} at {arr_station}, "
            f"duration approx {duration_str}."
        )
        trains.append(record)

    return trains


# ============================================================================
# MCP Tools
# ============================================================================

@mcp.tool()
async def search_flights(date: str, from_city: str, to_city: str) -> str:
    """
    Search flights between cities.

    date: YYYY-MM-DD format
    from_city: Departure city name
    to_city: Arrival city name
    """
    try:
        flights = _generate_flights(date, from_city, to_city)
        if not flights:
            raise ValueError(f"No flights available between {from_city} and {to_city}")
        return json.dumps(flights, ensure_ascii=False)
    except Exception as e:
        logger.error(f"[search_flights] Error: {e}")
        raise ValueError(f"No flights available between {from_city} and {to_city}: {e}")


@mcp.tool()
async def search_train_tickets(
    date: str,
    from_city: str,
    to_city: str,
    from_city_adcode: str = "",
    to_city_adcode: str = "",
    from_lat: str = "",
    from_lon: str = "",
    to_lat: str = "",
    to_lon: str = "",
) -> str:
    """
    Search train tickets between cities.

    date: Departure date (YYYY-MM-DD format)
    from_city / to_city: City names
    from_city_adcode / to_city_adcode: Administrative codes
    from_lat, from_lon, to_lat, to_lon: Coordinates
    """
    try:
        trains = _generate_trains(date, from_city, to_city)
        if not trains:
            raise ValueError(f"No direct trains available between {from_city} and {to_city}")
        return json.dumps(trains, ensure_ascii=False)
    except Exception as e:
        logger.error(f"[search_train_tickets] Error: {e}")
        raise ValueError(f"No direct trains available between {from_city} and {to_city}: {e}")


if __name__ == "__main__":
    mcp.run()
