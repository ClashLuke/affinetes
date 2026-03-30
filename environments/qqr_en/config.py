"""
English Travel Planning Evaluation Environment - Configuration

Tools: OSM (POI search, routing, weather) and Transport (flight/train search)
"""

import os
from typing import List

# API Keys
CHUTES_API_KEY = os.getenv("CHUTES_API_KEY")
PYTHONPATH = os.getenv("PYTHONPATH", "")

# Required tools by problem type
REQUIRED_TOOLS_BY_TYPE = {
    "intercity": ["poi_search", "direction", "weather", "search_flights", "search_train_tickets"],
    "multiday": ["poi_search", "around_search", "direction", "weather"],
    "hybrid": ["poi_search", "around_search", "direction", "weather", "search_flights", "search_train_tickets"],
    "single_poi": ["poi_search", "around_search", "direction", "weather"],
    "food_tour": ["poi_search", "around_search", "direction", "weather"],
    "business": ["poi_search", "direction", "weather", "search_flights", "search_train_tickets"],
    "family_study": ["poi_search", "around_search", "direction", "weather"],
}

# Cities for problem generation (~70 cities, US + Europe)
MAJOR_CITIES: List[str] = [
    # US — Major Metros
    "New York", "Los Angeles", "Chicago", "San Francisco", "Miami",
    "Las Vegas", "Washington DC", "Boston", "Seattle", "New Orleans",
    "Nashville", "Austin", "Denver", "Portland OR", "Philadelphia",
    "San Diego", "Orlando", "Honolulu",
    # US — Tourist / Small Cities
    "Savannah", "Charleston", "Asheville", "Santa Fe", "Sedona",
    "Key West", "Napa Valley", "Memphis", "San Antonio", "Scottsdale",
    "Williamsburg", "Bar Harbor", "Jackson Hole", "Monterey", "Annapolis",
    "Park City", "Moab",
    # Europe — Major Cities
    "London", "Paris", "Rome", "Barcelona", "Amsterdam", "Berlin",
    "Prague", "Vienna", "Lisbon", "Dublin", "Edinburgh", "Copenhagen",
    "Stockholm", "Athens", "Istanbul", "Budapest", "Munich", "Florence",
    "Venice",
    # Europe — Small / Tourist Cities
    "Bruges", "Dubrovnik", "Santorini", "Reykjavik", "Porto", "Zurich",
    "Nice", "Seville", "Krakow", "Tallinn", "Bergen", "Salzburg",
    "Lucerne", "Cinque Terre", "Hallstatt", "Colmar",
]

# City pairs by distance
CITY_PAIRS = {
    "short": [
        ("New York", "Philadelphia"), ("New York", "Boston"), ("San Francisco", "Monterey"),
        ("Los Angeles", "San Diego"), ("Washington DC", "Annapolis"), ("London", "Edinburgh"),
        ("Paris", "Amsterdam"), ("Rome", "Florence"), ("Munich", "Salzburg"),
        ("Vienna", "Budapest"), ("Barcelona", "Nice"), ("Prague", "Vienna"),
        ("Lisbon", "Porto"), ("Dublin", "Edinburgh"), ("Copenhagen", "Stockholm"),
        ("Austin", "San Antonio"), ("Denver", "Park City"), ("Berlin", "Prague"),
        ("Amsterdam", "Bruges"), ("Florence", "Venice"), ("Zurich", "Lucerne"),
    ],
    "medium": [
        ("New York", "Washington DC"), ("Boston", "Philadelphia"), ("Chicago", "Nashville"),
        ("San Francisco", "Las Vegas"), ("Miami", "Orlando"), ("Seattle", "Portland OR"),
        ("London", "Paris"), ("Paris", "Barcelona"), ("Rome", "Venice"),
        ("Berlin", "Munich"), ("Amsterdam", "Berlin"), ("London", "Amsterdam"),
        ("Paris", "Rome"), ("Barcelona", "Seville"), ("Athens", "Istanbul"),
        ("Budapest", "Krakow"), ("Munich", "Prague"), ("Vienna", "Krakow"),
        ("Copenhagen", "Berlin"), ("Lisbon", "Seville"), ("Denver", "Austin"),
        ("Chicago", "Philadelphia"), ("New Orleans", "Memphis"),
    ],
    "long": [
        ("New York", "Los Angeles"), ("New York", "Miami"), ("Boston", "San Francisco"),
        ("Chicago", "Los Angeles"), ("New York", "Seattle"), ("Miami", "Las Vegas"),
        ("New York", "New Orleans"), ("Los Angeles", "Honolulu"), ("Chicago", "Miami"),
        ("London", "Rome"), ("London", "Istanbul"), ("Paris", "Athens"),
        ("London", "Barcelona"), ("Amsterdam", "Rome"), ("Berlin", "Istanbul"),
        ("London", "Reykjavik"), ("Paris", "Istanbul"), ("Barcelona", "Athens"),
        ("New York", "Honolulu"), ("Boston", "Miami"), ("Seattle", "Austin"),
        ("Denver", "Miami"), ("Philadelphia", "San Francisco"), ("London", "Athens"),
    ],
}

# Problem types (7 types for expanded task space)
PROBLEM_TYPES = [
    "intercity", "multiday", "hybrid",
    "single_poi", "food_tour", "business", "family_study",
]

# Tool coverage threshold by problem type
REQUIRED_TOOLS_THRESHOLD = {
    "intercity": 0.6,
    "multiday": 0.6,
    "hybrid": 0.6,
    "single_poi": 0.6,
    "food_tour": 0.6,
    "business": 0.6,
    "family_study": 0.6,
}

# Core tools that must all be called
CORE_TOOLS_BY_TYPE = {
    "intercity": set(),
    "multiday": {"poi_search"},
    "hybrid": {"poi_search"},
    "single_poi": {"poi_search"},
    "food_tour": {"poi_search"},
    "business": {"poi_search"},
    "family_study": {"poi_search"},
}

# Tool diversity tiers by problem type
TOOL_TIERS_BY_TYPE = {
    "food_tour":    {"must_call": {"poi_search", "weather"}, "should_call": {"direction"},       "nice_to_have": {"around_search"}},
    "multiday":     {"must_call": {"poi_search", "weather"}, "should_call": {"direction"},       "nice_to_have": {"around_search"}},
    "single_poi":   {"must_call": {"poi_search", "weather"}, "should_call": {"around_search"},   "nice_to_have": {"direction"}},
    "family_study": {"must_call": {"poi_search", "weather"}, "should_call": {"direction"},       "nice_to_have": {"around_search"}},
    "intercity":    {"must_call": {"poi_search"},            "should_call": set(),                "nice_to_have": {"direction"}},
    "hybrid":       {"must_call": {"poi_search"},            "should_call": {"direction"},        "nice_to_have": {"around_search"}},
    "business":     {"must_call": {"poi_search"},            "should_call": set(),                "nice_to_have": {"direction"}},
}
DIVERSITY_SHOULD_CALL_PENALTY = 0.25
DIVERSITY_NICE_TO_HAVE_BONUS = 0.05
DIVERSITY_FLOOR = 0.3
DIVERSITY_ATTEMPTED_RECOVERY = 0.15

# Transport tools
TRANSPORT_TOOLS = {"search_flights", "search_train_tickets"}
REQUIRES_TRANSPORT = {"intercity", "hybrid", "business"}

# Conflicting constraint pairs
CONFLICTING_CONSTRAINT_PAIRS = [
    ("deep experience", "relaxed leisure"),
    ("budget priority", "comfort priority"),
    ("speed priority", "economy priority"),
    ("avoid crowds", "popular landmark checklist"),
    ("public transit priority", "speed priority"),
    ("vegetarian requirement", "foodie exploration"),
    ("no red-eye flights", "economy priority"),
]

# Anti-memorization: require minimum info consistency ratio
INFO_CONSISTENCY_MIN_RATIO = 0.4

# IC minimum quantity gate
IC_MIN_QUANTITY_THRESHOLD = 5
IC_MIN_QUANTITY_RATIO = 0.2
IC_MIN_QUANTITY_CAP = 3
IC_BELOW_MINIMUM_SCALE = 0.65

# IC bonus categories
IC_BONUS_CATEGORIES = {"distances", "road_names", "travel_durations", "times"}

# POI IC denominator cap
IC_POI_DENOMINATOR_CAP = 30

# POI density penalty
IC_POI_DENSITY_THRESHOLD = 20
IC_POI_DENSITY_DECAY = 0.02

# Single category max contribution share
IC_CATEGORY_MAX_SHARE = 0.35

# Template detection parameters
FACT_INTEGRATION_MIN_REASONING = 3
FACT_INTEGRATION_PENALTY = 0.6

# Format validation thresholds
FORMAT_MIN_LENGTH = 200

# Anti-echo
TIER2_PROXIMITY_DISTANCE = 500
STRUCTURAL_CREDIT_RATIO = 0.1

# IC context-sensitive matching
IC_OUT_OF_CONTEXT_WEIGHT = 0.5

# IC breadth
INFO_CONSISTENCY_MIN_BREADTH_TOTAL = 4
IC_BREADTH_PENALTY_MULTIPLIER = 0.5

# Code-determined tool_info_used thresholds
CODE_TOOL_USED_IC_THRESHOLD = 6.0
CODE_TOOL_USED_COMP_THRESHOLD = 6.0
CODE_TOOL_USED_IC_THRESHOLD_NONTRANSPORT = 8.0
CODE_TOOL_USED_COMP_THRESHOLD_NONTRANSPORT = 8.0

# POI verification
ENABLE_POI_VERIFICATION = True
MIN_POI_MATCH_COUNT = 2

# Transport grounding
ENABLE_TRANSPORT_GROUNDING = True
TRANSPORT_GROUNDING_CONFIG = {
    "transport_id_match_ratio": 1.0,
    "transport_price_tolerance": 0.15,
    "transport_price_match_ratio": 0.7,
    "transport_time_match_ratio": 0.7,
    "max_transport_fabrication_ratio": 0.2,
}

# Code score weights (max 50)
CODE_SCORE_WEIGHTS = {
    "tool_coverage": 0.0,
    "tool_validity": 0.0,
    "info_consistency": 25.0,
    "completeness": 25.0,
}

# Info consistency ratio divisor
INFO_CONSISTENCY_RATIO_DIVISOR = 0.5

# Fabrication penalty
FABRICATION_PENALTY_MAX = -12.5

# Hard constraint penalty multipliers
HARD_CONSTRAINT_PENALTIES = {
    "format_valid": 0.15,
    "tool_info_used": 0.0,
    "required_tools_called": 0.5,
    "poi_names_verified": 0.7,
    "transport_grounded": 0.3,
    "tool_quality": 0.5,
}

# LLM-code smooth coupling factor
LLM_CODE_RATIO_FACTOR = 0.6

# LLM rubric penalty ranges
LLM_RUBRIC_PENALTY_RANGES = {
    "no_transport_mode": (2, 4),
    "no_time_slots": (1, 3),
    "time_conflict": (3, 5),
    "cross_city_no_transport": (3, 5),
    "cross_district": (2, 4),
    "backtracking": (1, 3),
    "no_order_reason": (1, 3),
    "bad_geography": (3, 5),
    "ungrounded_transport": (3, 5),
    "ungrounded_time_distance": (2, 4),
    "fabricated_price": (2, 4),
    "ungrounded_poi": (1, 3),
}

# LLM score weights (max 50) - 5 dimensions x 10 points each
LLM_SCORE_WEIGHTS = {
    "practicality": 10.0,
    "logic": 10.0,
    "user_experience": 10.0,
    "analysis_depth": 10.0,
    "factual_grounding": 10.0,
}

# LLM evaluation models
LLM_MODELS = [
    "openai/gpt-oss-120b-TEE",
    "Qwen/Qwen3-235B-A22B-Instruct-2507-TEE",
    "Qwen/Qwen2.5-72B-Instruct",
    "Qwen/Qwen3-32B",
]
LLM_QUALITY_MODELS = LLM_MODELS
LLM_GROUNDING_MODELS = LLM_MODELS

# Total scores
TOTAL_CODE_SCORE = sum(CODE_SCORE_WEIGHTS.values())
TOTAL_LLM_SCORE = sum(LLM_SCORE_WEIGHTS.values())

# Minimum per-person one-way transport cost estimate by distance category (USD)
MIN_TRANSPORT_COST = {
    "short": 30,
    "medium": 80,
    "long": 200,
}

# Evaluation settings
MAX_TOOL_STEPS = 15

# System prompt for the travel planning agent
SYSTEM_PROMPT = """You are a professional travel planning assistant that helps users plan trips.

## Available Tools

You can use the following tools to gather real information:

1. **poi_search(address, region)** - Search for place information
   - address: Place name or keyword (e.g. "Central Park", "train station")
   - region: Optional, city name to narrow search scope

2. **around_search(location, radius, keyword, region)** - Nearby search
   - location: Center point coordinates (longitude,latitude)
   - radius: Search radius in meters (max 50000)
   - keyword: Search keyword
   - region: Optional, city name

3. **direction(origin, destination, mode, waypoints)** - Route planning
   - origin: Origin coordinates (longitude,latitude)
   - destination: Destination coordinates (longitude,latitude)
   - mode: Travel mode (driving/walking/bicycling/transit)
   - waypoints: Optional, via points as semicolon-separated coordinates

4. **weather(city)** - Weather forecast
   - city: City name

5. **search_flights(date, from_city, to_city)** - Flight search
   - date: Date in YYYY-MM-DD format
   - from_city: Departure city
   - to_city: Arrival city

6. **search_train_tickets(date, from_city, to_city)** - Train ticket search
   - date: Date in YYYY-MM-DD format
   - from_city: Departure city
   - to_city: Arrival city

## Workflow

1. **Step 1**: Call poi_search to find attractions, hotels, restaurants, etc.
2. **Step 2**: Call weather to check the destination forecast (**must call**)
3. **Step 3**: Call direction to plan routes between attractions (**must call**)
4. **Step 4**: If needed, call around_search to find nearby facilities
5. **Finally**: Based on all tool results, provide a detailed travel plan

## Important Requirements

- You **must** call multiple tools to gather complete information
- You **must** call the weather tool — it's critical for travel planning
- You **must** call the direction tool to plan routes with specific travel times and distances
- All information in your final plan must match the tool results
- Do not fabricate information that tools did not return
- Do not rush to give a final plan before gathering enough information
"""

# OpenAI Function Calling Schema
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "poi_search",
            "description": "Search for place information (attractions, hotels, restaurants, etc.). Returns name, address, coordinates, and other details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "address": {
                        "type": "string",
                        "description": "Search keyword or address, e.g. 'Central Park', 'museums near downtown'"
                    },
                    "region": {
                        "type": "string",
                        "description": "City name to narrow search scope, e.g. 'New York', 'London'"
                    }
                },
                "required": ["address"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "around_search",
            "description": "Nearby search. Search for places within a specified center point and radius.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "Center point coordinates, format 'longitude,latitude', e.g. '-73.968,40.785'"
                    },
                    "radius": {
                        "type": "integer",
                        "description": "Search radius in meters, range 0-50000"
                    },
                    "keyword": {
                        "type": "string",
                        "description": "Search keyword, e.g. 'restaurant', 'hotel'"
                    },
                    "region": {
                        "type": "string",
                        "description": "City name"
                    }
                },
                "required": ["location"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "direction",
            "description": "Route planning. Calculate route, distance, and travel time between two points.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {
                        "type": "string",
                        "description": "Origin coordinates, format 'longitude,latitude'"
                    },
                    "destination": {
                        "type": "string",
                        "description": "Destination coordinates, format 'longitude,latitude'"
                    },
                    "mode": {
                        "type": "string",
                        "description": "Travel mode: driving, walking, bicycling, transit",
                        "enum": ["driving", "walking", "bicycling", "transit"]
                    },
                    "waypoints": {
                        "type": "string",
                        "description": "Via points, semicolon-separated coordinates. Max 16 points."
                    }
                },
                "required": ["origin", "destination"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Weather forecast. Get weather forecast for a specified city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. 'New York', 'London'"
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "Flight search. Query flight information between two cities.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "Departure date, format YYYY-MM-DD"
                    },
                    "from_city": {
                        "type": "string",
                        "description": "Departure city name"
                    },
                    "to_city": {
                        "type": "string",
                        "description": "Arrival city name"
                    }
                },
                "required": ["date", "from_city", "to_city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_train_tickets",
            "description": "Train ticket search. Query train service between two cities.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "Departure date, format YYYY-MM-DD"
                    },
                    "from_city": {
                        "type": "string",
                        "description": "Departure city name"
                    },
                    "to_city": {
                        "type": "string",
                        "description": "Arrival city name"
                    }
                },
                "required": ["date", "from_city", "to_city"]
            }
        }
    }
]

# ============================================================================
# CITY_PAIRS SAFETY ASSERTIONS
# ============================================================================
CITIES_WITHOUT_AIRPORTS = {
    "Napa Valley", "Williamsburg", "Bar Harbor", "Moab", "Park City",
    "Cinque Terre", "Hallstatt", "Colmar", "Bruges",
}
CITIES_WITHOUT_TRAINS = {
    "Honolulu", "Key West", "Sedona", "Moab", "Jackson Hole",
    "Bar Harbor", "Scottsdale", "Monterey", "Santorini", "Reykjavik",
    "Hallstatt", "Dubrovnik",
}

for _dist, _pairs in CITY_PAIRS.items():
    for _o, _d in _pairs:
        assert (_o not in CITIES_WITHOUT_AIRPORTS or _o not in CITIES_WITHOUT_TRAINS), \
            f"CITY_PAIR ({_o}, {_d}): {_o} has no transport"
        assert (_d not in CITIES_WITHOUT_AIRPORTS or _d not in CITIES_WITHOUT_TRAINS), \
            f"CITY_PAIR ({_o}, {_d}): {_d} has no transport"
