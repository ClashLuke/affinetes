"""
City Knowledge Graph for English Travel Planning.

Provides semantically grounded city profiles covering all MAJOR_CITIES.
Used by problem_generator.py to ensure:
- Cities match their food themes (no seafood in landlocked cities)
- Interests align with city strengths
- Seasonal appropriateness (no winter trips to closed scenic areas)
- POI pool auto-generated from landmarks
"""

from dataclasses import dataclass, field
from typing import Dict, List

from config import MAJOR_CITIES


@dataclass
class CityProfile:
    specialties: List[str]      # City strengths (from MULTIDAY_INTERESTS)
    landmarks: List[str]        # Famous attractions (2-6)
    food_themes: List[str]      # Matching FOOD_THEMES (at least 1)
    seasonal_avoid: List[int]   # Months to avoid (empty = year-round)


CITY_KNOWLEDGE: Dict[str, CityProfile] = {
    # ======================== US — Major Metros ========================
    "New York": CityProfile(
        specialties=["cultural history", "museums", "foodie exploration", "shopping"],
        landmarks=["Statue of Liberty", "Central Park", "Metropolitan Museum of Art", "Times Square", "Brooklyn Bridge", "Empire State Building"],
        food_themes=["Michelin restaurants", "street food", "ethnic cuisine", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Los Angeles": CityProfile(
        specialties=["beach resort", "foodie exploration", "photography", "shopping"],
        landmarks=["Hollywood Sign", "Griffith Observatory", "Santa Monica Pier", "Getty Center", "Venice Beach"],
        food_themes=["ethnic cuisine", "Michelin restaurants", "street food", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Chicago": CityProfile(
        specialties=["cultural history", "museums", "foodie exploration", "photography"],
        landmarks=["Millennium Park", "Art Institute of Chicago", "Willis Tower", "Navy Pier", "Wrigley Field"],
        food_themes=["local street food", "Michelin restaurants", "ethnic cuisine"],
        seasonal_avoid=[],
    ),
    "San Francisco": CityProfile(
        specialties=["cultural history", "foodie exploration", "photography", "natural scenery"],
        landmarks=["Golden Gate Bridge", "Alcatraz Island", "Fisherman's Wharf", "Chinatown", "Lombard Street"],
        food_themes=["Michelin restaurants", "seafood", "ethnic cuisine", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Miami": CityProfile(
        specialties=["beach resort", "foodie exploration", "shopping", "relaxation"],
        landmarks=["South Beach", "Art Deco Historic District", "Vizcaya Museum", "Little Havana", "Everglades National Park"],
        food_themes=["seafood", "ethnic cuisine", "Michelin restaurants"],
        seasonal_avoid=[8, 9],  # hurricane season peak
    ),
    "Las Vegas": CityProfile(
        specialties=["shopping", "foodie exploration", "relaxation", "photography"],
        landmarks=["The Strip", "Fremont Street", "Bellagio Fountains", "Red Rock Canyon", "High Roller"],
        food_themes=["Michelin restaurants", "heritage restaurants", "craft drinks & desserts"],
        seasonal_avoid=[7, 8],  # extreme heat
    ),
    "Washington DC": CityProfile(
        specialties=["cultural history", "museums", "photography"],
        landmarks=["National Mall", "Smithsonian Museums", "Lincoln Memorial", "Capitol Building", "Arlington Cemetery"],
        food_themes=["ethnic cuisine", "Michelin restaurants", "heritage restaurants"],
        seasonal_avoid=[],
    ),
    "Boston": CityProfile(
        specialties=["cultural history", "museums", "foodie exploration"],
        landmarks=["Freedom Trail", "Fenway Park", "Harvard University", "Boston Common", "New England Aquarium"],
        food_themes=["seafood", "heritage restaurants", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Seattle": CityProfile(
        specialties=["natural scenery", "foodie exploration", "cultural history", "photography"],
        landmarks=["Space Needle", "Pike Place Market", "Museum of Pop Culture", "Chihuly Garden", "Pioneer Square"],
        food_themes=["seafood", "craft drinks & desserts", "ethnic cuisine", "street food"],
        seasonal_avoid=[],
    ),
    "New Orleans": CityProfile(
        specialties=["foodie exploration", "cultural history", "folk culture", "photography"],
        landmarks=["French Quarter", "Jackson Square", "Garden District", "Bourbon Street", "St. Louis Cathedral"],
        food_themes=["local street food", "heritage restaurants", "ethnic cuisine", "craft drinks & desserts"],
        seasonal_avoid=[8, 9],  # hurricane season
    ),
    "Nashville": CityProfile(
        specialties=["cultural history", "folk culture", "foodie exploration"],
        landmarks=["Grand Ole Opry", "Country Music Hall of Fame", "Broadway Honky Tonks", "Parthenon", "Ryman Auditorium"],
        food_themes=["BBQ & grill", "local street food", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Austin": CityProfile(
        specialties=["foodie exploration", "folk culture", "outdoor sports"],
        landmarks=["Congress Avenue Bridge", "Barton Springs Pool", "South Congress", "Texas State Capitol", "Lady Bird Lake"],
        food_themes=["BBQ & grill", "street food", "ethnic cuisine", "craft drinks & desserts"],
        seasonal_avoid=[7, 8],  # extreme heat
    ),
    "Denver": CityProfile(
        specialties=["outdoor sports", "natural scenery", "hiking", "craft drinks & desserts"],
        landmarks=["Red Rocks Amphitheatre", "Denver Art Museum", "Rocky Mountain National Park", "Union Station", "Denver Botanic Gardens"],
        food_themes=["craft drinks & desserts", "BBQ & grill", "local street food"],
        seasonal_avoid=[],
    ),
    "Portland OR": CityProfile(
        specialties=["foodie exploration", "natural scenery", "folk culture"],
        landmarks=["Powell's City of Books", "Portland Japanese Garden", "Pittock Mansion", "Multnomah Falls", "Pearl District"],
        food_themes=["street food", "craft drinks & desserts", "vegetarian & vegan", "ethnic cuisine"],
        seasonal_avoid=[],
    ),
    "Philadelphia": CityProfile(
        specialties=["cultural history", "museums", "foodie exploration"],
        landmarks=["Independence Hall", "Liberty Bell", "Philadelphia Museum of Art", "Reading Terminal Market", "Eastern State Penitentiary"],
        food_themes=["local street food", "heritage restaurants", "ethnic cuisine"],
        seasonal_avoid=[],
    ),
    "San Diego": CityProfile(
        specialties=["beach resort", "natural scenery", "family fun", "relaxation"],
        landmarks=["San Diego Zoo", "Balboa Park", "Coronado Beach", "Gaslamp Quarter", "La Jolla Cove"],
        food_themes=["seafood", "ethnic cuisine", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Orlando": CityProfile(
        specialties=["family fun", "relaxation", "shopping"],
        landmarks=["Walt Disney World", "Universal Studios", "Kennedy Space Center", "ICON Park", "SeaWorld"],
        food_themes=["local street food", "ethnic cuisine"],
        seasonal_avoid=[8, 9],  # hurricane season
    ),
    "Honolulu": CityProfile(
        specialties=["beach resort", "natural scenery", "relaxation", "hiking"],
        landmarks=["Waikiki Beach", "Diamond Head", "Pearl Harbor Memorial", "Hanauma Bay", "Iolani Palace"],
        food_themes=["seafood", "ethnic cuisine", "local street food"],
        seasonal_avoid=[],
    ),
    # ======================== US — Tourist / Small Cities ========================
    "Savannah": CityProfile(
        specialties=["cultural history", "historic towns", "photography", "foodie exploration"],
        landmarks=["Forsyth Park", "River Street", "Bonaventure Cemetery", "Cathedral of St. John", "Mercer-Williams House"],
        food_themes=["heritage restaurants", "seafood", "local street food"],
        seasonal_avoid=[7, 8],
    ),
    "Charleston": CityProfile(
        specialties=["cultural history", "historic towns", "foodie exploration", "beach resort"],
        landmarks=["Rainbow Row", "Fort Sumter", "Waterfront Park", "Charleston City Market", "Magnolia Plantation"],
        food_themes=["heritage restaurants", "seafood", "local street food"],
        seasonal_avoid=[8, 9],
    ),
    "Asheville": CityProfile(
        specialties=["natural scenery", "foodie exploration", "folk culture", "hiking"],
        landmarks=["Biltmore Estate", "Blue Ridge Parkway", "Downtown Asheville", "River Arts District"],
        food_themes=["craft drinks & desserts", "local street food", "vegetarian & vegan"],
        seasonal_avoid=[],
    ),
    "Santa Fe": CityProfile(
        specialties=["cultural history", "folk culture", "photography", "foodie exploration"],
        landmarks=["Santa Fe Plaza", "Georgia O'Keeffe Museum", "Canyon Road", "Loretto Chapel", "Palace of the Governors"],
        food_themes=["ethnic cuisine", "local street food", "heritage restaurants"],
        seasonal_avoid=[],
    ),
    "Sedona": CityProfile(
        specialties=["natural scenery", "hiking", "photography", "relaxation"],
        landmarks=["Cathedral Rock", "Bell Rock", "Chapel of the Holy Cross", "Devil's Bridge", "Slide Rock State Park"],
        food_themes=["local street food", "craft drinks & desserts"],
        seasonal_avoid=[7, 8],
    ),
    "Key West": CityProfile(
        specialties=["beach resort", "cultural history", "relaxation", "photography"],
        landmarks=["Duval Street", "Ernest Hemingway Home", "Fort Zachary Taylor", "Mallory Square", "Dry Tortugas"],
        food_themes=["seafood", "local street food", "craft drinks & desserts"],
        seasonal_avoid=[8, 9],
    ),
    "Napa Valley": CityProfile(
        specialties=["foodie exploration", "relaxation", "photography", "natural scenery"],
        landmarks=["Napa Valley Wine Train", "Castello di Amorosa", "Oxbow Public Market", "Robert Mondavi Winery"],
        food_themes=["Michelin restaurants", "craft drinks & desserts", "heritage restaurants"],
        seasonal_avoid=[],
    ),
    "Memphis": CityProfile(
        specialties=["cultural history", "folk culture", "foodie exploration"],
        landmarks=["Graceland", "Beale Street", "National Civil Rights Museum", "Sun Studio", "Memphis Rock 'n' Soul Museum"],
        food_themes=["BBQ & grill", "local street food", "heritage restaurants"],
        seasonal_avoid=[7, 8],
    ),
    "San Antonio": CityProfile(
        specialties=["cultural history", "folk culture", "foodie exploration", "family fun"],
        landmarks=["The Alamo", "River Walk", "San Antonio Missions", "Pearl District", "Natural Bridge Caverns"],
        food_themes=["ethnic cuisine", "BBQ & grill", "local street food"],
        seasonal_avoid=[7, 8],
    ),
    "Scottsdale": CityProfile(
        specialties=["relaxation", "outdoor sports", "shopping", "hot springs"],
        landmarks=["Old Town Scottsdale", "Taliesin West", "McDowell Sonoran Preserve", "Scottsdale Museum of Contemporary Art"],
        food_themes=["Michelin restaurants", "craft drinks & desserts"],
        seasonal_avoid=[6, 7, 8],  # extreme heat
    ),
    "Williamsburg": CityProfile(
        specialties=["cultural history", "historic towns", "family fun"],
        landmarks=["Colonial Williamsburg", "Busch Gardens", "Jamestown Settlement", "Governor's Palace"],
        food_themes=["heritage restaurants", "local street food"],
        seasonal_avoid=[],
    ),
    "Bar Harbor": CityProfile(
        specialties=["natural scenery", "hiking", "wildlife", "seafood"],
        landmarks=["Acadia National Park", "Cadillac Mountain", "Bar Island", "Thunder Hole"],
        food_themes=["seafood", "local street food"],
        seasonal_avoid=[12, 1, 2, 3],
    ),
    "Jackson Hole": CityProfile(
        specialties=["natural scenery", "outdoor sports", "hiking", "wildlife"],
        landmarks=["Grand Teton National Park", "Yellowstone National Park", "Jackson Town Square", "National Elk Refuge"],
        food_themes=["local street food", "BBQ & grill"],
        seasonal_avoid=[],
    ),
    "Monterey": CityProfile(
        specialties=["natural scenery", "beach resort", "wildlife", "photography"],
        landmarks=["Monterey Bay Aquarium", "17-Mile Drive", "Cannery Row", "Big Sur", "Point Lobos"],
        food_themes=["seafood", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Annapolis": CityProfile(
        specialties=["cultural history", "beach resort", "foodie exploration"],
        landmarks=["US Naval Academy", "Maryland State House", "City Dock", "William Paca House"],
        food_themes=["seafood", "heritage restaurants"],
        seasonal_avoid=[],
    ),
    "Park City": CityProfile(
        specialties=["outdoor sports", "natural scenery", "relaxation"],
        landmarks=["Park City Mountain Resort", "Historic Main Street", "Utah Olympic Park", "Deer Valley Resort"],
        food_themes=["Michelin restaurants", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Moab": CityProfile(
        specialties=["natural scenery", "outdoor sports", "hiking", "photography"],
        landmarks=["Arches National Park", "Canyonlands National Park", "Dead Horse Point", "Delicate Arch"],
        food_themes=["local street food", "BBQ & grill"],
        seasonal_avoid=[7, 8],
    ),
    # ======================== Europe — Major Cities ========================
    "London": CityProfile(
        specialties=["cultural history", "museums", "shopping", "foodie exploration"],
        landmarks=["Tower of London", "British Museum", "Buckingham Palace", "Big Ben", "Hyde Park", "Tower Bridge"],
        food_themes=["Michelin restaurants", "street food", "ethnic cuisine", "brunch culture"],
        seasonal_avoid=[],
    ),
    "Paris": CityProfile(
        specialties=["cultural history", "museums", "foodie exploration", "photography"],
        landmarks=["Eiffel Tower", "Louvre Museum", "Notre-Dame Cathedral", "Champs-Elysees", "Montmartre", "Musee d'Orsay"],
        food_themes=["Michelin restaurants", "heritage restaurants", "street food", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Rome": CityProfile(
        specialties=["cultural history", "museums", "foodie exploration", "photography"],
        landmarks=["Colosseum", "Vatican Museums", "Trevi Fountain", "Pantheon", "Roman Forum", "Spanish Steps"],
        food_themes=["heritage restaurants", "street food", "local street food", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Barcelona": CityProfile(
        specialties=["cultural history", "beach resort", "foodie exploration", "photography"],
        landmarks=["Sagrada Familia", "Park Guell", "La Rambla", "Casa Batllo", "Gothic Quarter"],
        food_themes=["local street food", "Michelin restaurants", "street food", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Amsterdam": CityProfile(
        specialties=["cultural history", "museums", "photography", "folk culture"],
        landmarks=["Rijksmuseum", "Anne Frank House", "Van Gogh Museum", "Canal Ring", "Vondelpark"],
        food_themes=["street food", "ethnic cuisine", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Berlin": CityProfile(
        specialties=["cultural history", "museums", "folk culture", "foodie exploration"],
        landmarks=["Brandenburg Gate", "Berlin Wall Memorial", "Museum Island", "Reichstag Building", "East Side Gallery"],
        food_themes=["street food", "ethnic cuisine", "craft drinks & desserts", "night market"],
        seasonal_avoid=[],
    ),
    "Prague": CityProfile(
        specialties=["cultural history", "historic towns", "photography", "foodie exploration"],
        landmarks=["Charles Bridge", "Prague Castle", "Old Town Square", "Astronomical Clock", "St. Vitus Cathedral"],
        food_themes=["heritage restaurants", "local street food", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Vienna": CityProfile(
        specialties=["cultural history", "museums", "foodie exploration", "folk culture"],
        landmarks=["Schonbrunn Palace", "St. Stephen's Cathedral", "Belvedere Palace", "Vienna State Opera", "Hofburg Palace"],
        food_themes=["heritage restaurants", "craft drinks & desserts", "local street food"],
        seasonal_avoid=[],
    ),
    "Lisbon": CityProfile(
        specialties=["cultural history", "foodie exploration", "photography", "beach resort"],
        landmarks=["Belem Tower", "Jeronimos Monastery", "Alfama District", "Sao Jorge Castle", "Tram 28"],
        food_themes=["seafood", "local street food", "heritage restaurants", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Dublin": CityProfile(
        specialties=["cultural history", "folk culture", "foodie exploration"],
        landmarks=["Trinity College", "Temple Bar", "Guinness Storehouse", "St. Patrick's Cathedral", "Phoenix Park"],
        food_themes=["heritage restaurants", "craft drinks & desserts", "local street food"],
        seasonal_avoid=[],
    ),
    "Edinburgh": CityProfile(
        specialties=["cultural history", "historic towns", "photography", "folk culture"],
        landmarks=["Edinburgh Castle", "Royal Mile", "Arthur's Seat", "Holyrood Palace", "Calton Hill"],
        food_themes=["heritage restaurants", "craft drinks & desserts", "local street food"],
        seasonal_avoid=[],
    ),
    "Copenhagen": CityProfile(
        specialties=["foodie exploration", "museums", "photography", "cultural history"],
        landmarks=["Tivoli Gardens", "Nyhavn", "The Little Mermaid", "Rosenborg Castle", "Christiania"],
        food_themes=["Michelin restaurants", "street food", "brunch culture", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Stockholm": CityProfile(
        specialties=["cultural history", "museums", "photography", "natural scenery"],
        landmarks=["Vasa Museum", "Gamla Stan", "Royal Palace", "ABBA Museum", "Djurgarden"],
        food_themes=["Michelin restaurants", "heritage restaurants", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Athens": CityProfile(
        specialties=["cultural history", "museums", "foodie exploration"],
        landmarks=["Acropolis", "Parthenon", "Plaka District", "Temple of Olympian Zeus", "Ancient Agora"],
        food_themes=["local street food", "heritage restaurants", "seafood"],
        seasonal_avoid=[7, 8],  # extreme heat
    ),
    "Istanbul": CityProfile(
        specialties=["cultural history", "foodie exploration", "shopping", "photography"],
        landmarks=["Hagia Sophia", "Blue Mosque", "Grand Bazaar", "Topkapi Palace", "Bosphorus Cruise"],
        food_themes=["street food", "local street food", "heritage restaurants", "ethnic cuisine"],
        seasonal_avoid=[7, 8],
    ),
    "Budapest": CityProfile(
        specialties=["cultural history", "hot springs", "photography", "foodie exploration"],
        landmarks=["Buda Castle", "Parliament Building", "Szechenyi Thermal Bath", "Fisherman's Bastion", "Chain Bridge"],
        food_themes=["heritage restaurants", "local street food", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Munich": CityProfile(
        specialties=["cultural history", "folk culture", "foodie exploration", "museums"],
        landmarks=["Marienplatz", "Neuschwanstein Castle", "English Garden", "BMW Museum", "Nymphenburg Palace"],
        food_themes=["heritage restaurants", "local street food", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Florence": CityProfile(
        specialties=["cultural history", "museums", "foodie exploration", "photography"],
        landmarks=["Duomo", "Uffizi Gallery", "Ponte Vecchio", "Piazzale Michelangelo", "Palazzo Pitti"],
        food_themes=["heritage restaurants", "local street food", "Michelin restaurants", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Venice": CityProfile(
        specialties=["cultural history", "photography", "relaxation", "folk culture"],
        landmarks=["St. Mark's Basilica", "Rialto Bridge", "Grand Canal", "Doge's Palace", "Murano Island"],
        food_themes=["seafood", "heritage restaurants", "local street food"],
        seasonal_avoid=[11, 12],  # acqua alta season
    ),
    # ======================== Europe — Small / Tourist Cities ========================
    "Bruges": CityProfile(
        specialties=["historic towns", "foodie exploration", "photography"],
        landmarks=["Belfry of Bruges", "Markt Square", "Church of Our Lady", "Bruges Canal"],
        food_themes=["craft drinks & desserts", "heritage restaurants", "local street food"],
        seasonal_avoid=[],
    ),
    "Dubrovnik": CityProfile(
        specialties=["cultural history", "beach resort", "photography", "historic towns"],
        landmarks=["Old Town Walls", "Stradun", "Fort Lovrijenac", "Lokrum Island"],
        food_themes=["seafood", "heritage restaurants"],
        seasonal_avoid=[],
    ),
    "Santorini": CityProfile(
        specialties=["beach resort", "photography", "relaxation", "natural scenery"],
        landmarks=["Oia Village", "Fira Town", "Red Beach", "Akrotiri Archaeological Site"],
        food_themes=["seafood", "heritage restaurants", "craft drinks & desserts"],
        seasonal_avoid=[12, 1, 2],
    ),
    "Reykjavik": CityProfile(
        specialties=["natural scenery", "photography", "outdoor sports", "folk culture"],
        landmarks=["Hallgrimskirkja", "Blue Lagoon", "Golden Circle", "Harpa Concert Hall"],
        food_themes=["seafood", "local street food"],
        seasonal_avoid=[],  # winter is aurora season
    ),
    "Porto": CityProfile(
        specialties=["cultural history", "foodie exploration", "photography"],
        landmarks=["Ribeira District", "Dom Luis I Bridge", "Livraria Lello", "Clerigos Tower"],
        food_themes=["heritage restaurants", "local street food", "craft drinks & desserts", "seafood"],
        seasonal_avoid=[],
    ),
    "Zurich": CityProfile(
        specialties=["natural scenery", "museums", "shopping", "cultural history"],
        landmarks=["Lake Zurich", "Old Town", "Swiss National Museum", "Grossmunster", "Bahnhofstrasse"],
        food_themes=["Michelin restaurants", "craft drinks & desserts", "heritage restaurants"],
        seasonal_avoid=[],
    ),
    "Nice": CityProfile(
        specialties=["beach resort", "foodie exploration", "photography", "relaxation"],
        landmarks=["Promenade des Anglais", "Old Town", "Castle Hill", "Marc Chagall Museum"],
        food_themes=["heritage restaurants", "seafood", "local street food", "Michelin restaurants"],
        seasonal_avoid=[],
    ),
    "Seville": CityProfile(
        specialties=["cultural history", "folk culture", "foodie exploration", "photography"],
        landmarks=["Alcazar of Seville", "Seville Cathedral", "Plaza de Espana", "Triana District"],
        food_themes=["local street food", "heritage restaurants", "street food"],
        seasonal_avoid=[7, 8],  # extreme heat
    ),
    "Krakow": CityProfile(
        specialties=["cultural history", "historic towns", "foodie exploration"],
        landmarks=["Wawel Castle", "Main Market Square", "St. Mary's Basilica", "Kazimierz District", "Wieliczka Salt Mine"],
        food_themes=["local street food", "heritage restaurants", "street food"],
        seasonal_avoid=[],
    ),
    "Tallinn": CityProfile(
        specialties=["cultural history", "historic towns", "photography"],
        landmarks=["Old Town", "Toompea Castle", "Alexander Nevsky Cathedral", "Telliskivi Creative City"],
        food_themes=["heritage restaurants", "local street food"],
        seasonal_avoid=[12, 1, 2],
    ),
    "Bergen": CityProfile(
        specialties=["natural scenery", "cultural history", "hiking", "photography"],
        landmarks=["Bryggen Wharf", "Floyen Mountain", "Fish Market", "Trolltunga"],
        food_themes=["seafood", "local street food"],
        seasonal_avoid=[],
    ),
    "Salzburg": CityProfile(
        specialties=["cultural history", "natural scenery", "folk culture"],
        landmarks=["Hohensalzburg Fortress", "Mirabell Palace", "Mozart's Birthplace", "Salzburg Cathedral"],
        food_themes=["heritage restaurants", "craft drinks & desserts", "local street food"],
        seasonal_avoid=[],
    ),
    "Lucerne": CityProfile(
        specialties=["natural scenery", "cultural history", "photography", "relaxation"],
        landmarks=["Chapel Bridge", "Lake Lucerne", "Mount Pilatus", "Lion Monument"],
        food_themes=["heritage restaurants", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
    "Cinque Terre": CityProfile(
        specialties=["natural scenery", "hiking", "photography", "beach resort"],
        landmarks=["Monterosso al Mare", "Vernazza", "Manarola", "Riomaggiore", "Corniglia"],
        food_themes=["seafood", "local street food", "heritage restaurants"],
        seasonal_avoid=[12, 1, 2],
    ),
    "Hallstatt": CityProfile(
        specialties=["natural scenery", "photography", "historic towns", "relaxation"],
        landmarks=["Hallstatt Lake", "Skywalk", "Salt Mine", "Dachstein Ice Cave"],
        food_themes=["heritage restaurants", "local street food"],
        seasonal_avoid=[],
    ),
    "Colmar": CityProfile(
        specialties=["historic towns", "photography", "foodie exploration", "folk culture"],
        landmarks=["Little Venice", "Unterlinden Museum", "Maison Pfister", "Alsatian Wine Route"],
        food_themes=["heritage restaurants", "local street food", "craft drinks & desserts"],
        seasonal_avoid=[],
    ),
}


# ============================================================================
# Module-level validation: every MAJOR_CITIES entry must have a profile
# ============================================================================
_missing = set(MAJOR_CITIES) - set(CITY_KNOWLEDGE.keys())
assert not _missing, f"Knowledge graph missing cities: {_missing}"

_extra = set(CITY_KNOWLEDGE.keys()) - set(MAJOR_CITIES)
assert not _extra, f"Knowledge graph has extra cities not in MAJOR_CITIES: {_extra}"


# ============================================================================
# Helper functions
# ============================================================================

def get_profile(city: str) -> CityProfile:
    """Get city profile. All MAJOR_CITIES are guaranteed to exist."""
    return CITY_KNOWLEDGE[city]


def cities_for_food_theme(theme: str) -> List[str]:
    """Return cities matching the given food theme."""
    return [
        city for city, profile in CITY_KNOWLEDGE.items()
        if theme in profile.food_themes
    ]


def is_season_ok(city: str, month: int) -> bool:
    """Check if the given month is appropriate for visiting the city."""
    profile = CITY_KNOWLEDGE.get(city)
    if profile is None:
        return True
    return month not in profile.seasonal_avoid


def get_all_landmarks() -> Dict[str, List[str]]:
    """Return {landmark: [cities]} mapping for POI_CITY_MAP generation."""
    result: Dict[str, List[str]] = {}
    for city, profile in CITY_KNOWLEDGE.items():
        for landmark in profile.landmarks:
            if landmark not in result:
                result[landmark] = []
            result[landmark].append(city)
    return result
