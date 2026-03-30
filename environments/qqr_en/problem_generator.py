"""
Deterministic Problem Generator for Travel Planning Evaluation.

Supports seven problem types:
1. InterCity - Intercity transport planning (required: poi_search + flights/trains + direction + weather)
2. MultiDay - Multi-day trip planning (required: poi_search + around_search + direction + weather)
3. Hybrid - Combined planning (required: all 6 tools)
4. SinglePOI - Deep exploration of a single attraction area
5. FoodTour - Food-focused city exploration
6. Business - Business trip planning with transport
7. FamilyStudy - Educational family trip planning

Core principle: Same task_id always generates the same problem.

Enhanced with knowledge graph for semantic coherence, DifficultyProfile for
multi-dimensional difficulty control, and seasonal validation.
"""

import hashlib
import os
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Optional

from config import (
    MAJOR_CITIES,
    CITY_PAIRS,
    PROBLEM_TYPES,
    REQUIRED_TOOLS_BY_TYPE,
    CONFLICTING_CONSTRAINT_PAIRS,
    MIN_TRANSPORT_COST,
)
from knowledge_graph import (
    get_profile,
    cities_for_food_theme,
    is_season_ok,
    get_all_landmarks,
)


# ==================== Auto-generated POI data from knowledge graph ====================

POI_CITY_MAP = get_all_landmarks()
SINGLE_POI_TYPES = list(POI_CITY_MAP.keys())


# ==================== Difficulty Profile ====================

@dataclass
class DifficultyProfile:
    """Multi-dimensional difficulty control, independent of the 3-level difficulty."""
    constraint_tightness: float  # 0.5~0.95: budget tightness factor (always tight)
    constraint_conflicts: int    # 1~3: number of conflicting constraint pairs
    time_pressure: bool          # tight time window for transport problems

    @staticmethod
    def from_task_id(task_id: int) -> 'DifficultyProfile':
        rng = random.Random(task_id * 31337)  # Independent RNG
        return DifficultyProfile(
            constraint_tightness=round(rng.uniform(0.5, 0.95), 2),
            constraint_conflicts=rng.randint(1, 3),
            time_pressure=rng.random() < 0.5,
        )


# ==================== Travel Problem ====================

@dataclass
class TravelProblem:
    """Travel planning problem definition."""

    # Basic info
    task_id: int
    problem_type: str  # intercity, multiday, hybrid, single_poi, food_tour, business, family_study

    # City info
    origin_city: str  # Origin city (InterCity/Hybrid/Business)
    destination_city: str  # Destination city

    # Time info
    travel_date: str  # Departure date YYYY-MM-DD
    num_days: int  # Trip duration (MultiDay/Hybrid)

    # Constraints
    budget: Optional[int] = None  # Budget (USD/person)
    arrival_constraint: Optional[str] = None  # Arrival time constraint
    preference: Optional[str] = None  # Preference (comfort/economy/speed)
    group_type: str = "solo"  # Group type
    group_size: int = 1

    # Interests and special requirements
    interests: List[str] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)

    # Required tools
    required_tools: List[str] = field(default_factory=list)

    # Difficulty level (1=beginner, 2=intermediate, 3=advanced)
    difficulty: int = 2

    # Budget level for parameterized constraints
    budget_level: str = "economy"  # budget, economy, comfort, luxury

    # Multi-dimensional difficulty profile
    difficulty_profile: Optional[DifficultyProfile] = None

    def to_dict(self) -> dict:
        d = {
            "task_id": self.task_id,
            "problem_type": self.problem_type,
            "origin_city": self.origin_city,
            "destination_city": self.destination_city,
            "travel_date": self.travel_date,
            "num_days": self.num_days,
            "budget": self.budget,
            "arrival_constraint": self.arrival_constraint,
            "preference": self.preference,
            "group_type": self.group_type,
            "group_size": self.group_size,
            "interests": self.interests,
            "constraints": self.constraints,
            "required_tools": self.required_tools,
            "difficulty": self.difficulty,
            "budget_level": self.budget_level,
        }
        if self.difficulty_profile:
            d["difficulty_profile"] = {
                "constraint_tightness": self.difficulty_profile.constraint_tightness,
                "constraint_conflicts": self.difficulty_profile.constraint_conflicts,
                "time_pressure": self.difficulty_profile.time_pressure,
            }
        return d


# ==================== Problem Type Specific Configuration ====================

INTERCITY_PREFERENCES = ["comfort priority", "economy priority", "speed priority", "no preference"]
INTERCITY_ARRIVAL_CONSTRAINTS = [
    "arrive before 10 AM", "arrive before noon", "arrive before 3 PM",
    "arrive before 8 PM", "no time constraint"
]

MULTIDAY_INTERESTS = [
    "natural scenery", "cultural history", "foodie exploration", "shopping", "relaxation",
    "photography", "family fun", "outdoor sports", "folk culture", "museums",
    "historic towns", "hot springs", "beach resort", "hiking", "wildlife",
]
MULTIDAY_CONSTRAINTS = [
    "avoid crowds", "budget priority", "relaxed leisure", "deep experience",
    "public transit priority", "wheelchair accessible", "vegetarian requirement", "pet friendly",
    "no red-eye flights", "prefer free admission days",
]
MULTIDAY_GROUP_TYPES = ["solo", "couple", "family", "friends", "elderly"]

BUDGET_LEVELS = {
    "budget": (50, 150),
    "economy": (150, 300),
    "comfort": (300, 600),
    "luxury": (600, 1200),
}

MIN_BUDGET_PER_PERSON_DAY = {
    "intercity": 100,
    "multiday": 80,
    "hybrid": 100,
    "single_poi": 30,
    "food_tour": 50,
    "business": 150,
    "family_study": 60,
}


def _apply_budget_tightness(budget: int, problem_type: str, num_days: int,
                            group_size: int, tightness: float,
                            transport_cost: int = 0) -> int:
    """Apply constraint tightness to budget with a minimum floor.

    transport_cost: minimum per-person one-way transport cost.
    """
    budget = int(budget * tightness)
    per_person_day = MIN_BUDGET_PER_PERSON_DAY.get(problem_type, 100)
    min_budget = per_person_day * num_days * max(1, group_size) + transport_cost * max(1, group_size)
    return max(budget, min_budget)

FOOD_THEMES = [
    "local street food", "BBQ & grill", "seafood", "brunch culture",
    "night market", "heritage restaurants", "Michelin restaurants", "street food",
    "vegetarian & vegan", "craft drinks & desserts", "ethnic cuisine",
]

BUSINESS_PURPOSES = [
    "business conference", "client meeting", "trade show", "corporate retreat",
    "business inspection", "project negotiation",
]

STUDY_THEMES = [
    "science museum exploration", "museum study tour", "natural science field trip",
    "history & culture experience", "heritage craft workshop", "astronomy observation",
    "zoo & botanical garden", "historic architecture appreciation",
]


# ==================== Helpers ====================

def _get_month_from_date(travel_date: str) -> int:
    """Extract month from YYYY-MM-DD date string."""
    return int(travel_date.split("-")[1])


def _generate_travel_date(task_id: int) -> str:
    """Generate deterministic travel date from task_id."""
    base_date = datetime(2025, 3, 1)
    day_offset = task_id % 365
    return (base_date + timedelta(days=day_offset)).strftime("%Y-%m-%d")


def _pick_season_safe_city(rng: random.Random, candidates: List[str], month: int) -> str:
    """Pick a city from candidates that is season-appropriate.

    If no candidates pass the season check, return original random pick (don't block).
    """
    safe = [c for c in candidates if is_season_ok(c, month)]
    if safe:
        return rng.choice(safe)
    return rng.choice(candidates)


def _pick_interest_from_specialties(rng: random.Random, city: str) -> Optional[str]:
    """Pick an interest that is both a city specialty and in MULTIDAY_INTERESTS."""
    profile = get_profile(city)
    overlap = [s for s in profile.specialties if s in MULTIDAY_INTERESTS]
    if overlap:
        return rng.choice(overlap)
    return None


def _inject_conflicting_constraints(
    rng: random.Random, constraints: List[str], num_conflicts: int
) -> List[str]:
    """Inject conflicting constraint pairs into the constraints list."""
    if num_conflicts <= 0:
        return constraints
    available_pairs = [p for p in CONFLICTING_CONSTRAINT_PAIRS
                       if p[0] not in constraints and p[1] not in constraints]
    rng.shuffle(available_pairs)
    for pair in available_pairs[:num_conflicts]:
        constraints.extend(pair)
    return constraints


class ProblemGenerator:
    """Deterministic problem generator with knowledge graph integration."""

    def __init__(self):
        self.cities = MAJOR_CITIES
        self.city_pairs = CITY_PAIRS

    def generate(self, task_id: int, difficulty: Optional[int] = None) -> TravelProblem:
        """
        Generate problem deterministically based on task_id.

        task_id determines problem type, cities, dates, and all other parameters.
        difficulty: optional override (1/2/3), default derived from task_id.
        """
        rng = random.Random(task_id)

        # P4: Hash-based problem type — unpredictable, prevents task_id % 7 memorization
        _epoch_salt = os.getenv("TRANSPORT_SALT", "default")
        _type_hash = hashlib.sha256(f"{task_id}_{_epoch_salt}_type".encode()).hexdigest()
        problem_type = PROBLEM_TYPES[int(_type_hash[:8], 16) % len(PROBLEM_TYPES)]

        # Determine difficulty if not overridden
        if difficulty is None:
            difficulty = (task_id // len(PROBLEM_TYPES)) % 3 + 1

        # Create difficulty profile (independent RNG)
        profile = DifficultyProfile.from_task_id(task_id)

        if problem_type == "intercity":
            problem = self._generate_intercity(rng, task_id, difficulty, profile)
        elif problem_type == "multiday":
            problem = self._generate_multiday(rng, task_id, difficulty, profile)
        elif problem_type == "hybrid":
            problem = self._generate_hybrid(rng, task_id, difficulty, profile)
        elif problem_type == "single_poi":
            problem = self._generate_single_poi(rng, task_id, difficulty, profile)
        elif problem_type == "food_tour":
            problem = self._generate_food_tour(rng, task_id, difficulty, profile)
        elif problem_type == "business":
            problem = self._generate_business(rng, task_id, difficulty, profile)
        else:  # family_study
            problem = self._generate_family_study(rng, task_id, difficulty, profile)

        problem.difficulty_profile = profile
        return problem

    def _generate_intercity(
        self, rng: random.Random, task_id: int, difficulty: int, profile: DifficultyProfile
    ) -> TravelProblem:
        """Generate intercity transport planning problem."""
        distance_type = rng.choice(["short", "medium", "long"])
        city_pair = rng.choice(self.city_pairs[distance_type])
        origin, destination = city_pair

        travel_date = _generate_travel_date(task_id)

        month = _get_month_from_date(travel_date)
        if not is_season_ok(destination, month):
            safe_pairs = [
                p for p in self.city_pairs[distance_type]
                if is_season_ok(p[1], month)
            ]
            if safe_pairs:
                city_pair = rng.choice(safe_pairs)
                origin, destination = city_pair

        budget_level = rng.choice(list(BUDGET_LEVELS.keys()))
        budget_range = BUDGET_LEVELS[budget_level]
        budget = rng.randint(budget_range[0], budget_range[1])
        budget = _apply_budget_tightness(budget, "intercity", 1, 1, profile.constraint_tightness,
                                         transport_cost=MIN_TRANSPORT_COST[distance_type])

        if profile.time_pressure:
            arrival_constraint = rng.choice(["arrive before 9 AM", "arrive before 10 AM"])
        else:
            arrival_constraint = rng.choice(INTERCITY_ARRIVAL_CONSTRAINTS)
        preference = rng.choice(INTERCITY_PREFERENCES)

        required_tools = ["poi_search", "direction", "weather"]
        if distance_type == "short":
            required_tools.append("search_train_tickets")
        elif distance_type == "long":
            required_tools.append("search_flights")
        else:
            required_tools.extend(["search_flights", "search_train_tickets"])

        return TravelProblem(
            task_id=task_id,
            problem_type="intercity",
            origin_city=origin,
            destination_city=destination,
            travel_date=travel_date,
            num_days=1,
            budget=budget,
            arrival_constraint=arrival_constraint,
            preference=preference,
            required_tools=required_tools,
            difficulty=difficulty,
            budget_level=budget_level,
        )

    def _generate_multiday(
        self, rng: random.Random, task_id: int, difficulty: int, profile: DifficultyProfile
    ) -> TravelProblem:
        """Generate multi-day trip planning problem."""
        destination = rng.choice(self.cities)

        travel_date = _generate_travel_date(task_id)

        month = _get_month_from_date(travel_date)
        if not is_season_ok(destination, month):
            destination = _pick_season_safe_city(rng, self.cities, month)

        if difficulty == 1:
            num_days = rng.choice([3, 4])
        elif difficulty == 2:
            num_days = rng.choice([4, 5, 6])
        else:
            num_days = rng.choice([5, 6, 7])

        group_type = rng.choice(MULTIDAY_GROUP_TYPES)
        group_size = self._get_group_size(rng, group_type)

        budget_level = rng.choice(list(BUDGET_LEVELS.keys()))
        budget_range = BUDGET_LEVELS[budget_level]
        budget_per_day = rng.randint(budget_range[0], budget_range[1])
        total_budget = budget_per_day * num_days * group_size
        total_budget = _apply_budget_tightness(total_budget, "multiday", num_days, group_size, profile.constraint_tightness)

        num_interests = rng.randint(3, 5)
        specialty_interest = _pick_interest_from_specialties(rng, destination)
        if specialty_interest:
            remaining_pool = [i for i in MULTIDAY_INTERESTS if i != specialty_interest]
            rest = rng.sample(remaining_pool, min(num_interests - 1, len(remaining_pool)))
            interests = [specialty_interest] + rest
        else:
            interests = rng.sample(MULTIDAY_INTERESTS, num_interests)

        max_constraints = min(difficulty, 2)
        num_constraints = rng.randint(0, max_constraints)
        constraints = rng.sample(MULTIDAY_CONSTRAINTS, num_constraints) if num_constraints > 0 else []

        constraints = _inject_conflicting_constraints(rng, constraints, profile.constraint_conflicts)

        required_tools = REQUIRED_TOOLS_BY_TYPE["multiday"].copy()

        return TravelProblem(
            task_id=task_id,
            problem_type="multiday",
            origin_city="",
            destination_city=destination,
            travel_date=travel_date,
            num_days=num_days,
            budget=total_budget,
            group_type=group_type,
            group_size=group_size,
            interests=interests,
            constraints=constraints,
            required_tools=required_tools,
            difficulty=difficulty,
            budget_level=budget_level,
        )

    def _generate_hybrid(
        self, rng: random.Random, task_id: int, difficulty: int, profile: DifficultyProfile
    ) -> TravelProblem:
        """Generate hybrid planning problem (transport + multi-day itinerary)."""
        distance_type = rng.choice(["medium", "long"])
        city_pair = rng.choice(self.city_pairs[distance_type])
        origin, destination = city_pair

        travel_date = _generate_travel_date(task_id)

        month = _get_month_from_date(travel_date)
        if not is_season_ok(destination, month):
            safe_pairs = [
                p for p in self.city_pairs[distance_type]
                if is_season_ok(p[1], month)
            ]
            if safe_pairs:
                city_pair = rng.choice(safe_pairs)
                origin, destination = city_pair

        num_days = rng.randint(4, 7)

        group_type = rng.choice(MULTIDAY_GROUP_TYPES)
        group_size = self._get_group_size(rng, group_type)

        budget_level = rng.choice(list(BUDGET_LEVELS.keys()))
        budget_range = BUDGET_LEVELS[budget_level]
        budget_per_day = rng.randint(budget_range[0], budget_range[1])
        transport_budget = rng.choice([1000, 1500, 2000, 3000])
        total_budget = (budget_per_day * num_days + transport_budget) * group_size
        total_budget = _apply_budget_tightness(total_budget, "hybrid", num_days, group_size, profile.constraint_tightness,
                                              transport_cost=MIN_TRANSPORT_COST[distance_type])

        num_interests = rng.randint(3, 5)
        specialty_interest = _pick_interest_from_specialties(rng, destination)
        if specialty_interest:
            remaining_pool = [i for i in MULTIDAY_INTERESTS if i != specialty_interest]
            rest = rng.sample(remaining_pool, min(num_interests - 1, len(remaining_pool)))
            interests = [specialty_interest] + rest
        else:
            interests = rng.sample(MULTIDAY_INTERESTS, num_interests)

        num_constraints = rng.randint(0, 2)
        constraints = rng.sample(MULTIDAY_CONSTRAINTS, num_constraints) if num_constraints > 0 else []

        constraints = _inject_conflicting_constraints(rng, constraints, profile.constraint_conflicts)

        if profile.time_pressure:
            preference = rng.choice(["speed priority", "comfort priority"])
        else:
            preference = rng.choice(INTERCITY_PREFERENCES)

        required_tools = REQUIRED_TOOLS_BY_TYPE["hybrid"].copy()

        return TravelProblem(
            task_id=task_id,
            problem_type="hybrid",
            origin_city=origin,
            destination_city=destination,
            travel_date=travel_date,
            num_days=num_days,
            budget=total_budget,
            preference=preference,
            group_type=group_type,
            group_size=group_size,
            interests=interests,
            constraints=constraints,
            required_tools=required_tools,
            difficulty=difficulty,
            budget_level=budget_level,
        )

    def _generate_single_poi(
        self, rng: random.Random, task_id: int, difficulty: int, profile: DifficultyProfile
    ) -> TravelProblem:
        """Generate single POI deep exploration problem."""
        poi_focus = rng.choice(SINGLE_POI_TYPES)
        valid_cities = POI_CITY_MAP.get(poi_focus, self.cities)
        destination = rng.choice(valid_cities)

        travel_date = _generate_travel_date(task_id)

        month = _get_month_from_date(travel_date)
        if not is_season_ok(destination, month):
            safe_pois = [
                p for p in SINGLE_POI_TYPES
                if any(is_season_ok(c, month) for c in POI_CITY_MAP.get(p, []))
            ]
            if safe_pois:
                poi_focus = rng.choice(safe_pois)
                safe_cities = [c for c in POI_CITY_MAP.get(poi_focus, []) if is_season_ok(c, month)]
                if safe_cities:
                    destination = rng.choice(safe_cities)

        group_type = rng.choice(MULTIDAY_GROUP_TYPES)
        group_size = self._get_group_size(rng, group_type)

        budget_level = rng.choice(["budget", "economy", "comfort"])
        budget_range = BUDGET_LEVELS[budget_level]
        budget = rng.randint(budget_range[0], budget_range[1]) * group_size
        budget = _apply_budget_tightness(budget, "single_poi", 1, group_size, profile.constraint_tightness)

        interests = [poi_focus, rng.choice(["photography", "deep experience", "cultural history", "natural scenery"])]
        constraints = []
        if difficulty >= 2:
            constraints = rng.sample(["avoid crowds", "wheelchair accessible", "relaxed leisure"], rng.randint(0, 1))

        constraints = _inject_conflicting_constraints(rng, constraints, profile.constraint_conflicts)

        required_tools = REQUIRED_TOOLS_BY_TYPE["single_poi"].copy()

        return TravelProblem(
            task_id=task_id,
            problem_type="single_poi",
            origin_city="",
            destination_city=destination,
            travel_date=travel_date,
            num_days=1,
            budget=budget,
            group_type=group_type,
            group_size=group_size,
            interests=interests,
            constraints=constraints,
            required_tools=required_tools,
            difficulty=difficulty,
            budget_level=budget_level,
        )

    def _generate_food_tour(
        self, rng: random.Random, task_id: int, difficulty: int, profile: DifficultyProfile
    ) -> TravelProblem:
        """Generate food-focused tour problem."""
        food_theme = rng.choice(FOOD_THEMES)
        matching_cities = cities_for_food_theme(food_theme)
        if not matching_cities:
            matching_cities = self.cities
        destination = rng.choice(matching_cities)

        travel_date = _generate_travel_date(task_id)

        month = _get_month_from_date(travel_date)
        if not is_season_ok(destination, month):
            safe_matching = [c for c in matching_cities if is_season_ok(c, month)]
            if safe_matching:
                destination = rng.choice(safe_matching)

        num_days = rng.choice([2, 3]) if difficulty <= 2 else rng.choice([3, 4])

        group_type = rng.choice(["solo", "couple", "friends"])
        group_size = self._get_group_size(rng, group_type)

        budget_level = rng.choice(list(BUDGET_LEVELS.keys()))
        budget_range = BUDGET_LEVELS[budget_level]
        budget = rng.randint(budget_range[0], budget_range[1]) * num_days * group_size
        budget = _apply_budget_tightness(budget, "food_tour", num_days, group_size, profile.constraint_tightness)

        interests = ["foodie exploration", food_theme]
        interests.append(rng.choice(["photography", "folk culture", "shopping"]))
        if difficulty >= 2:
            extra = rng.choice(["cultural history", "historic towns", "night market"])
            if extra not in interests:
                interests.append(extra)

        constraints = []
        if rng.random() < 0.3:
            constraints.append(rng.choice(["vegetarian requirement", "budget priority", "avoid crowds"]))

        constraints = _inject_conflicting_constraints(rng, constraints, profile.constraint_conflicts)

        required_tools = REQUIRED_TOOLS_BY_TYPE["food_tour"].copy()

        return TravelProblem(
            task_id=task_id,
            problem_type="food_tour",
            origin_city="",
            destination_city=destination,
            travel_date=travel_date,
            num_days=num_days,
            budget=budget,
            group_type=group_type,
            group_size=group_size,
            interests=interests,
            constraints=constraints,
            required_tools=required_tools,
            difficulty=difficulty,
            budget_level=budget_level,
        )

    def _generate_business(
        self, rng: random.Random, task_id: int, difficulty: int, profile: DifficultyProfile
    ) -> TravelProblem:
        """Generate business trip problem."""
        distance_type = rng.choice(["medium", "long"])
        city_pair = rng.choice(self.city_pairs[distance_type])
        origin, destination = city_pair

        travel_date = _generate_travel_date(task_id)

        month = _get_month_from_date(travel_date)
        if not is_season_ok(destination, month):
            safe_pairs = [
                p for p in self.city_pairs[distance_type]
                if is_season_ok(p[1], month)
            ]
            if safe_pairs:
                city_pair = rng.choice(safe_pairs)
                origin, destination = city_pair

        num_days = rng.choice([2, 3]) if difficulty <= 2 else rng.choice([3, 4])

        purpose = rng.choice(BUSINESS_PURPOSES)

        if profile.time_pressure:
            preference = "speed priority"
            arrival_constraint = rng.choice(["arrive before 9 AM", "arrive before 10 AM"])
        else:
            preference = rng.choice(["comfort priority", "speed priority"])
            arrival_constraint = rng.choice(["arrive before 10 AM", "arrive before noon", "no time constraint"])

        budget_level = rng.choice(["comfort", "luxury"])
        budget_range = BUDGET_LEVELS[budget_level]
        budget = rng.randint(budget_range[0], budget_range[1]) * num_days
        budget = _apply_budget_tightness(budget, "business", num_days, 1, profile.constraint_tightness,
                                         transport_cost=MIN_TRANSPORT_COST[distance_type])

        interests = [purpose]
        constraints = []
        if difficulty >= 2:
            constraints.append(rng.choice(["no red-eye flights", "public transit priority"]))

        constraints = _inject_conflicting_constraints(rng, constraints, profile.constraint_conflicts)

        required_tools = REQUIRED_TOOLS_BY_TYPE["business"].copy()

        return TravelProblem(
            task_id=task_id,
            problem_type="business",
            origin_city=origin,
            destination_city=destination,
            travel_date=travel_date,
            num_days=num_days,
            budget=budget,
            arrival_constraint=arrival_constraint,
            preference=preference,
            interests=interests,
            constraints=constraints,
            required_tools=required_tools,
            difficulty=difficulty,
            budget_level=budget_level,
        )

    def _generate_family_study(
        self, rng: random.Random, task_id: int, difficulty: int, profile: DifficultyProfile
    ) -> TravelProblem:
        """Generate family educational trip problem."""
        destination = rng.choice(self.cities)

        travel_date = _generate_travel_date(task_id)

        month = _get_month_from_date(travel_date)
        if not is_season_ok(destination, month):
            destination = _pick_season_safe_city(rng, self.cities, month)

        num_days = rng.choice([3, 4, 5]) if difficulty <= 2 else rng.choice([5, 6, 7])

        group_type = "family"
        group_size = rng.randint(3, 5)

        budget_level = rng.choice(["economy", "comfort"])
        budget_range = BUDGET_LEVELS[budget_level]
        budget = rng.randint(budget_range[0], budget_range[1]) * num_days * group_size
        budget = _apply_budget_tightness(budget, "family_study", num_days, group_size, profile.constraint_tightness)

        study_theme = rng.choice(STUDY_THEMES)
        interests = [study_theme, "family fun"]
        specialty_interest = _pick_interest_from_specialties(rng, destination)
        if specialty_interest and specialty_interest not in interests:
            interests.append(specialty_interest)
        else:
            interests.append(rng.choice(["cultural history", "natural scenery", "museums"]))
        if difficulty >= 2:
            extra = rng.choice(["folk culture", "foodie exploration", "outdoor sports"])
            if extra not in interests:
                interests.append(extra)

        constraints = ["wheelchair accessible"]
        if difficulty >= 3:
            constraints.append(rng.choice(["relaxed leisure", "budget priority"]))

        constraints = _inject_conflicting_constraints(rng, constraints, profile.constraint_conflicts)

        required_tools = REQUIRED_TOOLS_BY_TYPE["family_study"].copy()

        return TravelProblem(
            task_id=task_id,
            problem_type="family_study",
            origin_city="",
            destination_city=destination,
            travel_date=travel_date,
            num_days=num_days,
            budget=budget,
            group_type=group_type,
            group_size=group_size,
            interests=interests,
            constraints=constraints,
            required_tools=required_tools,
            difficulty=difficulty,
            budget_level=budget_level,
        )

    def _get_group_size(self, rng: random.Random, group_type: str) -> int:
        """Determine group size based on group type."""
        if group_type == "solo":
            return 1
        elif group_type == "couple":
            return 2
        elif group_type == "family":
            return rng.randint(3, 5)
        elif group_type == "friends":
            return rng.randint(3, 6)
        elif group_type == "elderly":
            return rng.randint(2, 4)
        return 2

    def to_prompt(self, problem: TravelProblem) -> str:
        """Convert problem to natural language prompt."""
        if problem.problem_type == "intercity":
            return self._intercity_to_prompt(problem)
        elif problem.problem_type == "multiday":
            return self._multiday_to_prompt(problem)
        elif problem.problem_type == "hybrid":
            return self._hybrid_to_prompt(problem)
        elif problem.problem_type == "single_poi":
            return self._single_poi_to_prompt(problem)
        elif problem.problem_type == "food_tour":
            return self._food_tour_to_prompt(problem)
        elif problem.problem_type == "business":
            return self._business_to_prompt(problem)
        else:
            return self._family_study_to_prompt(problem)

    def _intercity_to_prompt(self, problem: TravelProblem) -> str:
        """Generate prompt for intercity transport planning problem."""
        parts = [f"I'm planning to travel from {problem.origin_city} to {problem.destination_city}"]

        if problem.travel_date:
            parts.append(f"departing on {problem.travel_date}")

        if problem.budget:
            parts.append(f"with a budget of ${problem.budget}/person")

        if problem.arrival_constraint and problem.arrival_constraint != "no time constraint":
            parts.append(f"I'd like to {problem.arrival_constraint.lower()}")

        if problem.preference and problem.preference != "no preference":
            parts.append(f"my preference is {problem.preference}")

        prompt = ", ".join(parts) + "."

        prompt += "\n\nPlease help me:\n"

        has_flights = "search_flights" in problem.required_tools
        has_trains = "search_train_tickets" in problem.required_tools
        if has_flights and has_trains:
            transport_desc = "flights and train services"
        elif has_flights:
            transport_desc = "flights"
        elif has_trains:
            transport_desc = "train services"
        else:
            transport_desc = "transport options"

        prompt += f"1. Search all available {transport_desc} (list flight/train numbers, times, prices)\n"
        prompt += "2. Compare at least 3 travel options, analyzing pros and cons (time, price, comfort)\n"
        prompt += "3. Recommend the best option with detailed reasoning\n"
        prompt += "4. Suggest attractions and brief itinerary upon arrival"

        return prompt

    def _multiday_to_prompt(self, problem: TravelProblem) -> str:
        """Generate prompt for multi-day trip planning problem."""
        group_desc = self._get_group_description(problem)

        parts = [f"Please plan a {problem.num_days}-day trip to {problem.destination_city}"]

        parts.append(f"travelers: {group_desc}")

        if problem.travel_date:
            parts.append(f"departure date: {problem.travel_date}")

        if problem.budget:
            parts.append(f"total budget: ${problem.budget}")

        prompt = ", ".join(parts) + "."

        if problem.interests:
            prompt += f"\n\nInterests: {', '.join(problem.interests)}"

        if problem.constraints:
            prompt += f"\nSpecial requirements: {', '.join(problem.constraints)}"

        prompt += "\n\nPlease provide a detailed daily itinerary including:\n"
        prompt += "1. Daily attraction schedule and route (at least 2-3 per day, with ticket prices)\n"
        prompt += "2. Daily dining recommendations (specific restaurant names and per-person cost)\n"
        prompt += "3. Accommodation suggestions (specific hotel names, price range, location advantages)\n"
        prompt += "4. Transportation between attractions (mode, distance, estimated time)\n"
        prompt += "5. Daily expense breakdown and total budget allocation"

        return prompt

    def _hybrid_to_prompt(self, problem: TravelProblem) -> str:
        """Generate prompt for hybrid planning problem."""
        group_desc = self._get_group_description(problem)

        prompt = f"I'm planning to travel from {problem.origin_city} to {problem.destination_city} for {problem.num_days} days.\n\n"

        prompt += f"Basic information:\n"
        prompt += f"- Travelers: {group_desc}\n"
        prompt += f"- Departure date: {problem.travel_date}\n"
        prompt += f"- Total budget: ${problem.budget}\n"

        if problem.preference and problem.preference != "no preference":
            prompt += f"- Transport preference: {problem.preference}\n"

        if problem.interests:
            prompt += f"\nInterests: {', '.join(problem.interests)}"

        if problem.constraints:
            prompt += f"\nSpecial requirements: {', '.join(problem.constraints)}"

        prompt += "\n\nPlease help me with a complete travel plan:\n"
        prompt += "1. Round-trip transport options (compare at least 2 options, list flight/train numbers, times, prices)\n"
        prompt += "2. Detailed daily itinerary (at least 2-3 attractions per day, with tickets and transport)\n"
        prompt += "3. Daily dining recommendations (specific restaurant names and per-person cost) and accommodation suggestions\n"
        prompt += "4. Complete budget breakdown (transport, accommodation, dining, tickets itemized)"

        return prompt

    def _single_poi_to_prompt(self, problem: TravelProblem) -> str:
        """Generate prompt for single POI deep exploration."""
        group_desc = self._get_group_description(problem)
        poi_name = problem.interests[0] if problem.interests else "attraction"

        prompt = f"I'd like to do an in-depth visit to {poi_name} and its surrounding area in {problem.destination_city}.\n\n"
        prompt += f"Basic information:\n"
        prompt += f"- Travelers: {group_desc}\n"
        prompt += f"- Date: {problem.travel_date}\n"
        if problem.budget:
            prompt += f"- Budget: ${problem.budget}\n"

        if len(problem.interests) > 1:
            prompt += f"\nFocus areas: {', '.join(problem.interests[1:])}"

        if problem.constraints:
            prompt += f"\nSpecial requirements: {', '.join(problem.constraints)}"

        prompt += "\n\nPlease help me plan:\n"
        prompt += f"1. Best touring route for {poi_name} (morning/afternoon segments with time estimates)\n"
        prompt += "2. At least 4-5 nearby recommended attractions, restaurants, or specialty shops\n"
        prompt += "3. Transportation between each point (mode, distance, walking/driving time)\n"
        prompt += "4. Ticket prices, opening hours, and tips for each attraction\n"
        prompt += "5. Total cost estimate (tickets + dining + transport itemized)"

        return prompt

    def _food_tour_to_prompt(self, problem: TravelProblem) -> str:
        """Generate prompt for food tour."""
        group_desc = self._get_group_description(problem)
        food_theme = problem.interests[1] if len(problem.interests) > 1 else "local cuisine"

        prompt = f"I'd like to go on a {food_theme} tour in {problem.destination_city}"
        if problem.num_days > 1:
            prompt += f", planning for {problem.num_days} days"
        prompt += ".\n\n"

        prompt += f"Basic information:\n"
        prompt += f"- Travelers: {group_desc}\n"
        prompt += f"- Date: {problem.travel_date}\n"
        if problem.budget:
            prompt += f"- Dining budget: ${problem.budget}\n"

        if problem.constraints:
            prompt += f"\nSpecial requirements: {', '.join(problem.constraints)}"

        prompt += "\n\nPlease help me plan:\n"
        prompt += "1. At least 6-8 must-try restaurants/shops (with specific names and signature dishes)\n"
        prompt += "2. A food route organized by area or time of day (with each shop's neighborhood)\n"
        prompt += "3. Transportation between shops (mode, walking distance, travel time)\n"
        prompt += "4. Per-person cost at each shop and total budget allocation\n"
        prompt += "5. Recommended dining times and estimated wait times"

        return prompt

    def _business_to_prompt(self, problem: TravelProblem) -> str:
        """Generate prompt for business trip."""
        purpose = problem.interests[0] if problem.interests else "business travel"

        prompt = f"I need to travel from {problem.origin_city} to {problem.destination_city} for a {purpose}"
        if problem.num_days > 1:
            prompt += f", estimated {problem.num_days} days"
        prompt += ".\n\n"

        prompt += f"Basic information:\n"
        prompt += f"- Departure date: {problem.travel_date}\n"
        if problem.budget:
            prompt += f"- Travel budget: ${problem.budget}\n"
        if problem.preference:
            prompt += f"- Transport preference: {problem.preference}\n"
        if problem.arrival_constraint and problem.arrival_constraint != "no time constraint":
            prompt += f"- Arrival requirement: {problem.arrival_constraint}\n"

        if problem.constraints:
            prompt += f"\nSpecial requirements: {', '.join(problem.constraints)}"

        prompt += "\n\nPlease help me plan:\n"
        prompt += "1. Compare at least 2-3 transport options (list flight/train numbers, times, prices)\n"
        prompt += "2. Recommend 2-3 hotels near the business district (with prices, distance to venue/client)\n"
        prompt += "3. Daily dining arrangements (specific restaurant names and business dinner options)\n"
        prompt += "4. Detailed travel expense estimate (transport + accommodation + dining itemized)"

        return prompt

    def _family_study_to_prompt(self, problem: TravelProblem) -> str:
        """Generate prompt for family educational trip."""
        study_theme = problem.interests[0] if problem.interests else "family study tour"

        prompt = f"Our family of {problem.group_size} would like to take a {study_theme} trip to {problem.destination_city}"
        prompt += f", planning for {problem.num_days} days.\n\n"

        prompt += f"Basic information:\n"
        prompt += f"- Departure date: {problem.travel_date}\n"
        if problem.budget:
            prompt += f"- Total budget: ${problem.budget}\n"

        if problem.interests:
            prompt += f"\nStudy themes: {', '.join(problem.interests)}"

        if problem.constraints:
            prompt += f"\nSpecial requirements: {', '.join(problem.constraints)}"

        prompt += "\n\nPlease help me plan:\n"
        prompt += "1. At least 1 educational activity and 1 leisure activity per day (with age-appropriate notes)\n"
        prompt += "2. Detailed daily itinerary (paced for children, morning/afternoon segments, with transport between attractions)\n"
        prompt += "3. Daily family-friendly restaurant recommendations (specific names and kids' menu options) and accommodation (family room prices)\n"
        prompt += "4. Ticket prices (child/family tickets), opening hours, and educational highlights for each attraction\n"
        prompt += "5. Total budget breakdown (tickets + dining + accommodation + transport itemized)"

        return prompt

    def _get_group_description(self, problem: TravelProblem) -> str:
        """Get group description in English."""
        desc_map = {
            "solo": "traveling solo",
            "couple": "a couple",
            "family": f"a family of {problem.group_size}",
            "friends": f"a group of {problem.group_size} friends",
            "elderly": f"{problem.group_size} senior travelers",
        }
        return desc_map.get(problem.group_type, f"{problem.group_size} travelers")


# Singleton
_default_generator = None


def get_generator() -> ProblemGenerator:
    """Get default generator instance."""
    global _default_generator
    if _default_generator is None:
        _default_generator = ProblemGenerator()
    return _default_generator
