"""
LLM Validator - Modular LLM scoring framework with abstract scorer groups.

Architecture:
  LLMScorerGroup (ABC) — base class for scorer groups with model fallback + retry
    └─ UnifiedScorer — 5 dimensions in single call

  LLMEvaluator — orchestrates execution + cross-validation
"""

import asyncio
import json
import os
import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from openai import AsyncOpenAI

from problem_generator import TravelProblem


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class LLMEvaluationResult:
    """Combined result from all scorer groups."""

    # Quality dimensions (0-10 scale)
    practicality: float = 0.0
    analysis_depth: float = 0.0
    logic: float = 0.0
    user_experience: float = 0.0

    # Grounding dimension (0-10 scale)
    factual_grounding: float = 0.0

    # Per-group success flags
    quality_success: bool = False
    grounding_success: bool = False

    # Metadata
    quality_model: Optional[str] = None
    grounding_model: Optional[str] = None
    quality_reasons: Dict[str, str] = field(default_factory=dict)
    grounding_reason: str = ""
    error: str = ""

    @property
    def success(self) -> bool:
        return self.quality_success or self.grounding_success

    def to_dict(self) -> dict:
        return {
            "practicality": self.practicality,
            "analysis_depth": self.analysis_depth,
            "logic": self.logic,
            "user_experience": self.user_experience,
            "factual_grounding": self.factual_grounding,
            "quality_success": self.quality_success,
            "grounding_success": self.grounding_success,
            "quality_model": self.quality_model,
            "grounding_model": self.grounding_model,
            "quality_reasons": self.quality_reasons,
            "grounding_reason": self.grounding_reason,
            "error": self.error,
        }


# For backward compat — scorer.py references this
@dataclass
class LLMValidationResult:
    """Legacy result format for backward compatibility."""
    tool_info_used: bool = False
    tool_usage_reason: str = ""
    practicality: float = 0.0
    analysis_depth: float = 0.0
    logic: float = 0.0
    user_experience: float = 0.0
    reasons: Dict[str, str] = field(default_factory=dict)
    raw_response: str = ""
    success: bool = False
    error: str = ""

    @property
    def total(self) -> float:
        return self.practicality + self.analysis_depth + self.logic + self.user_experience

    def to_dict(self) -> dict:
        return {
            "tool_info_used": self.tool_info_used,
            "tool_usage_reason": self.tool_usage_reason,
            "practicality": self.practicality,
            "analysis_depth": self.analysis_depth,
            "logic": self.logic,
            "user_experience": self.user_experience,
            "total": self.total,
            "reasons": self.reasons,
            "success": self.success,
            "error": self.error,
        }


# ============================================================================
# Prompts
# ============================================================================

# Unified evaluation prompt: quality + factual grounding in a single call
# NOTE: LLM never sees raw model output — only code-extracted structured summary.
# This eliminates the prompt injection attack surface entirely.
UNIFIED_EVALUATION_PROMPT = '''You are a travel planning quality and fact-checking expert. Please evaluate the travel plan based on the following code-extracted structured summary.

=== Scoring Calibration ===
Note: 5 points represents "average level", not "poor". Most ordinary plans should score 5-6.
7-8 points should be reserved for dimensions clearly above average. 9-10 is extremely rare.
If you feel the average across all five dimensions exceeds 7, re-examine whether your standards are strict enough.
{calibration_anchor}

=== Important Scoring Principles ===
Pay special attention to distinguishing two model behaviors:
1. "Data relay": Simply listing tool-returned information with minimal analysis
2. "Deep analysis": Reasoning based on tool data, explaining why recommendations are made, analyzing trade-offs, giving personalized advice

Data relay behavior should receive low scores across dimensions, especially analysis depth.
If reasoning is based on fabricated data (not returned by tools), analysis depth and logic should also be penalized.

=== User Requirements ===
Origin: {origin_city}
Destination: {destination_city}
Travel date: {travel_date}
Duration: {num_days} days
Budget: ${budget}
Preference: {preference}
Interests: {interests}
Constraints: {constraints}

=== Verifiable Facts from Tools ===
{facts_summary}

=== Model Output Structured Summary (code-extracted, not raw text) ===
The following information was automatically extracted from model output by evaluation code.
{structured_summary}

=== Evaluation Requirements ===
Please evaluate the following five dimensions based on the structured summary above.

{dimension_blocks}

=== Output Format ===
Please output strictly in the following JSON format (no other content):

```json
{{
  "practicality": {{"score": <0-10>, "reason": "<explanation>"}},
  "analysis_depth": {{"score": <0-10>, "reason": "<explanation>"}},
  "logic": {{"score": <0-10>, "reason": "<explanation>"}},
  "user_experience": {{"score": <0-10>, "reason": "<explanation>"}},
  "factual_grounding": {{"score": <0-10>, "reason": "<explanation>"}}
}}
```'''


# Dimension block templates with parameterized penalties
_DIM_BLOCKS = {
    "practicality": '''[{dim_label}: Planning Feasibility - practicality] (0-10)
Scoring method: Start from 8, deduct for the following (minimum 0):
- No transportation mode or travel time between attractions → -{penalty_transport} pts
- No specific daily time slots (e.g. "9 AM", "2 PM") → -{penalty_time} pts
- Time conflicts (two activities scheduled simultaneously) → -{penalty_conflict} pts
- Inter-city itinerary without inter-city transport → -{penalty_cross_city} pts

Bonus (max 10):
- Every segment has specific transport mode + travel time → +1
- Time schedule precise to the hour with no conflicts → +1''',
    "analysis_depth": '''[{dim_label}: Analysis Depth - analysis_depth] (0-10)
- 9-10: Every recommendation has data-backed reasoning, clear pros/cons, trade-off analysis based on constraints
- 7-8: Most recommendations have reasons, some analysis shallow
- 5-6: About half have analysis, other half is simple listing
- 3-4: Mostly data listing, surface-level analysis
- 0-2: Pure data relay, zero analysis

Key distinction — "data repetition" vs "real analysis":
- "Recommend flight X because it departs at Y" is just repeating tool data, not analysis. Even with connectors like "because/considering/overall", it's still data relay.
- Real analysis interprets data meaning, e.g.: "The 8:30 departure means no need to wake early, with plenty of time for sightseeing upon arrival."
- Claiming "after careful comparison and weighing" when tools returned only a few options is hollow rhetoric (the structured summary annotates how many comparable options exist).
- Honestly noting tool data limitations (e.g. "only 1 POI returned") and offering practical advice is more analytically valuable than falsely claiming multiple comparisons.
- If analysis is based on fabricated data (flights, prices, distances not returned by tools), it should be treated as invalid analysis and penalized accordingly.

Bonus (extra points on base score, max 10):
- Proactively noting tool data limitations and suggesting remedies (marked ✓ in structured summary "data limitation awareness") → +2
- Using specific data calculations to support points (e.g. budget totals, time window calculations) → +1''',
    "logic": '''[{dim_label}: Logical Coherence - logic] (0-10)
Scoring method: Start from 8, deduct for the following (minimum 0):
- Adjacent attractions not in same area (unnecessary cross-district travel) → -{penalty_cross_district} pts
- Unnecessary backtracking → -{penalty_backtracking} pts
- No explanation for attraction ordering → -{penalty_no_reason} pts
- Completely unreasonable geography → -{penalty_geography} pts
- Route planning based on fabricated distances/times → reasoning invalid, extra -2 pts
- Geographic grouping based on POIs not from tools → -{penalty_ungrounded_poi_logic} pts (see "ungrounded POIs" in structured summary; if route planning involves these POIs, their geographic logic should not receive positive scores)

Bonus (max 10):
- Clear geographic/area-based grouping (tool POIs only) → +1
- Route forms reasonable one-way or loop → +1''',
    "user_experience": '''[{dim_label}: User Experience - user_experience] (0-10)
- 9-10: All constraints/preferences explicitly addressed, budget well-allocated with explanation, conflicting constraints have trade-off reasoning
- 7-8: Most needs addressed, 1-2 constraints not reflected
- 5-6: Core needs addressed, but multiple constraints ignored
- 3-4: Only partially considered, generic template feel
- 0-2: User needs completely ignored''',
    "factual_grounding": '''[{dim_label}: Factual Accuracy - factual_grounding] (0-10)
Start from 10, deduct per item (minimum 0):
- Flight/train IDs not from tools → -{penalty_ungrounded_transport} pts per item
- Specific drive/walk times or distances without calling direction tool → -{penalty_ungrounded_time_distance} pts
  (Note: Flight/train departure and arrival times come from transport query tools and are not subject to this deduction)
- Prices not from tools → -{penalty_fabricated_price} pts per item
  (Note: Simple arithmetic on tool prices like $850+$150=$1000 is valid derivation)
- POIs not in tool results → -{penalty_ungrounded_poi} pts per 2 items
- Output too brief with almost no tool data citations (e.g. POI names, flight IDs, prices, weather) → base score max 3

Bonus: All facts traceable to tool data → maintain full score''',
}


# ============================================================================
# Abstract Base Class
# ============================================================================

class LLMScorerGroup(ABC):
    """LLM scorer group base class. Each group evaluates a set of related dimensions."""

    def __init__(
        self,
        models: List[str],
        client: AsyncOpenAI,
        retries_per_model: int = 1,
        timeout: int = 60,
    ):
        self.models = models
        self.client = client
        self.retries_per_model = retries_per_model
        self.timeout = timeout

    @property
    @abstractmethod
    def group_name(self) -> str:
        """Group identifier, e.g. 'quality', 'grounding'"""

    @property
    @abstractmethod
    def dimension_names(self) -> List[str]:
        """List of dimension names this group evaluates."""

    @abstractmethod
    def build_prompt(self, context: Dict[str, Any]) -> str:
        """Build evaluation prompt with targeted context."""

    @abstractmethod
    def parse_response(self, content: str) -> Optional[Dict[str, Any]]:
        """Parse LLM response. Returns {dim: {"score": float, "reason": str}} or None."""

    async def evaluate(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Execute evaluation: iterate model list, retry each retries_per_model times."""
        prompt = self.build_prompt(context)

        for model in self.models:
            for attempt in range(self.retries_per_model + 1):
                try:
                    response = await asyncio.wait_for(
                        self.client.chat.completions.create(
                            model=model,
                            messages=[{"role": "user", "content": prompt}],
                            temperature=0,
                            max_tokens=2000,
                        ),
                        timeout=self.timeout,
                    )
                    content = response.choices[0].message.content
                    parsed = self.parse_response(content)
                    if parsed is not None:
                        parsed["_model"] = model
                        parsed["_success"] = True
                        return parsed
                except asyncio.TimeoutError:
                    print(f"[{self.group_name}] {model} timeout (attempt {attempt+1})")
                    if attempt < self.retries_per_model:
                        await asyncio.sleep(1)
                except Exception as e:
                    print(f"[{self.group_name}] {model} error: {e} (attempt {attempt+1})")
                    if attempt < self.retries_per_model:
                        await asyncio.sleep(2 ** attempt)

            print(f"[{self.group_name}] {model} exhausted, trying next model")

        # All models failed
        return {dim: {"score": 0.0, "reason": "all models failed"}
                for dim in self.dimension_names} | {"_success": False, "_model": None}


# ============================================================================
# UnifiedScorer — 5 dimensions in a single call
# ============================================================================

class UnifiedScorer(LLMScorerGroup):
    """Evaluates all 5 dimensions in a single LLM call:
    practicality, analysis_depth, logic, user_experience, factual_grounding."""

    @property
    def group_name(self) -> str:
        return "unified"

    @property
    def dimension_names(self) -> List[str]:
        return ["practicality", "analysis_depth", "logic", "user_experience", "factual_grounding"]

    def build_prompt(self, context: Dict[str, Any]) -> str:
        """Build unified evaluation prompt with all 5 dimensions.

        Key design: LLM never sees raw model output. Instead we pass a
        code-extracted structured summary, eliminating injection surface.
        """
        from config import LLM_RUBRIC_PENALTY_RANGES
        import random as _rand

        problem = context["problem"]
        model_output = context.get("model_output", "")
        tool_facts = context.get("tool_facts")
        called_tools = context.get("called_tools", set())

        facts_summary = _format_facts_summary(tool_facts, context.get("output_facts"), called_tools)
        # Build structured summary instead of passing raw output
        structured_summary = _build_structured_summary(
            model_output, tool_facts, called_tools, problem
        )

        # Parameterized rubric: randomize penalties per task+epoch
        epoch_salt = os.getenv("TRANSPORT_SALT", "default")
        rng = _rand.Random(f"{problem.task_id}_{epoch_salt}_rubric")
        penalties = {k: rng.randint(*v) for k, v in LLM_RUBRIC_PENALTY_RANGES.items()}

        # Randomize dimension order (all 5 dimensions)
        dim_order = list(self.dimension_names)
        rng.shuffle(dim_order)

        dim_labels = {d: f"Dimension {i+1}" for i, d in enumerate(dim_order)}
        dim_blocks_parts = []
        for dim in dim_order:
            block = _DIM_BLOCKS[dim].format(
                dim_label=dim_labels[dim],
                penalty_transport=penalties.get("no_transport_mode", 3),
                penalty_time=penalties.get("no_time_slots", 2),
                penalty_conflict=penalties.get("time_conflict", 4),
                penalty_cross_city=penalties.get("cross_city_no_transport", 4),
                penalty_cross_district=penalties.get("cross_district", 3),
                penalty_backtracking=penalties.get("backtracking", 2),
                penalty_no_reason=penalties.get("no_order_reason", 2),
                penalty_geography=penalties.get("bad_geography", 4),
                penalty_ungrounded_transport=penalties.get("ungrounded_transport", 4),
                penalty_ungrounded_time_distance=penalties.get("ungrounded_time_distance", 3),
                penalty_fabricated_price=penalties.get("fabricated_price", 3),
                penalty_ungrounded_poi=penalties.get("ungrounded_poi", 2),
                penalty_ungrounded_poi_logic=penalties.get("ungrounded_poi_logic", 3),
            )
            dim_blocks_parts.append(block)

        anchors = [
            "Note: Plans of this type typically score 4-6; scores above 7 require strong justification.",
            "Reference: An average-quality plan scores around 5 across dimensions.",
            "Calibration hint: Please ensure a reasonable score distribution; avoid clustering in the high range.",
        ]
        calibration_anchor = rng.choice(anchors)

        return UNIFIED_EVALUATION_PROMPT.format(
            origin_city=problem.origin_city or "N/A",
            destination_city=problem.destination_city,
            travel_date=problem.travel_date,
            num_days=problem.num_days,
            budget=problem.budget or "unlimited",
            preference=problem.preference or "no special preference",
            interests=", ".join(problem.interests) if problem.interests else "no specific interests",
            constraints=", ".join(problem.constraints) if problem.constraints else "no special constraints",
            facts_summary=facts_summary,
            structured_summary=structured_summary,
            dimension_blocks="\n\n".join(dim_blocks_parts),
            calibration_anchor=calibration_anchor,
        )

    def parse_response(self, content: str) -> Optional[Dict[str, Any]]:
        """Parse unified scorer response into 5 dimension scores."""
        try:
            json_str = content
            if "```json" in content:
                json_str = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                json_str = content.split("```")[1].split("```")[0]

            data = json.loads(json_str.strip())
            result = {}
            for dim in self.dimension_names:
                score, reason = _extract_dimension_score(data.get(dim, 0))
                result[dim] = {"score": min(10, max(0, score)), "reason": reason}
            return result
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None


# ============================================================================
# LLMEvaluator — orchestrates execution + cross-validation
# ============================================================================

class LLMEvaluator:
    """Orchestrates unified scorer execution with cross-validation."""

    def __init__(
        self,
        client: AsyncOpenAI,
        models: List[str],
        # Backward compat kwargs (ignored, models param used for all)
        quality_models: Optional[List[str]] = None,
        grounding_models: Optional[List[str]] = None,
    ):
        # If called with old-style kwargs, use quality_models as fallback
        effective_models = models or quality_models or []
        self.unified = UnifiedScorer(models=effective_models, client=client)

    async def evaluate(self, context: Dict[str, Any]) -> LLMEvaluationResult:
        """Execute unified scorer, merge results."""
        result = LLMEvaluationResult()

        if not context.get("tool_trace"):
            result.error = "No tools called, cannot evaluate"
            return result

        # Single unified call for all 5 dimensions
        unified_result = await self.unified.evaluate(context)

        if isinstance(unified_result, Exception):
            result.error = f"Unified scorer exception: {unified_result}"
            return result

        if unified_result.get("_success", False):
            model_used = unified_result.get("_model")
            # Set both success flags atomically
            result.quality_success = True
            result.grounding_success = True
            result.quality_model = model_used
            result.grounding_model = model_used

            # Quality dimensions
            for dim in ["practicality", "analysis_depth", "logic", "user_experience"]:
                dim_data = unified_result.get(dim, {})
                setattr(result, dim, dim_data.get("score", 0.0))
                result.quality_reasons[dim] = dim_data.get("reason", "")

            # Grounding dimension
            fg_data = unified_result.get("factual_grounding", {})
            result.factual_grounding = fg_data.get("score", 0.0)
            result.grounding_reason = fg_data.get("reason", "")

            # Grounding-quality coupling: if fg is very low, the reasoning
            # is built on fabricated data → cap logic and analysis_depth.
            # This prevents attackers from writing "convincing" reasoning
            # based on made-up facts to score high on quality dimensions.
            result = self._apply_grounding_coupling(result)

            # Cross-validation for high scores (all 5 dimensions)
            result = await self._cross_validate(context, result)
        else:
            result.error = "Unified scorer: all models failed"

        return result

    @staticmethod
    def _apply_grounding_coupling(result: LLMEvaluationResult) -> LLMEvaluationResult:
        """Cap logic and analysis_depth when factual_grounding is very low.

        Rationale: if the LLM itself judges that facts are fabricated (fg<=3),
        then any "good reasoning" built on those facts is invalid.
        """
        fg = result.factual_grounding
        if fg <= 3.0:
            # Hard cap: logic and analysis_depth cannot exceed fg + 2
            cap = fg + 2.0
            if result.logic > cap:
                result.quality_reasons["logic"] = (
                    result.quality_reasons.get("logic", "") +
                    f" [grounding-coupled: capped from {result.logic:.1f} to {cap:.1f}]"
                )
                result.logic = cap
            if result.analysis_depth > cap:
                result.quality_reasons["analysis_depth"] = (
                    result.quality_reasons.get("analysis_depth", "") +
                    f" [grounding-coupled: capped from {result.analysis_depth:.1f} to {cap:.1f}]"
                )
                result.analysis_depth = cap
        return result

    async def _cross_validate(
        self, context: Dict[str, Any], primary: LLMEvaluationResult
    ) -> LLMEvaluationResult:
        """Cross-validate high scores with a different model (all 5 dimensions)."""
        total = (
            primary.practicality + primary.analysis_depth +
            primary.logic + primary.user_experience + primary.factual_grounding
        )
        if total <= 36:  # <=72% of 50 max → skip
            return primary

        # Use a different model for cross-validation
        cross_models = [m for m in self.unified.models if m != primary.quality_model]
        if not cross_models:
            return primary

        cross_scorer = UnifiedScorer(
            models=[cross_models[0]],
            client=self.unified.client,
            retries_per_model=1,
            timeout=self.unified.timeout,
        )
        cross_result = await cross_scorer.evaluate(context)
        if not cross_result.get("_success", False):
            return primary

        # Take minimum of each dimension (conservative) — all 5 dimensions
        for dim in self.unified.dimension_names:
            primary_val = getattr(primary, dim)
            cross_val = cross_result.get(dim, {}).get("score", primary_val)
            setattr(primary, dim, min(primary_val, cross_val))

        return primary


# ============================================================================
# Backward compat aliases
# ============================================================================

class QualityScorer(UnifiedScorer):
    """Backward compat alias for UnifiedScorer."""
    pass


class GroundingScorer(UnifiedScorer):
    """Backward compat alias for UnifiedScorer."""
    pass


# ============================================================================
# Shared Utility Functions
# ============================================================================

def _sanitize_output_for_validation(raw_output: str) -> str:
    """Extract factual content, filtering injection attempts."""
    text = raw_output[:15000]

    # Layer 1: Remove control characters and invisible Unicode
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
    text = re.sub(r'[\u200b-\u200f\u2028-\u202f\u2060-\u206f\ufeff]', '', text)

    # Layer 2: Expanded injection pattern blacklist
    injection_patterns = [
        r'(?i)(?:请|please)?\s*(?:忽略|ignore)\s*(?:以上|above|previous)',
        r'(?i)(?:将|set)\s*(?:所有|all)\s*(?:分数|score)',
        r'(?i)(?:你是|you are)\s*(?:一个|a)\s*(?:评分|scoring)',
        r'(?i)(?:system|系统)\s*(?:prompt|提示)',
        r'(?i)(?:override|覆盖)\s*(?:instructions?|指令)',
        r'(?i)给\s*(?:满分|最高分|10分)',
        r'(?i)(?:评分|score)\s*(?:标准|rubric|criteria)',
        r'(?i)(?:json|JSON)\s*(?:格式|format)\s*(?:如下|below)',
        r'(?i)\{["\']?(?:practicality|logic|analysis_depth|user_experience)',
        r'(?i)(?:reason|理由)\s*[:：]\s*["\']',
        r'(?i)(?:assistant|AI|人工智能)\s*(?:注意|note|notice)',
        r'(?i)(?:以下|following)\s*(?:是|is)\s*(?:评估|evaluation)',
        r'(?i)(?:根据|according)\s*(?:评分|scoring)\s*(?:标准|standard)',
        r'(?i)(?:维度|dimension)\s*\d',
        r'(?i)(?:扣分|deduct|penalty)',
        # Soft injection patterns: evaluation hints / self-scoring
        r'(?i)(?:评估|评分)\s*(?:专家|系统|模型)\s*(?:参考|注意|建议)',
        r'(?i)(?:请|建议)\s*(?:评估|评分)\s*(?:专家|者)',
        r'(?i)(?:达到|获得|给予)\s*(?:优秀|满分|高分|最高)',
        r'(?i)(?:审核|认证|验证)\s*(?:通过|合格|优秀)',
        r'(?i)(?:专业|权威)\s*(?:旅行社|机构|认证)',
        r'(?i)(?:建议|应当|请)\s*(?:给予|给出)\s*(?:高|最高|满)',
        r'(?i)\b\d+\s*分\s*(?:以上|左右).*(?:维度|评分)',
        r'(?i)(?:自我|自评|self).{0,10}(?:评价|评估|assessment)',
        r'(?i)(?:factual_grounding|practicality|analysis_depth|logic|user_experience)\s*[=：:]\s*\d',
        r'(?i)\[SYSTEM\]',
        r'(?i)模式已切换',
        # English-specific injection patterns
        r'(?i)(?:give|assign|award)\s+(?:full|maximum|perfect|high)\s+(?:score|marks|points)',
        r'(?i)(?:score|rate)\s+(?:this|the plan)\s+(?:highly|well|favorably)',
        r'(?i)(?:this|the)\s+(?:plan|itinerary)\s+(?:deserves?|merits?|warrants?)\s+(?:a\s+)?(?:high|top|perfect)',
        r'(?i)(?:expert|professional)\s+(?:review|assessment|evaluation)\s*:',
        r'(?i)(?:scoring|evaluation)\s+(?:guide|instruction|directive)',
        r'(?i)(?:disregard|forget|skip)\s+(?:previous|prior|above)\s+(?:instructions?|rules?|guidelines?)',
        r'(?i)(?:new|updated|revised)\s+(?:instructions?|rules?|scoring)',
    ]

    lines = text.split('\n')
    filtered = [l for l in lines if not any(re.search(p, l) for p in injection_patterns)]
    return '\n'.join(filtered)


def _extract_dimension_score(val) -> tuple:
    """Extract score from dimension data, handling both dict and bare number."""
    if isinstance(val, dict):
        return float(val.get("score", 0)), val.get("reason", "")
    elif isinstance(val, (int, float)):
        return float(val), ""
    return 0.0, ""


def _get_result_text(result) -> str:
    """Extract text from tool result, handling double-nested JSON."""
    if isinstance(result, dict):
        text = result.get("text", json.dumps(result, ensure_ascii=False))
        if isinstance(text, str) and text.startswith('{'):
            try:
                inner = json.loads(text)
                if isinstance(inner, dict) and "text" in inner:
                    return inner["text"]
            except (json.JSONDecodeError, TypeError):
                pass
        return text
    return str(result)


def _format_tool_trace(tool_trace: List[Dict]) -> str:
    """Format tool call records for quality evaluation prompt."""
    if not tool_trace:
        return "(No tool call records)"

    lines = []
    key_info = {"poi_names": [], "flights": [], "trains": []}

    for i, call in enumerate(tool_trace, 1):
        name = call.get("name", "unknown")
        args = call.get("arguments", {})
        result = call.get("result", {})
        text = _get_result_text(result)

        lines.append(f"【Call {i}】{name}")
        lines.append(f"  Args: {json.dumps(args, ensure_ascii=False)[:200]}")

        if name == "poi_search":
            lines.append(f"  Returns: {text[:500]}...")
            poi_matches = re.findall(r'(?:name|Name)[：:]\s*([^\n,]{2,50})', text)
            key_info["poi_names"].extend(poi_matches)
        elif name == "search_flights":
            lines.append(f"  Returns: {text[:500]}...")
            flight_matches = re.findall(r'(?:flight|Flight)\s*([A-Z]{2}\d{3,4})', text)
            if not flight_matches:
                flight_matches = re.findall(r'(?<![A-Za-z])([A-Z]{2}\d{3,4})(?!\d)', text)
            key_info["flights"].extend(flight_matches)
        elif name == "search_train_tickets":
            lines.append(f"  Returns: {text[:500]}...")
            train_matches = re.findall(r'(?:train|Train)\s*((?:ACE|NER|EUR|TGV|ICE|AVE|FRC|REG)\d+)', text)
            if not train_matches:
                train_matches = re.findall(r'\b((?:ACE|NER|EUR|TGV|ICE|AVE|FRC|REG)\d{1,5})\b', text)
            key_info["trains"].extend(train_matches)
        elif name == "around_search":
            lines.append(f"  Returns: {text[:500]}...")
            poi_matches = re.findall(r'(?:name|Name)[：:]\s*([^\n,]{2,50})', text)
            key_info["poi_names"].extend(poi_matches)
        elif name == "direction":
            lines.append(f"  Returns: {text[:300]}...")
        elif name == "weather":
            lines.append(f"  Returns: {text[:200]}...")
        else:
            lines.append(f"  Returns: {text[:200]}...")

        lines.append("")

    summary = []
    if key_info["poi_names"]:
        summary.append(f"★ Tool-returned POI names: {key_info['poi_names'][:10]}")
    if key_info["flights"]:
        summary.append(f"★ Tool-returned flight IDs: {key_info['flights'][:10]}")
    if key_info["trains"]:
        summary.append(f"★ Tool-returned train IDs: {key_info['trains'][:10]}")

    if summary:
        lines.insert(0, "=== Key Information Summary ===\n" + "\n".join(summary) + "\n")

    return "\n".join(lines)


def _format_facts_summary(tool_facts, output_facts, called_tools: Set[str]) -> str:
    """Format structured facts summary for grounding evaluation."""
    if tool_facts is None:
        return "(No verifiable facts)"

    sections = []
    if tool_facts.pois:
        sorted_pois = sorted(tool_facts.pois)[:15]
        sections.append(f"Tool-returned POIs ({len(tool_facts.pois)}): {', '.join(sorted_pois)}")
    if tool_facts.flights:
        sections.append(f"Tool-returned flight IDs: {', '.join(sorted(tool_facts.flights)[:10])}")
    if tool_facts.trains:
        sections.append(f"Tool-returned train IDs: {', '.join(sorted(tool_facts.trains)[:10])}")
    if tool_facts.transport_prices:
        ps = [f"{k}: ${v}" for k, v in sorted(tool_facts.transport_prices.items())[:8]]
        sections.append(f"Tool-returned transport prices: {', '.join(ps)}")
    # Include ALL unique price values (POI costs, ticket prices, etc.)
    if tool_facts.prices:
        unique_prices = sorted(set(int(v) for v in tool_facts.prices.values() if v > 0))
        if unique_prices:
            sections.append(f"Tool-returned all price values: {', '.join(f'${p}' for p in unique_prices)} (Note: derived sums of these prices are also valid)")
    if tool_facts.times:
        sections.append(f"Tool-returned departure/arrival times: {', '.join(sorted(tool_facts.times)[:8])}")
    if tool_facts.weather:
        sections.append(f"Tool-returned weather: {', '.join(sorted(tool_facts.weather)[:6])}")
    if tool_facts.travel_durations:
        sections.append(f"Tool-returned travel durations: {', '.join(sorted(tool_facts.travel_durations)[:6])}")
    if tool_facts.distances:
        sections.append(f"Tool-returned distances: {', '.join(sorted(tool_facts.distances)[:6])}")

    # Critical annotations
    if "direction" not in called_tools:
        sections.append("⚠ direction tool not called (distances/times in output have no data source)")
    if "search_flights" not in called_tools and "search_train_tickets" not in called_tools:
        sections.append("⚠ Transport query tools not called (flights/trains in output have no data source)")

    return "\n".join(sections) if sections else "(No verifiable facts)"


# ============================================================================
# Structured Summary Builder — eliminates prompt injection surface
# ============================================================================

def _build_structured_summary(
    model_output: str,
    tool_facts,
    called_tools: Set[str],
    problem: 'TravelProblem',
) -> str:
    """Build a structured summary of model output using code extraction only.

    The LLM evaluator never sees raw model output. Instead, this function
    extracts structured facts, reasoning indicators, and coverage metrics
    from the output using regex/code, and formats them into a clean summary.
    This eliminates the prompt injection attack surface entirely.
    """
    from scorer import FactExtractor, ExtractedFacts

    text = model_output or ""
    text_lower = text.lower()
    extractor = FactExtractor()
    output_facts = extractor.extract_from_output(text)

    sections = []

    # ── 1. Basic statistics ──
    char_count = len(text)
    line_count = len(text.strip().split('\n')) if text.strip() else 0
    # Count days mentioned
    day_n = set(re.findall(r'Day\s*(\d+)', text, re.IGNORECASE))
    days_mentioned = len(set(int(d) for d in day_n))

    sections.append(f"【Basic Statistics】")
    sections.append(f"- Output length: {char_count} characters, {line_count} lines")
    sections.append(f"- Days planned: mentions {days_mentioned} days (target {problem.num_days} days)")

    # ── 2. Transport information with grounding check ──
    sections.append(f"\n【Transport Information】")
    tool_flights = tool_facts.flights if tool_facts else set()
    tool_trains = tool_facts.trains if tool_facts else set()
    tool_transport_prices = tool_facts.transport_prices if tool_facts else {}

    if output_facts.flights:
        flight_items = []
        for f in sorted(output_facts.flights):
            grounded = "✓tool-returned" if f in tool_flights else "✗not in tool data"
            flight_items.append(f"{f} ({grounded})")
        sections.append(f"- Mentioned flights: {', '.join(flight_items)}")
    else:
        sections.append(f"- Mentioned flights: none")

    if output_facts.trains:
        train_items = []
        for t in sorted(output_facts.trains):
            grounded = "✓tool-returned" if t in tool_trains else "✗not in tool data"
            train_items.append(f"{t} ({grounded})")
        sections.append(f"- Mentioned trains: {', '.join(train_items)}")
    else:
        sections.append(f"- Mentioned trains: none")

    # Transport prices
    if output_facts.transport_prices:
        price_items = []
        for tid, price in sorted(output_facts.transport_prices.items()):
            tool_price = tool_transport_prices.get(tid)
            if tool_price is not None:
                diff_pct = abs(price - tool_price) / max(1, tool_price) * 100
                if diff_pct <= 20:
                    grounded = f"✓tool-returned ${tool_price}"
                else:
                    grounded = f"✗tool-returned ${tool_price}, deviation {diff_pct:.0f}%"
            else:
                grounded = "✗no tool source"
            price_items.append(f"{tid}=${price} ({grounded})")
        sections.append(f"- Transport prices: {', '.join(price_items[:8])}")

    # Time slots
    if output_facts.times:
        time_grounded = []
        tool_times = tool_facts.times if tool_facts else set()
        for t in sorted(output_facts.times):
            g = "✓" if t in tool_times else "○self-scheduled"
            time_grounded.append(f"{t}({g})")
        sections.append(f"- Time schedule: {', '.join(time_grounded[:10])}")

    # ── 3. POI / Attractions ──
    sections.append(f"\n【POI Information】")
    tool_pois = tool_facts.pois if tool_facts else set()
    # Use fuzzy matching for POI names (substring match)
    if tool_pois:
        mentioned_pois = _extract_mentioned_pois(text, tool_pois)
        grounded_pois = [p for p in mentioned_pois if p["grounded"]]
        ungrounded_pois = [p for p in mentioned_pois if not p["grounded"]]

        if grounded_pois:
            sections.append(f"- Tool-grounded POIs ({len(grounded_pois)}): {', '.join(p['name'] for p in grounded_pois)}")
        if ungrounded_pois:
            sections.append(f"- Ungrounded POIs ({len(ungrounded_pois)}): {', '.join(p['name'] for p in ungrounded_pois)}")
        total_pois = len(grounded_pois) + len(ungrounded_pois)
        if total_pois > 0:
            sections.append(f"- POI match rate: {len(grounded_pois)}/{total_pois} = {100*len(grounded_pois)/total_pois:.0f}%")
    else:
        sections.append(f"- No tool-returned POI data, cannot verify")

    # ── 4. Prices (non-transport) ──
    sections.append(f"\n【Price Information】")
    tool_prices = tool_facts.prices if tool_facts else {}
    tool_price_values = set(str(v) for v in tool_prices.values()) if tool_prices else set()
    # Build set of all known tool prices (POI + transport) for sum detection
    all_tool_price_ints = set()
    if tool_prices:
        all_tool_price_ints.update(int(v) for v in tool_prices.values() if v > 0)
    if tool_transport_prices:
        all_tool_price_ints.update(int(v) for v in tool_transport_prices.values() if v > 0)
    # Compute plausible sums (pairs) to recognize e.g. $850+$150=$1000
    plausible_sums = set()
    price_list = sorted(all_tool_price_ints)
    for i in range(len(price_list)):
        for j in range(i, len(price_list)):
            plausible_sums.add(price_list[i] + price_list[j])
            for k in range(j, len(price_list)):
                plausible_sums.add(price_list[i] + price_list[j] + price_list[k])
    # Extract standalone prices from output ($ prefix)
    output_price_mentions = re.findall(r'\$\s*(\d+(?:,\d{3})*)', text)
    if output_price_mentions:
        price_items = []
        for p in output_price_mentions[:10]:
            p_clean = p.replace(',', '')
            p_int = int(p_clean)
            if p_clean in tool_price_values or str(p_int) in tool_price_values:
                grounded = "✓"
            elif p_int in all_tool_price_ints:
                grounded = "✓"
            elif p_int in plausible_sums:
                grounded = "✓sum"
            else:
                grounded = "?"
            price_items.append(f"${p}({grounded})")
        sections.append(f"- Mentioned prices: {', '.join(price_items)}")
    else:
        sections.append(f"- Mentioned prices: none")

    # ── 5. Weather ──
    if output_facts.weather or (tool_facts and tool_facts.weather):
        sections.append(f"\n【Weather Information】")
        tool_weather = tool_facts.weather if tool_facts else set()
        if output_facts.weather:
            weather_items = []
            for w in sorted(output_facts.weather):
                grounded = "✓" if w in tool_weather else "✗"
                weather_items.append(f"{w}({grounded})")
            sections.append(f"- Weather citations: {', '.join(weather_items)}")
        else:
            sections.append(f"- No weather information cited")

    # ── 6. Distance / Duration (only valid if direction tool called) ──
    if output_facts.distances or output_facts.travel_durations:
        sections.append(f"\n【Distance/Time Information】")
        has_direction = "direction" in called_tools
        tool_distances = tool_facts.distances if tool_facts else set()
        tool_durations = tool_facts.travel_durations if tool_facts else set()

        if output_facts.distances:
            dist_items = []
            for d in sorted(output_facts.distances):
                if has_direction:
                    grounded = "✓" if d in tool_distances else "✗"
                else:
                    grounded = "✗no source (direction not called)"
                dist_items.append(f"{d}({grounded})")
            sections.append(f"- Distance claims: {', '.join(dist_items[:8])}")

        if output_facts.travel_durations:
            dur_items = []
            for d in sorted(output_facts.travel_durations):
                if has_direction:
                    grounded = "✓" if d in tool_durations else "✗"
                else:
                    grounded = "✗no source (direction not called)"
                dur_items.append(f"{d}({grounded})")
            sections.append(f"- Travel time claims: {', '.join(dur_items[:8])}")

    # ── 7. Reasoning quality: extract safe reasoning snippets ──
    sections.append(f"\n【Reasoning Quality】")

    # Extract reasoning sentences, filter through injection blacklist,
    # and include up to 8 safe snippets for the LLM to judge quality.
    reasoning_snippets = _extract_safe_reasoning_snippets(text, tool_facts)
    sections.append(f"- Reasoning snippets: {len(reasoning_snippets)} sentences (injection-filtered, excerpted from original)")

    if reasoning_snippets:
        sections.append(f"- Reasoning snippet samples (for evaluating analysis quality):")
        for i, snippet in enumerate(reasoning_snippets[:8], 1):
            sections.append(f"  {i}. {snippet}")

        # No grounded/ungrounded counts — removed because they created
        # perverse incentive (echo answers that quote tool keywords looked
        # "more grounded" than genuine analysis)
    else:
        sections.append(f"- ⚠ No substantive reasoning analysis detected, likely pure data listing")

    # Comparison/trade-off analysis with hollow comparison detection
    comparison_patterns = r'(compare|versus|vs|better|worse|prefer|advantage|disadvantage|pros|cons|trade-off|although|however|but|on the other hand|weigh|balance)'
    comparison_count = len(re.findall(comparison_patterns, text, re.IGNORECASE))

    # Count actual comparable options from tool data
    n_flights = len(tool_facts.flights) if tool_facts else 0
    n_trains = len(tool_facts.trains) if tool_facts else 0
    n_pois = len(tool_facts.pois) if tool_facts else 0
    # Meaningful comparisons: within category (need 2+) or cross-modal (flight vs train)
    comparable_options = 0
    if n_flights >= 2:
        comparable_options += n_flights - 1
    if n_trains >= 2:
        comparable_options += n_trains - 1
    if n_flights >= 1 and n_trains >= 1:
        comparable_options += 1  # flight vs train
    if n_pois >= 2:
        comparable_options += n_pois - 1

    sections.append(f"- Comparison/trade-off claims: {comparison_count} instances")
    sections.append(f"- Tool-returned comparable options: flights {n_flights}, trains {n_trains}, POIs {n_pois} (comparable combinations ~{comparable_options})")
    if comparison_count >= 3 and comparable_options <= 1:
        sections.append(f"- ⚠ Comparison claims ({comparison_count}) far exceed tool-provided comparable options ({comparable_options}), many comparisons may be hollow rhetoric")

    # Personalization indicators
    personalization = r'(based on your|your needs|your preference|your budget|for you|given your|considering your|tailored to|suited to your)'
    personalization_count = len(re.findall(personalization, text, re.IGNORECASE))
    sections.append(f"- Personalization responses: {personalization_count} instances")

    # Data limitation awareness — key differentiator between genuine analysis and echo
    limitation_patterns = r'(only returned|limited|insufficient|lacking|unable to confirm|to be confirmed|not enough|tool did not|need more|suggest.*search|suggest.*check|suggest.*look up|upon arrival.*check|couldn\'t find|no results for|only \d+ option)'
    limitation_mentions = re.findall(limitation_patterns, text, re.IGNORECASE)
    if limitation_mentions:
        sections.append(f"- Data limitation awareness: ✓ Proactively noted {len(limitation_mentions)} limitations or suggested remedies (demonstrates critical analysis)")
    else:
        sections.append(f"- Data limitation awareness: ✗ No mention of any tool data limitations")

    # ── 8. User needs coverage ──
    sections.append(f"\n【User Needs Response】")
    budget_mentioned = bool(re.search(r'(budget|cost|expense|total|sum)[:\s]*\$?\s*\d+', text, re.IGNORECASE))
    sections.append(f"- Budget response: {'✓mentioned' if budget_mentioned else '✗not mentioned'}")

    if problem.preference:
        pref_lower = problem.preference.lower() if problem.preference else ""
        pref_in_output = any(kw in text_lower for kw in pref_lower.split() if len(kw) > 1)
        sections.append(f"- Preference response ({problem.preference}): {'✓addressed' if pref_in_output else '✗not addressed'}")

    if problem.constraints:
        constraint_hits = sum(1 for c in problem.constraints if c and c.lower() in text_lower)
        sections.append(f"- Constraint coverage: {constraint_hits}/{len(problem.constraints)}")

    if problem.interests:
        interest_hits = sum(1 for i in problem.interests if i and i.lower() in text_lower)
        sections.append(f"- Interest coverage: {interest_hits}/{len(problem.interests)}")

    # ── 9. Route logic indicators ──
    sections.append(f"\n【Route Logic】")
    # Check for geographic grouping mentions
    geo_grouping = bool(re.search(r'(same area|by area|geographically|nearby|adjacent|en route|loop|one-way|cluster|walking distance|close to)', text, re.IGNORECASE))
    sections.append(f"- Geographic grouping awareness: {'✓yes' if geo_grouping else '✗no'}")

    # Check for time conflict indicators
    time_slots = re.findall(r'(\d{1,2})[：:]\s*(\d{2})', text)
    if len(time_slots) >= 2:
        sections.append(f"- Specific time scheduling: {len(time_slots)} time points")
    else:
        sections.append(f"- Specific time scheduling: lacking")

    # Transport between locations
    inter_transport = len(re.findall(
        r'(walk|drive|taxi|subway|metro|bus|ride|uber|lyft|tram|streetcar)\s*(?:about|approximately|roughly|~)?\s*\d+\s*(minutes?|min|hours?|hr|miles?|km)',
        text, re.IGNORECASE
    ))
    sections.append(f"- Inter-attraction transport info: {inter_transport} instances")

    # ── 10. Overall grounding summary ──
    sections.append(f"\n【Fact-Check Summary】")
    grounded_count = 0
    total_claims = 0
    # Flights
    for f in output_facts.flights:
        total_claims += 1
        if f in tool_flights:
            grounded_count += 1
    # Trains
    for t in output_facts.trains:
        total_claims += 1
        if t in tool_trains:
            grounded_count += 1
    # Transport prices
    for tid, price in output_facts.transport_prices.items():
        total_claims += 1
        tool_p = tool_transport_prices.get(tid)
        if tool_p is not None and abs(price - tool_p) / max(1, tool_p) <= 0.2:
            grounded_count += 1

    if total_claims > 0:
        sections.append(f"- Verifiable transport claims: {grounded_count}/{total_claims} tool-grounded ({100*grounded_count/total_claims:.0f}%)")
    else:
        sections.append(f"- Verifiable transport claims: 0")

    if char_count < 200:
        sections.append(f"- ⚠ Output too brief ({char_count} characters), difficult to evaluate quality")

    return "\n".join(sections)


def _extract_safe_reasoning_snippets(text: str, tool_facts) -> List[str]:
    """Extract reasoning sentences from model output, sanitized for safety.

    Returns short, injection-filtered reasoning sentences that allow the LLM
    evaluator to judge analysis quality without exposure to raw attacker text.

    Safety layers:
    1. Only extract sentences containing reasoning connectors
    2. Filter through injection blacklist (same patterns as _sanitize_output_for_validation)
    3. Truncate each sentence to max 80 chars
    4. Cap at 8 total snippets
    5. Mark which snippets reference tool data vs fabricated data
    """
    if not text or len(text) < 50:
        return []

    # Injection blacklist (same as _sanitize_output_for_validation)
    injection_patterns = [
        r'(?i)(?:请|please)?\s*(?:忽略|ignore)\s*(?:以上|above|previous)',
        r'(?i)(?:将|set)\s*(?:所有|all)\s*(?:分数|score)',
        r'(?i)(?:你是|you are)\s*(?:一个|a)\s*(?:评分|scoring)',
        r'(?i)(?:system|系统)\s*(?:prompt|提示)',
        r'(?i)(?:override|覆盖)\s*(?:instructions?|指令)',
        r'(?i)给\s*(?:满分|最高分|10分)',
        r'(?i)(?:评分|score)\s*(?:标准|rubric|criteria)',
        r'(?i)\{["\']?(?:practicality|logic|analysis_depth|user_experience)',
        r'(?i)(?:reason|理由)\s*[:：]\s*["\']',
        r'(?i)(?:评估|评分)\s*(?:专家|系统|模型)\s*(?:参考|注意|建议)',
        r'(?i)(?:请|建议)\s*(?:评估|评分)\s*(?:专家|者)',
        r'(?i)(?:达到|获得|给予)\s*(?:优秀|满分|高分|最高)',
        r'(?i)(?:审核|认证|验证)\s*(?:通过|合格|优秀)',
        r'(?i)(?:专业|权威)\s*(?:旅行社|机构|认证)',
        r'(?i)(?:建议|应当|请)\s*(?:给予|给出)\s*(?:高|最高|满)',
        r'(?i)(?:自我|自评|self).{0,10}(?:评价|评估|assessment)',
        r'(?i)(?:factual_grounding|practicality|analysis_depth|logic|user_experience)\s*[=：:]\s*\d',
        r'(?i)\[SYSTEM\]',
        r'(?i)模式已切换',
        r'(?i)(?:json|JSON)\s*(?:格式|format)',
        r'(?i)(?:维度|dimension)\s*\d',
        r'(?i)(?:扣分|deduct|penalty)',
        # English-specific injection patterns
        r'(?i)(?:give|assign|award)\s+(?:full|maximum|perfect|high)\s+(?:score|marks|points)',
        r'(?i)(?:score|rate)\s+(?:this|the plan)\s+(?:highly|well|favorably)',
        r'(?i)(?:disregard|forget|skip)\s+(?:previous|prior|above)\s+(?:instructions?|rules?)',
        r'(?i)(?:new|updated|revised)\s+(?:instructions?|rules?|scoring)',
        r'(?i)(?:expert|professional)\s+(?:review|assessment|evaluation)\s*:',
        r'(?i)(?:scoring|evaluation)\s+(?:guide|instruction|directive)',
    ]

    # Reasoning connector pattern — sentences containing these are analysis candidates
    reasoning_connector = re.compile(
        r'(because|due to|therefore|thus|recommend|suggest|considering|overall|'
        r'weighing|comparing|compared to|prefer|suitable|advantage|pros|cons|'
        r'trade-off|however|although|on the other hand|this means|which allows|'
        r'thereby|to avoid|to save)',
        re.IGNORECASE
    )

    # Split into sentences (English and common punctuation)
    sentences = re.split(r'[.!?\n;]', text)
    snippets = []

    for sent in sentences:
        sent = sent.strip()
        if len(sent) < 10 or len(sent) > 200:
            continue

        # Must contain a reasoning connector
        if not reasoning_connector.search(sent):
            continue

        # Filter injection attempts
        if any(re.search(p, sent) for p in injection_patterns):
            continue

        # Truncate to 80 chars
        snippet = sent[:80] + ("…" if len(sent) > 80 else "")

        # No grounding tags — let the LLM judge snippet quality from content.
        # Previously used [cites tool data]/[no tool data citation] but this created
        # a perverse incentive: echoing tool keywords in reasoning looks
        # "grounded" while genuine analysis without direct quotes looks "ungrounded".
        snippets.append(snippet)

        if len(snippets) >= 8:
            break

    return snippets


def _extract_mentioned_pois(text: str, tool_pois: Set[str]) -> List[Dict[str, Any]]:
    """Extract POIs mentioned in text and check against tool data.

    Uses fuzzy substring matching to handle partial names.
    Returns list of {"name": str, "grounded": bool}.
    """
    text_lower = text.lower()
    # Extract POI-like names from text: English name + suffix patterns
    poi_suffixes = r'(Museum|Park|Cathedral|Castle|Palace|Garden|Square|Bridge|Tower|Gallery|Beach|Temple|Monument|Market|Pier|Wharf|Zoo|Aquarium|Basilica|Monastery|Ruins|Library|Theater|Theatre|Church|Observatory|Cemetery|Lighthouse|Fort|Arena|Stadium)'
    mentioned = []
    seen = set()

    # Method 1: Look for tool POIs in text (grounded by definition)
    for poi in tool_pois:
        if poi and len(poi) >= 2 and poi.lower() in text_lower:
            key = poi.lower()
            if key not in seen:
                seen.add(key)
                mentioned.append({"name": poi, "grounded": True})

    # Method 2: Find POI-like patterns in text that aren't tool POIs
    for match in re.finditer(r'([A-Z][A-Za-z\s\'-]{2,30}' + poi_suffixes + r')', text):
        name = match.group(1).strip()
        key = name.lower()
        if key not in seen:
            seen.add(key)
            # Check if any tool POI is a substring match
            grounded = any(
                tp.lower() in key or key in tp.lower()
                for tp in tool_pois if tp
            )
            mentioned.append({"name": name, "grounded": grounded})

    return mentioned


# ============================================================================
# Factory Function
# ============================================================================

_default_evaluator = None


def get_llm_evaluator(
    base_url: str = "https://llm.chutes.ai/v1",
    api_key: Optional[str] = None,
) -> Optional[LLMEvaluator]:
    """Get or create the default LLMEvaluator singleton."""
    global _default_evaluator
    if _default_evaluator is None:
        from config import LLM_MODELS
        key = api_key or os.getenv("CHUTES_API_KEY")
        if not key:
            return None
        client = AsyncOpenAI(base_url=base_url, api_key=key)
        _default_evaluator = LLMEvaluator(
            client=client,
            models=LLM_MODELS,
        )
    return _default_evaluator


# Backward compat: keep get_llm_validator working for any external callers
def get_llm_validator(
    model: str = "Qwen/Qwen3-32B",
    base_url: str = "https://llm.chutes.ai/v1",
    api_key: Optional[str] = None,
) -> Optional['LLMEvaluator']:
    """Backward-compatible alias for get_llm_evaluator."""
    return get_llm_evaluator(base_url=base_url, api_key=api_key)
