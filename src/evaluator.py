"""
Evaluator: 6-metric LLM-as-Judge evaluation system for email replies.

All metrics are computed via a single LLM call to minimize API usage.
Each metric returns a score + explanation for transparency.

Metrics:
1. Intent Fulfillment (0.25) — Did the reply achieve the user's stated intent?
2. Relevance (0.25) — Does the reply address the incoming email?
3. Tone Appropriateness (0.15) — Is the tone suitable for the context?
4. Completeness (0.15) — Are all key points from the email covered?
5. Fluency & Professionalism (0.10) — Grammar, clarity, professionalism.
6. Semantic Similarity (0.10) — How close to the reference reply in meaning?

Why LLM-as-Judge instead of BLEU/ROUGE:
- BLEU/ROUGE penalize valid paraphrases ("I apologize" vs "Sorry about that")
- Email replies are open-ended; many different replies can be equally good
- LLM judges can explain their reasoning, not just output a number
"""

from dataclasses import dataclass, field

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from src.config import EVAL_WEIGHTS, GRADE_THRESHOLDS
from src.llm import LLMClient

console = Console()

# ─── Evaluation Prompt ───────────────────────────────────────────────────────

EVAL_SYSTEM_PROMPT = """You are an expert email quality evaluator. You evaluate \
generated email replies on 6 specific criteria. You are strict but fair.

You MUST respond in valid JSON only. No markdown, no commentary, no explanation \
outside the JSON structure. Just the JSON object."""

EVAL_USER_PROMPT = """Evaluate this generated email reply:

INCOMING EMAIL:
From: {from_addr}
Subject: {subject}
Body:
{body}

USER'S DESIRED INTENT: {intent}

GENERATED REPLY:
{generated_reply}

REFERENCE REPLY (a known-good reply for comparison — not the only correct answer):
{reference_reply}

Score the generated reply on these 6 criteria. Respond in this exact JSON format:

{{
  "intent_fulfillment": {{
    "fulfilled": true,
    "explanation": "1-2 sentence explanation of whether the reply achieves the stated intent"
  }},
  "relevance": {{
    "score": 4,
    "explanation": "1-2 sentence explanation of how well the reply addresses the incoming email"
  }},
  "tone_appropriateness": {{
    "score": 4,
    "explanation": "1-2 sentence explanation of whether the tone is appropriate for the context"
  }},
  "completeness": {{
    "key_points_in_email": ["point1", "point2"],
    "points_addressed": ["point1"],
    "score": 4,
    "explanation": "1-2 sentence explanation of point coverage"
  }},
  "fluency_professionalism": {{
    "score": 4,
    "explanation": "1-2 sentence explanation of grammar, clarity, professionalism"
  }},
  "semantic_similarity": {{
    "score": 4,
    "explanation": "1-2 sentence explanation of how similar the generated reply is to the reference in meaning and structure"
  }}
}}

IMPORTANT: All scores must be integers from 1 to 5. fulfilled must be true or false."""


# ─── Data Classes ────────────────────────────────────────────────────────────


@dataclass
class EvalResult:
    """Holds all evaluation scores and explanations for a single reply."""

    # Intent
    intent_fulfilled: bool = False
    intent_explanation: str = ""

    # Relevance (1-5)
    relevance_score: float = 0.0
    relevance_explanation: str = ""

    # Tone (1-5)
    tone_score: float = 0.0
    tone_explanation: str = ""

    # Completeness (1-5)
    completeness_score: float = 0.0
    completeness_key_points: list[str] = field(default_factory=list)
    completeness_addressed: list[str] = field(default_factory=list)
    completeness_explanation: str = ""

    # Fluency (1-5)
    fluency_score: float = 0.0
    fluency_explanation: str = ""

    # Semantic Similarity (1-5)
    similarity_score: float = 0.0
    similarity_explanation: str = ""

    # Aggregate
    overall_score: float = 0.0
    grade: str = "F"


# ─── Evaluator ───────────────────────────────────────────────────────────────


class Evaluator:
    """6-metric LLM-as-Judge evaluation system."""

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def evaluate(
        self,
        incoming_email: dict,
        intent: str,
        generated_reply: str,
        reference_reply: str | None = None,
    ) -> EvalResult:
        """
        Evaluate a generated reply using all 6 metrics in a single LLM call.

        Args:
            incoming_email: Dict with 'from', 'subject', 'body'.
            intent: The user's desired intent for the reply.
            generated_reply: The LLM-generated reply to evaluate.
            reference_reply: Optional known-good reply for comparison.

        Returns:
            EvalResult with per-metric scores, explanations, and overall score.
        """
        # Build evaluation prompt
        prompt = EVAL_USER_PROMPT.format(
            from_addr=incoming_email.get("from", "unknown"),
            subject=incoming_email.get("subject", "(no subject)"),
            body=incoming_email.get("body", ""),
            intent=intent,
            generated_reply=generated_reply,
            reference_reply=reference_reply or "(no reference available)",
        )

        # Call LLM with low temperature for consistent scoring
        raw = self.llm.chat_json(EVAL_SYSTEM_PROMPT, prompt)

        # Parse into EvalResult
        result = self._parse_response(raw)

        return result

    def _parse_response(self, raw: dict) -> EvalResult:
        """Parse the LLM's JSON response into an EvalResult."""
        result = EvalResult()

        # Intent fulfillment
        intent_data = raw.get("intent_fulfillment", {})
        result.intent_fulfilled = bool(intent_data.get("fulfilled", False))
        result.intent_explanation = intent_data.get("explanation", "")

        # Relevance
        rel_data = raw.get("relevance", {})
        result.relevance_score = self._clamp_score(rel_data.get("score", 3))
        result.relevance_explanation = rel_data.get("explanation", "")

        # Tone
        tone_data = raw.get("tone_appropriateness", {})
        result.tone_score = self._clamp_score(tone_data.get("score", 3))
        result.tone_explanation = tone_data.get("explanation", "")

        # Completeness
        comp_data = raw.get("completeness", {})
        result.completeness_score = self._clamp_score(comp_data.get("score", 3))
        result.completeness_key_points = comp_data.get("key_points_in_email", [])
        result.completeness_addressed = comp_data.get("points_addressed", [])
        result.completeness_explanation = comp_data.get("explanation", "")

        # Fluency
        flu_data = raw.get("fluency_professionalism", {})
        result.fluency_score = self._clamp_score(flu_data.get("score", 3))
        result.fluency_explanation = flu_data.get("explanation", "")

        # Semantic similarity
        sim_data = raw.get("semantic_similarity", {})
        result.similarity_score = self._clamp_score(sim_data.get("score", 3))
        result.similarity_explanation = sim_data.get("explanation", "")

        # Compute overall score
        intent_score = 5.0 if result.intent_fulfilled else 0.0
        weighted = (
            EVAL_WEIGHTS["intent"] * (intent_score / 5.0)
            + EVAL_WEIGHTS["relevance"] * (result.relevance_score / 5.0)
            + EVAL_WEIGHTS["tone"] * (result.tone_score / 5.0)
            + EVAL_WEIGHTS["completeness"] * (result.completeness_score / 5.0)
            + EVAL_WEIGHTS["fluency"] * (result.fluency_score / 5.0)
            + EVAL_WEIGHTS["similarity"] * (result.similarity_score / 5.0)
        )
        result.overall_score = round(weighted * 100, 1)
        result.grade = self._score_to_grade(result.overall_score)

        return result

    def _clamp_score(self, score) -> float:
        """Ensure score is a float between 1 and 5."""
        try:
            s = float(score)
        except (TypeError, ValueError):
            return 3.0
        return max(1.0, min(5.0, s))

    def _score_to_grade(self, score: float) -> str:
        """Convert a 0-100 score to a letter grade."""
        for grade, threshold in sorted(
            GRADE_THRESHOLDS.items(), key=lambda x: x[1], reverse=True
        ):
            if score >= threshold:
                return grade
        return "F"

    def format_report(self, result: EvalResult) -> Panel:
        """Format the evaluation result as a rich Panel for terminal display."""
        text = Text()

        # Overall score
        grade_colors = {"A": "green", "B": "blue", "C": "yellow", "D": "red", "F": "red bold"}
        grade_color = grade_colors.get(result.grade, "white")

        text.append(f"Overall Score: {result.overall_score}/100", style="bold")
        text.append("  │  ", style="dim")
        text.append(f"Grade: {result.grade}\n\n", style=f"bold {grade_color}")

        # Intent
        intent_icon = "✅" if result.intent_fulfilled else "❌"
        intent_val = "YES" if result.intent_fulfilled else "NO"
        text.append(f"{intent_icon} Intent Fulfillment (×0.25)    : {intent_val}\n")
        text.append(f"   └─ {result.intent_explanation}\n\n", style="dim")

        # Relevance
        text.append(f"📊 Relevance (×0.25)            : {int(result.relevance_score)}/5\n")
        text.append(f"   └─ {result.relevance_explanation}\n\n", style="dim")

        # Tone
        text.append(f"🎭 Tone (×0.15)                 : {int(result.tone_score)}/5\n")
        text.append(f"   └─ {result.tone_explanation}\n\n", style="dim")

        # Completeness
        text.append(
            f"📋 Completeness (×0.15)         : {int(result.completeness_score)}/5\n"
        )
        if result.completeness_key_points:
            points_str = ""
            for pt in result.completeness_key_points:
                if pt in result.completeness_addressed:
                    points_str += f"[{pt} ✓] "
                else:
                    points_str += f"[{pt} ✗] "
            text.append(f"   ├─ Points: {points_str.strip()}\n", style="dim")
        text.append(f"   └─ {result.completeness_explanation}\n\n", style="dim")

        # Fluency
        text.append(f"✍️  Fluency (×0.10)              : {int(result.fluency_score)}/5\n")
        text.append(f"   └─ {result.fluency_explanation}\n\n", style="dim")

        # Semantic similarity
        text.append(
            f"🔗 Semantic Similarity (×0.10)  : {int(result.similarity_score)}/5\n"
        )
        text.append(f"   └─ {result.similarity_explanation}\n", style="dim")

        return Panel(
            text,
            title="[bold]📊 Evaluation Report[/]",
            border_style="cyan",
            padding=(1, 2),
        )
