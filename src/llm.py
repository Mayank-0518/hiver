"""
Groq LLM client with rate-limit handling and retry logic.
Provides both raw text and JSON-parsed responses.
"""

import json
import os
import re
import time

from dotenv import load_dotenv
from groq import Groq, RateLimitError
from rich.console import Console

from src.config import (
    EVAL_MAX_TOKENS,
    EVAL_TEMPERATURE,
    GEN_MAX_TOKENS,
    GEN_TEMPERATURE,
    GROQ_MODEL,
    MAX_RETRIES,
    RETRY_BASE_WAIT,
)

load_dotenv()
console = Console()


class LLMClient:
    """Abstraction over Groq's API for email generation and evaluation."""

    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            console.print(
                "[bold red]Error:[/] GROQ_API_KEY not found. "
                "Copy .env.example to .env and add your key."
            )
            raise SystemExit(1)

        self.client = Groq(api_key=api_key)
        self.model = GROQ_MODEL

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = GEN_TEMPERATURE,
        max_tokens: int = GEN_MAX_TOKENS,
    ) -> str:
        """
        Call Groq API with exponential backoff on rate limits.
        Returns the generated text.
        """
        for attempt in range(MAX_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return response.choices[0].message.content
            except RateLimitError:
                wait = (2**attempt) * RETRY_BASE_WAIT
                console.print(
                    f"[yellow]Rate limited. Waiting {wait}s "
                    f"(attempt {attempt + 1}/{MAX_RETRIES})...[/]"
                )
                time.sleep(wait)

        raise RuntimeError("Groq rate limit exceeded after max retries.")

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = EVAL_TEMPERATURE,
        max_tokens: int = EVAL_MAX_TOKENS,
    ) -> dict:
        """
        Call LLM and parse the response as JSON.
        Handles markdown code fences that LLMs sometimes wrap JSON in.
        """
        raw = self.chat(system_prompt, user_prompt, temperature, max_tokens)

        # Strip markdown code fences if present
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```\s*$", "", cleaned)
        cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            console.print(f"[red]Failed to parse LLM JSON response:[/] {e}")
            console.print(f"[dim]Raw response:[/]\n{raw[:500]}")
            # Return a minimal fallback to avoid crashing the eval pipeline
            return {
                "intent_fulfillment": {
                    "fulfilled": False,
                    "explanation": "Failed to parse evaluation response",
                },
                "relevance": {"score": 3, "explanation": "Parse error fallback"},
                "tone_appropriateness": {
                    "score": 3,
                    "explanation": "Parse error fallback",
                },
                "completeness": {
                    "key_points_in_email": [],
                    "points_addressed": [],
                    "score": 3,
                    "explanation": "Parse error fallback",
                },
                "fluency_professionalism": {
                    "score": 3,
                    "explanation": "Parse error fallback",
                },
                "semantic_similarity": {
                    "score": 3,
                    "explanation": "Parse error fallback",
                },
            }
