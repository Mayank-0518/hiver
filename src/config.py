"""
Configuration constants for the AI Email Response System.
All settings, model names, paths, and evaluation weights live here.
"""

import os
from pathlib import Path

# ─── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET_PATH = DATA_DIR / "dataset.json"
FAISS_CACHE_DIR = DATA_DIR / ".faiss_cache"
RESULTS_DIR = PROJECT_ROOT / "results"

# ─── Groq LLM Settings ──────────────────────────────────────────────────────
GROQ_MODEL = "llama-3.3-70b-versatile"

# Generation settings
GEN_TEMPERATURE = 0.7
GEN_MAX_TOKENS = 1024

# Evaluation settings (low temp for consistency)
EVAL_TEMPERATURE = 0.1
EVAL_MAX_TOKENS = 2048

# Dataset generation settings
DATASET_GEN_TEMPERATURE = 0.8
DATASET_GEN_MAX_TOKENS = 4096

# Rate limit retry
MAX_RETRIES = 3
RETRY_BASE_WAIT = 5  # seconds

# ─── RAG Settings ────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
RAG_TOP_K = 3

# ─── Evaluator Weights ──────────────────────────────────────────────────────
# Must sum to 1.0
EVAL_WEIGHTS = {
    "intent": 0.25,
    "relevance": 0.25,
    "tone": 0.15,
    "completeness": 0.15,
    "fluency": 0.10,
    "similarity": 0.10,
}

# Grade thresholds
GRADE_THRESHOLDS = {
    "A": 90,
    "B": 80,
    "C": 70,
    "D": 60,
    "F": 0,
}

# ─── Dataset Categories ─────────────────────────────────────────────────────
CATEGORIES = [
    "customer_support",
    "meeting",
    "project_update",
    "complaint",
    "sales",
    "internal",
    "follow_up",
]

CATEGORY_ABBREVS = {
    "customer_support": "cs",
    "meeting": "mt",
    "project_update": "pu",
    "complaint": "ch",
    "sales": "sl",
    "internal": "it",
    "follow_up": "fu",
}
