# AI Email Suggested-Response System — Implementation Plan

## Problem Summary

Build a terminal-based Python app that takes an incoming email + user intent, generates a suggested reply using Groq's free LLM tier, evaluates the reply with 6 explainable metrics (all LLM-as-judge), and supports retry with feedback. Users can also grow the dataset with a `/take-example` command.

**Confirmed decisions:**
- **LLM Provider**: Groq (free tier, `llama-3.3-70b-versatile`)
- **Project tooling**: `uv` for init & dependency management
- **Retrieval**: RAG with sentence-transformers + FAISS
- **Evaluation**: 100% LLM-as-judge (6 metrics, no embedding-based eval)
- **Interface**: Terminal-based interactive app

---

## Architecture Overview

```mermaid
flowchart TD
    START["python -m src.main"] --> INIT["Load Config\nInit LLM Client\nLoad Dataset\nBuild/Load FAISS Index"]
    INIT --> WELCOME["Print Welcome Banner"]
    WELCOME --> INPUT{"User Input"}
    
    INPUT -->|"Email text"| PARSE["Parse Email\n(subject + body)"]
    INPUT -->|"/take-example"| TAKE["Collect Example Flow"]
    INPUT -->|"/eval"| BATCH["Batch Evaluation"]
    INPUT -->|"/quit"| EXIT["Exit"]
    
    TAKE --> SAVE["Append to dataset.json\nRebuild FAISS Index"]
    SAVE --> WELCOME
    
    PARSE --> INTENT["Prompt: What reply do you want?"]
    INTENT --> RETRIEVE["RAG Retriever\nEmbed query -> FAISS search\nReturn top-3 similar emails"]
    RETRIEVE --> PROMPT["Build Few-Shot Prompt\n(system + 3 examples + query)"]
    PROMPT --> LLM["Groq API Call\nllama-3.3-70b-versatile\ntemperature=0.7"]
    LLM --> DISPLAY["Display Generated Reply\n(rich Panel)"]
    DISPLAY --> EVAL_LLM["Evaluator: LLM-as-Judge\nSingle API call -> 6 metrics\nJSON structured output"]
    EVAL_LLM --> REPORT["Display Evaluation Report\n(rich Table)"]
    REPORT --> DECISION{"[Enter] Accept\n[R] Retry\n[Q] Quit"}
    
    DECISION -->|"Enter"| WELCOME
    DECISION -->|"R"| FEEDBACK["Prompt: What to improve?"]
    FEEDBACK --> PROMPT_V2["Rebuild Prompt\n+ previous reply\n+ feedback"]
    PROMPT_V2 --> LLM
    DECISION -->|"Q"| EXIT
```

---

## Project Structure

```
hiver/
├── pyproject.toml               # uv project config + dependencies
├── README.md                    # Full writeup (approach, tradeoffs, how to run)
├── .env.example                 # GROQ_API_KEY=gsk_your_key_here
├── .env                         # Actual API key (gitignored)
├── .gitignore
├── .python-version              # Created by uv (e.g., 3.12)
│
├── data/
│   ├── dataset.json             # The email-reply pairs (seed + user-added)
│   ├── generate_dataset.py      # Script that creates the synthetic seed dataset
│   └── .faiss_cache/            # Cached FAISS index + metadata (gitignored)
│       ├── index.faiss
│       └── index_meta.json      # Dataset hash, model name, timestamp
│
├── src/
│   ├── __init__.py
│   ├── main.py                  # Entry point — terminal app event loop
│   ├── config.py                # All constants, model names, paths, weights
│   ├── llm.py                   # Groq API client with retry/rate-limit handling
│   ├── retriever.py             # RAG: embedding, FAISS indexing, similarity search
│   ├── generator.py             # Prompt construction + LLM call for reply generation
│   └── evaluator.py             # 6-metric LLM-as-judge evaluation system
│
├── evaluation/
│   ├── __init__.py
│   └── run_eval.py              # Batch evaluation script with ablation testing
│
└── results/                     # Auto-generated output directory
    └── eval_report.json         # Batch evaluation results
```

---

## UV Project Setup

### Initialization

```bash
cd /home/mayank/hiver
uv init .
```

### Dependencies

```bash
uv add groq                      # Groq API client
uv add sentence-transformers     # Local embeddings (all-MiniLM-L6-v2) for RAG
uv add faiss-cpu                 # Vector similarity search for RAG
uv add python-dotenv             # Load .env for API keys
uv add rich                      # Beautiful terminal output
uv add numpy                     # Array ops for embeddings (pulled by sentence-transformers too)
```

### Dev Dependencies

```bash
uv add --dev ruff                # Linting (optional, good for challenge polish)
```

### Full Dependency Table

| Package | Version | Purpose | Why This One |
|---------|---------|---------|--------------|
| `groq` | `>=0.28` | LLM API client | Official Groq SDK, handles auth + streaming |
| `sentence-transformers` | `>=3.0` | Embed emails for RAG retrieval | `all-MiniLM-L6-v2`: 384-dim, fast, ~80MB, best quality-to-size ratio |
| `faiss-cpu` | `>=1.8` | Vector index for similarity search | Industry standard, brute-force is instant at 100-500 items |
| `python-dotenv` | `>=1.0` | Load `GROQ_API_KEY` from `.env` | Simple, standard, no config boilerplate |
| `rich` | `>=13.0` | Terminal panels, tables, spinners, colors | Zero-config beautiful CLI; makes the demo impressive |
| `numpy` | `>=1.24` | Array operations for embedding vectors | Required by sentence-transformers and FAISS anyway |

---

## Component 1: Dataset (`data/`)

### Schema

Every entry in `dataset.json` follows this structure:

```json
{
  "id": "cs_001",
  "category": "customer_support",
  "incoming_email": {
    "from": "jane.doe@customer.com",
    "to": "support@ourcompany.com",
    "subject": "Order #4521 — still not delivered",
    "body": "Hi,\n\nI placed order #4521 ten days ago and it still hasn't arrived. The tracking page hasn't updated since last Tuesday. Can someone please look into this?\n\nThanks,\nJane"
  },
  "intent": "apologize for delay, provide tracking update, offer resolution",
  "reply": {
    "subject": "Re: Order #4521 — still not delivered",
    "body": "Hi Jane,\n\nI sincerely apologize for the delay with your order. I've looked into it and can see the package was held at our distribution center due to a processing backlog.\n\nIt's now been dispatched and you should receive it within 2-3 business days. Your updated tracking number is: TB-88291-XX.\n\nIf it doesn't arrive by Friday, please reply to this email and I'll personally arrange a replacement or full refund — whichever you prefer.\n\nSorry again for the inconvenience.\n\nBest,\nSupport Team"
  },
  "metadata": {
    "tone": "empathetic_professional",
    "urgency": "high",
    "source": "hand_authored"
  }
}
```

### Dataset Composition

| Category | Abbrev | Hand-Authored Seeds | LLM Variations | Total |
|----------|--------|-------------------|----------------|-------|
| Customer Support | `cs` | 3 | 12 | 15 |
| Meeting Scheduling | `mt` | 3 | 12 | 15 |
| Project Updates | `pu` | 2 | 12 | 14 |
| Complaint Handling | `ch` | 3 | 12 | 15 |
| Sales / Outreach | `sl` | 2 | 12 | 14 |
| Internal Team Comms | `it` | 2 | 11 | 13 |
| Follow-ups | `fu` | 2 | 12 | 14 |
| **Total** | | **17** | **83** | **~100** |

### `generate_dataset.py` — How It Works

```
Step 1: Define 17 hand-authored seed pairs as Python dicts
        (written directly in the script — full control, no external data)

Step 2: For each seed, call Groq LLM with this prompt:
        "Given this email-reply example, generate 5 variations.
         Vary the: sender name, company, specific details, 
         tone (slightly), length, and scenario specifics.
         Keep the same category and general pattern.
         Return as JSON array."

Step 3: Assign IDs (category_abbrev + incrementing number)

Step 4: Write all entries to data/dataset.json

Step 5: Print summary (count per category)
```

**Idempotency**: Seeds are deterministic. LLM variations use `temperature=0.8` so re-runs produce slightly different variations, but the seeds are always the same.

---

## Component 2: RAG Retriever (`src/retriever.py`) — Detailed Design

### Why RAG For Emails (Not Traditional Document RAG)

**Key insight**: Email RAG is fundamentally different from document RAG. Documents are long so you chunk them into passages. Emails are short (50-500 words) so **each email IS a chunk**. No splitting needed.

### Chunking Strategy

**There is no chunking.** Each dataset entry is treated as one atomic unit.

The **embedding unit** for each entry is:

```python
text_to_embed = f"{entry['incoming_email']['subject']} {entry['incoming_email']['body']}"
```

We embed only the **incoming email** (not the reply), because at query time we're searching for *similar incoming emails* to find relevant reply patterns.

**Why not embed the reply too?**
- At query time, we only have the incoming email — we don't have a reply yet
- Embedding the reply would pollute the search (we'd match on reply style, not email similarity)
- The reply is what we *retrieve*, not what we *search by*

### Embedding Model

| Property | Value |
|----------|-------|
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Dimensions | 384 |
| Max Sequence Length | 256 tokens (~200 words) |
| Size on Disk | ~80MB (downloaded once, cached) |
| Speed | ~1ms per embedding on CPU |
| Similarity Metric | Cosine similarity |

**Why this model**: Best quality-to-size ratio for short texts. Emails rarely exceed 200 words. Larger models (e.g., `all-mpnet-base-v2`, 768-dim) offer marginal improvement for 2x the compute.

### FAISS Index Design

```python
import faiss
import numpy as np

# Normalize embeddings for cosine similarity via inner product
embeddings = model.encode(texts, normalize_embeddings=True)  # shape: (N, 384)

# IndexFlatIP = brute-force inner product (= cosine sim when normalized)
index = faiss.IndexFlatIP(384)
index.add(embeddings.astype(np.float32))
```

**Why `IndexFlatIP` (brute-force)?**
- At 100-500 emails, brute-force search takes <1ms
- Approximate methods (IVF, HNSW) add complexity for zero performance gain at this scale
- No training step required

**Why not `IndexFlatL2` (Euclidean)?**
- Cosine similarity is better for text — it measures direction, not magnitude
- "Order not delivered" and "My order hasn't arrived" are close in direction but may differ in magnitude

### Retrieval Flow (Step by Step)

```
User pastes email:
  "Hi, I ordered a laptop 2 weeks ago and it hasn't shipped yet..."

Step 1: Concatenate subject + body into query string
        query = "Order not shipped Hi, I ordered a laptop 2 weeks ago..."

Step 2: Encode query with sentence-transformers
        query_vector = model.encode(query, normalize_embeddings=True)
        # Shape: (1, 384)

Step 3: Search FAISS index
        scores, indices = index.search(query_vector, k=3)
        # scores: [[0.87, 0.82, 0.71]]  (cosine similarities)
        # indices: [[4, 12, 7]]          (dataset positions)

Step 4: Look up full dataset entries at those indices
        results = [
            { ...dataset[4],  "similarity": 0.87 },  # "Order #4521 not delivered"
            { ...dataset[12], "similarity": 0.82 },  # "Package stuck in transit"
            { ...dataset[7],  "similarity": 0.71 },  # "Refund for late delivery"
        ]

Step 5: Return results to generator
```

### Index Caching

To avoid re-embedding on every startup:

```
data/.faiss_cache/
├── index.faiss           # Serialized FAISS index
└── index_meta.json       # { "dataset_hash": "abc123", "model": "all-MiniLM-L6-v2", 
                          #   "num_entries": 100, "created_at": "2025-..." }
```

**Cache invalidation**: On startup, compute SHA256 hash of `dataset.json`. If it matches `index_meta.json`, load cached index. Otherwise, rebuild. This means `/take-example` triggers a rebuild on next startup (or immediately inline).

### Full Class Design

```python
class EmailRetriever:
    def __init__(self, dataset_path: str, cache_dir: str = "data/.faiss_cache"):
        self.dataset = self._load_dataset(dataset_path)
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = None
        self.cache_dir = cache_dir
        self._init_index()
    
    def _load_dataset(self, path: str) -> list[dict]:
        """Load dataset.json, return list of entries."""
    
    def _compute_dataset_hash(self) -> str:
        """SHA256 of dataset.json for cache invalidation."""
    
    def _init_index(self):
        """Load cached index or build fresh one."""
        if self._cache_is_valid():
            self.index = faiss.read_index(f"{self.cache_dir}/index.faiss")
        else:
            self._build_index()
    
    def _build_index(self):
        """Embed all incoming emails, build FAISS index, save to cache."""
        texts = [
            f"{e['incoming_email']['subject']} {e['incoming_email']['body']}"
            for e in self.dataset
        ]
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings.astype(np.float32))
        faiss.write_index(self.index, f"{self.cache_dir}/index.faiss")
        self._save_meta()
    
    def retrieve(self, email_subject: str, email_body: str, top_k: int = 3) -> list[dict]:
        """Find top-k most similar past emails with their replies."""
        query = f"{email_subject} {email_body}"
        query_vec = self.model.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(query_vec.astype(np.float32), top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            entry = self.dataset[idx].copy()
            entry["similarity"] = float(score)
            results.append(entry)
        return results
    
    def add_example(self, entry: dict, dataset_path: str):
        """Add a new example to dataset and rebuild index."""
        self.dataset.append(entry)
        self._save_dataset(dataset_path)
        self._build_index()  # Rebuild (instant at this scale)
```

---

## Component 3: LLM Client (`src/llm.py`)

### Groq Configuration

| Setting | Value | Rationale |
|---------|-------|-----------|
| Model | `llama-3.3-70b-versatile` | Best quality on Groq free tier |
| API Base | `https://api.groq.com/openai/v1` | Default Groq endpoint |
| Rate Limit | 30 RPM / 15,000 TPM (free tier) | Need to handle with backoff |
| Max Tokens (generation) | 1024 | Emails rarely exceed 300 words |
| Max Tokens (evaluation) | 2048 | JSON output needs more space |
| Temperature (generation) | 0.7 | Creative but coherent |
| Temperature (evaluation) | 0.1 | Consistent, deterministic scoring |

### Implementation

```python
import time
from groq import Groq, RateLimitError

class LLMClient:
    def __init__(self):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = "llama-3.3-70b-versatile"
    
    def chat(self, system_prompt: str, user_prompt: str,
             temperature: float = 0.7, max_tokens: int = 1024) -> str:
        """Call Groq API with exponential backoff on rate limits."""
        for attempt in range(3):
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
                wait = 2 ** attempt * 5  # 5s, 10s, 20s
                time.sleep(wait)
        raise Exception("Groq rate limit exceeded after 3 retries")
    
    def chat_json(self, system_prompt: str, user_prompt: str,
                  temperature: float = 0.1, max_tokens: int = 2048) -> dict:
        """Call LLM and parse JSON response. Used by evaluator."""
        raw = self.chat(system_prompt, user_prompt, temperature, max_tokens)
        # Strip markdown code fences if present
        # Parse JSON
        # Validate expected keys
        return parsed
```

**Why two methods?**
- `chat()` -> for generation (returns raw text reply)
- `chat_json()` -> for evaluation (returns parsed JSON with scores)

---

## Component 4: Response Generator (`src/generator.py`)

### Prompt Construction

Two modes: **initial generation** and **retry with feedback**.

#### Mode 1: Initial Generation

```python
SYSTEM_PROMPT = """You are a professional email assistant. Your job is to write 
email replies that are appropriate, complete, and match the desired intent.

You will be given:
1. Similar past email exchanges to learn tone and style from
2. A new incoming email to reply to
3. The user's desired intent for the reply

Write ONLY the reply email body. Do not include meta-commentary, subject lines, 
or placeholder text like [Your Name] or [Company]."""

USER_PROMPT_TEMPLATE = """Here are similar past email exchanges to learn from:

{examples_block}

---

Now write a reply for this new email:

FROM: {from_addr}
SUBJECT: {subject}
BODY:
{body}

DESIRED INTENT: {intent}

Write the reply:"""
```

Where `{examples_block}` is built as:

```
--- Example 1 (similarity: 0.87) ---
INCOMING EMAIL:
From: jane@customer.com
Subject: Order #4521 not delivered
Body: Hi, I placed an order 10 days ago...

INTENT: apologize and provide tracking update

REPLY SENT:
Hi Jane, I sincerely apologize for the delay...

--- Example 2 (similarity: 0.82) ---
[...]

--- Example 3 (similarity: 0.71) ---
[...]
```

#### Mode 2: Retry With Feedback

```python
RETRY_ADDITION = """

--- REVISION REQUESTED ---

Your previous reply was:
{previous_reply}

The user's feedback:
"{feedback}"

Write an improved version that addresses the feedback while keeping the 
parts that were already good. Write ONLY the revised reply:"""
```

This gets appended to the user prompt, so the LLM sees: examples + original email + previous attempt + feedback.

### Class Design

```python
class ResponseGenerator:
    def __init__(self, llm_client: LLMClient, retriever: EmailRetriever):
        self.llm = llm_client
        self.retriever = retriever
    
    def generate(self, email: dict, intent: str,
                 feedback: str = None, previous_reply: str = None) -> tuple[str, list[dict]]:
        """
        Generate a reply. Returns (reply_text, retrieved_examples).
        
        On first call: retrieves examples, builds prompt, calls LLM.
        On retry: reuses examples, adds feedback to prompt.
        """
        # Step 1: Retrieve (only on first call, reuse on retry)
        examples = self.retriever.retrieve(
            email["subject"], email["body"], top_k=3
        )
        
        # Step 2: Build prompt
        examples_block = self._format_examples(examples)
        user_prompt = USER_PROMPT_TEMPLATE.format(
            examples_block=examples_block,
            from_addr=email.get("from", "sender"),
            subject=email["subject"],
            body=email["body"],
            intent=intent,
        )
        
        # Step 3: Add feedback if retry
        if feedback and previous_reply:
            user_prompt += RETRY_ADDITION.format(
                previous_reply=previous_reply,
                feedback=feedback,
            )
        
        # Step 4: Call LLM
        reply = self.llm.chat(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.7,
            max_tokens=1024,
        )
        
        return reply.strip(), examples
```

---

## Component 5: Evaluator (`src/evaluator.py`) — Core

### Philosophy

"Accurate" for a suggested email reply means:

| Dimension | Question | Why It Matters |
|-----------|----------|----------------|
| Intent Fulfillment | Did it do what the user asked? | A beautifully written reply that ignores the user's intent is useless |
| Relevance | Does it address the incoming email? | Must respond to what was actually asked |
| Tone | Is the tone appropriate for context? | A joke in a complaint reply = disaster |
| Completeness | Does it cover all points raised? | Partial replies frustrate recipients |
| Fluency | Is it well-written and professional? | Table stakes for business email |
| Semantic Similarity | Is it in the same ballpark as the reference reply? | Sanity check against known-good replies |

### All 6 Metrics — LLM-as-Judge

| # | Metric | Scale | Weight | Computation |
|---|--------|-------|--------|-------------|
| 1 | Intent Fulfillment | Yes/No (mapped to 0 or 5) | 0.25 | LLM judges if the reply achieves the stated intent |
| 2 | Relevance | 1-5 | 0.25 | LLM judges if the reply addresses the incoming email |
| 3 | Tone Appropriateness | 1-5 | 0.15 | LLM judges if the tone fits the context |
| 4 | Completeness | 1-5 | 0.15 | LLM extracts key points from email, checks coverage |
| 5 | Fluency & Professionalism | 1-5 | 0.10 | LLM judges grammar, clarity, professionalism |
| 6 | Semantic Similarity | 1-5 | 0.10 | LLM judges how similar the generated reply is to the reference in meaning |

**Overall Score** = `(sum of weight_i * score_i / 5) * 100` -> 0-100 scale

**Grade mapping**:
- 90-100: A
- 80-89: B
- 70-79: C
- 60-69: D
- Below 60: F

### Evaluation Prompt

```python
EVAL_SYSTEM_PROMPT = """You are an expert email quality evaluator. You evaluate 
generated email replies on 6 specific criteria. You are strict but fair.

You MUST respond in valid JSON only. No other text."""

EVAL_USER_PROMPT = """Evaluate this generated email reply:

INCOMING EMAIL:
From: {from_addr}
Subject: {subject}
Body: {body}

USER'S DESIRED INTENT: {intent}

GENERATED REPLY:
{generated_reply}

REFERENCE REPLY (a known-good reply for comparison — not the only correct answer):
{reference_reply}

Score the generated reply on these 6 criteria. Respond in this exact JSON format:

{{
  "intent_fulfillment": {{
    "fulfilled": true or false,
    "explanation": "1-2 sentence explanation"
  }},
  "relevance": {{
    "score": 1-5,
    "explanation": "1-2 sentence explanation"
  }},
  "tone_appropriateness": {{
    "score": 1-5,
    "explanation": "1-2 sentence explanation"
  }},
  "completeness": {{
    "key_points_in_email": ["point1", "point2"],
    "points_addressed": ["point1"],
    "score": 1-5,
    "explanation": "1-2 sentence explanation"
  }},
  "fluency_professionalism": {{
    "score": 1-5,
    "explanation": "1-2 sentence explanation"
  }},
  "semantic_similarity": {{
    "score": 1-5,
    "explanation": "How close is the generated reply to the reference in meaning, structure, and coverage?"
  }}
}}"""
```

**Why `temperature=0.1` for evaluation?** We want consistent, reproducible scores. High temperature would make the same reply score differently each time.

### Why LLM-as-Judge Works Here (And How We Validate It)

**Potential bias**: The LLM evaluating its own output could be lenient. We mitigate this with:
1. **Different persona**: Generator prompt = "write a reply", Evaluator prompt = "be strict but fair"
2. **Explanations required**: Forces the LLM to reason, not just output a number
3. **Ablation testing**: We generate intentionally bad replies and verify they score low (in `run_eval.py`)
4. **Score distribution check**: If all scores cluster at 85-90, the metric isn't discriminating
5. **Reference comparison**: The evaluator sees the reference reply as a quality anchor

**Why not BLEU/ROUGE?** These metrics measure n-gram overlap with a reference text. For email replies, two completely different wordings can both be perfect. "I apologize for the inconvenience" vs. "Sorry about that" should score equally, but BLEU would penalize the shorter one. BLEU/ROUGE are **wrong for open-ended generation tasks**.

### Evaluator Class

```python
@dataclass
class EvalResult:
    # Per-metric scores
    intent_fulfilled: bool
    intent_explanation: str
    relevance_score: float          # 1-5
    relevance_explanation: str
    tone_score: float               # 1-5
    tone_explanation: str
    completeness_score: float       # 1-5
    completeness_key_points: list[str]
    completeness_addressed: list[str]
    completeness_explanation: str
    fluency_score: float            # 1-5
    fluency_explanation: str
    similarity_score: float         # 1-5
    similarity_explanation: str
    # Aggregate
    overall_score: float            # 0-100
    grade: str                      # A/B/C/D/F


class Evaluator:
    WEIGHTS = {
        "intent": 0.25,
        "relevance": 0.25,
        "tone": 0.15,
        "completeness": 0.15,
        "fluency": 0.10,
        "similarity": 0.10,
    }
    
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
    
    def evaluate(self, incoming_email: dict, intent: str,
                 generated_reply: str, reference_reply: str = None) -> EvalResult:
        """Run all 6 metrics via a single LLM call. Returns EvalResult."""
        
        # 1. Build evaluation prompt
        prompt = EVAL_USER_PROMPT.format(...)
        
        # 2. Call LLM with low temperature
        raw = self.llm.chat_json(EVAL_SYSTEM_PROMPT, prompt, temperature=0.1)
        
        # 3. Parse scores
        intent_score = 5.0 if raw["intent_fulfillment"]["fulfilled"] else 0.0
        
        # 4. Compute weighted overall score
        weighted = (
            self.WEIGHTS["intent"] * (intent_score / 5) +
            self.WEIGHTS["relevance"] * (raw["relevance"]["score"] / 5) +
            self.WEIGHTS["tone"] * (raw["tone_appropriateness"]["score"] / 5) +
            self.WEIGHTS["completeness"] * (raw["completeness"]["score"] / 5) +
            self.WEIGHTS["fluency"] * (raw["fluency_professionalism"]["score"] / 5) +
            self.WEIGHTS["similarity"] * (raw["semantic_similarity"]["score"] / 5)
        )
        overall = round(weighted * 100, 1)
        
        # 5. Assign grade
        grade = self._score_to_grade(overall)
        
        return EvalResult(...)
    
    def format_report(self, result: EvalResult) -> str:
        """Format as a rich Panel/Table for terminal display."""
```

---

## Component 6: Terminal App (`src/main.py`)

### State Machine

```
                    ┌──────────────────┐
                    │   WELCOME STATE  │
                    │  Print banner    │
                    │  Show commands   │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
             ┌──────│  WAITING_INPUT   │◄──────────────────┐
             │      │  Read user input │                   │
             │      └────────┬─────────┘                   │
             │               │                             │
    ┌────────▼───┐   ┌───────▼────────┐   ┌──────────┐    │
    │ /take-     │   │ Email pasted   │   │ /eval    │    │
    │ example    │   │                │   │          │    │
    └────────┬───┘   └───────┬────────┘   └────┬─────┘    │
             │               │                  │          │
    ┌────────▼───┐   ┌───────▼────────┐   ┌────▼─────┐    │
    │ Collect    │   │ READ_INTENT    │   │ Run batch│    │
    │ email+reply│   │ "What reply?"  │   │ eval     │    │
    │ +metadata  │   └───────┬────────┘   └────┬─────┘    │
    └────────┬───┘           │                  │          │
             │       ┌───────▼────────┐         │          │
    ┌────────▼───┐   │ GENERATING     │         │          │
    │ Save to    │   │ Retrieve + LLM │         │          │
    │ dataset    │   └───────┬────────┘         │          │
    │ Rebuild    │           │                  │          │
    │ index      │   ┌───────▼────────┐         │          │
    └────────┬───┘   │ EVALUATING     │         │          │
             │       │ LLM-as-judge   │         │          │
             │       └───────┬────────┘         │          │
             │               │                  │          │
             │       ┌───────▼────────┐         │          │
             │       │ SHOW_RESULT    │         │          │
             │       │ Reply + Scores │         │          │
             │       └───────┬────────┘         │          │
             │               │                  │          │
             │       ┌───────▼────────┐         │          │
             │       │ USER_DECISION  │         │          │
             │       │ Enter/R/Q      │         │          │
             │       └──┬─────┬───┬───┘         │          │
             │          │     │   │              │          │
             │   Accept │  R  │   │ Quit         │          │
             │          │     │   │              │          │
             │          │  ┌──▼──────────┐       │          │
             │          │  │ FEEDBACK    │       │          │
             │          │  │ "What to    │       │          │
             │          │  │  improve?"  │       │          │
             │          │  └──┬──────────┘       │          │
             │          │     │                  │          │
             │          │     │ (loops back to   │          │
             │          │     │  GENERATING)     │          │
             │          │     │                  │          │
             └──────────┴─────┴──────────────────┴──────────┘
```

### Terminal UX (using `rich`)

```
╭──────────────────────────────────────────────────────────╮
│                                                          │
│   AI Email Response Assistant                            │
│   ─────────────────────────────────                      │
│   Powered by Llama 3.3 70B via Groq                      │
│                                                          │
│   Commands:                                              │
│     Paste an email to get a suggested reply               │
│     /take-example  — Add an email-reply pair             │
│     /eval          — Run batch evaluation                │
│     /quit          — Exit                                │
│                                                          │
╰──────────────────────────────────────────────────────────╯

Paste the incoming email (press Enter twice to finish):
│ Hi team, just wanted to check in on the Q3 roadmap.
│ Are we still on track for the August milestone?
│ Let me know if anything has shifted.
│ - Sarah
│

What kind of reply do you want?
> confirm we're on track, mention one risk about the auth module

Finding similar past emails...
  ├─ Match 1: "Q2 roadmap status request" (similarity: 0.84)
  ├─ Match 2: "Sprint progress check-in" (similarity: 0.79)
  └─ Match 3: "Milestone delay notification" (similarity: 0.71)

Generating reply...

╭─── Generated Reply ─────────────────────────────────────╮
│                                                          │
│  Hi Sarah,                                               │
│                                                          │
│  Thanks for checking in. We're on track for the          │
│  August milestone — most workstreams are progressing      │
│  as planned.                                             │
│                                                          │
│  One area to flag: the auth module integration is        │
│  running about a week behind due to some API changes     │
│  from the identity provider. The team is working on      │
│  it and we expect to recover by end of next week.        │
│                                                          │
│  Happy to set up a quick sync if you'd like more         │
│  detail.                                                 │
│                                                          │
│  Best regards                                            │
│                                                          │
╰──────────────────────────────────────────────────────────╯

Evaluating response quality...

╭─── Evaluation Report ───────────────────────────────────╮
│                                                          │
│  Overall Score: 88/100  |  Grade: A                      │
│                                                          │
│  Intent Fulfillment (x0.25)    : YES                     │
│     "Confirms on-track status and flags auth             │
│      module risk as requested"                           │
│                                                          │
│  Relevance (x0.25)             : 5/5                     │
│     "Directly addresses Q3 roadmap and August            │
│      milestone questions"                                │
│                                                          │
│  Tone (x0.15)                  : 5/5                     │
│     "Professional, reassuring, concise"                  │
│                                                          │
│  Completeness (x0.15)          : 4/5                     │
│     Points: [roadmap status Y] [milestone Y]             │
│     [risk Y] [other workstreams N]                       │
│                                                          │
│  Fluency (x0.10)               : 5/5                     │
│     "Clear, well-structured, no issues"                  │
│                                                          │
│  Semantic Similarity (x0.10)   : 4/5                     │
│     "Similar structure and coverage to reference,        │
│      slightly different wording"                         │
│                                                          │
╰──────────────────────────────────────────────────────────╯

  [Enter] Accept    [R] Retry with feedback    [Q] Quit

> r

What should be improved?
> make it shorter, drop the sign-off, more casual

Regenerating with feedback...
[... cycle repeats with new reply + fresh evaluation ...]
```

### `/take-example` Flow

```
> /take-example

╭─── Add Email-Reply Example ─────────────────────────────╮
│  This teaches the system your email style.               │
╰──────────────────────────────────────────────────────────╯

Paste the INCOMING email you received (Enter twice to finish):
│ Hey, are we still meeting Friday at 3pm?
│

Paste the REPLY you sent (Enter twice to finish):
│ Hi! Yes, Friday 3pm works. I'll send a calendar invite.
│ See you then!
│

What was your intent for that reply?
> confirm meeting and offer to send invite

Category:
  1. customer_support     2. meeting
  3. project_update       4. complaint
  5. sales                6. internal
  7. follow_up
> 2

Example added! (Dataset: 101 entries)
RAG index rebuilt.
```

---

## Component 7: Batch Evaluation (`evaluation/run_eval.py`)

### What It Does

1. Loads full dataset
2. Samples N entries (default: 20, configurable via `--samples`)
3. For each: generates a reply -> evaluates it -> records scores
4. Runs 5 **ablation tests** (intentionally bad replies)
5. Produces summary statistics + saves full report

### Ablation Tests

These prove the metrics actually work (bad replies should score badly):

| Test | What We Generate | Expected Score |
|------|-----------------|----------------|
| Off-topic | Reply about the weather to a support email | < 30 (F) |
| Wrong tone | Rude reply to a polite inquiry | < 40 (D/F) |
| Incomplete | Reply that only says "Got it, thanks" to a 5-point email | < 50 (D) |
| Generic | "Thank you for your email. We will get back to you." | < 60 (D) |
| Copy-paste incoming | Just echo the incoming email back | < 40 (D/F) |

### Output Format

```
$ python -m evaluation.run_eval --samples 20

Batch Evaluation Report
  Samples: 20  |  Model: llama-3.3-70b-versatile

┌────┬─────────┬──────────────────────────┬───────┬───────┐
│  # │ ID      │ Category                 │ Score │ Grade │
├────┼─────────┼──────────────────────────┼───────┼───────┤
│  1 │ cs_003  │ customer_support         │  85   │   A   │
│  2 │ mt_001  │ meeting                  │  91   │   A   │
│  3 │ ch_007  │ complaint                │  78   │   B   │
│ .. │ ...     │ ...                      │  ...  │  ...  │
│ 20 │ fu_004  │ follow_up                │  82   │   B   │
└────┴─────────┴──────────────────────────┴───────┴───────┘

OVERALL SYSTEM METRICS:
  Mean:    82.4 / 100
  Median:  84.0
  Std Dev: 8.3
  Min:     65  |  Max: 95

Score Distribution:
  90-100 ############ 6
  80-89  ################ 8
  70-79  ######## 4
  60-69  #### 2
  < 60   0

Ablation Tests:
  Off-topic reply   : 22/100 (F) -- Low as expected
  Wrong tone        : 38/100 (F) -- Low as expected
  Incomplete reply  : 45/100 (D) -- Low as expected
  Generic reply     : 51/100 (D) -- Low as expected
  Echo-back         : 31/100 (F) -- Low as expected

  VALIDATED: Bad replies score 37.4 avg vs 82.4 avg
  Difference: 45.0 points (statistically significant)

Full report saved to: results/eval_report.json
```

### `eval_report.json` Structure

```json
{
  "run_metadata": {
    "timestamp": "2025-...",
    "model": "llama-3.3-70b-versatile",
    "num_samples": 20,
    "dataset_size": 100
  },
  "per_response_scores": [
    {
      "id": "cs_003",
      "category": "customer_support",
      "overall_score": 85,
      "grade": "A",
      "metrics": { "..." : "..." },
      "generated_reply": "...",
      "reference_reply": "..."
    }
  ],
  "aggregate": {
    "mean": 82.4,
    "median": 84.0,
    "std_dev": 8.3,
    "min": 65,
    "max": 95,
    "distribution": { "90-100": 6, "80-89": 8 }
  },
  "ablation": {
    "off_topic": { "score": 22, "grade": "F" }
  },
  "validation": {
    "good_avg": 82.4,
    "bad_avg": 37.4,
    "difference": 45.0,
    "discriminates": true
  }
}
```

---

## Key Design Decisions & Tradeoffs Summary

| Decision | Chosen | Alternative | Why |
|----------|--------|-------------|-----|
| Dataset | Hand-authored seeds + LLM augmentation | Public corpus | Control over quality, clean pairs, honest about source |
| Retrieval | Dense (sentence-transformers + FAISS) | TF-IDF / BM25 | Better semantic matching for ~80MB cost |
| Chunking | No chunking (each email = one unit) | Split emails into paragraphs | Emails are short; splitting destroys context |
| Generation | Few-shot with retrieved examples | Fine-tuning / zero-shot | Best quality-to-cost ratio on free tier |
| Evaluation | 100% LLM-as-judge (6 metrics) | BLEU/ROUGE / embedding similarity | BLEU/ROUGE wrong for this task; unified LLM judge is simpler + explainable |
| Validation | Ablation tests + score distribution | Manual review only | Proves metrics discriminate, not just produce numbers |
| Terminal UI | `rich` library | Plain print / curses | Beautiful without complexity |
| Retry mechanism | Feedback-augmented re-prompting | Start from scratch | Preserves good parts, focuses improvement |
| Dataset growth | `/take-example` command | Static dataset only | System learns from user's own patterns |

---

## Implementation Order

| Step | Files | What | Dependencies |
|------|-------|------|--------------|
| 1 | `uv init`, `pyproject.toml`, `.env.example`, `.gitignore` | Project scaffold | None |
| 2 | `src/config.py` | Constants, paths, model names, eval weights | None |
| 3 | `src/llm.py` | Groq client with retry logic | `groq`, `python-dotenv` |
| 4 | `data/generate_dataset.py` -> `data/dataset.json` | Create seed dataset | `src/llm.py` |
| 5 | `src/retriever.py` | RAG: embeddings + FAISS index + search | `sentence-transformers`, `faiss-cpu` |
| 6 | `src/generator.py` | Prompt builder + LLM generation | `src/llm.py`, `src/retriever.py` |
| 7 | `src/evaluator.py` | 6-metric LLM-as-judge system | `src/llm.py` |
| 8 | `src/main.py` | Terminal app loop (all flows) | All `src/` modules |
| 9 | `evaluation/run_eval.py` | Batch eval + ablation testing | All modules |
| 10 | `README.md` | Full writeup | After everything works |

---

## Verification Plan

### Automated (run in order)

```bash
# 1. Generate dataset
uv run python data/generate_dataset.py

# 2. Verify dataset
uv run python -c "import json; d=json.load(open('data/dataset.json')); print(f'{len(d)} entries')"

# 3. Test imports
uv run python -c "from src.llm import LLMClient; from src.retriever import EmailRetriever; from src.generator import ResponseGenerator; from src.evaluator import Evaluator; print('OK')"

# 4. Interactive test
uv run python -m src.main

# 5. Batch evaluation (the ultimate end-to-end test)
uv run python -m evaluation.run_eval --samples 10
```

### Manual
- Paste a real email -> verify the reply makes sense
- Check that retrieved examples are topically relevant
- Retry with feedback -> verify the reply actually improves
- Use `/take-example` -> verify the new example shows up in future retrievals
- Review ablation scores -> verify bad replies score low
- Spot-check 3 evaluation explanations for reasonableness
