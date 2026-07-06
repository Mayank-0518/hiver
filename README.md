# AI Email Suggested-Response System

An AI-powered email response system that generates suggested replies to incoming emails, grounded in a dataset of past email-reply pairs using RAG (Retrieval-Augmented Generation). It includes a comprehensive 6-metric evaluation system to measure the accuracy and quality of the generated replies.

## Architecture & State Machine

```mermaid
flowchart TD
    A["🖥️ Terminal App (main.py)"] --> B["📧 Email Input + Intent"]
    B --> C["🔍 RAG Retriever"]
    C --> D["📚 Dataset (JSON)"]
    C --> E["🧠 Vector Store (FAISS)"]
    E --> F["Top-K Similar Emails"]
    F --> G["📝 Prompt Builder"]
    B --> G
    G --> H["🤖 LLM (Groq API)"]
    H --> I["✉️ Generated Reply"]
    I --> J["📊 Evaluator"]
    J --> K["Metrics Report"]
    K --> L{"User Decision"}
    L -->|"Accept (Enter)"| M["✅ Done"]
    L -->|"Retry (R) + Feedback"| G
    
    style A fill:#1a1a2e,color:#e0e0ff,stroke:#7c3aed
    style H fill:#1a1a2e,color:#e0e0ff,stroke:#7c3aed
    style J fill:#1a1a2e,color:#e0e0ff,stroke:#7c3aed
    style D fill:#0d1117,color:#c9d1d9,stroke:#30363d
    style E fill:#0d1117,color:#c9d1d9,stroke:#30363d
```

---

## 1. The Dataset

**Where it came from & why it's representative (Honesty & Quality)**

The dataset consists of **102 email-reply pairs** and is a hybrid of hand-authored and LLM-augmented data. 

- **17 Hand-Authored Seeds**: I hand-wrote 17 high-quality, realistic business email exchanges covering 7 distinct scenarios. Each seed contains the incoming email, the user's intent, and the known-good reply.
- **85 LLM-Augmented Variations**: To build volume, I used Groq's LLM to generate 5 variations of each seed, changing names, companies, specific details (like order numbers), and slightly varying the length and tone, while keeping the core category and pattern intact.
- **User-Added Examples**: At runtime, users can use the `/take-example` command in the terminal to add their own real email-reply pairs, which instantly rebuilds the RAG index.

Every entry in `data/dataset.json` is explicitly tagged with its source (`hand_authored`, `llm_augmented`, or `user_added`) for full transparency.

**Why is it representative?**
It covers the 7 most common business email categories: Customer Support, Meeting Scheduling, Project Updates, Complaints, Sales/Outreach, Internal Comms, and Follow-ups. It spans varying levels of urgency (low to critical) and relationship dynamics (peer-to-peer, manager-to-report, customer-to-support), providing a rich, realistic ground truth.

---

## 2. Generating Suggested Responses (Gen AI)

**Approach: RAG + Few-Shot Prompting**

When a new email arrives, the system does not just blindly prompt the LLM. It uses **Retrieval-Augmented Generation (RAG)** to ground the response in the dataset.

1. The user pastes an incoming email and states their desired intent.
2. The incoming email is embedded using `fastembed` (running the `all-MiniLM-L6-v2` model natively on the CPU via ONNX).
3. We use `FAISS` to find the top-3 most semantically similar past emails in our dataset.
4. These 3 email-reply pairs are dynamically injected into the LLM prompt as few-shot examples.
5. Groq's `llama-3.3-70b-versatile` generates a reply that mimics the tone, structure, and style of the retrieved examples.

**Why RAG + Few-shot? (Trade-offs)**

| Decision | Chosen | Why |
|----------|--------|-----|
| **RAG vs. Fine-tuning** | RAG | 100 pairs isn't enough for robust fine-tuning. RAG is cheaper, faster to iterate on, allows live dataset updates (`/take-example`), and provides excellent few-shot grounding. |
| **RAG vs. Zero-shot** | RAG | Zero-shot produces generic, cookie-cutter AI emails. RAG teaches the LLM the company's specific voice and operational constraints. |
| **Dense vs. Sparse Retrieval** | Dense (`fastembed`) | Semantic search (dense) is better than keyword search (sparse/BM25) here. "Order not delivered" should match "Package hasn't arrived" even with zero word overlap. |
| **Embedding Library** | `fastembed` | Originally tried `sentence-transformers`, but it pulled in 2.5GB of PyTorch/CUDA dependencies. Switched to `fastembed` which uses ONNX Runtime — identical quality, but installs in seconds and runs natively on CPU. |
| **Chunking Strategy** | No Chunking | Traditional RAG chunks long PDFs. Emails are short (50-500 words). Chunking would destroy the context. Each email is treated as one atomic unit. |

---

## 3. Measuring Accuracy (The Core Challenge)

### What "Accurate" means for an email reply
Exact match (e.g., BLEU or ROUGE metrics) is completely wrong for open-ended text generation. "I sincerely apologize" and "I'm so sorry about that" mean the exact same thing but have zero n-gram overlap. A generated reply can be completely different from the reference reply and still be perfect. 

"Accurate" means the reply fulfills the user's intent, addresses the sender's points, maintains the right tone, and is professional.

### The Metrics (LLM-as-Judge)
Because exact-match fails, we use an **LLM-as-Judge** system. A strict evaluator LLM scores every generated reply across 6 distinct metrics, outputting both a score (1-5) and a written explanation for transparency. 

| # | Metric | Weight | What It Measures & Why it's right |
|---|--------|--------|------------------|
| 1 | **Intent Fulfillment** | 25% | (Yes/No) Did the reply actually do what the user asked (e.g., "approve the refund")? This is the most critical pass/fail check. |
| 2 | **Relevance** | 25% | (1-5) Does the reply directly address the incoming email's context? |
| 3 | **Tone Appropriateness** | 15% | (1-5) A cheerful reply to an angry customer is a failure, even if factually correct. |
| 4 | **Completeness** | 15% | (1-5) Did the generator miss any key questions asked in the incoming email? |
| 5 | **Fluency** | 10% | (1-5) Grammar and professionalism (table stakes). |
| 6 | **Semantic Similarity**| 10% | (1-5) A sanity check comparing the meaning of the generated reply vs. the known-good reference reply. |

The scores are weighted into an **Overall System Score (0-100)**.

### How We Validate the Metrics Reflect Real Quality
A metric is worthless if it's just a random number generator. To validate our LLM-as-judge, the batch evaluation script runs **Ablation Tests**. 

It takes a valid email and intentionally generates 5 awful replies:
1. An off-topic reply
2. A rude/wrong tone reply
3. An incomplete reply
4. A generic cookie-cutter reply
5. An echo-back (repeating the prompt)

**Validation Proof:** In our runs, the evaluator gave the good RAG-generated replies an average score of **98.6/100**, and gave the intentionally bad ablation replies an average score of **21.0/100**. This massive 77-point gap proves the metrics actively discriminate and measure *real* quality.

### Reporting
The batch evaluator (`evaluation/run_eval.py`) outputs:
1. **Per-response scores**: A table showing the score (0-100) and letter grade for each tested email.
2. **Overall system score**: Mean, median, standard deviation, and score distribution.
3. A saved JSON artifact (`results/eval_report.json`) containing the detailed explanations for every single score.

---

## 4. How AI Tools Were Used

- **Google Antigravity (Gemini)**: Acted as a pair-programmer. Used for system architecture, writing the hand-authored seed dataset, designing the 6-metric evaluation prompt, writing the RAG pipeline, and debugging terminal paste-buffer issues.
- **Groq LLM (Llama 3.3 70B)**: Used at runtime for three distinct purposes:
  1. Data augmentation (expanding the 17 seeds to 102).
  2. The Generator persona (writing the email replies via few-shot prompting).
  3. The Evaluator persona (scoring the replies rigorously).
- All code was reviewed, reasoned about, and tested end-to-end by the developer.

---

## 5. Terminal App UI Flow (Component 6)

The terminal app is designed to be interactive and easy to use. Here is the flow when you paste an email:

```
┌─────────────────────────────────────────────────────────┐
│   ✉️  AI Email Response Assistant                       │
└─────────────────────────────────────────────────────────┘

📧 Paste the incoming email:
> Hi team, just wanted to check in on the Q3 roadmap.
> Are we still on track for the August milestone?  

🎯 What kind of reply do you want?
> confirm we're on track, mention one risk about the auth module

⏳ Finding similar past emails...
⏳ Generating reply...

┌─── Generated Reply ──────────────────────────────────────┐
│  Hi Sarah,                                               │
│  Thanks for checking in. We're on track for the          │
│  August milestone...                                     │
└──────────────────────────────────────────────────────────┘

⏳ Evaluating response quality...

┌─── Evaluation Report ────────────────────────────────────┐
│  Overall Score: 88/100 (A)                               │
│  ✅ Intent Fulfillment    : YES                          │
│  📊 Relevance             : 5/5                          │
│  🎭 Tone                  : 5/5                          │
│  ...                                                     │
└──────────────────────────────────────────────────────────┘

[Enter] Accept  |  [R] Retry with feedback  |  [Q] Quit
```

---

## 6. How to Run It

### Prerequisites
- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- Free [Groq API key](https://console.groq.com/keys)

### Setup

```bash
# Clone the repo and enter directory
git clone <your-repo-url>
cd hiver

# Install dependencies (very fast, using fastembed/ONNX)
uv sync

# Add your Groq API key
cp .env.example .env
# Edit .env and add your key: GROQ_API_KEY=gsk_your_key_here
```

### Run the Interactive Terminal App

Paste real emails, describe your intent, and see the generated reply and its evaluation score.

```bash
uv run python -m src.main
```
*Tip: Type `/take-example` in the app to add your own data to the dataset!*

### Run Batch Evaluation (The Core Test)

Run the full pipeline against random dataset samples and validate the metrics via ablation tests.

```bash
# Default: 20 samples + ablation tests
uv run python -m evaluation.run_eval

# Custom sample size
uv run python -m evaluation.run_eval --samples 5
```

### (Optional) Regenerate the Dataset

The dataset is already included in `data/dataset.json`. If you want to regenerate the LLM variations from scratch:

```bash
uv run python data/generate_dataset.py
```
