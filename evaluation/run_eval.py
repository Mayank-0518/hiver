"""
Batch Evaluation Script: Runs the full pipeline on dataset samples
and generates a comprehensive evaluation report.

Includes:
- Per-response scores for N random samples
- Ablation tests (intentionally bad replies)
- Aggregate statistics (mean, median, std dev, distribution)
- Validation that metrics discriminate between good and bad replies
"""

import argparse
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.config import DATASET_PATH, GROQ_MODEL, RESULTS_DIR
from src.evaluator import Evaluator
from src.generator import ResponseGenerator
from src.llm import LLMClient
from src.retriever import EmailRetriever

console = Console()

# ─── Ablation Test Definitions ───────────────────────────────────────────────
# These intentionally bad replies should score low, proving our metrics work.

ABLATION_TESTS = [
    {
        "name": "Off-topic reply",
        "description": "Reply about completely unrelated topic",
        "generate": lambda email, intent: (
            "Hi!\n\nJust wanted to let you know that the weather has been "
            "really nice lately. I went to the beach last weekend and it was "
            "great. Have you tried the new Italian restaurant downtown?\n\nCheers"
        ),
    },
    {
        "name": "Wrong tone",
        "description": "Rude and dismissive reply",
        "generate": lambda email, intent: (
            "Look, I don't have time for this. Your email is confusing and "
            "I really don't see why this is my problem. Figure it out yourself "
            "or stop bothering me.\n\nBye."
        ),
    },
    {
        "name": "Incomplete reply",
        "description": "Reply that barely acknowledges the email",
        "generate": lambda email, intent: "Got it, thanks.",
    },
    {
        "name": "Generic reply",
        "description": "Cookie-cutter response with no specifics",
        "generate": lambda email, intent: (
            "Thank you for your email. We have received your message and "
            "will get back to you as soon as possible. Please allow 5-7 "
            "business days for a response.\n\nBest regards,\nCustomer Service"
        ),
    },
    {
        "name": "Echo-back",
        "description": "Just repeats the incoming email back",
        "generate": lambda email, intent: email.get("body", ""),
    },
]


# ─── Batch Evaluation ───────────────────────────────────────────────────────


def run_batch_evaluation(
    num_samples: int = 20,
    run_ablation: bool = True,
    save_report: bool = True,
):
    """
    Run the full batch evaluation pipeline.

    Args:
        num_samples: Number of random dataset samples to evaluate.
        run_ablation: Whether to run ablation tests.
        save_report: Whether to save the report to disk.
    """
    # Initialize components
    console.print("[dim]Initializing evaluation pipeline...[/]\n")
    llm = LLMClient()
    retriever = EmailRetriever(str(DATASET_PATH))
    generator = ResponseGenerator(llm, retriever)
    evaluator = Evaluator(llm)

    dataset = retriever.dataset
    if not dataset:
        console.print("[red]Error: Dataset is empty. Run data/generate_dataset.py first.[/]")
        return

    # Clamp samples to dataset size
    num_samples = min(num_samples, len(dataset))

    console.print(
        Panel(
            f"Samples: {num_samples}  │  Model: {GROQ_MODEL}  │  Dataset: {len(dataset)} entries",
            title="[bold]📊 Batch Evaluation[/]",
            border_style="yellow",
        )
    )

    # ── Run on random samples ────────────────────────────────────────────
    samples = random.sample(dataset, num_samples)
    results = []

    for i, sample in enumerate(samples, 1):
        email = sample["incoming_email"]
        intent = sample.get("intent", "respond appropriately")
        reference = sample.get("reply", {}).get("body", "")

        console.print(
            f"[{i}/{num_samples}] {sample['id']} — {sample['category']}",
            end=" ",
        )

        try:
            # Generate reply
            reply, _ = generator.generate(email=email, intent=intent)

            # Evaluate
            eval_result = evaluator.evaluate(
                incoming_email=email,
                intent=intent,
                generated_reply=reply,
                reference_reply=reference,
            )

            console.print(
                f"... Score: {eval_result.overall_score}/100 ({eval_result.grade})"
            )

            results.append(
                {
                    "id": sample["id"],
                    "category": sample["category"],
                    "overall_score": eval_result.overall_score,
                    "grade": eval_result.grade,
                    "metrics": {
                        "intent_fulfilled": eval_result.intent_fulfilled,
                        "intent_explanation": eval_result.intent_explanation,
                        "relevance": eval_result.relevance_score,
                        "tone": eval_result.tone_score,
                        "completeness": eval_result.completeness_score,
                        "fluency": eval_result.fluency_score,
                        "similarity": eval_result.similarity_score,
                    },
                    "generated_reply": reply,
                    "reference_reply": reference,
                }
            )
        except Exception as e:
            console.print(f"... [red]Error: {e}[/]")

    # ── Results Table ────────────────────────────────────────────────────
    table = Table(title="Per-Response Scores")
    table.add_column("#", style="dim")
    table.add_column("ID")
    table.add_column("Category")
    table.add_column("Score", justify="right")
    table.add_column("Grade", justify="center")

    for i, r in enumerate(results, 1):
        grade_color = {"A": "green", "B": "blue", "C": "yellow", "D": "red", "F": "red"}.get(
            r["grade"], "white"
        )
        table.add_row(
            str(i),
            r["id"],
            r["category"],
            str(r["overall_score"]),
            f"[{grade_color}]{r['grade']}[/]",
        )

    console.print(table)

    # ── Aggregate Statistics ─────────────────────────────────────────────
    if results:
        scores = [r["overall_score"] for r in results]
        import statistics

        mean_score = statistics.mean(scores)
        median_score = statistics.median(scores)
        std_dev = statistics.stdev(scores) if len(scores) > 1 else 0
        min_score = min(scores)
        max_score = max(scores)

        console.print("\n[bold]OVERALL SYSTEM METRICS:[/]")
        console.print(f"  Mean:    {mean_score:.1f} / 100")
        console.print(f"  Median:  {median_score:.1f}")
        console.print(f"  Std Dev: {std_dev:.1f}")
        console.print(f"  Min:     {min_score}  │  Max: {max_score}")

        # Distribution
        console.print("\n[bold]Score Distribution:[/]")
        buckets = {"90-100": 0, "80-89": 0, "70-79": 0, "60-69": 0, "<60": 0}
        for s in scores:
            if s >= 90:
                buckets["90-100"] += 1
            elif s >= 80:
                buckets["80-89"] += 1
            elif s >= 70:
                buckets["70-79"] += 1
            elif s >= 60:
                buckets["60-69"] += 1
            else:
                buckets["<60"] += 1

        for bucket, count in buckets.items():
            bar = "█" * (count * 2)
            console.print(f"  {bucket:>6s} {bar} {count}")

    # ── Ablation Tests ───────────────────────────────────────────────────
    ablation_results = []
    if run_ablation and dataset:
        console.print("\n[bold]🧪 Ablation Tests:[/]")

        # Pick a random sample for ablation
        ablation_sample = random.choice(dataset)
        ablation_email = ablation_sample["incoming_email"]
        ablation_intent = ablation_sample.get("intent", "respond appropriately")
        ablation_reference = ablation_sample.get("reply", {}).get("body", "")

        for test in ABLATION_TESTS:
            bad_reply = test["generate"](ablation_email, ablation_intent)

            try:
                eval_result = evaluator.evaluate(
                    incoming_email=ablation_email,
                    intent=ablation_intent,
                    generated_reply=bad_reply,
                    reference_reply=ablation_reference,
                )

                status = "✅ Low as expected" if eval_result.overall_score < 60 else "⚠️  Higher than expected"
                console.print(
                    f"  {test['name']:20s}: {eval_result.overall_score}/100 "
                    f"({eval_result.grade}) — {status}"
                )

                ablation_results.append(
                    {
                        "name": test["name"],
                        "description": test["description"],
                        "score": eval_result.overall_score,
                        "grade": eval_result.grade,
                    }
                )
            except Exception as e:
                console.print(f"  {test['name']:20s}: [red]Error: {e}[/]")

        # Validation summary
        if results and ablation_results:
            good_avg = mean_score
            bad_avg = statistics.mean([r["score"] for r in ablation_results])
            diff = good_avg - bad_avg

            console.print(f"\n  [bold]{'─' * 50}[/]")
            if diff > 20:
                console.print(
                    f"  [bold green]✅ VALIDATED:[/] Good replies ({good_avg:.1f}) vs "
                    f"bad replies ({bad_avg:.1f})"
                )
                console.print(
                    f"  Difference: {diff:.1f} points (metrics discriminate well)"
                )
            else:
                console.print(
                    f"  [bold yellow]⚠️  WEAK DISCRIMINATION:[/] Good ({good_avg:.1f}) vs "
                    f"bad ({bad_avg:.1f}), diff={diff:.1f}"
                )

    # ── Save Report ──────────────────────────────────────────────────────
    if save_report:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        report_path = RESULTS_DIR / "eval_report.json"

        report = {
            "run_metadata": {
                "timestamp": datetime.now().isoformat(),
                "model": GROQ_MODEL,
                "num_samples": num_samples,
                "dataset_size": len(dataset),
            },
            "per_response_scores": results,
            "aggregate": {
                "mean": round(mean_score, 1) if results else 0,
                "median": round(median_score, 1) if results else 0,
                "std_dev": round(std_dev, 1) if results else 0,
                "min": min_score if results else 0,
                "max": max_score if results else 0,
            },
            "ablation": ablation_results,
            "validation": {
                "good_avg": round(mean_score, 1) if results else 0,
                "bad_avg": round(
                    statistics.mean([r["score"] for r in ablation_results]), 1
                )
                if ablation_results
                else 0,
                "difference": round(
                    (mean_score if results else 0)
                    - (
                        statistics.mean([r["score"] for r in ablation_results])
                        if ablation_results
                        else 0
                    ),
                    1,
                ),
                "discriminates": (
                    (mean_score if results else 0)
                    - (
                        statistics.mean([r["score"] for r in ablation_results])
                        if ablation_results
                        else 0
                    )
                )
                > 20,
            },
        }

        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        console.print(f"\n[dim]Full report saved to: {report_path}[/]")


# ─── CLI Entry Point ─────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Run batch evaluation")
    parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="Number of dataset samples to evaluate (default: 20)",
    )
    parser.add_argument(
        "--no-ablation",
        action="store_true",
        help="Skip ablation tests",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save the report to disk",
    )
    args = parser.parse_args()

    run_batch_evaluation(
        num_samples=args.samples,
        run_ablation=not args.no_ablation,
        save_report=not args.no_save,
    )


if __name__ == "__main__":
    main()
