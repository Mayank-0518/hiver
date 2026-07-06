"""
AI Email Response Assistant — Terminal Application.

Interactive CLI that lets users:
1. Paste an incoming email and describe the desired reply
2. Get a generated reply grounded in similar past emails (RAG)
3. See a detailed quality evaluation (6 metrics, LLM-as-judge)
4. Retry with feedback to improve the reply
5. Add new email-reply examples to grow the dataset (/take-example)
6. Run batch evaluation (/eval)
"""

import sys
try:
    import termios
    def flush_input():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
except ImportError:
    def flush_input():
        pass

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from src.config import CATEGORIES, CATEGORY_ABBREVS, DATASET_PATH, GROQ_MODEL
from src.evaluator import Evaluator
from src.generator import ResponseGenerator
from src.llm import LLMClient
from src.retriever import EmailRetriever

console = Console()


# ─── Input Helpers ───────────────────────────────────────────────────────────


def read_multiline(prompt: str) -> str:
    """Read multi-line input, terminated by an empty line."""
    console.print(f"\n[bold cyan]{prompt}[/] [dim](press Enter twice to finish):[/]")
    lines = []
    while True:
        try:
            line = input("│ ")
        except EOFError:
            break
        if line == "":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def read_single(prompt: str) -> str:
    """Read a single line of input."""
    console.print(f"\n[bold cyan]{prompt}[/]")
    flush_input()
    try:
        return input("> ").strip()
    except EOFError:
        return ""


# ─── Welcome Banner ─────────────────────────────────────────────────────────


def print_banner():
    """Print the welcome banner."""
    banner = Text()
    banner.append("✉️  AI Email Response Assistant\n", style="bold white")
    banner.append("─" * 40 + "\n", style="dim")
    banner.append(f"Powered by {GROQ_MODEL} via Groq\n\n", style="dim")
    banner.append("Commands:\n", style="bold")
    banner.append("  Paste an email to get a suggested reply\n")
    banner.append("  /take-example  ", style="bold green")
    banner.append("— Add an email-reply pair to the dataset\n")
    banner.append("  /eval          ", style="bold yellow")
    banner.append("— Run batch evaluation\n")
    banner.append("  /quit          ", style="bold red")
    banner.append("— Exit\n")

    console.print(Panel(banner, border_style="bright_blue", padding=(1, 2)))


# ─── /take-example Flow ─────────────────────────────────────────────────────


def handle_take_example(retriever: EmailRetriever):
    """Collect a new email-reply example from the user and add to dataset."""
    console.print(
        Panel(
            "This teaches the system your email style.\n"
            "Add a past email you received and the reply you sent.",
            title="[bold green]📥 Add Email-Reply Example[/]",
            border_style="green",
        )
    )

    # Collect incoming email
    incoming_body = read_multiline("📧 Paste the INCOMING email you received")
    if not incoming_body:
        console.print("[yellow]Cancelled — no email provided.[/]")
        return

    incoming_subject = read_single("📋 Subject line of that email (optional)")

    # Collect reply
    reply_body = read_multiline("✉️  Paste the REPLY you sent")
    if not reply_body:
        console.print("[yellow]Cancelled — no reply provided.[/]")
        return

    # Collect intent
    intent = read_single("🎯 What was your intent for that reply?")

    # Collect category
    console.print("\n[bold cyan]📂 Category:[/]")
    for i, cat in enumerate(CATEGORIES, 1):
        console.print(f"  {i}. {cat}")

    cat_input = read_single("Enter number or name")
    category = _parse_category(cat_input)

    # Build entry
    dataset_size = retriever.get_dataset_size()
    abbrev = CATEGORY_ABBREVS.get(category, "xx")
    entry_id = f"{abbrev}_{dataset_size + 1:03d}"

    entry = {
        "id": entry_id,
        "category": category,
        "incoming_email": {
            "from": "user-provided",
            "to": "user-provided",
            "subject": incoming_subject or "(no subject)",
            "body": incoming_body,
        },
        "intent": intent or "not specified",
        "reply": {
            "subject": f"Re: {incoming_subject or '(no subject)'}",
            "body": reply_body,
        },
        "metadata": {
            "tone": "user_provided",
            "urgency": "medium",
            "source": "user_added",
        },
    }

    # Add to dataset and rebuild index
    retriever.add_example(entry)

    console.print(
        f"\n[bold green]✅ Example added![/] "
        f"(Dataset: {retriever.get_dataset_size()} entries)"
    )
    console.print("[dim]RAG index rebuilt.[/]")


def _parse_category(user_input: str) -> str:
    """Parse category from number or name."""
    user_input = user_input.strip()

    # Try as number
    try:
        idx = int(user_input) - 1
        if 0 <= idx < len(CATEGORIES):
            return CATEGORIES[idx]
    except ValueError:
        pass

    # Try as name (fuzzy match)
    for cat in CATEGORIES:
        if user_input.lower() in cat.lower():
            return cat

    return "internal"  # default


# ─── /eval Flow ──────────────────────────────────────────────────────────────


def handle_eval():
    """Run batch evaluation (delegates to evaluation module)."""
    console.print("\n[bold yellow]Running batch evaluation...[/]\n")
    try:
        from evaluation.run_eval import run_batch_evaluation

        run_batch_evaluation()
    except Exception as e:
        console.print(f"[red]Evaluation error: {e}[/]")


# ─── Main Email Reply Flow ──────────────────────────────────────────────────


def handle_email_reply(
    email_text: str,
    generator: ResponseGenerator,
    evaluator: Evaluator,
    retriever: EmailRetriever,
):
    """Main flow: email → retrieve → generate → evaluate → accept/retry."""
    # Parse email (simple: first line = subject if short, rest = body)
    lines = email_text.strip().split("\n")
    subject = ""
    body = email_text

    # Heuristic: if first line looks like a subject (short, no greeting)
    if len(lines) > 1 and len(lines[0]) < 100 and not lines[0].lower().startswith(("hi", "hey", "hello", "dear")):
        subject = lines[0]
        body = "\n".join(lines[1:]).strip()

    email = {"subject": subject, "body": body, "from": "sender"}

    # Get intent
    intent = read_single("🎯 What kind of reply do you want?")
    if not intent:
        console.print("[yellow]No intent specified. Using 'respond appropriately'.[/]")
        intent = "respond appropriately"

    # Generation + evaluation loop
    previous_reply = None
    feedback = None
    retrieved_examples = None

    while True:
        # Generate
        with console.status("[bold cyan]Finding similar past emails..."):
            reply, retrieved_examples = generator.generate(
                email=email,
                intent=intent,
                feedback=feedback,
                previous_reply=previous_reply,
                retrieved_examples=retrieved_examples if previous_reply else None,
            )

        # Show retrieved examples
        if retrieved_examples and not previous_reply:
            console.print("\n[dim]Retrieved examples:[/]")
            for ex in retrieved_examples:
                sim = ex.get("similarity", 0)
                subj = ex.get("incoming_email", {}).get("subject", "untitled")
                console.print(f"  [dim]├─ \"{subj}\" (similarity: {sim:.2f})[/]")

        # Display reply
        console.print(
            Panel(
                reply,
                title="[bold]✉️  Generated Reply[/]",
                border_style="bright_green",
                padding=(1, 2),
            )
        )

        # Evaluate
        with console.status("[bold cyan]Evaluating response quality..."):
            # Find the best matching reference reply for evaluation
            reference_reply = None
            if retrieved_examples:
                best = retrieved_examples[0]
                reference_reply = best.get("reply", {}).get("body", None)

            eval_result = evaluator.evaluate(
                incoming_email=email,
                intent=intent,
                generated_reply=reply,
                reference_reply=reference_reply,
            )

        # Display evaluation
        console.print(evaluator.format_report(eval_result))

        # User decision
        console.print(
            "\n  [bold][Enter][/] ✅ Accept    "
            "[bold][R][/] 🔄 Retry with feedback    "
            "[bold][Q][/] 👋 Quit\n"
        )
        flush_input()
        try:
            choice = input("> ").strip().lower()
        except EOFError:
            break

        if choice == "r":
            feedback = read_single("💬 What should be improved?")
            previous_reply = reply
            console.print("\n[cyan]Regenerating with feedback...[/]")
        elif choice == "q":
            console.print("\n[dim]Goodbye![/]")
            sys.exit(0)
        else:
            # Accept (Enter or anything else)
            console.print("\n[green]✅ Reply accepted![/]")
            break


# ─── Main Entry Point ───────────────────────────────────────────────────────


def main():
    """Main entry point for the terminal application."""
    # Initialize components
    console.print("[dim]Initializing...[/]\n")

    llm = LLMClient()
    retriever = EmailRetriever(str(DATASET_PATH))
    generator = ResponseGenerator(llm, retriever)
    evaluator = Evaluator(llm)

    # Show banner
    print_banner()

    # Main loop
    while True:
        email_text = read_multiline("📧 Paste the incoming email")

        if not email_text:
            continue

        # Handle commands
        cmd = email_text.strip().lower()

        if cmd in ("/quit", "quit", "exit", "/exit"):
            console.print("\n[dim]Goodbye![/]")
            break
        elif cmd in ("/take-example", "/take", "/add"):
            handle_take_example(retriever)
            continue
        elif cmd in ("/eval", "/evaluate", "/batch"):
            handle_eval()
            continue
        elif cmd == "/help":
            print_banner()
            continue

        # It's an email — handle the reply flow
        handle_email_reply(email_text, generator, evaluator, retriever)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[dim]Goodbye![/]")
        sys.exit(0)
