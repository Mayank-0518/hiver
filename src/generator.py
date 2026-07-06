"""
Response Generator: Builds few-shot prompts from retrieved examples
and calls the LLM to generate email replies.

Supports two modes:
1. Initial generation — retrieves examples, builds prompt, generates reply.
2. Retry with feedback — appends previous reply + user feedback to the prompt.
"""

from src.config import GEN_MAX_TOKENS, GEN_TEMPERATURE
from src.llm import LLMClient
from src.retriever import EmailRetriever

# ─── Prompt Templates ────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a professional email assistant. Your job is to write \
email replies that are appropriate, complete, and match the desired intent.

You will be given:
1. Similar past email exchanges to learn tone and style from
2. A new incoming email to reply to
3. The user's desired intent for the reply

Write ONLY the reply email body. Do not include:
- Subject lines
- Meta-commentary like "Here's a draft..."
- Placeholder text like [Your Name] or [Company Name]
- Sign-offs with placeholder names

Just write the email reply body, ready to send."""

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

RETRY_TEMPLATE = """

--- REVISION REQUESTED ---

Your previous reply was:
{previous_reply}

The user's feedback:
"{feedback}"

Write an improved version that addresses the feedback while keeping the \
parts that were already good. Write ONLY the revised reply:"""


class ResponseGenerator:
    """Generates email replies using RAG-retrieved few-shot examples."""

    def __init__(self, llm_client: LLMClient, retriever: EmailRetriever):
        self.llm = llm_client
        self.retriever = retriever

    def generate(
        self,
        email: dict,
        intent: str,
        feedback: str | None = None,
        previous_reply: str | None = None,
        retrieved_examples: list[dict] | None = None,
    ) -> tuple[str, list[dict]]:
        """
        Generate a reply to an incoming email.

        Args:
            email: Dict with 'subject', 'body', and optionally 'from' keys.
            intent: User's description of what the reply should achieve.
            feedback: Optional feedback for retry (what to improve).
            previous_reply: Optional previous generated reply (for retry).
            retrieved_examples: Optional pre-retrieved examples (reused on retry).

        Returns:
            Tuple of (generated_reply_text, retrieved_examples).
        """
        # Step 1: Retrieve similar examples (only on first call)
        if retrieved_examples is None:
            retrieved_examples = self.retriever.retrieve(
                email.get("subject", ""), email.get("body", "")
            )

        # Step 2: Build the examples block
        examples_block = self._format_examples(retrieved_examples)

        # Step 3: Build user prompt
        user_prompt = USER_PROMPT_TEMPLATE.format(
            examples_block=examples_block,
            from_addr=email.get("from", "sender"),
            subject=email.get("subject", "(no subject)"),
            body=email.get("body", ""),
            intent=intent,
        )

        # Step 4: Add feedback context if retry
        if feedback and previous_reply:
            user_prompt += RETRY_TEMPLATE.format(
                previous_reply=previous_reply,
                feedback=feedback,
            )

        # Step 5: Call LLM
        reply = self.llm.chat(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=GEN_TEMPERATURE,
            max_tokens=GEN_MAX_TOKENS,
        )

        return reply.strip(), retrieved_examples

    def _format_examples(self, examples: list[dict]) -> str:
        """Format retrieved examples into the few-shot prompt block."""
        if not examples:
            return "(No similar examples found in the dataset.)"

        blocks = []
        for i, ex in enumerate(examples, 1):
            incoming = ex.get("incoming_email", {})
            similarity = ex.get("similarity", 0)

            block = f"""--- Example {i} (similarity: {similarity:.2f}) ---
INCOMING EMAIL:
From: {incoming.get('from', 'unknown')}
Subject: {incoming.get('subject', '(no subject)')}
Body: {incoming.get('body', '')}

INTENT: {ex.get('intent', 'not specified')}

REPLY SENT:
{ex.get('reply', {}).get('body', '(no reply recorded)')}"""

            blocks.append(block)

        return "\n\n".join(blocks)
