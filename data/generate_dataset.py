"""
Dataset Generator: Creates the email-reply dataset for the AI Email Response System.

Strategy:
- 17 hand-authored seed email-reply pairs across 7 categories
- Each seed is expanded into ~5 variations using the LLM
- Total: ~100 email-reply pairs

This script can be run standalone to (re)generate the dataset.
"""

import json
import os
import sys

# Add project root to path so we can import src modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CATEGORY_ABBREVS, DATASET_PATH
from src.llm import LLMClient

# ─── Hand-Authored Seed Pairs ────────────────────────────────────────────────
# These are the human-written foundation of the dataset.
# The LLM will expand each into variations.

SEED_PAIRS = [
    # ── Customer Support (3 seeds) ───────────────────────────────────────
    {
        "category": "customer_support",
        "incoming_email": {
            "from": "jane.doe@customer.com",
            "to": "support@ourcompany.com",
            "subject": "Order #4521 — still not delivered",
            "body": "Hi,\n\nI placed order #4521 ten days ago and it still hasn't arrived. The tracking page hasn't updated since last Tuesday. Can someone please look into this?\n\nThanks,\nJane",
        },
        "intent": "apologize for delay, provide tracking update, offer resolution",
        "reply": {
            "subject": "Re: Order #4521 — still not delivered",
            "body": "Hi Jane,\n\nI sincerely apologize for the delay with your order. I've looked into it and can see the package was held at our distribution center due to a processing backlog.\n\nIt's now been dispatched and you should receive it within 2-3 business days. Your updated tracking number is: TB-88291-XX.\n\nIf it doesn't arrive by Friday, please reply to this email and I'll personally arrange a replacement or full refund — whichever you prefer.\n\nSorry again for the inconvenience.\n\nBest,\nSupport Team",
        },
        "metadata": {"tone": "empathetic_professional", "urgency": "high"},
    },
    {
        "category": "customer_support",
        "incoming_email": {
            "from": "mike.chen@gmail.com",
            "to": "help@techstore.com",
            "subject": "Refund request for defective headphones",
            "body": "Hello,\n\nI bought wireless headphones from your store last week (order #7823). The right earbud stopped working after just 2 days. I'd like a refund please.\n\nI can send photos if needed.\n\nMike",
        },
        "intent": "acknowledge the issue, approve the refund, explain the return process",
        "reply": {
            "subject": "Re: Refund request for defective headphones",
            "body": "Hi Mike,\n\nI'm sorry to hear about the issue with your headphones. That's definitely not the experience we want you to have.\n\nI've approved a full refund for order #7823. Here's what to do next:\n\n1. You'll receive a prepaid return label at this email within the hour\n2. Pack the headphones in any box and drop them off at any courier location\n3. Once we receive them, your refund will be processed within 3-5 business days\n\nNo need to send photos — we trust your report. If you'd like a replacement instead of a refund, just let me know.\n\nBest regards,\nCustomer Care Team",
        },
        "metadata": {"tone": "helpful_professional", "urgency": "medium"},
    },
    {
        "category": "customer_support",
        "incoming_email": {
            "from": "sarah.k@enterprise.co",
            "to": "support@saasplatform.com",
            "subject": "Can't access my account — password reset not working",
            "body": "Hi support,\n\nI've been trying to reset my password for the past hour but the reset email never arrives. I've checked spam. I need access urgently as I have a client demo in 2 hours.\n\nMy account email is sarah.k@enterprise.co.\n\nPlease help ASAP.\n\nSarah",
        },
        "intent": "acknowledge urgency, manually reset the account, provide temporary access",
        "reply": {
            "subject": "Re: Can't access my account — password reset not working",
            "body": "Hi Sarah,\n\nI understand the urgency — let me help right away.\n\nI've manually reset your password. Here's your temporary access:\n\n  Temporary password: TempAccess_2024!\n  Login at: https://app.saasplatform.com/login\n\nPlease change this password immediately after logging in (Settings → Security → Change Password).\n\nThe reset email issue was likely caused by your company's email filter. I've also added our domain to the allowlist on our end to prevent this in the future.\n\nGood luck with your demo! Let me know if you need anything else.\n\nBest,\nSupport Team",
        },
        "metadata": {"tone": "urgent_helpful", "urgency": "critical"},
    },
    # ── Meeting Scheduling (3 seeds) ─────────────────────────────────────
    {
        "category": "meeting",
        "incoming_email": {
            "from": "david.r@partnerco.com",
            "to": "alex@ourcompany.com",
            "subject": "Q3 partnership review — scheduling",
            "body": "Hi Alex,\n\nIt's time for our quarterly partnership review. Could we find 60 minutes sometime next week? I'm flexible Monday through Wednesday.\n\nWould be great to cover the revenue numbers and discuss the renewal.\n\nBest,\nDavid",
        },
        "intent": "propose specific times, confirm agenda topics",
        "reply": {
            "subject": "Re: Q3 partnership review — scheduling",
            "body": "Hi David,\n\nGreat, let's get that on the calendar. Here are a few slots that work for me:\n\n- Monday 2:00–3:00 PM\n- Tuesday 10:00–11:00 AM\n- Wednesday 3:00–4:00 PM\n\nAll times are EST. Let me know which works best and I'll send the invite.\n\nFor the agenda, revenue numbers and renewal discussion sound perfect. I'd also like to add a quick update on the integration roadmap if that works for you.\n\nLooking forward to it.\n\nBest,\nAlex",
        },
        "metadata": {"tone": "professional_friendly", "urgency": "medium"},
    },
    {
        "category": "meeting",
        "incoming_email": {
            "from": "lisa@team.com",
            "to": "dev-team@ourcompany.com",
            "subject": "Cancelling tomorrow's standup",
            "body": "Hey team,\n\nI need to cancel tomorrow's standup — I have a conflict with an all-hands meeting that just got scheduled. Can we do async updates instead? Just drop your updates in the #standup Slack channel by 10am.\n\nSorry for the short notice.\n\nLisa",
        },
        "intent": "acknowledge cancellation, confirm async format, provide update",
        "reply": {
            "subject": "Re: Cancelling tomorrow's standup",
            "body": "Hey Lisa,\n\nNo worries, async works perfectly. I'll post my update in #standup by 10am.\n\nQuick heads up: I'll flag in my update that the API migration is blocked on the DevOps ticket — might need your input on priority when you're free.\n\nThanks,\nAlex",
        },
        "metadata": {"tone": "casual_professional", "urgency": "low"},
    },
    {
        "category": "meeting",
        "incoming_email": {
            "from": "cto@startup.io",
            "to": "sales@ourcompany.com",
            "subject": "Demo request — enterprise plan",
            "body": "Hi,\n\nWe're evaluating tools for our engineering team (about 50 developers). Could you set up a demo of your enterprise plan? We'd want to see SSO integration, audit logs, and the API.\n\nAnytime next week works. Our team is in Pacific time.\n\nThanks,\nJames\nCTO, Startup.io",
        },
        "intent": "confirm demo, propose times in their timezone, set expectations",
        "reply": {
            "subject": "Re: Demo request — enterprise plan",
            "body": "Hi James,\n\nThanks for your interest! I'd be happy to set up a demo tailored to your needs.\n\nHere are some available slots (all Pacific time):\n\n- Tuesday 11:00 AM – 12:00 PM\n- Thursday 2:00 PM – 3:00 PM\n- Friday 10:00 AM – 11:00 AM\n\nThe demo will cover SSO integration, audit logs, and API access as you mentioned. I'll also walk through our team management features since those are popular with engineering teams your size.\n\nPlease let me know which time works, and feel free to invite anyone else from your team who should join.\n\nBest regards,\nSales Team",
        },
        "metadata": {"tone": "professional_enthusiastic", "urgency": "medium"},
    },
    # ── Project Updates (2 seeds) ────────────────────────────────────────
    {
        "category": "project_update",
        "incoming_email": {
            "from": "pm@company.com",
            "to": "engineering@company.com",
            "subject": "Status update needed: Auth module",
            "body": "Hi team,\n\nThe exec review is next Monday. I need a status update on the auth module by EOD Friday. Specifically:\n\n1. Current progress (% complete)\n2. Any blockers\n3. Revised timeline if needed\n\nPlease keep it concise — I'll be compiling updates from all teams.\n\nThanks,\nPriya",
        },
        "intent": "provide concise status with progress %, mention one blocker, confirm timeline",
        "reply": {
            "subject": "Re: Status update needed: Auth module",
            "body": "Hi Priya,\n\nHere's the auth module status:\n\n1. **Progress**: ~75% complete. Core OAuth2 flow is working. SSO integration is in testing.\n\n2. **Blocker**: We're waiting on the identity provider to whitelist our staging environment. I've followed up with them — expecting resolution by Wednesday.\n\n3. **Timeline**: Still on track for the original March 15 deadline, assuming the blocker is resolved this week. If it slips, we'd need 3-4 extra days.\n\nLet me know if you need more detail for the exec review.\n\nBest,\nAlex",
        },
        "metadata": {"tone": "concise_professional", "urgency": "medium"},
    },
    {
        "category": "project_update",
        "incoming_email": {
            "from": "vp-product@company.com",
            "to": "team-leads@company.com",
            "subject": "Launch date moved — please adjust plans",
            "body": "Team,\n\nThe board has moved our product launch from April 1 to March 15. I know this is tight. Please review your team's deliverables and let me know by tomorrow:\n\n- What can be delivered by March 15\n- What needs to be descoped\n- Any additional resources needed\n\nWe'll discuss in Thursday's leads meeting.\n\nRegards,\nAmara",
        },
        "intent": "acknowledge the change, list what's feasible and what to descope, request one additional resource",
        "reply": {
            "subject": "Re: Launch date moved — please adjust plans",
            "body": "Hi Amara,\n\nUnderstood — tight but doable with some adjustments. Here's my assessment:\n\n**Can deliver by March 15:**\n- Core user flows (registration, dashboard, settings)\n- Payment integration\n- Basic analytics dashboard\n\n**Recommend descoping to post-launch:**\n- Advanced reporting (adds ~2 weeks)\n- Multi-language support (adds ~1 week)\n\n**Resource request:**\n- One additional frontend developer for the next 3 weeks would let us keep advanced reporting in scope. If that's not possible, we'll descope it cleanly.\n\nHappy to discuss details in Thursday's meeting.\n\nBest,\nAlex",
        },
        "metadata": {"tone": "direct_professional", "urgency": "high"},
    },
    # ── Complaint Handling (3 seeds) ─────────────────────────────────────
    {
        "category": "complaint",
        "incoming_email": {
            "from": "angry.customer@email.com",
            "to": "complaints@ourcompany.com",
            "subject": "TERRIBLE customer service experience",
            "body": "I am absolutely furious. I've been on hold for 45 minutes, got transferred 3 times, and NOBODY could help me with my billing issue. Your agent was rude and dismissive.\n\nThis is the worst customer service I've ever experienced. I'm considering switching to your competitor.\n\nFix this NOW or I'm leaving.\n\nRegards,\nRobert",
        },
        "intent": "de-escalate, sincerely apologize, offer concrete resolution, provide direct contact",
        "reply": {
            "subject": "Re: TERRIBLE customer service experience",
            "body": "Hi Robert,\n\nI'm truly sorry for what you went through. Being transferred multiple times and dealing with a dismissive agent is completely unacceptable, and I understand your frustration.\n\nHere's what I'm doing to make this right:\n\n1. I've personally reviewed your billing issue and corrected it. You should see the adjustment on your next statement.\n\n2. I've applied a $25 service credit to your account as an apology for the wasted time.\n\n3. I've flagged the interaction for our quality team so we can address the behavior you experienced.\n\nIf you need anything else, you can reach me directly at sarah.manager@ourcompany.com — no hold times, no transfers.\n\nYou deserve better service than what you received, and I want to earn back your trust.\n\nSincerely,\nSarah, Customer Experience Manager",
        },
        "metadata": {"tone": "empathetic_de-escalation", "urgency": "critical"},
    },
    {
        "category": "complaint",
        "incoming_email": {
            "from": "business.client@corp.com",
            "to": "account-manager@vendor.com",
            "subject": "Missed SLA — 3rd time this quarter",
            "body": "Hi,\n\nYour platform had 2 hours of downtime yesterday, bringing our total to 8 hours this quarter. Our SLA guarantees 99.9% uptime. We're at 99.1%.\n\nThis is affecting our business. We need:\n1. Root cause analysis\n2. SLA credit\n3. A plan to prevent recurrence\n\nPlease respond by EOD.\n\nMark, VP Engineering",
        },
        "intent": "acknowledge SLA breach, commit to root cause analysis, confirm credit, outline prevention plan",
        "reply": {
            "subject": "Re: Missed SLA — 3rd time this quarter",
            "body": "Hi Mark,\n\nYou're right, and I take full responsibility. Three incidents this quarter is unacceptable. Here's where we are:\n\n**Root Cause**: Yesterday's outage was caused by a database failover that didn't trigger correctly. The previous incidents were related to capacity planning gaps during peak traffic.\n\n**SLA Credit**: I've already initiated the credit process. Based on our agreement, you'll receive a 15% credit on this quarter's invoice. You'll see this on your next billing cycle.\n\n**Prevention Plan**:\n- We've added redundant failover checks (effective immediately)\n- Capacity auto-scaling thresholds have been lowered by 30%\n- Your account will be moved to our priority infrastructure tier at no additional cost\n- I'll provide weekly stability reports for the next 8 weeks\n\nI'd also like to schedule a 30-minute call to walk through the technical details. Would tomorrow work?\n\nBest regards,\nJamie, Director of Customer Success",
        },
        "metadata": {"tone": "accountable_professional", "urgency": "critical"},
    },
    {
        "category": "complaint",
        "incoming_email": {
            "from": "user123@freemail.com",
            "to": "feedback@app.com",
            "subject": "Your new update ruined the app",
            "body": "The latest update completely changed the interface and I can't find anything anymore. The old design was fine. Why do you keep changing things that work?\n\nPlease bring back the old layout or at least give us an option.\n\nA frustrated long-time user",
        },
        "intent": "acknowledge frustration, explain the reasoning behind changes, offer help navigating the new UI",
        "reply": {
            "subject": "Re: Your new update ruined the app",
            "body": "Hi,\n\nThank you for your honest feedback — I completely understand the frustration of having your workflow disrupted.\n\nWe redesigned the interface based on feedback from user research, aiming to make common tasks faster. But I hear you that the transition is jarring, especially for long-time users who knew the old layout well.\n\nHere are a couple things that might help:\n- We have a quick 2-minute video walkthrough of the new layout: [link]\n- You can customize the sidebar to match your preferred workflow: Settings → Layout → Customize\n\nWe're also collecting feedback on the redesign through a survey — your input would genuinely help us improve: [link]\n\nI'm sorry for the disruption and appreciate your loyalty as a long-time user.\n\nBest,\nProduct Team",
        },
        "metadata": {"tone": "understanding_helpful", "urgency": "low"},
    },
    # ── Sales / Outreach (2 seeds) ───────────────────────────────────────
    {
        "category": "sales",
        "incoming_email": {
            "from": "prospect@bigcorp.com",
            "to": "sales@ourproduct.com",
            "subject": "Pricing for 200 seats",
            "body": "Hi,\n\nWe're interested in your product for our team of 200. Could you send over pricing for the Business and Enterprise plans?\n\nAlso, do you offer annual billing discounts?\n\nThanks,\nKim",
        },
        "intent": "provide pricing details, highlight annual discount, suggest a call to discuss needs",
        "reply": {
            "subject": "Re: Pricing for 200 seats",
            "body": "Hi Kim,\n\nGreat to hear from you! Here's our pricing for 200 seats:\n\n**Business Plan**: $15/user/month ($3,000/month | $36,000/year)\n**Enterprise Plan**: $28/user/month ($5,600/month | $67,200/year)\n\nEnterprise includes SSO, advanced analytics, priority support, and a dedicated account manager.\n\n**Annual billing discount**: Yes! You save 20% with annual billing:\n- Business: $12/user/month ($28,800/year)\n- Enterprise: $22.40/user/month ($53,760/year)\n\nFor a team of 200, I'd recommend a quick call to understand your needs — we may be able to offer additional volume pricing. Would 20 minutes this week work?\n\nBest,\nSales Team",
        },
        "metadata": {"tone": "enthusiastic_professional", "urgency": "medium"},
    },
    {
        "category": "sales",
        "incoming_email": {
            "from": "cio@hospital.org",
            "to": "enterprise@healthtech.com",
            "subject": "Security and compliance questions",
            "body": "Hello,\n\nBefore we proceed with the pilot, our security team needs answers to these:\n\n1. Are you HIPAA compliant?\n2. Where is data stored?\n3. Do you support on-premise deployment?\n4. What's your data retention policy?\n\nPlease provide documentation if available.\n\nDr. Patel\nCIO, Regional Hospital",
        },
        "intent": "answer all security questions directly, provide documentation links, offer a security review call",
        "reply": {
            "subject": "Re: Security and compliance questions",
            "body": "Hi Dr. Patel,\n\nExcellent questions — happy to address each one:\n\n1. **HIPAA Compliance**: Yes, fully compliant. We sign BAAs with all healthcare clients. Our latest audit report is attached.\n\n2. **Data Storage**: All data is stored in SOC 2 Type II certified AWS data centers in the US (us-east-1 and us-west-2). We can restrict to a specific region if required.\n\n3. **On-Premise**: We offer a hybrid deployment option — the core application runs in our cloud, but sensitive data can remain on your infrastructure. Full on-premise is available for Enterprise Plus clients.\n\n4. **Data Retention**: Configurable per organization. Default is 7 years for healthcare clients, with automated purging. You control retention policies through the admin panel.\n\nI've attached our security whitepaper and SOC 2 report. I'd also recommend a 30-minute call with our security engineer to address any follow-up questions from your team.\n\nWould sometime next week work?\n\nBest regards,\nEnterprise Team",
        },
        "metadata": {"tone": "thorough_professional", "urgency": "high"},
    },
    # ── Internal Team Comms (2 seeds) ────────────────────────────────────
    {
        "category": "internal",
        "incoming_email": {
            "from": "hr@company.com",
            "to": "all-staff@company.com",
            "subject": "Reminder: Performance reviews due Friday",
            "body": "Hi everyone,\n\nFriendly reminder that self-assessments for the mid-year performance review are due this Friday at 5pm. Please complete them in the HR portal.\n\nIf you have questions about the process, check the FAQ or reach out to your HR partner.\n\nThanks,\nHR Team",
        },
        "intent": "acknowledge, confirm completion timeline, ask a specific question about the process",
        "reply": {
            "subject": "Re: Reminder: Performance reviews due Friday",
            "body": "Hi HR Team,\n\nThanks for the reminder. I'll have my self-assessment submitted by Thursday.\n\nOne quick question: for the \"key accomplishments\" section, should we focus only on this half or include carryover projects from Q4 of last year?\n\nThanks,\nAlex",
        },
        "metadata": {"tone": "casual_professional", "urgency": "medium"},
    },
    {
        "category": "internal",
        "incoming_email": {
            "from": "teamlead@company.com",
            "to": "backend-team@company.com",
            "subject": "New coding standards — please review",
            "body": "Hi team,\n\nI've drafted new coding standards for our Python services. Please review the doc and leave comments by next Wednesday:\n\nhttps://docs.internal/coding-standards-v2\n\nKey changes:\n- Strict type hints everywhere\n- Mandatory docstrings for public functions\n- New error handling patterns\n\nLet's discuss any concerns in Thursday's meeting.\n\nCheers,\nRaj",
        },
        "intent": "acknowledge, express support, raise one specific concern constructively",
        "reply": {
            "subject": "Re: New coding standards — please review",
            "body": "Hey Raj,\n\nThanks for putting this together — the doc looks solid overall. I'm especially glad to see the strict type hints requirement; that's been a pain point in code reviews.\n\nOne thing I'd flag: the new error handling pattern (custom exception hierarchy) might need a migration guide. We have ~30 services using the old pattern, and without a clear transition plan, we'll end up with inconsistency. Happy to help draft a migration guide if useful.\n\nI'll leave detailed comments in the doc by Tuesday.\n\nCheers,\nAlex",
        },
        "metadata": {"tone": "collaborative_constructive", "urgency": "low"},
    },
    # ── Follow-ups (2 seeds) ─────────────────────────────────────────────
    {
        "category": "follow_up",
        "incoming_email": {
            "from": "vendor@supplies.com",
            "to": "procurement@ourcompany.com",
            "subject": "Following up on proposal sent last week",
            "body": "Hi,\n\nJust checking in on the proposal I sent last Tuesday for the office supplies contract. Have you had a chance to review it?\n\nHappy to answer any questions or adjust the terms.\n\nBest,\nTom",
        },
        "intent": "confirm receipt, explain the delay, give a timeline for decision",
        "reply": {
            "subject": "Re: Following up on proposal sent last week",
            "body": "Hi Tom,\n\nThanks for following up. Yes, we received your proposal and it's currently under review. The delay is because we're comparing quotes from three vendors — we want to make sure we do our due diligence.\n\nWe expect to make a decision by end of next week. I'll reach out as soon as we have an update.\n\nIf the timeline doesn't work for your team, please let me know and we can discuss.\n\nBest,\nProcurement Team",
        },
        "metadata": {"tone": "professional_transparent", "urgency": "low"},
    },
    {
        "category": "follow_up",
        "incoming_email": {
            "from": "candidate@email.com",
            "to": "recruiting@company.com",
            "subject": "Following up on interview — Senior Engineer role",
            "body": "Hi,\n\nI interviewed for the Senior Engineer position two weeks ago and haven't heard back. I'm still very interested in the role and was wondering if there's an update on the hiring timeline.\n\nThank you for your time.\n\nBest,\nEmily",
        },
        "intent": "apologize for the delay, provide honest timeline update, keep the candidate warm",
        "reply": {
            "subject": "Re: Following up on interview — Senior Engineer role",
            "body": "Hi Emily,\n\nThank you for your patience and for following up — I apologize for the delay in getting back to you.\n\nYour interview went really well, and you're still actively being considered. We're finishing up final-round interviews this week and expect to make a decision by next Friday.\n\nI'll personally make sure you hear from us by then, regardless of the outcome.\n\nThank you again for your interest in the role — we really enjoyed meeting you.\n\nBest,\nRecruiting Team",
        },
        "metadata": {"tone": "warm_professional", "urgency": "medium"},
    },
]

# ─── LLM Augmentation ───────────────────────────────────────────────────────

AUGMENTATION_PROMPT = """You are generating variations of email-reply training data.

Given this seed example, generate exactly {num_variations} variations. Each variation should:
- Change the sender name, company, and specific details (order numbers, dates, etc.)
- Slightly vary the tone (keep it in the same general register)
- Adjust the length slightly (some shorter, some longer)
- Vary the specific scenario while keeping the same category and pattern

Keep the same JSON schema. Return a JSON array of {num_variations} objects.

SEED EXAMPLE:
{seed_json}

Return ONLY a valid JSON array. No other text. Each object must have these exact keys:
"incoming_email" (with "from", "to", "subject", "body"), "intent", "reply" (with "subject", "body"), "metadata" (with "tone", "urgency")"""


def generate_variations(
    llm: LLMClient, seed: dict, num_variations: int = 5
) -> list[dict]:
    """Use the LLM to generate variations of a seed email-reply pair."""
    seed_clean = {
        "incoming_email": seed["incoming_email"],
        "intent": seed["intent"],
        "reply": seed["reply"],
        "metadata": seed["metadata"],
    }

    prompt = AUGMENTATION_PROMPT.format(
        num_variations=num_variations,
        seed_json=json.dumps(seed_clean, indent=2),
    )

    result = llm.chat_json(
        system_prompt="You generate training data variations. Respond only with valid JSON arrays.",
        user_prompt=prompt,
        temperature=0.8,
        max_tokens=4096,
    )

    # Handle both list and dict responses
    if isinstance(result, list):
        return result
    elif isinstance(result, dict) and "variations" in result:
        return result["variations"]
    else:
        return [result]


def build_dataset(use_llm: bool = True) -> list[dict]:
    """
    Build the full dataset from seeds + LLM variations.

    Args:
        use_llm: If True, augment seeds with LLM-generated variations.
                 If False, return only the hand-authored seeds.
    """
    dataset = []
    counters: dict[str, int] = {}

    # Initialize LLM if needed
    llm = None
    if use_llm:
        try:
            llm = LLMClient()
        except SystemExit:
            print("Warning: No API key found. Generating seed-only dataset.")
            use_llm = False

    for seed in SEED_PAIRS:
        category = seed["category"]
        abbrev = CATEGORY_ABBREVS.get(category, "xx")

        # Initialize counter for this category
        if category not in counters:
            counters[category] = 0

        # Add the seed itself
        counters[category] += 1
        seed_entry = {
            "id": f"{abbrev}_{counters[category]:03d}",
            "category": category,
            "incoming_email": seed["incoming_email"],
            "intent": seed["intent"],
            "reply": seed["reply"],
            "metadata": {**seed["metadata"], "source": "hand_authored"},
        }
        dataset.append(seed_entry)

        # Generate variations
        if use_llm and llm:
            print(f"  Generating variations for {abbrev}_{counters[category]:03d}...")
            try:
                variations = generate_variations(llm, seed, num_variations=5)
                for var in variations:
                    counters[category] += 1
                    var_entry = {
                        "id": f"{abbrev}_{counters[category]:03d}",
                        "category": category,
                        "incoming_email": var.get("incoming_email", seed["incoming_email"]),
                        "intent": var.get("intent", seed["intent"]),
                        "reply": var.get("reply", seed["reply"]),
                        "metadata": {
                            **var.get("metadata", seed["metadata"]),
                            "source": "llm_augmented",
                        },
                    }
                    dataset.append(var_entry)
            except Exception as e:
                print(f"  Warning: Failed to generate variations: {e}")

    return dataset


def main():
    """Generate the dataset and save to disk."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate email-reply dataset")
    parser.add_argument(
        "--seeds-only",
        action="store_true",
        help="Only use hand-authored seeds (no LLM augmentation)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Email-Reply Dataset Generator")
    print("=" * 60)

    use_llm = not args.seeds_only
    if use_llm:
        print("\nGenerating dataset with LLM augmentation...")
        print("(Use --seeds-only to skip LLM calls)\n")
    else:
        print("\nGenerating seed-only dataset (no LLM augmentation)...\n")

    dataset = build_dataset(use_llm=use_llm)

    # Save
    import os
    os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
    with open(DATASET_PATH, "w") as f:
        json.dump(dataset, f, indent=2)

    # Summary
    print(f"\n{'=' * 60}")
    print(f"  Dataset generated: {len(dataset)} entries")
    print(f"  Saved to: {DATASET_PATH}")
    print(f"{'=' * 60}")

    # Category breakdown
    from collections import Counter
    cats = Counter(e["category"] for e in dataset)
    for cat, count in sorted(cats.items()):
        source_counts = Counter(e["metadata"]["source"] for e in dataset if e["category"] == cat)
        print(f"  {cat}: {count} ({source_counts.get('hand_authored', 0)} seed + {source_counts.get('llm_augmented', 0)} generated)")


if __name__ == "__main__":
    main()
