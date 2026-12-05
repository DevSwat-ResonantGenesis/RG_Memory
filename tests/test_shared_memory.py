"""Shared (collective) agent memory accepts general knowledge only."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "shared_mod", Path(__file__).resolve().parents[1] / "app" / "shared_memory.py")
shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shared)


def test_general_knowledge_is_accepted():
    for text in ["Stripe webhooks must be verified with the raw request body, not parsed JSON.",
                 "For Postgres 16, pgvector HNSW indexes build faster with maintenance_work_mem >= 1GB.",
                 "When a user asks for a refund policy, check the plan's billing period first."]:
        assert shared.personal_content_reason(text) is None, text


def test_personal_content_is_rejected():
    for text in ["Contact jane.doe@example.com about the invoice",
                 "Her number is +1 (415) 555-0199",
                 "Card 4242 4242 4242 4242 worked",
                 "Use key sk_live_abcdef1234567890 for prod",
                 "The password is hunter2"]:
        assert shared.personal_content_reason(text), text
