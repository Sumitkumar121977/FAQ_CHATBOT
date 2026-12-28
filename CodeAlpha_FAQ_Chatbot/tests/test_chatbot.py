import json
from pathlib import Path

from src.chatbot import FAQChatbot


def test_known_question_returns_answer():
    path = Path(__file__).parents[1] / "data" / "faqs.json"
    faqs = json.loads(path.read_text(encoding="utf-8"))
    bot = FAQChatbot(faqs, threshold=0.18)
    result = bot.get_answer("How do I get ready for a coding interview?")
    assert result["answer"] is not None
    assert "data structures" in result["answer"].lower()


def test_empty_question_returns_no_answer():
    bot = FAQChatbot([{"question": "What are your hours?", "answer": "Nine to five."}])
    assert bot.get_answer("   ")["answer"] is None
