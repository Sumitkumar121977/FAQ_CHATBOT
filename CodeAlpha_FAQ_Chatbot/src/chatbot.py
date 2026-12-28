import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class FAQChatbot:
    """Retrieval-based FAQ chatbot using TF-IDF and cosine similarity."""

    def __init__(self, faqs: list[dict[str, str]], threshold: float = 0.18):
        if not faqs:
            raise ValueError("The FAQ collection cannot be empty.")

        self.faqs = faqs
        self.threshold = threshold
        self.questions = [item["question"] for item in faqs]
        cleaned_questions = [self._clean(q) for q in self.questions]

        # Unigrams and bigrams help match short phrases as well as word pairs.
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.faq_matrix = self.vectorizer.fit_transform(cleaned_questions)

    @staticmethod
    def _clean(text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def get_answer(self, user_question: str) -> dict[str, Any]:
        cleaned = self._clean(user_question)
        if not cleaned:
            return {"answer": None, "matched_question": None, "score": 0.0}

        query_vector = self.vectorizer.transform([cleaned])
        scores = cosine_similarity(query_vector, self.faq_matrix).flatten()
        best_index = int(scores.argmax())
        best_score = float(scores[best_index])

        if best_score < self.threshold:
            return {"answer": None, "matched_question": None, "score": best_score}

        return {
            "answer": self.faqs[best_index]["answer"],
            "matched_question": self.questions[best_index],
            "score": best_score,
        }
