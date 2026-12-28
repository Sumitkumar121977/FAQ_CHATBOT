# CodeAlpha Project: FAQ Chatbot (NLP)

A small, explainable FAQ chatbot that cleans text, converts questions into TF-IDF vectors, and uses cosine similarity to retrieve the closest FAQ answer.

## Features
- Chat-style Streamlit interface
- TF-IDF + cosine similarity (no paid API key)
- Confidence threshold and helpful fallback response
- Editable FAQ dataset in `data/faqs.json`
- Shows the matched question and similarity score for transparency

## Setup
Python 3.10 or 3.11 is recommended.

```bash
cd CodeAlpha_FAQ_Chatbot
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## How it works
1. `data/faqs.json` stores question/answer pairs.
2. `src/chatbot.py` normalizes the FAQ questions and user query.
3. `TfidfVectorizer` converts text into numerical vectors.
4. `cosine_similarity` finds the nearest FAQ.
5. If the score is below the configured threshold, the bot asks the user to rephrase.

## Customize
Edit `data/faqs.json` and add objects with `question` and `answer` fields. Restart the app after editing.

## Suggested placement-demo improvements
- Add FAQs for a real domain (college placement cell, banking, healthcare appointment policies, etc.).
- Add unit tests and measure precision/recall on a held-out set of questions.
- Add multilingual support or semantic embeddings as a future enhancement.

## Important
This is a retrieval-based FAQ bot, not a generative AI system. It only answers from the FAQ dataset and should not be used as a source of professional or emergency advice.
