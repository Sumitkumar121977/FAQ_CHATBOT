import json
from pathlib import Path

import streamlit as st

from src.chatbot import FAQChatbot

ROOT = Path(__file__).parent
FAQ_PATH = ROOT / "data" / "faqs.json"

st.set_page_config(page_title="FAQ Assistant", page_icon="💬", layout="centered")
st.title("💬 FAQ Assistant")
st.caption("An NLP-powered FAQ retrieval chatbot using TF-IDF and cosine similarity.")

@st.cache_resource
def load_bot():
    with FAQ_PATH.open("r", encoding="utf-8") as f:
        faqs = json.load(f)
    return FAQChatbot(faqs, threshold=0.18)

bot = load_bot()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me a question about the sample college help desk FAQs."}
    ]

with st.sidebar:
    st.header("About this project")
    st.write("The bot compares your question with stored FAQs and returns the closest matching answer.")
    st.write("**NLP pipeline:** cleaning → TF-IDF → cosine similarity → answer.")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Type your question...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    result = bot.get_answer(prompt)

    if result["answer"] is None:
        reply = "I couldn't find a close match in my FAQ collection. Please rephrase your question or contact the help desk."
    else:
        reply = result["answer"]
        reply += f"\n\n*Matched FAQ: “{result['matched_question']}” · Similarity: {result['score']:.2f}*"

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()
