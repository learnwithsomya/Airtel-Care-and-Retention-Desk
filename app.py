"""Offline Streamlit console for the Airtel Care grounded assistant."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import Retriever, answer_question, build_chunks

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_retriever(strategy: str) -> Retriever:
    kb_df = pd.read_csv(ROOT / "data" / "kb_articles.csv", dtype=str, keep_default_na=False)
    chunks = build_chunks(kb_df, strategy)
    return Retriever(chunks)


def load_choice() -> dict:
    choice_path = ROOT / "outputs" / "rag_choice.json"
    if choice_path.exists():
        return json.loads(choice_path.read_text(encoding="utf-8"))
    return {"strategy": "article", "k": 3, "threshold": 0.30}


def main() -> None:
    st.title("Airtel Care Desk Assistant")

    choice = load_choice()
    retriever = load_retriever(choice["strategy"])

    if "history" not in st.session_state:
        st.session_state.history = []

    question = st.text_input("Ask the care desk", key="question")
    if st.button("Ask", key="ask"):
        decision = guard(question)
        if decision != "allow":
            msg = f"Blocked: {decision}"
            st.warning(msg)
            st.session_state.history.append({"question": question, "outcome": msg})
        else:
            answer, _ = answer_question(
                retriever,
                question,
                k=int(choice["k"]),
                threshold=float(choice["threshold"]),
            )
            if answer in (FALLBACK, REFUSAL):
                st.error(answer)
                st.session_state.history.append({"question": question, "outcome": answer})
            else:
                st.success(answer)
                st.session_state.history.append({"question": question, "outcome": answer})

    for item in st.session_state.history:
        st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
        st.sidebar.divider()


if __name__ == "__main__":
    main()
