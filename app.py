"""Phase 5: Streamlit chat interface for the Trier Study Assistant.

Run from the project root:
    streamlit run app.py
or double-click run_app.bat on Windows.
"""
import streamlit as st

from src.config import LLM_PROVIDER, get_llm_settings
from src.llm import LLMError
from src.rag import TOP_K, answer

st.set_page_config(page_title="Trier Study Assistant", page_icon="🎓", layout="centered")

EXAMPLES = [
    "Wie lange ist die Bearbeitungszeit der Masterarbeit?",
    "Wie oft darf ich eine Prüfung im Master wiederholen?",
    "How is the overall grade calculated in the Master?",
    "Can credits from another university be recognized?",
]

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    degree_choice = st.radio(
        "Degree programme",
        ["Auto-detect", "Master", "Bachelor"],
        help="Bachelor and Master have different rules. Auto-detect looks for "
        "'Master' or 'Bachelor' in your question and searches all documents otherwise.",
    )
    top_k = st.slider("Passages to retrieve", 3, 8, TOP_K, help="More passages = more context, slower answers.")
    show_all = st.toggle("Show all retrieved passages", value=False)

    st.divider()
    try:
        model = get_llm_settings()["model"]
        st.caption(f"🤖 Model: **{model}** via **{LLM_PROVIDER}**")
    except ValueError as error:
        st.error(str(error))
    st.caption("🔎 Embeddings: multilingual-e5-base (local)")
    st.caption("📚 Sources: APO Master 2025, FPO M.Sc. Informatik 2020, APO Bachelor")

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        "⚠️ A portfolio project, not an official service of Universität Trier. "
        "Answers can be wrong. Always check the cited regulation."
    )

DEGREE = {"Auto-detect": None, "Master": "master", "Bachelor": "bachelor"}[degree_choice]

# ---------- Header ----------
st.title("🎓 Trier Study Assistant")
st.write(
    "Ask questions about the **exam regulations of Universität Trier**, in German or English. "
    "Every answer cites the document, § section and page it comes from."
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_result(result: dict) -> None:
    """Show an answer with its sources."""
    if result.get("error"):
        st.error(result["error"])
        return
    st.markdown(result["answer"])
    if result["refused"]:
        st.info("No matching rule found in the documents, so the assistant did not guess.", icon="🙅")
    if result["uncited"]:
        st.warning("This answer cites no passage. Treat it with caution.", icon="⚠️")
    if result["sources"]:
        st.caption("**Sources**")
        for source in result["sources"]:
            with st.expander(f"[{source['n']}] {source['label']}"):
                st.write(source["text"])
                if source.get("score") is not None:
                    st.caption(f"Similarity: {source['score']}")
    if show_all and result.get("retrieved"):
        with st.expander("All retrieved passages"):
            for i, label in enumerate(result["retrieved"], start=1):
                st.write(f"[{i}] {label}")
    if result.get("degree"):
        st.caption(f"Searched in: {result['degree'].capitalize()} regulations")


# ---------- Chat history ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="🧑‍🎓" if message["role"] == "user" else "🎓"):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            render_result(message["result"])

# ---------- Example questions (only on an empty chat) ----------
clicked_example = None
if not st.session_state.messages:
    st.write("**Try an example:**")
    columns = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if columns[i % 2].button(example, key=f"example_{i}", use_container_width=True):
            clicked_example = example

# ---------- New question ----------
question = st.chat_input("Ask about exams, retakes, the thesis, grades …") or clicked_example
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Searching the regulations and writing an answer …"):
            try:
                result = answer(question, DEGREE, k=top_k)
            except LLMError as error:
                result = {"error": str(error)}
            except RuntimeError as error:  # e.g. empty vector store
                result = {"error": f"{error}"}
        render_result(result)
    st.session_state.messages.append({"role": "assistant", "result": result})
