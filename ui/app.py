"""
PaperTrail web interface (Streamlit). It talks to the PaperTrail API, so start that first:

    python -m uvicorn papertrail.api:app --port 8000        (terminal 1, from the project root)
    python -m streamlit run ui/app.py                       (terminal 2, from the project root)
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from papertrail.client import DEFAULT_URL, ClientError, PaperTrailClient  # noqa: E402

st.set_page_config(page_title="PaperTrail", page_icon=":page_facing_up:", layout="wide")

EXAMPLES = [
    "What role does HGF overexpression play in resistance to EGFR inhibitors?",
    "What accuracy did the Random Forest reach on the holdout set?",
    "How does osimertinib trigger AXL activation?",
]


def render_result(result: dict) -> None:
    if result["answered"]:
        st.markdown("#### Answer")
        st.write(result["answer"])
    else:
        st.warning(result["answer"])
        if result.get("ungrounded_figures"):
            st.caption("The reply was withheld because it contained figures that no retrieved passage has: "
                       + ", ".join(result["ungrounded_figures"]))

    if result["citations"]:
        st.markdown("**Sources**")
        for citation in result["citations"]:
            st.markdown(f"- **[{citation['marker']}]** {citation['doc']}, page {citation['page']}")
    elif result["answered"]:
        st.warning("This answer cites no passage, so treat it with caution.")
    if result.get("invalid_citations"):
        st.warning(f"The answer cites passages that do not exist: {result['invalid_citations']}")

    st.caption(f"{result['mode']} retrieval · {result['model']} · {result['duration_ms'] / 1000:.1f} s")

    with st.expander(f"Retrieved passages ({len(result['passages'])})"):
        for passage in result["passages"]:
            st.markdown(f"**{passage['marker']}** · {passage['doc']}, page {passage['page']} · similarity {passage['score']}")
            if passage["text"].startswith("Table on page"):
                st.code(passage["text"], language=None)
            else:
                st.text(passage["text"])


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.title("PaperTrail")
    st.caption("Questions about your papers, answered with page citations.")
    api_url = st.text_input("API address", os.environ.get("PAPERTRAIL_API", DEFAULT_URL))
    client = PaperTrailClient(api_url)

    try:
        with st.spinner("Connecting (the first call loads the models)..."):
            health = client.health()
            documents = client.documents()
    except ClientError as error:
        st.error(str(error))
        st.stop()

    st.success(f"Connected · {health['mode']} · {health['model']}")
    st.markdown(f"**Library** · {len(documents)} paper(s), {health['chunks']} passages")
    for document in documents:
        left, right = st.columns([5, 1])
        left.caption(f"{document['name']}  \n{document['chunks']} passages, {document['last_page']} pages")
        if right.button("✕", key=f"delete-{document['name']}", help=f"Remove {document['name']}"):
            try:
                client.delete(document["name"])
            except ClientError as error:
                st.error(str(error))
            else:
                st.rerun()

    st.divider()
    upload = st.file_uploader("Add a PDF", type=["pdf"])
    if upload is not None and st.button("Add to library"):
        try:
            with st.spinner("Reading and indexing the PDF..."):
                added = client.upload(upload.name, upload.getvalue())
        except ClientError as error:
            st.error(str(error))
        else:
            st.success(f"Added {added['document']} ({added['chunks']} passages)")
            st.rerun()

# ---------------------------------------------------------------- main page

ask_tab, history_tab = st.tabs(["Ask", "History"])

with ask_tab:
    st.header("Ask your papers")
    if not documents:
        st.info("The library is empty. Add a PDF in the sidebar to get started.")

    st.caption("Try one:")
    columns = st.columns(len(EXAMPLES))
    for column, example in zip(columns, EXAMPLES):
        if column.button(example, key=f"example-{example}"):
            st.session_state["question"] = example

    question = st.text_area("Your question", key="question", height=90)
    k = st.slider("Passages to retrieve", min_value=1, max_value=10, value=5)

    if st.button("Ask", type="primary", disabled=not question.strip() or not documents):
        try:
            with st.spinner("Searching and reading... a local model can take a minute or more"):
                result = client.ask(question.strip(), k)
        except ClientError as error:
            st.error(str(error))
        else:
            st.session_state.setdefault("session_log", []).insert(0, result)

    session_log = st.session_state.get("session_log", [])
    if session_log:
        st.divider()
        st.markdown(f"##### {session_log[0]['question']}")
        render_result(session_log[0])
        if len(session_log) > 1:
            st.divider()
            st.markdown("**Earlier in this session**")
            for earlier in session_log[1:]:
                with st.expander(earlier["question"]):
                    render_result(earlier)

with history_tab:
    st.header("History")
    try:
        rows = client.history(50)
    except ClientError as error:
        st.error(str(error))
        rows = []
    if rows:
        st.caption("Every question asked through the API, stored in PostgreSQL.")
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("No history yet. History needs the API to run with DATABASE_URL set to a PostgreSQL database.")
