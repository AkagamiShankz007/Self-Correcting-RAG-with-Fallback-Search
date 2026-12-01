from time import perf_counter

import streamlit as st

from crag.backends import Ollama, VectorIndex, search_web
from crag.documents import load_uploads
from crag.evaluation import csv_results, read_cases, run_cases
from crag.pipeline import CorrectiveRAG


from crag.quiz_dataset import load_quiz


def show_answer(result):
    st.markdown(result.text)
    st.write(f"Web search performed: {'Yes' if result.web_searched else 'No'}")
    if result.search_query:
        st.caption(f"Search query: {result.search_query}")
        st.caption(result.search_status)
    if result.sources:
        with st.expander("Passages reviewed"):
            for number, passage in enumerate(result.sources, 1):
                st.text(f"[{number}] {passage.source}")
                if passage.url:
                    st.link_button("Open source", passage.url)
                st.text(passage.text)


st.set_page_config(page_title="Document CRAG", page_icon="📚")
st.title("Document CRAG")
st.caption("Ask questions about uploaded documents. CRAG searches the web when local evidence is insufficient.")
source = st.radio("Document source", ["Upload documents", "Hugging Face quiz dataset"], horizontal=True)
use_quiz = source == "Hugging Face quiz dataset"
if use_quiz:
    split = st.text_input("Dataset split", value="train").strip()
    row_number = st.number_input("Quiz row", min_value=1, value=1, step=1)
    selection = (source, split, row_number)
    ready = bool(split)
else:
    files = st.file_uploader("Upload documents", type=["pdf", "txt", "md"], accept_multiple_files=True)
    uploads = [(file.name, file.getvalue()) for file in files]
    selection = (source, uploads)
    ready = bool(uploads)
st.caption("Web sources include DuckDuckGo, Wikipedia, Frankfurter exchange rates.")

if st.button("Index documents", disabled=not ready):
    try:
        with st.spinner("Extracting text and building the index…"):
            cases = []
            if use_quiz:
                material, cases = load_quiz(split, row_number - 1)
                uploads = [(f"quiz-{split}-{row_number}.md", material.encode("utf-8"))]
            passages = load_uploads(uploads)
            ollama = Ollama()
            index = VectorIndex(passages, ollama.embed)
        previous_index = st.session_state.get("index")
        st.session_state.update(index=index, ollama=ollama, indexed_source=selection, quiz_cases=cases)
        st.session_state.pop("answer", None)
        st.session_state.pop("evaluation", None)
        if previous_index is not None:
            previous_index.close()
    except Exception as error:
        st.error(str(error))

index = st.session_state.get("index")
if index is None or st.session_state.get("indexed_source") != selection:
    st.info("Choose your source and click Index documents.")
    st.stop()

st.success(f"Indexed {index.size} passages.")
pipeline = CorrectiveRAG(index.retrieve, Ollama().chat, search_web)
qa, evaluation = st.tabs(["Ask", "Evaluate"])

with qa:
    with st.form("ask"):
        question = st.text_input("Question")
        submitted = st.form_submit_button("Ask CRAG")
    if submitted:
        previous = st.session_state.pop("answer", None)
        try:
            with st.spinner("Checking evidence and preparing an answer…"):
                start = perf_counter()
                result = pipeline.answer(question, previous_answer=previous[1] if previous else None)
                st.session_state.answer = (question, result, perf_counter() - start)
        except Exception as error:
            st.error(str(error))
    if "answer" in st.session_state:
        asked, answer, elapsed = st.session_state.answer
        st.text(asked)
        show_answer(answer)
        st.caption(f"Route: {answer.route} · {elapsed:.1f} s")

with evaluation:
    if use_quiz:
        cases = st.session_state.quiz_cases
        st.write(f"Compare both systems on the {len(cases)} questions from this quiz.")
        comparison_ready = bool(cases)
    else:
        st.write("Upload a UTF-8 CSV with question and reference columns.")
        cases_file = st.file_uploader("Reference questions", type=["csv"])
        comparison_ready = cases_file is not None
    if st.button("Run comparison", disabled=not comparison_ready):
        st.session_state.pop("evaluation", None)
        try:
            if not use_quiz:
                cases = read_cases(cases_file.getvalue())
            with st.spinner("Running baseline RAG and CRAG…"):
                rows = run_cases(pipeline, cases)
            st.session_state.evaluation = rows
            st.session_state.run_id = st.session_state.get("run_id", 0) + 1
        except Exception as error:
            st.error(str(error))
    if "evaluation" in st.session_state:
        graded = []
        rows = st.session_state.evaluation
        for i, row in enumerate(rows, 1):
            with st.expander(f"{i}. {row['question']}", expanded=i == 1):
                st.text("Reference: " + row["reference"])
                st.text("Baseline: " + row["baseline"])
                st.text("CRAG: " + row["crag"])
                st.caption(f"Web search performed: {'Yes' if row['web_searched'] else 'No'} · Route: {row['route']}")
                graded_row = dict(row)
                for method in ("baseline", "crag"):
                    score = st.selectbox(f"{method.upper()} grade", ["Pending", "Correct", "Incorrect"],
                                         key=f"{st.session_state.run_id}-{i}-{method}")
                    graded_row[method + "_correct"] = {"Pending": None, "Correct": 1, "Incorrect": 0}[score]
                if all(graded_row[key] is not None for key in ("baseline_correct", "crag_correct")):
                    graded.append(graded_row)
        n = len(graded)
        st.caption(f"Paired questions graded: {n}/{len(rows)}")
        if n:
            left, right = st.columns(2)
            left.metric("Baseline accuracy", f"{sum(r['baseline_correct'] for r in graded)/n:.1%}")
            right.metric("CRAG accuracy", f"{sum(r['crag_correct'] for r in graded)/n:.1%}")
            st.download_button("Download graded results", csv_results(graded), "crag_results.csv", "text/csv")
