# Self-Correcting RAG with Fallback Search

Document CRAG is a Streamlit app that answers questions from uploaded documents or a Hugging Face quiz dataset. It checks whether retrieved passages support the answer, retries retrieval with a rewritten query when needed, and searches the web when local evidence is insufficient. The app shows citations, the route taken, and whether web search was used.

## Run locally

Install Python 3.11 or 3.12 and [Ollama](https://ollama.com/download). Open the Ollama app to start its server. If you use Ollama from the terminal, run `ollama serve` in a separate terminal.

Run these commands from the repository root in PowerShell.

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). On macOS or Linux, use `.venv/bin/python` in the last two commands. You can override the defaults with `OLLAMA_BASE_URL`, `OLLAMA_CHAT_MODEL`, and `OLLAMA_EMBED_MODEL`.

## Choose a document source

| Source | Steps |
| --- | --- |
| **Upload documents** | Select text-based PDF, TXT, or Markdown files and click **Index documents**. Use [the sample documents](examples/sample-pack/documents) for a quick demo. |
| **Hugging Face quiz dataset** | Select **Hugging Face quiz dataset**, choose a split and row, and click **Index documents**. The app fetches one row of [`fauzanrrizky/generate-quiz-dataset`](https://huggingface.co/datasets/fauzanrrizky/generate-quiz-dataset), indexes its source material, and loads its questions and answer key into **Evaluate**. |

The index is stored in memory, so re-index the source after restarting the app. Dataset downloads and web fallback require internet access.

## Demo video

[Download the Document CRAG demo video (MP4)](https://media.githubusercontent.com/media/AkagamiShankz007/Self-Correcting-RAG-with-Fallback-Search/main/Demo_video.mp4).

## Try the sample questions

Index all three files in [`examples/sample-pack/documents`](examples/sample-pack/documents), then open **Ask**.

| Question | Expected behavior |
| --- | --- |
| When does the astronomy club meet? | Answers from the handbook. Fridays at 4:00 p.m., with web search off. |
| Where is the meeting? | After the previous question, uses the same club context to find Room 204 of the Orion Building. |
| Who first walked on the Moon? | Falls back to web evidence if the local documents lack the answer. |

## How corrective retrieval works

1. The app extracts text and splits it into passages of up to 1,000 characters with a 150-character overlap. Ollama embeds them with `nomic-embed-text`, and Chroma retrieves up to four passages by cosine similarity.
2. The pipeline checks relevance, coverage, and freshness. It can cite explicit evidence directly or use `llama3.2` to generate an answer from the selected passages. If the initial passages are off-topic, it can rewrite the query and retry local retrieval.
3. For general web fallback, the app uses DuckDuckGo and Wikipedia without an API key. Dedicated sources handle supported live lookups such as exchange rates. If the available evidence still cannot support an answer, the app says so.

## Compare baseline RAG and CRAG

1. Open **Evaluate**. For uploaded documents, select a UTF-8 CSV with `question` and `reference` columns, such as [`examples/sample-pack/questions.csv`](examples/sample-pack/questions.csv). The quiz dataset mode fills in its own questions and references.
2. Click **Run comparison**. Baseline RAG generates directly from retrieved passages. CRAG also checks the evidence and can retry retrieval or search the web. Both use the same generation model.
3. Grade each answer against the reference. The app calculates accuracy over questions graded for both systems. Download the CSV for answers, grades, response times, and routing details.

## Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit interface for indexing, questions, and evaluation |
| `crag/documents.py` | Text extraction and passage splitting |
| `crag/backends.py` | Ollama, Chroma, DuckDuckGo, and Wikipedia |
| `crag/pipeline.py` | Baseline RAG, evidence checks, and corrective routing |
| `crag/current_facts.py` | Live lookups for supported questions |
| `crag/quiz_dataset.py` | Hugging Face quiz loading and parsing |
| `crag/evaluation.py` | Paired comparisons and CSV export |
| `examples/` | Sample documents and reference answers |
| `tests/` | Automated tests |

Run the tests from the repository root.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
