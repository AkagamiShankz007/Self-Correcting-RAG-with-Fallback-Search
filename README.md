# Document CRAG

A document question-answering app that checks whether retrieved passages can answer the whole question. It searches the web when local evidence is partial, outdated, or missing. Compare baseline RAG and CRAG on the same reference questions to measure answer accuracy.

## Setup

Use Python 3.11 or 3.12 and install [Ollama](https://ollama.com/download). Open the Ollama app, or run `ollama serve` in a separate terminal if the server is stopped. From this folder run:

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. The optional environment variables are `OLLAMA_BASE_URL`, `OLLAMA_CHAT_MODEL`, and `OLLAMA_EMBED_MODEL`.

## 1st Iteration Promot
--------------
"Engineer a CRAG pipeline, using Ollama, llama 3.2,

Divide each of these into a separate cell, in case any cell crashes due to any error, make sure to highlight the error with a custome error message

Use python to build the pipeline.

The pipeline, must be able to load in built text and documents from the same source folder

Use Recursive chunking, with a size of 1000 overlap 150 and build a retriever with k=4 and all the chunks that were retrieved

Grader, using the same llama3.2 build a grader that is able to sit in between retrieval and generation, where the grader is able to tell if the chunks that it retrieved are relevant to the query or no. The output is binary, yes or no

If the answer is no, then using the same LLM rewrite the question as similar to a websearch query and send it to duckduckgo, the results must be similar to the query. Attempt this method twice, if it fails the 3rd time flag the user with a custom error message and what went wrong

Finally while you generate the answer , if the grader returns a yes, then generate output from the source file
If the grader returns a no, then use the fallback websearch to return the output.
Regardless while it answers make sure it answers only from the context it retains, either from the documents or the websearch..if no context is retained then respond with a "i couldn't find an answer to this question from the provided resources"
---------------------

## Demo

1. Upload `examples/demo_document.txt` and click **Index documents**.
2. Ask “When does the astronomy club meet?” to exercise local retrieval.
3. Ask “Who first walked on the Moon?” to exercise web fallback.
4. Open **Evaluate**, upload `examples/demo_questions.csv`, and run the comparison. Grade both answers against each reference to calculate accuracy and export the results.

To try the three-file sample pack, select the files from `examples/sample-pack/documents/` and click **Index documents**. Asking "When does the astronomy club meet?" should cite `club_handbook.txt` and give Fridays at 4:00 p.m. in Room 204 of the Orion Building with web search off.

Follow up with "Where is the meeting?" to get the room from the same local source. If several meetings are possible and there is no matching context, the app asks you to name the club or event.

Use text-based PDFs, UTF-8 text, or Markdown. The index is in memory. Upload and index the documents again after restarting the app.

## How it works

- Ollama embeds uploaded passages with `nomic-embed-text`. Chroma retrieves up to four passages.
- The same `llama3.2` model generates both baseline and CRAG answers. The baseline generates directly from the retrieved passages.
- CRAG can cite a clear meeting schedule directly from a sentence or a handbook section. For other questions, it scores each passage and checks complete coverage and freshness. It retries local retrieval with a rewritten query once when initial results are off-topic.
- Fallback searches DuckDuckGo and retrieves English Wikipedia article extracts to verify details omitted by short snippets. Both providers receive only the search query and return source links without an API key.
- CRAG grades the web snippets, cites the passages it uses, and displays the search status. If search fails or evidence stays insufficient, it abstains. Keyless search depends on provider availability and snippets can omit needed details.

## Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Upload, QA, and evaluation interface |
| `crag/documents.py` | Text extraction and chunking |
| `crag/backends.py` | Ollama, Chroma, and DuckDuckGo integration |
| `crag/pipeline.py` | Baseline and corrective routing |
| `crag/evaluation.py` | Reference CSV, paired runs, and export |
| `examples/` | Demo upload and reference questions |
| `tests/` | Automated routing and document tests |

Run automated tests with `python -m unittest discover -s tests -v`. These use controlled model and search responses. The demo exercises the live integrations after setup.
