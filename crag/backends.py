import json
import os
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from uuid import uuid4

from .documents import Passage


class Ollama:
    def __init__(self):
        self.url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.chat_model = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2")
        self.embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

    def _post(self, endpoint, payload):
        request = Request(self.url + endpoint, json.dumps(payload).encode(),
                          {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=180) as response:
                return json.load(response)
        except HTTPError as error:
            detail = error.read().decode(errors="replace")
            raise RuntimeError(f"Ollama returned HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"Cannot reach Ollama at {self.url}. Start Ollama and check the model names.") from error

    def chat(self, instruction, payload):
        # Constrain control decisions at decoding time so model prose or echoed
        # request metadata cannot be mistaken for an evaluator verdict.
        control = {}
        if "Score this passage" in instruction:
            control = {"type": "integer", "enum": [0, 1, 2]}
        elif "Return YES" in instruction:
            control = {"type": "string", "enum": ["YES", "NO"]}
        elif "Select the passage IDs" in instruction:
            control = {"type": "array", "items": {"type": "integer"}}
        elif "one short verbatim span" in instruction:
            control = {"type": "object", "properties": {"id": {"type": "integer"},
                       "quote": {"type": "string"}}, "required": ["id", "quote"]}
        evidence = "\n\n".join(f"[{item['id']}] {item['source']}\n{item['text']}"
                               for item in payload["evidence"])
        prompt = f"Today: {payload['today']}\nQuestion: {payload['question']}\nPassages:\n{evidence}"
        body = {
            "model": self.chat_model,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 8192},
            "messages": [{"role": "system", "content": instruction},
                         {"role": "user", "content": prompt}],
        }
        if control:
            body["format"] = control
        response = self._post("/api/chat", body)["message"]["content"].strip()
        return response.strip('"') if control else response

    def embed(self, texts):
        return self._post("/api/embed", {"model": self.embed_model, "input": texts})["embeddings"]


class VectorIndex:
    def __init__(self, passages, embed):
        import chromadb

        self.embed = embed
        self.size = len(passages)
        self.client = chromadb.EphemeralClient()
        self.collection = self.client.create_collection(
            f"crag-{uuid4().hex}", embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        try:
            for start in range(0, self.size, 32):
                batch = passages[start:start + 32]
                texts = [p.text for p in batch]
                self.collection.add(
                    ids=[str(start + i) for i in range(len(batch))],
                    documents=texts,
                    embeddings=embed(texts),
                    metadatas=[{"source": p.source} for p in batch],
                )
        except Exception:
            self.close()
            raise

    def close(self):
        self.client.delete_collection(self.collection.name)

    def retrieve(self, question):
        hits = self.collection.query(query_embeddings=self.embed([question]),
                                     n_results=min(4, self.size), include=["documents", "metadatas"])
        return [Passage(text, meta["source"])
                for text, meta in zip(hits["documents"][0], hits["metadatas"][0])]


def wikipedia_data(params):
    url = "https://en.wikipedia.org/w/api.php?" + urlencode({"action": "query", "format": "json", **params})
    request = Request(url, headers={"User-Agent": "DocumentCRAG/1.0 (educational document QA)"})
    with urlopen(request, timeout=12) as response:
        data = json.load(response)
    if "error" in data:
        raise ValueError(data["error"].get("info", "Wikipedia search failed"))
    return list(data.get("query", {}).get("pages", {}).values())


def topical_excerpt(text, query):
    paragraphs = [p.strip() for p in text.splitlines() if len(p.strip()) > 60]
    terms = {w for w in re.findall(r"[a-z]+", query.lower()) if len(w) >= 4}
    def score(p):
        words = set(re.findall(r"[a-z]+", p.lower()))
        return len(words & terms) + int("date" in terms and bool(re.search(r"\b\d{4}\b", p)))
    ranked = sorted(paragraphs, key=score, reverse=True)
    return "\n".join(dict.fromkeys([text.split("\n")[0][:1000], *(p[:1500] for p in ranked[:3])]))


def search_web(query):
    try:
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException
    except ImportError:
        duck_status = "DuckDuckGo client unavailable."
        hits = []
    else:
        try:
            hits = DDGS(timeout=12).text(query, max_results=5, backend="duckduckgo")
            duck_status = "No usable snippets."
        except (DDGSException, OSError) as error:
            duck_status = str(error)
            hits = []

    passages = []
    for hit in hits:
        url = hit.get("href", "")
        body = hit.get("body", "").strip()
        if urlparse(url).scheme in {"http", "https"} and body:
            passages.append(Passage(body[:1600], hit.get("title") or url, url))
    # Search snippets often cut off just before a date or definition. Retrieve
    # article introductions as well, using a single batched MediaWiki request.
    params = {"action": "query", "generator": "search", "gsrsearch": query,
              "gsrlimit": 5, "prop": "extracts", "exintro": 1, "explaintext": 1,
              "exlimit": 5, "redirects": 1, "format": "json"}
    try:
        # Proper names in the question can identify the relevant article even
        # when full-question search ranks incidental mentions first.
        names = re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)*\b",
                           re.sub(r"^(?:How|What|Where|When|Who|On|The)\s+", "", query))
        for name in [n for n in names if n not in {"On", "How", "When", "What", "Who", "The", "Under"}][:2]:
            for page in wikipedia_data({"titles": name, "prop": "extracts", "explaintext": 1, "redirects": 1}):
                if page.get("extract"):
                    passages.append(Passage(topical_excerpt(page["extract"], query), page["title"],
                                            f"https://en.wikipedia.org/?curid={page['pageid']}"))
        pages = wikipedia_data(params)
        for page in sorted(pages, key=lambda item: item.get("index", 0)):
            extract = page.get("extract", "").strip()
            if extract:
                passages.append(Passage(extract[:4500], page["title"],
                                        f"https://en.wikipedia.org/?curid={page['pageid']}"))
    except (OSError, ValueError, KeyError, TypeError) as error:
        if not passages:
            raise RuntimeError(f"DuckDuckGo: {duck_status} Wikipedia search: {error}") from error
    return passages
