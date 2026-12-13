# Trier Study Assistant — German RAG Assistant

A retrieval-augmented generation (RAG) assistant that answers questions about
Universität Trier's exam regulations in German or English, and cites the exact
document, page and § section every answer comes from.

> **Status:** Phases 0–3 done and tested on real data (setup, documents, chunking, vector search).
> Next up: Phase 4, answer generation with citations.

---

## Why this project
Large language models are good at language but unreliable on specific, local
rules: ask a general chatbot how often you may retake an exam at Universität Trier
and it will often guess. This project grounds every answer in the official
regulations, says "I don't know" when the documents don't cover a question, and
measures answer quality with a proper evaluation set instead of just eyeballing it.

It is also a practical exercise in the skills behind real-world AI assistants:
document processing, multilingual embeddings, vector search, prompt design,
hallucination control and evaluation.

---

## How it works

```
 PDFs ──► load page by page ──► clean ──► chunk (+ page, § section) ──► embed ──► ChromaDB
                                                                                    │
 Question ──► embed as query ──► top-k similar chunks ◄─────────────────────────────┘
                                         │
                                         ▼
                        LLM writes answer from chunks only  ──►  answer + citations
                                   (Phase 4, coming next)
```

---

## What has been built so far

### ✅ Phase 0 — Project setup
- Clean repo structure (`src/`, `data/`, `tests/`, `notebooks/`).
- `setup.bat` for one-click setup on Windows (virtual environment, packages, `.env`).
- `src/config.py` loads settings from `.env`. One code path supports both
  **OpenAI** and **Ollama** (free and local), because Ollama offers an
  OpenAI-compatible API.
- `src/hello_llm.py`: a sanity check that sends one German question to the LLM.

### ✅ Phase 1 — Source documents
`src/download_docs.py` downloads the official PDFs into `data/raw/` and logs the
title, URL and download date of each one in `data/sources.csv`:

| Document | Source |
|---|---|
| Allgemeine Prüfungsordnung für die Masterstudiengänge (reading version, as of 01.08.2025) | uni-trier.de |
| Fachprüfungsordnung Master Informatik (1-Fach), 2020 | uni-trier.de |
| Allgemeine Prüfungsordnung für die Bachelorstudiengänge | uni-trier.de |

*Lesson learned:* Python on Windows often fails HTTPS downloads with
`CERTIFICATE_VERIFY_FAILED`. The script uses `truststore` (the Windows certificate
store) and falls back to `certifi`. Certificate checks stay switched on.

*Lesson learned:* PyTorch failed to load on Windows (`WinError 126`, missing DLL
dependencies). Instead of depending on system libraries, the embedding model now runs
through ONNX Runtime, which ChromaDB already needs, so there is one fewer heavy
dependency and the setup is easier to reproduce.

*Lesson learned:* ONNX Runtime then failed in the same way (`DLL load failed`). The
real cause was the missing **Microsoft Visual C++ Redistributable (x64)**, which
PyTorch and ONNX Runtime both need on Windows. Installing it fixed the problem.

### ✅ Phase 2 — Loading, cleaning and chunking
`src/ingest.py` turns PDFs into searchable chunks:
1. **Load** each PDF page by page with `pypdf`, so every chunk knows its page.
2. **Clean:** remove headers and footers that repeat at the top or bottom of most
   pages (e.g. "Nr. 71 / Seite 24 VERKÜNDUNGSBLATT …"), rejoin words hyphenated
   across line breaks (`Prüfungs-\nanspruch` → `Prüfungsanspruch`) and normalise
   whitespace.
3. **Track sections:** remember the latest `§ n` heading (also across page breaks),
   so answers can cite "§ 4, page 3".
4. **Chunk** into windows of about 300 words with 50 words of overlap. Chunks stop at
   page boundaries so each one maps to a single page.

**Result:** 3 PDFs → **101 chunks** (min 75, avg 237, max 300 words), saved as JSON
lines in `data/processed/chunks.jsonl`. A manual check of sample chunks showed clean
text with correct section tags.

### ✅ Phase 3 — Embeddings and vector search
`src/vector_store.py`:
- Embeds chunks locally with **`intfloat/multilingual-e5-base`**: free, offline
  after a one-time download of about 1 GB, and German and English share one vector
  space, so an English question can find a German passage.
- Runs the model through **ONNX Runtime** (`src/embeddings.py`) instead of PyTorch:
  tokenize → run the ONNX model → mean pooling over real (non-padding) tokens →
  normalise. Same vectors as sentence-transformers, a much lighter dependency.
- Adds the `passage:` / `query:` prefixes that e5 models expect.
- Normalises vectors, so the score shown is cosine similarity (1.0 = same meaning).
- Stores vectors, text and metadata (file, page, sections) in a persistent
  **ChromaDB** database at `data/processed/chroma_db`. Rebuilding starts from a clean
  collection, so no stale chunks are left behind.
- Command-line search to inspect the top-k chunks for any question, plus a `demo`
  command and `run_phase3.bat` that run preset German and English questions.

**First results** (top-3 retrieval, 101 chunks):

| Question | Best hit | Verdict |
|---|---|---|
| Wie lange ist die Bearbeitungszeit der Masterarbeit? | APO Master, p. 14, § 15 *Masterarbeit* (0.89) | ✅ right section |
| Can credits from another university be recognized? *(English)* | APO Master, p. 7, § 9 *Anerkennung* (0.79) | ✅ cross-lingual works |
| How is the final grade calculated? *(English)* | APO Master, p. 16, § 16 grade scale (rank 2, 0.79) | ✅ found, not first |
| Wie oft darf ich eine Prüfung wiederholen? | retake-related passages in § 13 / § 16 (0.86) | ⚠️ related, but no chunk states the number of retakes directly |

Observations for Phase 4 and Phase 6:
- Bachelor and Master rules are mixed in the results, so the assistant needs to know
  (or ask) which degree the user means, e.g. via a metadata filter on `file_name`.
- e5 similarity scores sit close together (about 0.78–0.89), so a fixed score cut-off
  for "no answer found" won't be reliable. The LLM prompt has to handle refusals.

### 🧪 Tests
`pytest` covers config handling, chunk overlap, header removal, hyphenation repair,
section tracking across pages, e5 prefixes and the distance-to-similarity conversion.

---

## Roadmap — what comes next

### Phase 4 — Answer generation with citations
- Retrieve the top-k chunks → build a prompt that says "answer only from this
  context, cite file, page and §, and say so if the answer isn't there" → LLM →
  answer plus a source list.
- Answer in the language of the question (German or English).
- Test questions the documents *don't* answer and make sure the bot refuses
  instead of hallucinating.

### Phase 5 — User interface
- Streamlit chat app: question box, answer, and expandable source snippets.
- Optional FastAPI endpoint (`/ask`) so other systems can call the assistant.

### Phase 6 — Evaluation (the part most student RAG projects skip)
- A test set of 30–50 questions with expected answers and sources, including
  trick questions that have no answer in the documents.
- Metrics: retrieval hit rate@k, answer correctness and faithfulness (RAGAS or
  LLM-as-judge), and refusal rate on unanswerable questions.
- Experiments with a results table: chunk size (150 / 300 / 500 words),
  embedding model (e5-small vs e5-base vs OpenAI), top-k, and reranking.

### Phase 7 — Polish and publish
- Dockerfile / Docker Compose for one-command setup.
- Demo GIF, architecture diagram and evaluation results in this README.
- More unit tests and a GitHub Actions workflow that runs them.

### Further ideas
- **Better table handling:** PDF tables are currently flattened into running text
  (see limitations). Try `pdfplumber` or layout-aware parsing.
- **More documents:** module handbooks, FAQ pages, other degree programmes.
- **Hybrid search:** combine vector search with BM25 keyword search, which helps
  with exact terms like "§ 16" or "Freiversuch".
- **Fully local mode:** run the LLM through Ollama as well, so no data leaves the
  machine (relevant for GDPR-sensitive organisations).
- **Follow-up projects:** a customer-service agent with tool calling, and a voice
  bot (Whisper → LLM → text-to-speech).

---

## Known limitations
- **Tables** are flattened into text, so cell values can end up mid-sentence.
- **Chunks never span pages.** That makes citations clean, but a rule that
  continues onto the next page is split across two chunks (overlap only works
  within a page).
- **Section detection** relies on the `§ n` pattern. Annexes (Anlagen) without §
  headings get no section tag.
- **Regulations change.** The assistant only knows the downloaded versions. Always
  check the official source for binding information.

---

## Project structure
```
German_RAG_assistant/
├── data/
│   ├── raw/                 # original PDFs (not committed)
│   ├── processed/           # chunks.jsonl, chroma_db/ (not committed)
│   └── sources.csv          # where each document came from
├── notebooks/               # experiments and exploration
├── src/
│   ├── config.py            # settings from .env (OpenAI or Ollama)
│   ├── hello_llm.py         # Phase 0: LLM sanity check
│   ├── download_docs.py     # Phase 1: fetch source PDFs
│   ├── ingest.py            # Phase 2: load, clean, chunk
│   ├── embeddings.py        # Phase 3: ONNX multilingual-e5 embedder
│   └── vector_store.py      # Phase 3: embed + Chroma search
├── tests/                   # pytest tests
├── .env.example             # copy to .env and fill in
├── requirements.txt
├── run_phase3.bat           # build vector store + demo searches, logs to data/processed
└── setup.bat                # one-click setup on Windows
```

---

## Setup (Windows)
1. Install Python 3.10+ from python.org (tick "Add Python to PATH") and the
   [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe).
2. Run `setup.bat`, or by hand:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   copy .env.example .env
   ```
3. Edit `.env`:
   - **OpenAI:** `LLM_PROVIDER=openai` plus your `OPENAI_API_KEY`.
   - **Ollama (free, local):** install from ollama.com, run `ollama pull llama3.1`,
     set `LLM_PROVIDER=ollama`.

## Usage
```
python -m src.hello_llm                       # Phase 0: check the LLM connection
python -m src.download_docs                   # Phase 1: download PDFs to data/raw
python -m src.ingest --show 3                 # Phase 2: chunk + print 3 samples
python -m src.vector_store build              # Phase 3: embed + store in Chroma
python -m src.vector_store search "Wie oft darf ich eine Prüfung wiederholen?"
python -m src.vector_store demo               # preset German + English questions
pytest                                        # run all tests
```

## Tech stack
Python · pypdf · ONNX Runtime (multilingual-e5) · ChromaDB ·
OpenAI API or Ollama · LlamaIndex · Streamlit · pytest

## Disclaimer
This is a learning and portfolio project. Answers can be wrong. For binding
information, always refer to the official regulations of Universität Trier.
