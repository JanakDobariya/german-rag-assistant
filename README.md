# 🎓 Trier Study Assistant — a German RAG assistant

A retrieval-augmented generation (RAG) assistant that answers questions about
Universität Trier's exam regulations **in German or English**, cites the exact
**document, § section and page** for every answer, and **refuses** when the
regulations don't cover a question. It runs fully locally: free, offline after
setup, and no data leaves the machine.

![tests](https://github.com/JanakDobariya/german-rag-assistant/actions/workflows/tests.yml/badge.svg)

> **Example (real output, qwen2.5:3b on a laptop)**
> **Q:** *Wie lange ist die Bearbeitungszeit der Masterarbeit?*
> **A:** Die Bearbeitungszeit der Masterarbeit beträgt unter Berücksichtigung der Arbeit für parallel laufende Module sechs Monate [1].
> **[1]** APO Master (2025), § 15, p. 14

---

## Highlights
- **Grounded answers with citations.** The model may only use the retrieved passages and
  cites them as `[1]`, `[2]`. Citations point to the document, § and page.
- **Refuses instead of guessing.** Questions outside the regulations (e.g. cafeteria
  prices) get "Dazu finde ich … keine Antwort". Answers that cite nothing are flagged.
- **Cross-lingual search.** An English question finds the right German paragraph
  (multilingual-e5 embeddings).
- **Measured, not eyeballed.** 28-question evaluation set with retrieval and answer
  metrics. See [Evaluation](#-evaluation).
- **100 % local and free.** ONNX Runtime embeddings, ChromaDB, Ollama (`qwen2.5:3b`).
  OpenAI is supported as an alternative.
- **Chat UI** in Streamlit with expandable source passages and a degree filter.
- **Small-talk router.** Greetings and questions about the assistant ("Wer bist du?",
  "What can you answer?") get an instant reply with the model name and covered documents,
  instead of a refusal from the document search.

---

## How it works

```
 PDFs ─► load page by page ─► clean ─► chunk (+ page, § section) ─► embed (e5, ONNX) ─► ChromaDB
                                                                                           │
 Question ─► detect language + degree ─► embed as query ─► top-k passages ◄────────────────┘
                                                                   │
                                     numbered context + strict rules
                                                                   ▼
                                     LLM (Ollama / OpenAI) ─► answer [1][2] + sources
                                                                   │
                                     citation check: invalid / missing citations are flagged
```

| Step | File | What it does |
|---|---|---|
| Download | `src/download_docs.py` | Fetches the official PDFs and logs them in `data/sources.csv` |
| Ingest | `src/ingest.py` | Page-wise text, header/footer removal, hyphenation repair, § tracking, 300-word chunks with 50-word overlap |
| Embed | `src/embeddings.py` | `multilingual-e5-base` via ONNX Runtime: mean pooling + normalisation, no PyTorch |
| Store / search | `src/vector_store.py` | Persistent ChromaDB, cosine similarity, degree filter |
| Answer | `src/rag.py`, `src/llm.py` | Prompt with numbered passages, language-matched answers, citation validation |
| UI | `app.py` | Streamlit chat with sources, settings and examples |
| Evaluate | `src/evaluate.py` | Hit@k, MRR, answer correctness, citation accuracy, refusal rate |

---

## 🚀 Quick start (Windows)

**Prerequisites:** Python 3.10+,
[Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe),
and [Ollama](https://ollama.com).

```powershell
git clone https://github.com/JanakDobariya/german-rag-assistant.git
cd german-rag-assistant
setup.bat                                  # venv + packages + .env
ollama pull qwen2.5:3b                     # local LLM (~2 GB)
```
In `.env` set `LLM_PROVIDER=ollama` and `OLLAMA_MODEL=qwen2.5:3b`, then:
```powershell
.venv\Scripts\python.exe -m src.download_docs     # 1. get the regulations
rebuild_index.bat                                 # 2. chunk + embed + quick retrieval check
run_app.bat                                       # 3. chat at http://localhost:8501
```

| Script | Purpose |
|---|---|
| `run_app.bat` | Start the chat app in your browser |
| `rebuild_index.bat` | Re-chunk the PDFs, rebuild the vector store, run the retrieval evaluation |
| `run_evaluation.bat` | Full evaluation with the LLM (about 1 hour on a laptop CPU) |
| `run_quick_eval.bat` | 6-question answer check (~10 min), for prompt changes |
| `run_phase3.bat` / `run_phase4.bat` | Command-line demos of search and answering |
| `publish_to_github.bat` | Commit and push all changes, and install the CI workflow |

### Command line
```
python -m src.rag ask "Can I write my master thesis in English?"
python -m src.rag ask "Wie oft kann man wiederholen?" --degree bachelor
python -m src.vector_store search "Anerkennung von Leistungen"
python -m src.evaluate retrieval --k 1 3 5 8
pytest
```

### Docker (alternative)
```
docker compose up --build
docker compose exec ollama ollama pull qwen2.5:3b
```
Then open http://localhost:8501. The first start downloads the PDFs and builds the
index inside a volume. *The Docker setup is written but not yet tested.*

---

## 📊 Evaluation

`eval/questions.json` holds **24 answerable questions** (German and English, Master and
Bachelor) and **4 unanswerable ones**. Instead of hard-coding chunk IDs, each question
stores an *evidence* pattern: a phrase that only appears in the passage containing the
answer (e.g. `bis zu zweimal wiederholt`). So the ground truth stays valid when the
chunking changes. Every pattern was checked against the real documents.

### Retrieval (multilingual-e5-base, 101 chunks)

| top-k | Hit@k | MRR |
|---|---|---|
| 1 | 67 % | 0.67 |
| 3 | **96 %** | 0.79 |
| 5 | 96 % | 0.79 |
| 8 | 96 % | 0.79 |

The right passage is in the top 3 for 23 of 24 questions. The one miss is the
composition of the Informatik examination board: that rule sits in a short chunk of
the FPO that covers §§ 1–5 at once, so its embedding is diluted.

### Answers (qwen2.5:3b, top-5 passages)

| Metric | Broken prompt (v1) | **Final prompt** |
|---|---|---|
| Answer contains the expected fact | 12 % | **79 %** |
| Answer cites a passage | 88 % | 79 % |
| A cited passage is the right one | 71 % | 62 % |
| Wrongly refused (answer was in the documents) | 0 % | 17 % |
| Unanswerable questions correctly refused | 100 % | **100 %** |
| Average time per answer (laptop CPU) | 86 s | 85 s |

**What this shows.** With a reliable prompt, a 3-billion-parameter model on a laptop
answers about four out of five questions correctly. It refused every question outside
the regulations (cafeteria prices, semester fee, library hours, visas) and never made
up an answer. Its typical failure is being *too cautious*: in 4 of 24 cases it refused
although the passage was retrieved (17 %). Mixed-language cases are hardest (English
question, German passage). One answer was wrong in substance ("nur einmal" instead
of "bis zu zweimal"), which is why the UI always shows the cited passage. The
"cited the right passage" score is a strict lower bound: it only counts the single
passage that holds the evidence phrase, although overlapping chunks often contain
the same rule.

**Caveat on the metric.** "Answer correct" checks for expected keywords (e.g.
"sechs Monate", "twice"). That is cheap and reproducible, but it can miss
paraphrases and occasionally count a vague answer as correct. An LLM-as-judge
comparison is listed under next steps.

Full per-question results: [`eval/results.md`](eval/results.md).

---

## 🔧 Engineering decisions and lessons learned

| Problem | Decision |
|---|---|
| `CERTIFICATE_VERIFY_FAILED` when downloading on Windows | `truststore` uses the Windows certificate store. Verification stays on. |
| PyTorch would not load (`WinError 126`) | Run the embedding model with **ONNX Runtime** instead: same vectors, far lighter. Root cause turned out to be the missing Visual C++ Redistributable, which ONNX Runtime also needs. |
| Ollama's OpenAI endpoint can't set the context window, so long German prompts were at risk of being cut | Call Ollama's native `/api/chat` with `num_ctx = 8192` |
| Wrong § tags: cross-references like "§ 16 Abs. 2 gilt entsprechend" starting a PDF line were read as new headings | Heading regex now rejects `Abs.`, `Satz`, `Nr.`, `HochSchG` …. The Bachelor thesis chunk moved from a wrong § 16 to the correct § 15. Covered by tests. |
| Bachelor and Master rules got mixed in results | Degree detection from the question plus a sidebar filter. Over-fetch, then filter by document. |
| The small model answered vaguely ("…wenn die Wiederholungsmöglichkeiten ausgeschöpft sind") | Prompt rule: the first sentence must answer directly (number, time limit, yes/no) |
| The small model cited `[16]` (a § number) instead of a passage number | Prompt states the valid range. Code drops invalid citations and flags uncited answers in the UI. |
| **Prompt regression caught by the evaluation.** Adding example answers and a final "cite only 1–N" line made the 3B model reply with just `[1]`, or copy the example sentence word for word. Answer accuracy fell to 12 %. | No example answers in the prompt. The prompt now *ends* with "Answer in German, in complete sentences, with citations:". Replies without text are retried once, and bracketed refusals are normalised. Full re-run: **79 %** correct, 100 % correct refusals. |
| e5 similarity scores sit close together (≈ 0.78–0.89) | No score cut-off for "not found". The LLM prompt handles refusals, and the evaluation measures them. |

---

## ⚠️ Known limitations
- **Small local model.** `qwen2.5:3b` runs on a laptop CPU (about 1.5 min per answer).
  It gets ~79 % of test questions right but is sometimes over-cautious (17 % wrongful
  refusals) and occasionally misreads a rule. Always check the cited passage. Switching `.env` to a larger Ollama model or OpenAI
  needs no code changes.
- **Tables** in the PDFs are flattened into running text.
- **Chunks never span pages.** Citations are exact, but a rule continuing onto the next
  page is split.
- **Only three documents** (general Master and Bachelor regulations, FPO M.Sc.
  Informatik). Module handbooks and other programmes are not included yet.
- **Regulations change.** Always check the official, current version.

## 🗺️ Next steps
- Reduce over-refusals (17 %): try a larger model (`qwen2.5:7b`, or OpenAI via `.env`) and compare with `run_evaluation.bat`.
- LLM-as-judge scoring next to the keyword check.
- Hybrid search (BM25 + vectors) and a cross-encoder reranker to raise Hit@1.
- More documents (module handbooks, FAQ pages) with per-programme filters.
- Layout-aware PDF parsing for tables.
- Compare chunk sizes and models in the evaluation (`--k`, `EMBED_MODEL`, `OLLAMA_MODEL`).

---

## Project structure
```
german-rag-assistant/
├── app.py                    # Streamlit chat UI
├── src/
│   ├── config.py             # settings from .env (Ollama or OpenAI)
│   ├── download_docs.py      # Phase 1: fetch PDFs
│   ├── ingest.py             # Phase 2: clean + chunk with § and page
│   ├── embeddings.py         # Phase 3: ONNX multilingual-e5 embedder
│   ├── vector_store.py       # Phase 3: ChromaDB build + search
│   ├── llm.py                # Phase 4: Ollama / OpenAI chat
│   ├── rag.py                # Phase 4: retrieval + prompt + citations
│   └── evaluate.py           # Phase 6: metrics + report
├── eval/                     # questions.json (ground truth), results.md
├── tests/                    # pytest: 29 tests, run on every push (GitHub Actions)
├── data/                     # sources.csv (PDFs and index are not committed)
├── Dockerfile, docker-compose.yml, docker/
└── *.bat                     # one-click Windows scripts
```

## Tech stack
Python · pypdf · ONNX Runtime · multilingual-e5-base · ChromaDB · Ollama (qwen2.5:3b) /
OpenAI · Streamlit · pytest · GitHub Actions · Docker

## Disclaimer
A learning and portfolio project, not an official service of Universität Trier.
Answers can be wrong. For binding information, always check the official regulations.
