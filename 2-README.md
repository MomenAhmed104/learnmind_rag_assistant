<div align="center">

# LearnMind

**An Arabic study assistant that answers only from the course book.**

A retrieval-augmented generation (RAG) system for Arabic course material, built with LangGraph, FAISS and OpenAI.<br>
It rewrites follow-up questions, filters retrieval by course, keeps saved conversations, and was evaluated with RAGAS on 214 questions.

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-pipeline-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![FAISS](https://img.shields.io/badge/FAISS-vector%20search-0467DF)](https://github.com/facebookresearch/faiss)
[![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4o--mini-412991?logo=openai&logoColor=white)](https://platform.openai.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![RAGAS](https://img.shields.io/badge/Evaluated%20with-RAGAS-2E7D32)](https://github.com/explodinggradients/ragas)

<br>

<img src="site/app-chat.png" alt="LearnMind answering an Arabic question about the TETRA radio system, with the course filter above the chat" width="900">

<sub>The Streamlit app answering a communications question. The course pills above the chat limit retrieval to the selected books.</sub>

</div>

---

## Contents

- [Overview](#overview)
- [Key features](#key-features)
- [Architecture](#architecture)
- [Evaluation](#evaluation)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Usage](#usage)
- [Engineering decisions](#engineering-decisions)
- [Limitations and future work](#limitations-and-future-work)

---

## Overview

General-purpose chatbots answer course questions from whatever they learned in pre-training. For students that is a problem: the answer can sound right and still contradict the book they will be examined on. Arabic adds more friction: diacritics, several forms of alif, and long-form textbook prose that splits poorly into fixed-size chunks.

LearnMind restricts the model to the course books. Each question goes through a two-step LangGraph pipeline:

1. **Rewrite.** The question is rewritten into a self-contained search query using the conversation history, so short follow-ups such as *"وما التقنية التي يعتمد عليها؟"* still retrieve the right pages.
2. **Retrieve, then answer.** The 10 nearest passages are fetched from a FAISS index, filtered to the courses the student selected, and the answer is generated from those passages only.

It ships with three Arabic course books:

| Course | Arabic title | Passages in the index |
|---|---|:---:|
| Geographic Information Systems | نظم المعلومات الجغرافية | 126 |
| Principles of Communications | مبادئ الاتصالات | 115 |
| Modern Technologies and Data Science | التقنيات الحديثة وعلم البيانات | 97 |
| **Total** | | **338** |

Indexing and retrieval are not tied to these three subjects: any book saved as a `.txt` file in `data/text_data/` is chunked, embedded and searchable (see [Adding a course](#adding-a-course)). Two places do still name the three courses above: the answer prompt in `prompt.py`, which tells the model to stay inside them, and the `COURSES` list and starter questions in `streamlit_app.py`. Adding a fourth course means editing those as well.

---

## Key features

| | |
|---|---|
| **Grounded answers** | The generation prompt restricts the model to the retrieved passages and the three course subjects. |
| **History-aware query rewriting** | A separate low-temperature LLM call turns each message plus the chat history into a precise retrieval query. |
| **Semantic chunking for Arabic** | Books are split where the meaning shifts (embedding-gradient breakpoints), not at fixed character counts, then cleaned of diacritics and alif variants. |
| **Course-scoped retrieval** | Every passage carries its source course as metadata; students pick one or more courses to search. |
| **Persistent conversations** | Accounts, messages and named conversations are stored in SQLite and listed in the sidebar. |
| **Right-to-left chat UI** | A custom-styled Streamlit interface built for Arabic reading, with suggested starter questions per course. |
| **Measured, not assumed** | A RAGAS evaluation over 214 reference Q&A pairs, plus ROUGE with AraBERT tokenization and a manual review set, including Saudi-dialect questions. |
| **Tracing** | LangSmith tracing is wired in through environment variables. |

---

## Architecture

### Indexing (runs once, on first start)

```mermaid
flowchart LR
    A["Course books<br/>data/text_data/*.txt"] --> B["SemanticChunker<br/>gradient breakpoints<br/>min 300 chars"]
    B --> C["Arabic cleanup<br/>strip diacritics<br/>normalise alif<br/>collapse whitespace"]
    C --> D["Tag metadata<br/>educational_material = file name"]
    D --> E["text-embedding-3-large"]
    E --> F[("FAISS index<br/>data/text_data_faiss_index")]
    D --> G["data/text_data.json<br/>passage snapshot"]
```

If `data/text_data_faiss_index/` exists it is loaded; otherwise every `.txt` file in `data/text_data/` is chunked concurrently (`asyncio.to_thread` per file) and the index is built and saved.

### Answering a question

```mermaid
flowchart TB
    U(["Student question<br/>+ selected courses"]) --> S["Streamlit app<br/>streamlit_app.py"]
    S -->|"sync_rag_interface()"| G

    subgraph G["LangGraph StateGraph (RAG_chatbot.py)"]
        direction TB
        R1["retrieve_context"] --> R2["generate_answer"]
    end

    R1 -.->|"1 · rewrite query<br/>gpt-4o-mini, T=0.2"| L1["OpenAI"]
    R1 -.->|"2 · similarity_search k=10"| V[("FAISS")]
    R1 -.->|"3 · keep passages from<br/>selected courses"| R1
    R2 -.->|"grounded prompt<br/>gpt-4o-mini, T=0.5"| L2["OpenAI"]

    G --> S
    S --> DB[("SQLite<br/>chat_history.db")]
    S --> A(["Answer in Arabic"])
```

The graph state (`RAGChatbotState`) carries the question, the rewritten query, the retrieved `Document`s, the chat history, the course filter and the answer, so every node reads and writes one typed object.

---

## Evaluation

The full workflow is in [`Eval_NB.ipynb`](Eval_NB.ipynb). Reference question/answer pairs were written from each book ([`Evaluation data/source Q&A data/`](Evaluation%20data/source%20Q%26A%20data/)), every question was run through the same LangGraph pipeline the app uses, with the matching course selected, and the outputs were scored with **RAGAS** using `gpt-4o-mini` as the judge and `text-embedding-3-large` for embeddings.

| Metric | Communications<br/>(70 Q) | Data Science<br/>(54 Q) | GIS<br/>(90 Q) | **All 214 Q** |
|---|:---:|:---:|:---:|:---:|
| Context recall ↑ | 0.956 | 0.880 | 0.958 | **0.938** |
| Faithfulness ↑ | 0.862 | 0.861 | 0.926 | **0.889** |
| Context precision (with reference) ↑ | 0.844 | 0.806 | 0.876 | **0.848** |
| Answer relevancy ↑ | 0.793 | 0.728 | 0.761 | **0.763** |
| Answer accuracy ↑ | 0.639 | 0.519 | 0.572 | **0.581** |
| Noise sensitivity ↓ | 0.337 | 0.392 | 0.381 | **0.369** |

<sub>"All" is the mean over the 214 questions. Some judge calls timed out during evaluation; those cells are empty in the result files (mostly noise sensitivity, 51 of 214) and are left out of the means. Per-question scores are in <a href="results/">results/</a>.</sub>

**Reading the numbers.** Retrieval is the strong part: the passage the reference answer depends on is in the top 10 for about 94% of questions, and about 89% of the claims in the generated answers are supported by retrieved text. Answer accuracy is lower because the answers are much longer than the short reference answers. ROUGE with AraBERT tokenization shows the same pattern: ROUGE-1 **recall** of 0.76–0.81 per course (the answers cover most of the reference) against ROUGE-1 **precision** of 0.13–0.15 (they also add a lot of text the reference does not contain).

---

## Tech stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph `StateGraph`, LangChain |
| LLM | OpenAI `gpt-4o-mini` (query rewriting and answer generation) |
| Embeddings | OpenAI `text-embedding-3-large` |
| Chunking | `langchain_experimental` `SemanticChunker` |
| Vector store | FAISS (CPU), persisted to disk |
| Configuration | `pydantic-settings`, read from `.env` |
| Interface | Streamlit with custom CSS (`site/tokens.css`, `.streamlit/config.toml`) |
| Persistence | SQLite (users, messages, conversation metadata) |
| Observability | LangSmith tracing |
| Evaluation | RAGAS, `rouge_score` with the AraBERT tokenizer, pandas |

---

## Project structure

```text
learnmind_assistant/
├── streamlit_app.py          # Landing page, auth, sidebar, chat UI, SQLite persistence
├── RAG_chatbot.py            # LangGraph pipeline: state, nodes, graph, sync entry point
├── semantic_chuncking.py     # Semantic chunking + Arabic text normalisation
├── faiss_index.py            # Build / load the FAISS vector store
├── prompt.py                 # Arabic prompts for query rewriting and grounded answers
├── core.py                   # Settings (pydantic-settings, .env)
├── requirements.txt
├── .streamlit/config.toml    # Theme
├── site/                     # Landing page shown before login (index.html, tokens.css, screenshot)
├── images/                   # UI icons
├── data/
│   ├── text_data/            # Source course books (.txt), one file per course
│   ├── text_data.json        # Chunked passages written when the index is built
│   └── text_data_faiss_index/# Prebuilt FAISS index (index.faiss, index.pkl)
├── Eval_NB.ipynb             # RAGAS, ROUGE and manual evaluation
├── Evaluation data/          # Reference Q&A pairs and generated answers + contexts
└── results/                  # Per-question RAGAS scores
```

---

## Getting started

### Prerequisites

- Python 3.13 (the version the project was developed on)
- An OpenAI API key
- Optional: a LangSmith API key for tracing

### Installation

```bash
git clone https://github.com/MomenAhmed104/learnmind_rag_assistant.git
cd learnmind_rag_assistant

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Configure

Copy the template and fill it in. `.env` is git-ignored, so your key never reaches the repository.

```bash
cp .env.example .env
```

```dotenv
OPENAI_API_KEY=sk-...

# Optional: LangSmith tracing
LANGCHAIN_API_KEY=
LANGCHAIN_TRACING_V2=false
```

### Run

```bash
streamlit run streamlit_app.py
```

The repository includes a prebuilt FAISS index, so the app starts without re-embedding the books. Open the app from the landing page, create an account, and ask a question in Arabic.

---

## Configuration

All settings live in [`core.py`](core.py) and can be overridden in `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | *required* | Embeddings and chat completions |
| `MODEL_NAME` | `gpt-4o-mini` | Model for query rewriting and answering |
| `EMBEDDING_MODEL` | `text-embedding-3-large` | Model for indexing and retrieval |
| `SOURCE_DATA` | `data/text_data` | Folder of course books (`.txt`) |
| `FAISS_INDEX_PATH` | `data/text_data_faiss_index` | Where the index is saved and loaded |
| `CHUNK_SIZE` | `300` | Minimum chunk size (characters) for the semantic chunker |
| `TEMPERATURE_THRESHOLD` | `0.5` | Breakpoint threshold for the gradient chunker (despite the name, not an LLM temperature) |
| `LANGCHAIN_TRACING_V2` | `true` | Enable LangSmith tracing; set to `false` without a LangSmith key |
| `LANGCHAIN_API_KEY` | empty | LangSmith key |
| `LANGSMITH_PROJECT` | `learnmind` | LangSmith project name |
| `LANGCHAIN_ENDPOINT` | `https://api.smith.langchain.com` | LangSmith endpoint |

---

## Usage

### In the app

1. Pick one or more courses above the chat, or leave all unselected to search every book.
2. Type a question in Arabic, or click one of the suggested questions.
3. Ask follow-ups normally: earlier turns feed the rewrite step.
4. Conversations are saved per account and named after their first question.

### From Python

The same pipeline the UI uses can be called directly:

```python
from RAG_chatbot import sync_rag_interface

result = sync_rag_interface(
    question="ما التقنية التي يستند إليها نظام تيترا في إدارة الاتصال؟",
    user_id="demo",
    history=[],
    educational_material=["مبادئ الاتصالات"],
)

print(result["text"])          # the answer
print(len(result["context"]))  # retrieved Document objects
print(result["full_prompt"])   # the exact prompt sent to the model
```

Importing `RAG_chatbot` loads (or builds) the FAISS index.

### Adding a course

1. Save the course book as a `.txt` file in `data/text_data/`. The file name becomes the course name.
2. Delete `data/text_data_faiss_index/`. The index, and `data/text_data.json`, are rebuilt on the next start.
3. Add the course to `COURSES` in [`streamlit_app.py`](streamlit_app.py) so it appears as a filter above the chat.

`semantic_chuncking.py` also contains `extract_text_from_pdf()` (PyPDF2) for turning PDF books into text first.

### Re-running the evaluation

Open [`Eval_NB.ipynb`](Eval_NB.ipynb). It additionally needs `pandas`, `ragas`, `rouge_score`, `transformers`, `nltk`, `sacrebleu` and `tqdm`. The notebook opens the source Q&A files and intermediate CSVs by bare file name, so run it from a folder containing them or adjust the paths to `Evaluation data/`.

---

## Engineering decisions

**Semantic chunking over fixed windows.** Arabic textbook prose has long sentences and few reliable structural markers. `SemanticChunker` with gradient breakpoints splits where consecutive sentence embeddings diverge, and the target chunk count is derived from the file length (about 120 words per chunk) so passages stay a consistent size across books of different lengths.

**Normalising Arabic after chunking.** Diacritics are removed and `إ أ آ` are folded into `ا` on each chunk, so the same word written with or without tashkeel embeds the same way. Normalisation runs after chunking so the chunker sees the original text.

**A dedicated rewrite step.** Retrieval on raw chat messages fails on follow-ups ("and what does it rely on?"). A separate call at temperature 0.2 rewrites the message into a standalone query before searching, while generation runs at 0.5. The rewritten query is also passed to the answer prompt.

**Course filtering after retrieval.** The top 10 passages are retrieved from the whole index and then filtered by `educational_material` metadata. If no passage matches the selected courses, the unfiltered top 10 is used rather than answering with no context.

**One graph for the app and the evaluation.** The notebook drives `RAGChatbotGraph` directly with the same state shape the UI uses, so the scores above describe the pipeline students actually use, not a separate evaluation harness.

**Typed, explicit state.** `RAGChatbotState` is a `TypedDict` passed through LangGraph nodes, and the final prompt and retrieved documents are returned alongside the answer, which makes individual answers easy to inspect and trace.

---

## Limitations and future work

| Area | Current state | Next step |
|---|---|---|
| Authentication | Passwords are stored in SQLite as plain text | Hash with bcrypt/argon2, or move to an identity provider |
| Course filtering | Filtering happens after a global top-10 search, so a selected course can receive fewer than 10 passages | Filter inside the vector search, or retrieve more candidates before filtering |
| Query normalisation | Diacritic and alif normalisation is applied to the indexed passages but not to incoming questions | Apply the same `clean_text` to queries |
| Answer length | High recall but low precision against short reference answers | Tune the answer prompt for concision; add a length budget |
| Citations | Answers do not show which passages they came from | Return passage references with each answer in the UI |
| Tests | No automated test suite; quality is measured with the evaluation notebook | Add unit tests for chunking/normalisation and a small regression eval |
| Dependencies | `requirements.txt` pins the app's runtime dependencies; the evaluation notebook's extras are installed by hand | Move the evaluation extras into `requirements-eval.txt` |
| Streaming | Answers appear only when complete | Stream tokens from the graph to the UI |

---

<div align="center">
<sub>Built with LangGraph, FAISS, OpenAI, Streamlit and RAGAS.</sub>
</div>
