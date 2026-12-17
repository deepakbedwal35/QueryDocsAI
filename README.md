# QueryDocsAI

Ask questions over research papers and get answers with citations. It combines vector search and keyword search, then checks that every citation points to text that was actually retrieved.

## How it works

```mermaid
flowchart LR
    Q[Question] --> D[Dense search: Qdrant]
    Q --> K[Keyword search: BM25]
    D --> F[Reciprocal Rank Fusion]
    K --> F
    F --> L[LLM on Groq]
    L --> C[Citation check]
    C --> A[Answer with sources]
```

- **Hybrid retrieval:** Qdrant embeddings and BM25 results are merged with Reciprocal Rank Fusion (`backend/retrieval/hybrid.py`).
- **Citation check:** chunk ids cited in the answer are compared with the chunks that were retrieved (`backend/generation/citation_verifier.py`).
- **Evaluation in CI:** GitHub Actions runs the eval suite on every push and pull request to `main`, with a score threshold (`.github/workflows/eval.yml`).
- **Tracing:** Langfuse records retrieval and generation steps.
- **App:** React interface with saved chats and document management.

## Tech stack

Python, FastAPI, Qdrant, rank-bm25, sentence-transformers, Groq, SQLAlchemy, Langfuse, React, Vite

## Run it locally

You need Python 3.12, Node.js, Docker and a [Groq](https://console.groq.com) API key.

```bash
git clone https://github.com/deepakbedwal35/QueryDocsAI.git
cd QueryDocsAI
pip install -r requirements.txt

# start the vector database
cd scripts && docker compose up -d && cd ..
```

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key
QDRANT_URL=http://localhost:6333
# optional tracing
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
```

The numbered scripts in `scripts/` (01 to 07) fetch papers, extract and chunk the text, and build the indexes.

```bash
# backend
uvicorn backend.main:app --reload --port 8080

# frontend, in another terminal
cd frontend
npm install
npm run dev
```

## Run the evaluation

```bash
python -m eval.rag_eval.main --models "GPT-OSS 120B" --limit 5 --threshold 0.6
```

Add `--judge` to score faithfulness and answer relevancy with an LLM judge.

## Project layout

| Folder | Contents |
|---|---|
| `backend/` | API, retrieval, generation, citation check, tracing |
| `frontend/` | React app |
| `eval/` | Test questions, judge and scoring |
| `scripts/` | Data and index pipeline |
| `Docs/` | Notes and requirements |
