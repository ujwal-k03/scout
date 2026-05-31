# Scout

An agentic RAG assistant for a local document corpus, written in Go.

Scout answers questions over a folder of Markdown/text files by pairing vector retrieval with a hand-written tool-calling agent loop. Given a question, the model decides when to search, can reformulate the query, and answers only from what it retrieved - citing the source file.

```
$ scout agent "Contrast Go's philosophy on sharing memory with how Qdrant indexes vectors."

iter 1: retrieve(query="Go sharing memory Qdrant vector index", k=4)
        -> 4 chunks from [go-concurrency.md vector-databases.md]
iter 2: retrieve(query="Qdrant vector index data structure HNSW", k=4)
        -> 4 chunks from [vector-databases.md go-concurrency.md]
iter 3: final answer

Go's philosophy: "Do not communicate by sharing memory; instead, share memory by
communicating" - goroutines pass data over channels rather than guarding shared
state (go-concurrency.md). Qdrant indexes vectors with HNSW, a layered graph that
skips across the space for fast approximate nearest-neighbour search (vector-databases.md).
```

This is a learning project for the modern AI stack - embeddings, chunking, vector search, and the agent loop - kept small and built end to end.

## Architecture

```
                          scout ingest <path>
  docs/*.md ─▶ chunk ─▶ embed (Gemini, batched + backoff) ─▶ upsert ─▶ ┌──────────┐
                                                                       │  Qdrant  │
  scout agent "<q>"                                                    │ (gRPC)   │
     │   ┌──────────────────────── agent loop ───────────────────────┐└────┬─────┘
     └──▶│ Gemini ⇄ retrieve(query,k) ─▶ similarity search ──────────▶│─────┘
         │   ↳ search again (reformulate)  OR  answer + cite          │
         └────────────────────────────────────────────────────────────┘
```

| Package | Responsibility |
|---|---|
| `internal/llm` | Env-driven factories: `NewEmbedder` + `NewChatModel` (langchaingo) and `NewGenAIClient` (native Gemini SDK for the agent). The only place that knows about concrete providers. |
| `internal/store` | Qdrant gateway (official gRPC client): collections, the metadata sentinel, upsert, similarity search. |
| `internal/ingest` | Pipeline: load → chunk → embed (batched, with backoff) → upsert. |
| `internal/retrieve` | `Retrieve(query, k)` plus an embed-model/dimension compatibility guard. Shared by `search` and the agent. |
| `internal/agent` | The hand-written tool-calling loop. |
| `main.go` | CLI and command dispatch. |

## Quickstart

Prerequisites: Go 1.25+, Docker (for Qdrant), and a Gemini API key (free from [AI Studio](https://aistudio.google.com/apikey)).

```bash
docker compose up -d        # Qdrant: REST on :6333 (dashboard), gRPC on :6334

cp .env.example .env        # paste your GOOGLE_API_KEY into .env
set -a; source .env; set +a # load it into the shell

go build -o scout .
./scout ingest docs
./scout agent "How long should coffee bloom, and why?"
```

## Commands

| Command | Description |
|---|---|
| `scout ingest <path>` | Add a file or directory of `.md`/`.txt` to the collection. Additive - never clears existing data. |
| `scout clear` | Delete the entire collection. The only destructive command. |
| `scout agent "<question>"` | Answer via the agent loop. Loop steps are traced to stderr; the answer goes to stdout. |
| `scout search "<query>"` | Print the top-k chunks with similarity scores. No LLM involved - useful for inspecting retrieval. |

## Configuration

All configuration is via environment variables. The provider selectors have no defaults; Scout exits with an error if any is missing.

| Variable | Example | Notes |
|---|---|---|
| `SCOUT_CHAT_PROVIDER` | `google` | Chat provider. |
| `SCOUT_CHAT_MODEL` | `gemini-3.5-flash` | A thinking-capable Gemini model. |
| `SCOUT_EMBED_PROVIDER` | `google` | Embeddings provider. `anthropic` is rejected (no embeddings API). |
| `SCOUT_EMBED_MODEL` | `gemini-embedding-2` | Dimension is measured at ingest and pinned to the collection. |
| `GOOGLE_API_KEY` | `AIza…` | Gemini key; one key covers both chat and embeddings. |
| `QDRANT_HOST` / `QDRANT_PORT` | `localhost` / `6334` | Qdrant gRPC endpoint. |
| `SCOUT_COLLECTION` | `scout` | Collection name. |

Note on the Gemini free tier: it may train on your data and rate-limits requests per minute. Keep `docs/` non-confidential, and note that ingest batches embeddings with exponential backoff to stay under the cap.

## The agent loop

The core of Scout (`internal/agent`) is about 100 lines:

```
contents = [question]
repeat (max 5 iterations):
    resp = Gemini.GenerateContent(contents, tools=[retrieve])
    append resp to contents          # verbatim - see "thought signatures" below
    if resp has tool calls:
        run retrieve(...) for each, append results
        continue                     # let the model react to what it found
    else:
        return resp.text             # the model is done
```

A `retrieve` tool is declared with a JSON schema. The model emits a call, Scout runs the similarity search, feeds the chunks back, and the model decides whether to search again or answer.

## Stack

Go · [langchaingo](https://github.com/tmc/langchaingo) (embeddings, text splitting) · [google.golang.org/genai](https://pkg.go.dev/google.golang.org/genai) (agent chat) · [Qdrant](https://qdrant.tech) (vector store).
