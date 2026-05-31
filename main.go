package main

import (
	"context"
	"fmt"
	"os"
	"strconv"

	"scout/internal/agent"
	"scout/internal/ingest"
	"scout/internal/llm"
	"scout/internal/retrieve"
	"scout/internal/store"
)

func usage() {
	fmt.Fprintln(os.Stderr, "usage: scout <ingest|clear|agent|search>")
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, format+"\n", args...)
	os.Exit(1)
}

func collection() string {
	if v := os.Getenv("SCOUT_COLLECTION"); v != "" {
		return v
	}
	return "scout"
}

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}

	ctx := context.Background()
	cfg, err := llm.LoadConfig()
	if err != nil {
		fatal("config error: %v", err)
	}

	switch os.Args[1] {
	case "ingest":
		runIngest(ctx, cfg, os.Args[2:])
	case "clear":
		runClear(ctx)
	case "agent":
		runAgent(ctx, cfg, os.Args[2:])
	case "search":
		runSearch(ctx, cfg, os.Args[2:])
	default:
		usage()
		os.Exit(2)
	}
}

func runClear(ctx context.Context) {
	existed, err := newStore().Clear(ctx)
	if err != nil {
		fatal("clear: %v", err)
	}
	if existed {
		fmt.Printf("cleared collection %q\n", collection())
	} else {
		fmt.Printf("collection %q was already empty\n", collection())
	}
}

func runAgent(ctx context.Context, cfg llm.Config, args []string) {
	if len(args) < 1 {
		fatal("usage: scout agent \"<question>\"")
	}
	question := args[0]

	emb, err := llm.NewEmbedder(ctx, cfg)
	if err != nil {
		fatal("embedder: %v", err)
	}
	client, err := llm.NewGenAIClient(ctx, cfg)
	if err != nil {
		fatal("genai client: %v", err)
	}
	r := retrieve.New(emb, newStore(), cfg.EmbedModel)

	ag := agent.New(client, cfg.ChatModel, r, 5, os.Stderr)
	answer, err := ag.Run(ctx, question)
	if err != nil {
		fatal("agent: %v", err)
	}
	fmt.Println("\n" + answer)
}

func runSearch(ctx context.Context, cfg llm.Config, args []string) {
	if len(args) < 1 {
		fatal("usage: scout search \"<query>\"")
	}
	query := args[0]

	emb, err := llm.NewEmbedder(ctx, cfg)
	if err != nil {
		fatal("embedder: %v", err)
	}
	r := retrieve.New(emb, newStore(), cfg.EmbedModel)

	hits, err := r.Retrieve(ctx, query, 3)
	if err != nil {
		fatal("retrieve: %v", err)
	}
	fmt.Printf("query: %q\n", query)
	for i, h := range hits {
		preview := h.Text
		if len(preview) > 80 {
			preview = preview[:80]
		}
		fmt.Printf("%d. [%.4f] %s | %s...\n", i+1, h.Score, h.Source, preview)
	}
}

func runIngest(ctx context.Context, cfg llm.Config, paths []string) {
	embedder, err := llm.NewEmbedder(ctx, cfg)
	if err != nil {
		fatal("embedder: %v", err)
	}
	storeClient := newStore()

	for _, path := range paths {
		stats, err := ingest.Run(
			ctx,
			embedder,
			storeClient,
			path,
			ingest.Options{
				ChunkSize:    1000,
				ChunkOverlap: 200,
				EmbedModel:   cfg.EmbedModel,
			},
		)

		if err != nil {
			fatal("ingest: %v", err)
		}

		fmt.Printf("done: %d files, %d chunks, dim %d -> collection %q\n",
			stats.Files, stats.Chunks, stats.Dim, collection())
	}

}

func newStore() *store.Client {
	qdrantHost := "localhost"
	if v := os.Getenv("QDRANT_HOST"); v != "" {
		qdrantHost = v
	}

	qdrantPort := 6334
	if v := os.Getenv("QDRANT_PORT"); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			qdrantPort = n
		}
	}

	st, err := store.New(qdrantHost, qdrantPort, collection())
	if err != nil {
		fatal("qdrant: %v", err)
	}
	return st
}
