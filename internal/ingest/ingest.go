package ingest

import (
	"context"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"

	"scout/internal/store"

	"github.com/tmc/langchaingo/embeddings"
	"github.com/tmc/langchaingo/textsplitter"
)

type Stats struct {
	Files  int
	Chunks int
	Dim    int
}

type Options struct {
	ChunkSize    int
	ChunkOverlap int
	EmbedModel   string // recorded in the collection's sentinel point
}

func Run(
	ctx context.Context,
	emb embeddings.Embedder,
	st *store.Client,
	path string,
	opts Options,
) (Stats, error) {
	// 1. Load + split every document into chunks.
	chunks, err := loadAndChunk(path, opts)
	if err != nil {
		return Stats{}, err
	}
	if len(chunks) == 0 {
		return Stats{}, fmt.Errorf("no .md/.txt files found under %q", path)
	}
	files := countSources(chunks)
	fmt.Printf("loaded %d chunks from %d files\n", len(chunks), files)

	// 2. Embed all chunk texts (batched, with backoff).
	texts := make([]string, len(chunks))
	for i, ch := range chunks {
		texts[i] = ch.Text
	}
	vectors, err := embedAll(ctx, emb, texts)
	if err != nil {
		return Stats{}, err
	}
	dim := len(vectors[0])
	fmt.Printf("embedded %d chunks at dimension %d\n", len(vectors), dim)

	// 3. Ingest is ADDITIVE: ensure the collection exists and is compatible
	//    (creating + stamping the sentinel on first run), then add these chunks.
	//    It never clears existing data — use `scout clear` for that.
	if err := st.EnsureCollection(ctx, opts.EmbedModel, dim); err != nil {
		return Stats{}, err
	}
	if err := st.UpsertChunks(ctx, vectors, chunks); err != nil {
		return Stats{}, fmt.Errorf("upsert chunks: %w", err)
	}

	return Stats{Files: files, Chunks: len(chunks), Dim: dim}, nil
}

func loadAndChunk(root string, opts Options) ([]store.Chunk, error) {
	splitter := textsplitter.NewRecursiveCharacter(
		textsplitter.WithChunkSize(opts.ChunkSize),
		textsplitter.WithChunkOverlap(opts.ChunkOverlap),
	)

	var chunks []store.Chunk
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		ext := strings.ToLower(filepath.Ext(path))
		if ext != ".md" && ext != ".txt" {
			return nil
		}
		content, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		parts, err := splitter.SplitText(string(content))
		if err != nil {
			return fmt.Errorf("splitting %s: %w", path, err)
		}
		rel, relErr := filepath.Rel(root, path)
		if relErr != nil || rel == "." {
			// rel == "." happens when root *is* the file (single-file ingest);
			// fall back to the file's name so the source is meaningful.
			rel = filepath.Base(path)
		}
		for _, p := range parts {
			chunks = append(chunks, store.Chunk{Text: p, Source: rel})
		}
		return nil
	})
	return chunks, err
}

func embedAll(ctx context.Context, emb embeddings.Embedder, texts []string) ([][]float32, error) {
	const batchSize = 100
	out := make([][]float32, 0, len(texts))
	for i := 0; i < len(texts); i += batchSize {
		end := min(i+batchSize, len(texts))
		batch := texts[i:end]

		var vecs [][]float32
		err := withBackoff(ctx, 5, func() error {
			v, e := emb.EmbedDocuments(ctx, batch)
			if e != nil {
				return e
			}
			vecs = v
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("embedding batch %d-%d: %w", i, end, err)
		}
		out = append(out, vecs...)
		fmt.Printf("  embedded %d/%d\n", len(out), len(texts))
	}
	return out, nil
}

func withBackoff(ctx context.Context, attempts int, fn func() error) error {
	delay := time.Second
	for i := 0; i < attempts; i++ {
		err := fn()
		if err == nil {
			return nil
		}
		if i == attempts-1 {
			return err
		}
		fmt.Printf("  embed call failed (%v); retrying in %s\n", err, delay)
		select {
		case <-time.After(delay):
		case <-ctx.Done():
			return ctx.Err()
		}
		delay *= 2
	}
	return nil
}

func countSources(chunks []store.Chunk) int {
	seen := map[string]struct{}{}
	for _, c := range chunks {
		seen[c.Source] = struct{}{}
	}
	return len(seen)
}
