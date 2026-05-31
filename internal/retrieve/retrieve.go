// Package retrieve answers "which stored chunks are most relevant to this
// query?" — embed the query with the same model used at ingest, then run a
// similarity search in Qdrant.
//
// This is the shared seam between phases: Phase 1 (plain RAG) calls Retrieve
// directly, and Phase 2 (the agent loop) wraps the exact same method as a tool.
package retrieve

import (
	"context"
	"fmt"

	"scout/internal/store"

	"github.com/tmc/langchaingo/embeddings"
)

// Result is a retrieved chunk with its similarity score. It's an alias for the
// store's type so callers (Phase 1's ask, Phase 2's agent) depend only on this
// package, not on the storage layer.
type Result = store.Result

// Retriever bundles the pieces a search needs: an embedder (to vectorize the
// query) and the Qdrant store (to search). embedModel is the model the caller
// is configured to use; it's checked against the collection's sentinel so we
// never search a collection built with a different embedding model.
type Retriever struct {
	emb        embeddings.Embedder
	st         *store.Client
	embedModel string
}

func New(emb embeddings.Embedder, st *store.Client, embedModel string) *Retriever {
	return &Retriever{emb: emb, st: st, embedModel: embedModel}
}

// Retrieve returns the k chunks most similar to query.
func (r *Retriever) Retrieve(ctx context.Context, query string, k int) ([]Result, error) {
	// Embed the query first — len(vector) gives us the dimension to validate.
	vec, err := r.emb.EmbedQuery(ctx, query)
	if err != nil {
		return nil, fmt.Errorf("embed query: %w", err)
	}

	// Guard: the collection must have been built with the same embed model and
	// dimension, otherwise similarity scores are meaningless. Fail loudly and
	// tell the user to re-ingest rather than returning garbage (SPEC §1.1).
	if err := r.checkCompatible(ctx, len(vec)); err != nil {
		return nil, err
	}

	return r.st.Search(ctx, vec, k)
}

func (r *Retriever) checkCompatible(ctx context.Context, queryDim int) error {
	meta, ok, err := r.st.ReadMeta(ctx)
	if err != nil {
		return fmt.Errorf("read collection metadata: %w", err)
	}
	if !ok {
		return fmt.Errorf("collection has no data yet — run `scout ingest` first")
	}
	if meta.Model != r.embedModel {
		return fmt.Errorf(
			"embed model mismatch: collection was built with %q but SCOUT_EMBED_MODEL is %q — re-ingest",
			meta.Model, r.embedModel)
	}
	if meta.Dim != queryDim {
		return fmt.Errorf(
			"embed dimension mismatch: collection is %d-dim but query embedded to %d — re-ingest",
			meta.Dim, queryDim)
	}
	return nil
}
