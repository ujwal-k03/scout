package store

import (
	"context"
	"fmt"
	"hash/fnv"

	"github.com/qdrant/go-client/qdrant"
)

// Payload keys written into each point.
const (
	keyKind   = "kind"        // "meta" or "chunk"
	keyText   = "text"        // chunk text (chunk points only)
	keySource = "source_path" // originating file (chunk points only)
	keyModel  = "embed_model" // sentinel only
	keyDim    = "dim"         // sentinel only

	kindMeta  = "meta"
	kindChunk = "chunk"

	metaID = 0 // reserved sentinel point id
)

// Client is a handle to one Qdrant collection.
type Client struct {
	qc   *qdrant.Client
	coll string
}

func New(host string, port int, collection string) (*Client, error) {
	qc, err := qdrant.NewClient(&qdrant.Config{Host: host, Port: port})
	if err != nil {
		return nil, fmt.Errorf("connect to qdrant: %w", err)
	}
	return &Client{qc: qc, coll: collection}, nil
}

// Chunk is one piece of a source document.
type Chunk struct {
	Text   string
	Source string
}

// Result is a Chunk returned by a search, with its similarity score.
type Result struct {
	Chunk
	Score float32
}

// Meta is what the sentinel point records about the collection.
type Meta struct {
	Model string
	Dim   int
}

// EnsureCollection makes the collection ready for an *additive* ingest:
//   - if it doesn't exist, create it (sized for `dim`, cosine) and stamp the
//     sentinel with model+dim;
//   - if it does, verify the sentinel matches — appending vectors from a
//     different model/dimension would make similarity scores meaningless, so we
//     refuse and point the user at `scout clear`.
func (c *Client) EnsureCollection(ctx context.Context, model string, dim int) error {
	meta, ok, err := c.ReadMeta(ctx)
	if err != nil {
		return fmt.Errorf("read collection metadata: %w", err)
	}
	if !ok {
		if err := c.qc.CreateCollection(ctx, &qdrant.CreateCollection{
			CollectionName: c.coll,
			VectorsConfig: qdrant.NewVectorsConfig(&qdrant.VectorParams{
				Size:     uint64(dim),
				Distance: qdrant.Distance_Cosine,
			}),
		}); err != nil {
			return fmt.Errorf("create collection: %w", err)
		}
		return c.WriteMeta(ctx, model, dim)
	}
	if meta.Model != model {
		return fmt.Errorf("collection was built with embed model %q, not %q — run `scout clear` first", meta.Model, model)
	}
	if meta.Dim != dim {
		return fmt.Errorf("collection is %d-dim, not %d — run `scout clear` first", meta.Dim, dim)
	}
	return nil
}

// Clear deletes the collection and everything in it. existed reports whether
// there was anything to delete; a missing collection is not an error.
func (c *Client) Clear(ctx context.Context) (existed bool, err error) {
	exists, err := c.qc.CollectionExists(ctx, c.coll)
	if err != nil {
		return false, fmt.Errorf("check collection: %w", err)
	}
	if !exists {
		return false, nil
	}
	if err := c.qc.DeleteCollection(ctx, c.coll); err != nil {
		return false, fmt.Errorf("delete collection: %w", err)
	}
	return true, nil
}

// WriteMeta upserts the sentinel point. It needs a valid vector (Qdrant requires
// one per point); a unit vector along the first axis does — its value is
// irrelevant since search filters the sentinel out.
func (c *Client) WriteMeta(ctx context.Context, model string, dim int) error {
	vec := make([]float32, dim)
	vec[0] = 1
	_, err := c.qc.Upsert(ctx, &qdrant.UpsertPoints{
		CollectionName: c.coll,
		Wait:           ptr(true),
		Points: []*qdrant.PointStruct{{
			Id:      qdrant.NewIDNum(metaID),
			Vectors: qdrant.NewVectors(vec...),
			Payload: qdrant.NewValueMap(map[string]any{
				keyKind:  kindMeta,
				keyModel: model,
				keyDim:   dim,
			}),
		}},
	})
	return err
}

// ReadMeta fetches the sentinel point. ok is false if it doesn't exist yet
// (collection never ingested, or no collection at all).
func (c *Client) ReadMeta(ctx context.Context) (Meta, bool, error) {
	pts, err := c.qc.Get(ctx, &qdrant.GetPoints{
		CollectionName: c.coll,
		Ids:            []*qdrant.PointId{qdrant.NewIDNum(metaID)},
		WithPayload:    qdrant.NewWithPayload(true),
	})
	if err != nil || len(pts) == 0 {
		// A missing collection/point means "not ingested", not a hard error.
		return Meta{}, false, nil
	}
	p := pts[0].Payload
	return Meta{Model: p[keyModel].GetStringValue(), Dim: int(p[keyDim].GetIntegerValue())}, true, nil
}

// UpsertChunks adds chunk points. vectors[i] is the embedding of chunks[i].
//
// Each point's id is a hash of its (source, text), so ingest is additive *and*
// idempotent: re-ingesting an unchanged chunk overwrites the same point (no
// duplicate), while genuinely new content lands on a fresh id.
func (c *Client) UpsertChunks(ctx context.Context, vectors [][]float32, chunks []Chunk) error {
	if len(vectors) != len(chunks) {
		return fmt.Errorf("vectors (%d) and chunks (%d) length mismatch", len(vectors), len(chunks))
	}
	points := make([]*qdrant.PointStruct, len(chunks))
	for i, ch := range chunks {
		points[i] = &qdrant.PointStruct{
			Id:      qdrant.NewIDNum(chunkID(ch)),
			Vectors: qdrant.NewVectors(vectors[i]...),
			Payload: qdrant.NewValueMap(map[string]any{
				keyKind:   kindChunk,
				keyText:   ch.Text,
				keySource: ch.Source,
			}),
		}
	}
	_, err := c.qc.Upsert(ctx, &qdrant.UpsertPoints{
		CollectionName: c.coll,
		Wait:           ptr(true),
		Points:         points,
	})
	return err
}

// chunkID derives a stable point id from a chunk's content. Two chunks collide
// only if both their source path and text are identical — which is exactly when
// we *want* them to (re-ingest dedup). Id 0 is reserved for the sentinel, so a
// (vanishingly unlikely) hash of 0 is bumped to 1.
func chunkID(ch Chunk) uint64 {
	h := fnv.New64a()
	h.Write([]byte(ch.Source))
	h.Write([]byte{0})
	h.Write([]byte(ch.Text))
	id := h.Sum64()
	if id == metaID {
		id = 1
	}
	return id
}

// Search returns the k chunks most similar to `vector`, excluding the sentinel.
func (c *Client) Search(ctx context.Context, vector []float32, k int) ([]Result, error) {
	scored, err := c.qc.Query(ctx, &qdrant.QueryPoints{
		CollectionName: c.coll,
		Query:          qdrant.NewQuery(vector...),
		Limit:          ptr(uint64(k)),
		WithPayload:    qdrant.NewWithPayload(true),
		Filter: &qdrant.Filter{
			MustNot: []*qdrant.Condition{qdrant.NewMatch(keyKind, kindMeta)},
		},
	})
	if err != nil {
		return nil, err
	}
	out := make([]Result, len(scored))
	for i, s := range scored {
		out[i] = Result{
			Chunk: Chunk{Text: s.Payload[keyText].GetStringValue(), Source: s.Payload[keySource].GetStringValue()},
			Score: s.Score,
		}
	}
	return out, nil
}

// ptr returns a pointer to v — the Qdrant request structs use *bool / *uint64
// for optional fields.
func ptr[T any](v T) *T { return &v }
