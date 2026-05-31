package agent

import (
	"context"
	"fmt"
	"io"
	"strings"

	"scout/internal/retrieve"

	"google.golang.org/genai"
)

const systemPrompt = `You are Scout, a research assistant answering questions about a local document corpus.

You have one tool: retrieve(query, k) — it returns the k most semantically similar
chunks from the corpus, each tagged with its source file.

Guidelines:
- Use retrieve to ground every answer. Do not answer from prior knowledge.
- If the first results are weak or partial, call retrieve again with a reformulated
  query (different wording, or a more specific sub-question).
- Once you have enough context, answer concisely and cite the source file(s).
- If the corpus does not contain the answer, say you don't know.`

// retrieveTool is the function declaration the model sees — its schema is how
// the model knows what arguments to produce.
var retrieveTool = &genai.Tool{
	FunctionDeclarations: []*genai.FunctionDeclaration{{
		Name:        "retrieve",
		Description: "Search the local document corpus for chunks relevant to a query.",
		Parameters: &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"query": {Type: genai.TypeString, Description: "What to find in the corpus."},
				"k":     {Type: genai.TypeInteger, Description: "How many chunks to return (1-8). Default 4."},
			},
			Required: []string{"query"},
		},
	}},
}

// Agent runs the tool-calling loop against a genai client and a retriever.
type Agent struct {
	client    *genai.Client
	model     string
	retriever *retrieve.Retriever
	maxIters  int
	trace     io.Writer // optional: where to log each loop step (nil = silent)
}

func New(client *genai.Client, model string, r *retrieve.Retriever, maxIters int, trace io.Writer) *Agent {
	if maxIters <= 0 {
		maxIters = 5
	}
	return &Agent{client: client, model: model, retriever: r, maxIters: maxIters, trace: trace}
}

// Run drives the loop and returns the model's final answer.
func (a *Agent) Run(ctx context.Context, question string) (string, error) {
	config := &genai.GenerateContentConfig{
		SystemInstruction: genai.NewContentFromText(systemPrompt, genai.RoleUser),
		Tools:             []*genai.Tool{retrieveTool},
	}
	contents := []*genai.Content{
		genai.NewContentFromText(question, genai.RoleUser),
	}

	for iter := 1; iter <= a.maxIters; iter++ {
		resp, err := a.client.Models.GenerateContent(ctx, a.model, contents, config)
		if err != nil {
			return "", fmt.Errorf("generate (iter %d): %w", iter, err)
		}
		if len(resp.Candidates) == 0 || resp.Candidates[0].Content == nil {
			return "", fmt.Errorf("model returned no content (iter %d)", iter)
		}

		// Append the model's turn VERBATIM. This is the load-bearing line: the
		// returned parts include the thoughtSignature, which the API requires us
		// to send back on the next turn. Reconstructing the parts ourselves would
		// drop it (that was the langchaingo failure).
		contents = append(contents, resp.Candidates[0].Content)

		calls := resp.FunctionCalls()
		if len(calls) == 0 {
			a.logf("iter %d: final answer\n", iter)
			return resp.Text(), nil
		}

		// Execute every call and bundle the results into one follow-up turn.
		var parts []*genai.Part
		for _, fc := range calls {
			result := a.execute(ctx, fc, iter)
			parts = append(parts, genai.NewPartFromFunctionResponse(fc.Name, map[string]any{"result": result}))
		}
		contents = append(contents, genai.NewContentFromParts(parts, genai.RoleUser))
	}

	return "", fmt.Errorf("agent did not finish within %d iterations", a.maxIters)
}

// execute runs a single tool call and returns the observation text that goes
// back to the model. Errors are returned as text (not Go errors) so the model
// can see what went wrong and recover rather than crashing the loop.
func (a *Agent) execute(ctx context.Context, fc *genai.FunctionCall, iter int) string {
	if fc.Name != "retrieve" {
		return fmt.Sprintf("error: unknown tool %q", fc.Name)
	}

	query, _ := fc.Args["query"].(string)
	if query == "" {
		return "error: retrieve requires a non-empty query"
	}
	// JSON numbers arrive as float64.
	k := 4
	if kv, ok := fc.Args["k"].(float64); ok && kv > 0 && kv <= 8 {
		k = int(kv)
	}

	a.logf("iter %d: retrieve(query=%q, k=%d)\n", iter, query, k)

	hits, err := a.retriever.Retrieve(ctx, query, k)
	if err != nil {
		return fmt.Sprintf("error: retrieval failed: %v", err)
	}
	if len(hits) == 0 {
		return "No matching chunks found."
	}

	var b strings.Builder
	for i, h := range hits {
		fmt.Fprintf(&b, "[%d] (source: %s, score: %.3f)\n%s\n\n", i+1, h.Source, h.Score, h.Text)
	}
	a.logf("        -> %d chunks from %v\n", len(hits), sourcesOf(hits))
	return b.String()
}

func (a *Agent) logf(format string, args ...any) {
	if a.trace != nil {
		fmt.Fprintf(a.trace, format, args...)
	}
}

func sourcesOf(hits []retrieve.Result) []string {
	seen := map[string]struct{}{}
	var out []string
	for _, h := range hits {
		if _, ok := seen[h.Source]; ok {
			continue
		}
		seen[h.Source] = struct{}{}
		out = append(out, h.Source)
	}
	return out
}
