package llm

import (
	"context"
	"fmt"
	"os"

	"github.com/tmc/langchaingo/embeddings"
	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/llms/googleai"
	"google.golang.org/genai"
)

// Config is the fully-validated provider selection. Build it with LoadConfig,
// which reads it from the environment and fails fast on anything missing.
type Config struct {
	ChatProvider  string // SCOUT_CHAT_PROVIDER
	ChatModel     string // SCOUT_CHAT_MODEL
	EmbedProvider string // SCOUT_EMBED_PROVIDER
	EmbedModel    string // SCOUT_EMBED_MODEL

	GoogleAPIKey string // GOOGLE_API_KEY (required when either provider is "google")
}

// LoadConfig reads the four required SCOUT_* vars (plus any provider keys) from
// the environment and validates them. There are NO defaults: if a required var
// is unset, we return an error rather than guessing (SPEC §1.1).
func LoadConfig() (Config, error) {
	cfg := Config{
		ChatProvider:  os.Getenv("SCOUT_CHAT_PROVIDER"),
		ChatModel:     os.Getenv("SCOUT_CHAT_MODEL"),
		EmbedProvider: os.Getenv("SCOUT_EMBED_PROVIDER"),
		EmbedModel:    os.Getenv("SCOUT_EMBED_MODEL"),
		GoogleAPIKey:  os.Getenv("GOOGLE_API_KEY"),
	}

	// 1. Every selector must be set — no silent fallback.
	missing := []string{}
	for name, val := range map[string]string{
		"SCOUT_CHAT_PROVIDER":  cfg.ChatProvider,
		"SCOUT_CHAT_MODEL":     cfg.ChatModel,
		"SCOUT_EMBED_PROVIDER": cfg.EmbedProvider,
		"SCOUT_EMBED_MODEL":    cfg.EmbedModel,
	} {
		if val == "" {
			missing = append(missing, name)
		}
	}
	if len(missing) > 0 {
		return Config{}, fmt.Errorf("missing required env vars: %v (see .env.example)", missing)
	}

	// 2. Anthropic has no embeddings endpoint — reject it explicitly (SPEC §1.1).
	if cfg.EmbedProvider == "anthropic" {
		return Config{}, fmt.Errorf(
			"SCOUT_EMBED_PROVIDER=anthropic is invalid: Anthropic has no embeddings API; " +
				"use openai, google, voyage, or ollama")
	}

	// 3. Provider-specific key checks.
	if (cfg.ChatProvider == "google" || cfg.EmbedProvider == "google") && cfg.GoogleAPIKey == "" {
		return Config{}, fmt.Errorf("GOOGLE_API_KEY is required when a provider is \"google\"")
	}

	return cfg, nil
}

// NewChatModel returns the chat model selected by cfg.ChatProvider.
// The caller only ever sees llms.Model — never the concrete provider type.
func NewChatModel(ctx context.Context, cfg Config) (llms.Model, error) {
	switch cfg.ChatProvider {
	case "google":
		return googleai.New(ctx,
			googleai.WithAPIKey(cfg.GoogleAPIKey),
			googleai.WithDefaultModel(cfg.ChatModel),
		)
	case "openai", "anthropic", "ollama":
		return nil, fmt.Errorf("chat provider %q not wired up yet (only \"google\" so far)", cfg.ChatProvider)
	default:
		return nil, fmt.Errorf("unknown SCOUT_CHAT_PROVIDER=%q", cfg.ChatProvider)
	}
}

// NewGenAIClient returns Google's native genai client for the Phase 2 agent.
//
// Why not reuse NewChatModel (the langchaingo llms.Model)? Tool-calling with
// Gemini's thinking models (2.5+/3.x) requires echoing an opaque
// `thoughtSignature` back on each turn. langchaingo's llms.ToolCall type has no
// field for it, so the signature is lost at that abstraction boundary and the
// API rejects the follow-up turn. The native client keeps signatures on the
// message parts, so the agent works directly against genai types instead.
//
// This couples the agent to Google specifically — a deliberate trade for a
// working tool loop. (Embeddings still go through langchaingo, unaffected.)
func NewGenAIClient(ctx context.Context, cfg Config) (*genai.Client, error) {
	if cfg.ChatProvider != "google" {
		return nil, fmt.Errorf("agent loop currently supports only google chat, got %q", cfg.ChatProvider)
	}
	return genai.NewClient(ctx, &genai.ClientConfig{
		APIKey:  cfg.GoogleAPIKey,
		Backend: genai.BackendGeminiAPI,
	})
}

// NewEmbedder returns the embedder selected by cfg.EmbedProvider.
// We construct a provider client whose default embedding model is cfg.EmbedModel,
// then wrap it in langchaingo's embeddings.Embedder (which adds batching and the
// EmbedDocuments/EmbedQuery convenience methods on top of CreateEmbedding).
func NewEmbedder(ctx context.Context, cfg Config) (embeddings.Embedder, error) {
	switch cfg.EmbedProvider {
	case "google":
		client, err := googleai.New(ctx,
			googleai.WithAPIKey(cfg.GoogleAPIKey),
			googleai.WithDefaultEmbeddingModel(cfg.EmbedModel),
		)
		if err != nil {
			return nil, fmt.Errorf("google embedder: %w", err)
		}
		return embeddings.NewEmbedder(client)
	case "openai", "ollama", "voyage":
		return nil, fmt.Errorf("embed provider %q not wired up yet (only \"google\" so far)", cfg.EmbedProvider)
	default:
		return nil, fmt.Errorf("unknown SCOUT_EMBED_PROVIDER=%q", cfg.EmbedProvider)
	}
}
