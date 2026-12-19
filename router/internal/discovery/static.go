package discovery

import (
	"context"
	"fmt"
	"net/url"
	"sort"
	"strings"
	"sync"
)

var _ Provider = (*StaticProvider)(nil)

// StaticProvider serves a fixed, validated, sorted set of backend URLs.
// It is intended for local development, simulators, and deterministic tests.
type StaticProvider struct {
	mu        sync.RWMutex
	endpoints []Endpoint
	updates   chan []Endpoint
}

// NewStaticProvider validates, normalizes, deduplicates, and sorts rawURLs.
func NewStaticProvider(rawURLs []string) (*StaticProvider, error) {
	if len(rawURLs) == 0 {
		return nil, fmt.Errorf("at least one static endpoint is required")
	}

	eps := make([]Endpoint, 0, len(rawURLs))
	seen := make(map[string]struct{}, len(rawURLs))
	for _, raw := range rawURLs {
		trimmed := strings.TrimRight(strings.TrimSpace(raw), "/")
		if trimmed == "" {
			return nil, fmt.Errorf("invalid endpoint URL %q: empty value", raw)
		}
		parsed, err := url.Parse(trimmed)
		if err != nil {
			return nil, fmt.Errorf("parse endpoint URL %q: %w", raw, err)
		}
		if (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "" {
			return nil, fmt.Errorf("invalid endpoint URL %q: must use http or https scheme with non-empty host", raw)
		}
		if _, dup := seen[trimmed]; dup {
			continue
		}
		seen[trimmed] = struct{}{}
		eps = append(eps, Endpoint{
			ID:      parsed.Host,
			Address: trimmed,
		})
	}

	sort.Slice(eps, func(i, j int) bool {
		if eps[i].ID == eps[j].ID {
			return eps[i].Address < eps[j].Address
		}
		return eps[i].ID < eps[j].ID
	})

	return &StaticProvider{
		endpoints: eps,
		updates:   make(chan []Endpoint, 1),
	}, nil
}

// Run emits the initial static endpoint snapshot and blocks until ctx is done.
func (p *StaticProvider) Run(ctx context.Context) error {
	snapshot := p.Endpoints()
	p.mu.Lock()
	select {
	case <-p.updates:
	default:
	}
	p.updates <- snapshot
	p.mu.Unlock()

	<-ctx.Done()
	return nil
}

// Endpoints returns a defensive copy of the static endpoints sorted by ID.
func (p *StaticProvider) Endpoints() []Endpoint {
	p.mu.RLock()
	defer p.mu.RUnlock()
	out := make([]Endpoint, len(p.endpoints))
	copy(out, p.endpoints)
	return out
}

// Subscribe returns a channel that receives the static endpoint snapshot.
func (p *StaticProvider) Subscribe() <-chan []Endpoint {
	return p.updates
}
