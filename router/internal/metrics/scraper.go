package metrics

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/Archer-SN/infergrid/router/internal/config"
	"github.com/Archer-SN/infergrid/router/internal/discovery"
)

const (
	defaultScrapeInterval  = 500 * time.Millisecond
	defaultScrapeTimeout   = 400 * time.Millisecond
	defaultStaleThreshold  = 3
	maxMetricsResponseSize = 8 << 20 // 8 MiB safety cap per /metrics scrape.
)

// Snapshot stores the latest scraped telemetry and freshness state for one replica.
type Snapshot struct {
	Metrics             ReplicaMetrics
	LastSuccess         time.Time
	ConsecutiveFailures int
	Stale               bool
	HasData             bool
}

// Store provides read-only access to the latest per-replica telemetry snapshots.
type Store interface {
	Get(replicaID string) (Snapshot, bool)
}

var _ Store = (*Scraper)(nil)

type workerEntry struct {
	endpoint discovery.Endpoint
	cancel   context.CancelFunc
}

// Scraper manages one background HTTP polling goroutine per discovered backend
// endpoint, maintains thread-safe per-replica Snapshots, tracks scrape
// staleness, and invokes an optional OnUpdate hook on every successful scrape.
type Scraper struct {
	// OnUpdate is invoked outside internal locks after every successful scrape.
	// If set directly after NewScraper, it must be assigned before SetEndpoints.
	OnUpdate func(replicaID string, snap Snapshot)

	interval       time.Duration
	timeout        time.Duration
	staleThreshold int
	client         *http.Client

	baseCtx    context.Context
	baseCancel context.CancelFunc
	wg         sync.WaitGroup

	mu        sync.RWMutex
	closed    bool
	workers   map[string]*workerEntry
	snapshots map[string]Snapshot
}

// NewScraper creates a Scraper configured from cfg with an optional onUpdate
// callback invoked after every successful replica scrape.
func NewScraper(cfg config.ScrapeConfig, onUpdate func(replicaID string, snap Snapshot)) *Scraper {
	interval := cfg.Interval
	if interval <= 0 {
		interval = defaultScrapeInterval
	}
	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = defaultScrapeTimeout
	}
	staleThreshold := cfg.StaleThreshold
	if staleThreshold < 1 {
		staleThreshold = defaultStaleThreshold
	}

	transport := &http.Transport{
		MaxIdleConns:        128,
		MaxIdleConnsPerHost: 4,
		IdleConnTimeout:     30 * time.Second,
	}

	baseCtx, baseCancel := context.WithCancel(context.Background())
	return &Scraper{
		OnUpdate:       onUpdate,
		interval:       interval,
		timeout:        timeout,
		staleThreshold: staleThreshold,
		client:         &http.Client{Transport: transport},
		baseCtx:        baseCtx,
		baseCancel:     baseCancel,
		workers:        make(map[string]*workerEntry),
		snapshots:      make(map[string]Snapshot),
	}
}

// Get returns the latest telemetry snapshot for replicaID, if known.
func (s *Scraper) Get(replicaID string) (Snapshot, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	snap, ok := s.snapshots[replicaID]
	return snap, ok
}

// SetEndpoints reconciles the active set of background scrape goroutines to
// match endpoints: new or re-addressed endpoints spawn polling goroutines, and
// removed endpoints have their goroutines cancelled and snapshots purged.
func (s *Scraper) SetEndpoints(endpoints []discovery.Endpoint) {
	desired := make(map[string]discovery.Endpoint, len(endpoints))
	for _, ep := range endpoints {
		if ep.ID == "" || ep.Address == "" {
			continue
		}
		desired[ep.ID] = ep
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}

	for id, worker := range s.workers {
		ep, keep := desired[id]
		if !keep || ep.Address != worker.endpoint.Address {
			worker.cancel()
			delete(s.workers, id)
			if !keep {
				delete(s.snapshots, id)
			}
		}
	}

	for id, ep := range desired {
		if _, exists := s.workers[id]; exists {
			continue
		}
		workerCtx, cancel := context.WithCancel(s.baseCtx)
		worker := &workerEntry{
			endpoint: ep,
			cancel:   cancel,
		}
		s.workers[id] = worker
		s.wg.Add(1)
		go s.pollLoop(workerCtx, worker)
	}
}

// Close cancels all active scrape goroutines, waits for them to exit cleanly,
// and releases idle HTTP connections. Close is safe to call multiple times.
func (s *Scraper) Close() {
	s.mu.Lock()
	if !s.closed {
		s.closed = true
		s.baseCancel()
		for id, worker := range s.workers {
			worker.cancel()
			delete(s.workers, id)
		}
		clear(s.snapshots)
	}
	s.mu.Unlock()

	s.wg.Wait()
	s.client.CloseIdleConnections()
}

func (s *Scraper) pollLoop(ctx context.Context, worker *workerEntry) {
	defer s.wg.Done()

	s.scrapeAndRecord(ctx, worker)

	ticker := time.NewTicker(s.interval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			s.scrapeAndRecord(ctx, worker)
		}
	}
}

func (s *Scraper) scrapeAndRecord(ctx context.Context, worker *workerEntry) {
	if ctx.Err() != nil {
		return
	}
	metrics, err := s.scrapeOnce(ctx, worker.endpoint)
	if err != nil {
		// Ignore cancellation errors triggered during endpoint removal or Close.
		if ctx.Err() != nil {
			return
		}
		s.recordFailure(worker)
		return
	}
	s.recordSuccess(worker, metrics, time.Now())
}

func (s *Scraper) scrapeOnce(ctx context.Context, ep discovery.Endpoint) (ReplicaMetrics, error) {
	reqCtx, cancel := context.WithTimeout(ctx, s.timeout)
	defer cancel()

	metricsURL := strings.TrimRight(ep.Address, "/") + "/metrics"
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, metricsURL, nil)
	if err != nil {
		return ReplicaMetrics{}, fmt.Errorf("build metrics request %q: %w", metricsURL, err)
	}

	resp, err := s.client.Do(req)
	if err != nil {
		return ReplicaMetrics{}, fmt.Errorf("scrape %q: %w", metricsURL, err)
	}
	defer func() {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10))
		_ = resp.Body.Close()
	}()

	if resp.StatusCode != http.StatusOK {
		return ReplicaMetrics{}, fmt.Errorf("scrape %q: unexpected status %d", metricsURL, resp.StatusCode)
	}

	parsed, err := ParseVLLMMetrics(io.LimitReader(resp.Body, maxMetricsResponseSize))
	if err != nil {
		return ReplicaMetrics{}, fmt.Errorf("parse metrics from %q: %w", metricsURL, err)
	}
	return parsed, nil
}

func (s *Scraper) recordSuccess(worker *workerEntry, m ReplicaMetrics, now time.Time) {
	s.mu.Lock()
	if s.closed || s.workers[worker.endpoint.ID] != worker {
		s.mu.Unlock()
		return
	}
	snap := Snapshot{
		Metrics:             m,
		LastSuccess:         now,
		ConsecutiveFailures: 0,
		Stale:               false,
		HasData:             true,
	}
	s.snapshots[worker.endpoint.ID] = snap
	cb := s.OnUpdate
	s.mu.Unlock()

	if cb != nil {
		cb(worker.endpoint.ID, snap)
	}
}

func (s *Scraper) recordFailure(worker *workerEntry) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || s.workers[worker.endpoint.ID] != worker {
		return
	}
	snap := s.snapshots[worker.endpoint.ID]
	snap.ConsecutiveFailures++
	if snap.ConsecutiveFailures >= s.staleThreshold {
		snap.Stale = true
	}
	s.snapshots[worker.endpoint.ID] = snap
}
