package metrics

import (
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Archer-SN/infergrid/router/internal/config"
	"github.com/Archer-SN/infergrid/router/internal/discovery"
)

func almostEqual(a, b float64) bool {
	return math.Abs(a-b) < 1e-9
}

func TestParseVLLMMetricsV1Primary(t *testing.T) {
	exposition := `
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct-AWQ"} 0.64
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct-AWQ"} 7
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct-AWQ"} 3
# HELP vllm:prefix_cache_hits_total Prefix cache hits, in terms of number of cached tokens.
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct-AWQ"} 4200
# HELP vllm:prefix_cache_queries_total Prefix cache queries, in terms of number of queried tokens.
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct-AWQ"} 5000
`

	got, err := ParseVLLMMetrics(strings.NewReader(exposition))
	if err != nil {
		t.Fatalf("ParseVLLMMetrics returned error: %v", err)
	}
	if !almostEqual(got.KVCacheUsage, 0.64) {
		t.Errorf("KVCacheUsage = %v, want 0.64", got.KVCacheUsage)
	}
	if !almostEqual(got.RequestsRunning, 7) {
		t.Errorf("RequestsRunning = %v, want 7", got.RequestsRunning)
	}
	if !almostEqual(got.RequestsWaiting, 3) {
		t.Errorf("RequestsWaiting = %v, want 3", got.RequestsWaiting)
	}
	if !almostEqual(got.PrefixCacheHits, 4200) {
		t.Errorf("PrefixCacheHits = %v, want 4200", got.PrefixCacheHits)
	}
	if !almostEqual(got.PrefixCacheQueries, 5000) {
		t.Errorf("PrefixCacheQueries = %v, want 5000", got.PrefixCacheQueries)
	}
}

func TestParseVLLMMetricsV0Fallback(t *testing.T) {
	exposition := `
# TYPE vllm:gpu_cache_usage_perc gauge
vllm:gpu_cache_usage_perc{model_name="meta-llama/Llama-3-8B"} 0.42
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="meta-llama/Llama-3-8B"} 4
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="meta-llama/Llama-3-8B"} 1
# TYPE vllm:gpu_prefix_cache_hits_total counter
vllm:gpu_prefix_cache_hits_total{model_name="meta-llama/Llama-3-8B"} 150
# TYPE vllm:gpu_prefix_cache_queries_total counter
vllm:gpu_prefix_cache_queries_total{model_name="meta-llama/Llama-3-8B"} 200
`

	got, err := ParseVLLMMetrics(strings.NewReader(exposition))
	if err != nil {
		t.Fatalf("ParseVLLMMetrics returned error: %v", err)
	}
	if !almostEqual(got.KVCacheUsage, 0.42) {
		t.Errorf("KVCacheUsage = %v, want 0.42", got.KVCacheUsage)
	}
	if !almostEqual(got.RequestsRunning, 4) {
		t.Errorf("RequestsRunning = %v, want 4", got.RequestsRunning)
	}
	if !almostEqual(got.RequestsWaiting, 1) {
		t.Errorf("RequestsWaiting = %v, want 1", got.RequestsWaiting)
	}
	if !almostEqual(got.PrefixCacheHits, 150) {
		t.Errorf("PrefixCacheHits = %v, want 150", got.PrefixCacheHits)
	}
	if !almostEqual(got.PrefixCacheQueries, 200) {
		t.Errorf("PrefixCacheQueries = %v, want 200", got.PrefixCacheQueries)
	}
}

func TestParseVLLMMetricsV1PrecedenceOverV0(t *testing.T) {
	exposition := `
# TYPE vllm:gpu_cache_usage_perc gauge
vllm:gpu_cache_usage_perc 0.15
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc 0.83
# TYPE vllm:gpu_prefix_cache_hits_total counter
vllm:gpu_prefix_cache_hits_total 10
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total 90
# TYPE vllm:gpu_prefix_cache_queries_total counter
vllm:gpu_prefix_cache_queries_total 20
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total 100
`

	got, err := ParseVLLMMetrics(strings.NewReader(exposition))
	if err != nil {
		t.Fatalf("ParseVLLMMetrics returned error: %v", err)
	}
	if !almostEqual(got.KVCacheUsage, 0.83) {
		t.Fatalf("expected vllm:kv_cache_usage_perc (0.83) to take precedence over vllm:gpu_cache_usage_perc (0.15), got %v", got.KVCacheUsage)
	}
	if !almostEqual(got.PrefixCacheHits, 90) {
		t.Fatalf("expected vllm:prefix_cache_hits_total (90) precedence without double-counting, got %v", got.PrefixCacheHits)
	}
	if !almostEqual(got.PrefixCacheQueries, 100) {
		t.Fatalf("expected vllm:prefix_cache_queries_total (100) precedence without double-counting, got %v", got.PrefixCacheQueries)
	}
}

func TestParseVLLMMetricsClampingAndErrors(t *testing.T) {
	t.Run("clamps above one", func(t *testing.T) {
		got, err := ParseVLLMMetrics(strings.NewReader("vllm:kv_cache_usage_perc 1.45\n"))
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !almostEqual(got.KVCacheUsage, 1.0) {
			t.Fatalf("KVCacheUsage = %v, want 1.0", got.KVCacheUsage)
		}
	})

	t.Run("clamps below zero", func(t *testing.T) {
		got, err := ParseVLLMMetrics(strings.NewReader("vllm:kv_cache_usage_perc -0.25\n"))
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !almostEqual(got.KVCacheUsage, 0.0) {
			t.Fatalf("KVCacheUsage = %v, want 0.0", got.KVCacheUsage)
		}
	})

	t.Run("sums multi-engine running and waiting gauges", func(t *testing.T) {
		body := `
vllm:num_requests_running{engine="0"} 3
vllm:num_requests_running{engine="1"} 5
vllm:num_requests_waiting{engine="0"} 2
vllm:num_requests_waiting{engine="1"} 4
`
		got, err := ParseVLLMMetrics(strings.NewReader(body))
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !almostEqual(got.RequestsRunning, 8) || !almostEqual(got.RequestsWaiting, 6) {
			t.Fatalf("expected running=8 waiting=6, got %+v", got)
		}
	})

	t.Run("invalid exposition returns error", func(t *testing.T) {
		if _, err := ParseVLLMMetrics(strings.NewReader("not valid prometheus {===}\n")); err == nil {
			t.Fatal("expected parse error for malformed exposition, got nil")
		}
	})
}

func waitUntil(t *testing.T, timeout time.Duration, desc string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out after %v waiting for: %s", timeout, desc)
}

func TestScraperUpdatesStaleRecoveryAndOnUpdate(t *testing.T) {
	var mode atomic.Int32 // 0: healthy v1, 1: 500 error, 2: recovered v2
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/metrics" {
			http.NotFound(w, r)
			return
		}
		switch mode.Load() {
		case 0:
			_, _ = fmt.Fprint(w, "vllm:kv_cache_usage_perc 0.55\nvllm:num_requests_running 2\nvllm:num_requests_waiting 1\n")
		case 1:
			w.WriteHeader(http.StatusInternalServerError)
		case 2:
			_, _ = fmt.Fprint(w, "vllm:kv_cache_usage_perc 0.88\nvllm:num_requests_running 6\nvllm:num_requests_waiting 3\n")
		}
	}))
	defer srv.Close()

	var (
		cbMu       sync.Mutex
		cbUpdates  []Snapshot
		cbReplicas []string
	)
	scraper := NewScraper(config.ScrapeConfig{
		Interval:       15 * time.Millisecond,
		Timeout:        10 * time.Millisecond,
		StaleThreshold: 3,
	}, func(replicaID string, snap Snapshot) {
		cbMu.Lock()
		cbReplicas = append(cbReplicas, replicaID)
		cbUpdates = append(cbUpdates, snap)
		cbMu.Unlock()
	})
	defer scraper.Close()

	// Ensure Scraper satisfies Store interface.
	var store Store = scraper

	scraper.SetEndpoints([]discovery.Endpoint{
		{ID: "vllm-0", Address: srv.URL},
	})

	waitUntil(t, 2*time.Second, "initial healthy snapshot", func() bool {
		snap, ok := store.Get("vllm-0")
		return ok && snap.HasData && !snap.Stale && almostEqual(snap.Metrics.KVCacheUsage, 0.55)
	})

	cbMu.Lock()
	initialCBCount := len(cbUpdates)
	if initialCBCount == 0 || cbReplicas[0] != "vllm-0" {
		cbMu.Unlock()
		t.Fatalf("expected OnUpdate to fire for vllm-0, got count=%d replicas=%v", initialCBCount, cbReplicas)
	}
	cbMu.Unlock()

	// Flip backend to HTTP 500 and wait for StaleThreshold=3 failures.
	mode.Store(1)
	waitUntil(t, 2*time.Second, "snapshot marked stale after 3 failures", func() bool {
		snap, ok := store.Get("vllm-0")
		return ok && snap.Stale && snap.ConsecutiveFailures >= 3 && snap.HasData && almostEqual(snap.Metrics.KVCacheUsage, 0.55)
	})

	// Capture callback count while failing, wait a few ticks, verify OnUpdate does not fire on failures.
	cbMu.Lock()
	failingCBCount := len(cbUpdates)
	cbMu.Unlock()
	time.Sleep(50 * time.Millisecond)
	cbMu.Lock()
	if len(cbUpdates) != failingCBCount {
		got := len(cbUpdates)
		cbMu.Unlock()
		t.Fatalf("OnUpdate fired during failing scrapes: before=%d after=%d", failingCBCount, got)
	}
	cbMu.Unlock()

	// Recover backend to HTTP 200 with updated metrics and verify recovery clears Stale.
	mode.Store(2)
	waitUntil(t, 2*time.Second, "snapshot recovered and cleared stale", func() bool {
		snap, ok := store.Get("vllm-0")
		return ok && !snap.Stale && snap.ConsecutiveFailures == 0 && almostEqual(snap.Metrics.KVCacheUsage, 0.88) && almostEqual(snap.Metrics.RequestsRunning, 6)
	})

	cbMu.Lock()
	if len(cbUpdates) <= failingCBCount {
		got := len(cbUpdates)
		cbMu.Unlock()
		t.Fatalf("expected OnUpdate to fire on recovery: before=%d after=%d", failingCBCount, got)
	}
	last := cbUpdates[len(cbUpdates)-1]
	cbMu.Unlock()
	if !almostEqual(last.Metrics.KVCacheUsage, 0.88) || last.Stale {
		t.Fatalf("unexpected last callback snapshot on recovery: %+v", last)
	}
}

func TestScraperEndpointRemovalAndCloseCleanup(t *testing.T) {
	var hits1, hits2 atomic.Int64
	srv1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits1.Add(1)
		_, _ = fmt.Fprint(w, "vllm:kv_cache_usage_perc 0.20\n")
	}))
	defer srv1.Close()

	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits2.Add(1)
		_, _ = fmt.Fprint(w, "vllm:kv_cache_usage_perc 0.40\n")
	}))
	defer srv2.Close()

	scraper := NewScraper(config.ScrapeConfig{
		Interval:       15 * time.Millisecond,
		Timeout:        10 * time.Millisecond,
		StaleThreshold: 2,
	}, nil)

	ep1 := discovery.Endpoint{ID: "vllm-1", Address: srv1.URL}
	ep2 := discovery.Endpoint{ID: "vllm-2", Address: srv2.URL}
	scraper.SetEndpoints([]discovery.Endpoint{ep1, ep2})

	waitUntil(t, 2*time.Second, "both replicas scraped", func() bool {
		s1, ok1 := scraper.Get("vllm-1")
		s2, ok2 := scraper.Get("vllm-2")
		return ok1 && s1.HasData && ok2 && s2.HasData
	})

	// Remove vllm-2 and verify its snapshot is purged and polling stops.
	scraper.SetEndpoints([]discovery.Endpoint{ep1})
	if _, ok := scraper.Get("vllm-2"); ok {
		t.Fatal("expected vllm-2 snapshot to be removed immediately after SetEndpoints")
	}

	// Wait briefly for any in-flight scrape to unwind, then verify no further hits to srv2.
	time.Sleep(30 * time.Millisecond)
	hits2AfterRemove := hits2.Load()
	time.Sleep(60 * time.Millisecond)
	if got := hits2.Load(); got != hits2AfterRemove {
		t.Fatalf("removed endpoint vllm-2 continued receiving scrapes: before=%d after=%d", hits2AfterRemove, got)
	}
	if _, ok := scraper.Get("vllm-2"); ok {
		t.Fatal("removed endpoint vllm-2 resurrected in snapshot store")
	}

	// Close must stop all remaining goroutines and be idempotent.
	scraper.Close()
	scraper.Close()

	hits1AfterClose := hits1.Load()
	time.Sleep(60 * time.Millisecond)
	if got := hits1.Load(); got != hits1AfterClose {
		t.Fatalf("scraper continued polling after Close(): before=%d after=%d", hits1AfterClose, got)
	}

	// SetEndpoints after Close must be a safe no-op.
	scraper.SetEndpoints([]discovery.Endpoint{ep1})
	if _, ok := scraper.Get("vllm-1"); ok {
		t.Fatal("expected no snapshots after Close()")
	}
}

func TestScraperAddressChangeSwitchesTarget(t *testing.T) {
	srvOld := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = fmt.Fprint(w, "vllm:kv_cache_usage_perc 0.11\n")
	}))
	defer srvOld.Close()

	srvNew := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = fmt.Fprint(w, "vllm:kv_cache_usage_perc 0.77\n")
	}))
	defer srvNew.Close()

	scraper := NewScraper(config.ScrapeConfig{
		Interval:       15 * time.Millisecond,
		Timeout:        10 * time.Millisecond,
		StaleThreshold: 2,
	}, nil)
	defer scraper.Close()

	scraper.SetEndpoints([]discovery.Endpoint{{ID: "vllm-0", Address: srvOld.URL}})
	waitUntil(t, 2*time.Second, "old address scraped", func() bool {
		snap, ok := scraper.Get("vllm-0")
		return ok && snap.HasData && almostEqual(snap.Metrics.KVCacheUsage, 0.11)
	})

	scraper.SetEndpoints([]discovery.Endpoint{{ID: "vllm-0", Address: srvNew.URL}})
	waitUntil(t, 2*time.Second, "new address scraped", func() bool {
		snap, ok := scraper.Get("vllm-0")
		return ok && snap.HasData && almostEqual(snap.Metrics.KVCacheUsage, 0.77)
	})
}

func TestScraperConcurrentGetAndSetEndpointsRaceFree(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = fmt.Fprint(w, "vllm:kv_cache_usage_perc 0.50\nvllm:num_requests_running 3\n")
	}))
	defer srv.Close()

	var callbackCount atomic.Int64
	scraper := NewScraper(config.ScrapeConfig{
		Interval:       10 * time.Millisecond,
		Timeout:        8 * time.Millisecond,
		StaleThreshold: 2,
	}, func(_ string, _ Snapshot) {
		callbackCount.Add(1)
	})
	defer scraper.Close()

	var wg sync.WaitGroup
	stop := make(chan struct{})

	// Concurrent topology churner.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 40; i++ {
			switch i % 3 {
			case 0:
				scraper.SetEndpoints([]discovery.Endpoint{
					{ID: "r-0", Address: srv.URL},
					{ID: "r-1", Address: srv.URL},
				})
			case 1:
				scraper.SetEndpoints([]discovery.Endpoint{
					{ID: "r-1", Address: srv.URL},
					{ID: "r-2", Address: srv.URL},
				})
			case 2:
				scraper.SetEndpoints(nil)
			}
			time.Sleep(2 * time.Millisecond)
		}
		close(stop)
	}()

	// Concurrent readers hammering Get.
	for r := 0; r < 4; r++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
					_, _ = scraper.Get("r-0")
					_, _ = scraper.Get("r-1")
					_, _ = scraper.Get("r-2")
				}
			}
		}()
	}

	wg.Wait()
	scraper.Close()
}
