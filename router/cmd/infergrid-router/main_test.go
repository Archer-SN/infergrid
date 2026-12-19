package main

import (
	"context"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"

	"github.com/Archer-SN/infergrid/router/internal/config"
	"github.com/Archer-SN/infergrid/router/internal/discovery"
	"github.com/Archer-SN/infergrid/router/internal/metrics"
	"github.com/Archer-SN/infergrid/router/internal/prefix"
	"github.com/Archer-SN/infergrid/router/internal/proxy"
	"github.com/Archer-SN/infergrid/router/internal/scheduler"
	"github.com/Archer-SN/infergrid/router/internal/telemetry"
)

func TestReconcileTopologyPurgesRetiredReplicas(t *testing.T) {
	t.Parallel()

	cfg := config.Default()
	cfg.Proxy.CircuitFailureThreshold = 1

	tel, err := telemetry.New(context.Background(), cfg.Telemetry)
	if err != nil {
		t.Fatalf("telemetry.New: %v", err)
	}
	t.Cleanup(func() { _ = tel.Shutdown(context.Background()) })

	tracker := prefix.NewTracker(cfg.Prefix)
	scraper := metrics.NewScraper(cfg.Scrape, nil)
	t.Cleanup(scraper.Close)
	sched := scheduler.New(cfg.Scoring, scraper, tracker)
	breaker := proxy.NewBreaker(cfg.Proxy, func(replicaID string, state proxy.BreakerState) {
		tel.SetCircuitBreakerState(replicaID, int(state))
	})

	logger := slog.New(slog.NewJSONHandler(io.Discard, nil))
	reconciler := &topologyReconciler{
		scraper: scraper,
		tracker: tracker,
		sched:   sched,
		breaker: breaker,
		tel:     tel,
		logger:  logger,
	}

	ep0 := discovery.Endpoint{ID: "vllm-0", Address: "http://127.0.0.1:18000"}
	ep1 := discovery.Endpoint{ID: "vllm-1", Address: "http://127.0.0.1:18001"}

	// Step 1: Discover vllm-0 and vllm-1.
	prev := reconciler.reconcile(nil, []discovery.Endpoint{ep0, ep1})
	if len(prev) != 2 {
		t.Fatalf("tracked IDs = %d, want 2", len(prev))
	}

	// Populate state across prefix tracker, scheduler, breaker, and telemetry for both replicas.
	blocks := []uint64{101, 202, 303}
	tracker.Record("vllm-0", blocks)
	tracker.Record("vllm-1", blocks)
	dec1, err := sched.Select(config.PolicyRoundRobin, []discovery.Endpoint{ep1}, blocks)
	if err != nil {
		t.Fatalf("sched.Select: %v", err)
	}
	tel.SetBackendInFlight("vllm-1", sched.InFlight("vllm-1"))
	breaker.RecordFailure("vllm-1") // Opens breaker and sets gauge = 1.

	if tracker.CachedBlocks("vllm-1") != 3 {
		t.Fatalf("vllm-1 cached blocks = %d, want 3", tracker.CachedBlocks("vllm-1"))
	}
	if breaker.State("vllm-1") != proxy.StateOpen {
		t.Fatalf("vllm-1 breaker state = %v, want StateOpen", breaker.State("vllm-1"))
	}

	// Step 2: Retire vllm-1 while keeping vllm-0.
	next := reconciler.reconcile(prev, []discovery.Endpoint{ep0})
	if len(next) != 1 {
		t.Fatalf("tracked IDs after retirement = %d, want 1", len(next))
	}

	// Retired vllm-1 state must be purged across every component.
	if tracker.CachedBlocks("vllm-1") != 0 {
		t.Fatalf("vllm-1 cached blocks after removal = %d, want 0", tracker.CachedBlocks("vllm-1"))
	}
	if tracker.CachedBlocks("vllm-0") != 3 {
		t.Fatalf("vllm-0 cached blocks should remain 3, got %d", tracker.CachedBlocks("vllm-0"))
	}
	if breaker.State("vllm-1") != proxy.StateClosed {
		t.Fatalf("vllm-1 breaker state after removal = %v, want StateClosed", breaker.State("vllm-1"))
	}
	if sched.InFlight("vllm-1") != 0 {
		t.Fatalf("vllm-1 scheduler InFlight after removal = %d, want 0", sched.InFlight("vllm-1"))
	}
	// Releasing previously acquired decision must remain safe and not resurrect map entry.
	dec1.Release()
	if sched.InFlight("vllm-1") != 0 {
		t.Fatalf("vllm-1 scheduler InFlight after Release = %d, want 0", sched.InFlight("vllm-1"))
	}

	// Verify Prometheus gauges for vllm-1 were removed while vllm-0 stays present.
	rec := httptest.NewRecorder()
	tel.MetricsHandler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	parser := expfmt.NewTextParser(model.UTF8Validation)
	fams, err := parser.TextToMetricFamilies(strings.NewReader(rec.Body.String()))
	if err != nil {
		t.Fatalf("parse /metrics: %v", err)
	}
	for _, metricName := range []string{"infergrid_router_backend_inflight", "infergrid_router_circuit_breaker_state"} {
		mf := fams[metricName]
		if mf == nil {
			t.Fatalf("expected metric family %s to exist for vllm-0", metricName)
		}
		for _, m := range mf.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "replica" && lp.GetValue() == "vllm-1" {
					t.Fatalf("stale gauge %s still contains retired replica vllm-1", metricName)
				}
			}
		}
	}
}

func TestRouterLifecycleServesSSEMetricsAndDrainsGracefully(t *testing.T) {
	t.Parallel()

	streamStarted := make(chan struct{})
	finishStream := make(chan struct{})
	var closeFinishOnce sync.Once
	releaseStream := func() { closeFinishOnce.Do(func() { close(finishStream) }) }
	t.Cleanup(releaseStream)

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/metrics":
			w.Header().Set("Content-Type", "text/plain; version=0.0.4")
			_, _ = io.WriteString(w, "vllm:kv_cache_usage_perc 0.25\nvllm:num_requests_running 1\nvllm:num_requests_waiting 0\n")
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			flusher := w.(http.Flusher)
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
			flusher.Flush()
			if r.Header.Get("X-Request-Id") == "hold-stream" {
				close(streamStarted)
				select {
				case <-finishStream:
				case <-r.Context().Done():
					return
				}
			}
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"!\"}}]}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			flusher.Flush()
		default:
			http.NotFound(w, r)
		}
	}))
	defer backend.Close()

	cfg := config.Default()
	cfg.ListenAddr = "127.0.0.1:0"
	cfg.MetricsAddr = "127.0.0.1:0"
	cfg.ShutdownTimeout = 5 * time.Second
	cfg.Scrape.Interval = 100 * time.Millisecond
	cfg.Scrape.Timeout = 80 * time.Millisecond
	cfg.Discovery.Mode = "static"
	cfg.Discovery.StaticEndpoints = []string{backend.URL}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	logger := slog.New(slog.NewJSONHandler(io.Discard, nil))
	srv, err := startRouter(ctx, cfg, logger)
	if err != nil {
		t.Fatalf("startRouter: %v", err)
	}

	transport := &http.Transport{DisableKeepAlives: true}
	t.Cleanup(transport.CloseIdleConnections)
	client := &http.Client{
		Timeout:   5 * time.Second,
		Transport: transport,
	}

	// Verify /healthz and /readyz return 200.
	for _, path := range []string{"/healthz", "/readyz"} {
		resp, err := client.Get("http://" + srv.proxyAddr + path)
		if err != nil {
			t.Fatalf("GET %s: %v", path, err)
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("GET %s status = %d, want 200", path, resp.StatusCode)
		}
	}

	// Send one quick SSE request and verify observability headers + /metrics exposition.
	body := `{"model":"qwen-7b","stream":true,"messages":[{"role":"user","content":"hello from integration test"}]}`
	resp, err := client.Post("http://"+srv.proxyAddr+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	rawSSE, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST status = %d, want 200 (body=%s)", resp.StatusCode, string(rawSSE))
	}
	if resp.Header.Get(proxy.HeaderPolicy) != config.PolicyPrefixKVAware {
		t.Fatalf("policy header = %q, want %q", resp.Header.Get(proxy.HeaderPolicy), config.PolicyPrefixKVAware)
	}
	if resp.Header.Get(proxy.HeaderReplica) == "" {
		t.Fatal("expected non-empty X-InferGrid-Replica header")
	}

	metricsResp, err := client.Get("http://" + srv.metricsAddr + "/metrics")
	if err != nil {
		t.Fatalf("GET /metrics: %v", err)
	}
	metricsBody, _ := io.ReadAll(metricsResp.Body)
	_ = metricsResp.Body.Close()
	if metricsResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /metrics status = %d, want 200", metricsResp.StatusCode)
	}
	if !strings.Contains(string(metricsBody), "infergrid_router_requests_total") ||
		!strings.Contains(string(metricsBody), "infergrid_router_ttft_seconds") {
		t.Fatalf("expected router metrics in /metrics output, got:\n%s", string(metricsBody))
	}

	// Start a long-lived SSE request, then trigger shutdown and verify graceful stream drain.
	drainResult := make(chan int, 1)
	go func() {
		req, err := http.NewRequest(http.MethodPost, "http://"+srv.proxyAddr+"/v1/chat/completions", strings.NewReader(body))
		if err != nil {
			drainResult <- -1
			return
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Request-Id", "hold-stream")
		r, err := client.Do(req)
		if err != nil {
			drainResult <- -2
			return
		}
		_, _ = io.ReadAll(r.Body)
		_ = r.Body.Close()
		drainResult <- r.StatusCode
	}()

	<-streamStarted
	// Trigger graceful shutdown while SSE stream is active.
	cancel()

	// Wait briefly for SetDraining(true) to take effect, then release the active SSE stream.
	deadline := time.Now().Add(2 * time.Second)
	for !srv.handler.IsDraining() && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if !srv.handler.IsDraining() {
		t.Fatal("expected handler to enter draining state during shutdown")
	}

	releaseStream()

	if code := <-drainResult; code != http.StatusOK {
		t.Fatalf("in-flight SSE request during drain returned %d, want 200", code)
	}
	if err := srv.wait(); err != nil {
		t.Fatalf("router graceful shutdown returned error: %v", err)
	}
}

func TestEnsureLiveContextFallbackOnExpiredParent(t *testing.T) {
	t.Parallel()

	// Active parent context is returned unchanged.
	activeCtx, activeCancel := context.WithTimeout(context.Background(), time.Minute)
	defer activeCancel()
	gotActive, cancelActive := ensureLiveContext(activeCtx, 2*time.Second)
	defer cancelActive()
	if gotActive != activeCtx {
		t.Fatal("expected active context to be returned unchanged")
	}

	// Expired parent context receives a fresh bounded fallback context.
	expiredCtx, expiredCancel := context.WithCancel(context.Background())
	expiredCancel()
	gotFallback, cancelFallback := ensureLiveContext(expiredCtx, 2*time.Second)
	defer cancelFallback()
	if gotFallback.Err() != nil {
		t.Fatalf("expected live fallback context, got Err() = %v", gotFallback.Err())
	}
	if _, hasDeadline := gotFallback.Deadline(); !hasDeadline {
		t.Fatal("expected fallback context to have a bounded deadline")
	}
}
