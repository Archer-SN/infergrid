package telemetry

import (
	"context"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	dto "github.com/prometheus/client_model/go"
	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"

	"github.com/Archer-SN/infergrid/router/internal/config"
)

func scrapeMetrics(t *testing.T, handler http.Handler) map[string]*dto.MetricFamily {
	t.Helper()

	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("GET /metrics status = %d, want 200 (body=%s)", rec.Code, rec.Body.String())
	}

	parser := expfmt.NewTextParser(model.UTF8Validation)
	families, err := parser.TextToMetricFamilies(strings.NewReader(rec.Body.String()))
	if err != nil {
		t.Fatalf("parse /metrics exposition: %v", err)
	}
	return families
}

func findMetricByLabels(mf *dto.MetricFamily, want map[string]string) *dto.Metric {
	if mf == nil {
		return nil
	}
	for _, m := range mf.GetMetric() {
		if len(m.GetLabel()) != len(want) {
			continue
		}
		matched := true
		for _, lp := range m.GetLabel() {
			if want[lp.GetName()] != lp.GetValue() {
				matched = false
				break
			}
		}
		if matched {
			return m
		}
	}
	return nil
}

func TestTelemetry_PrometheusMetricsScrapeAllEight(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	tel, err := New(ctx, config.TelemetryConfig{ServiceName: "infergrid-router"})
	if err != nil {
		t.Fatalf("New telemetry error: %v", err)
	}
	t.Cleanup(func() {
		if err := tel.Shutdown(context.Background()); err != nil {
			t.Errorf("Shutdown error: %v", err)
		}
	})

	if tel.Registry() == nil {
		t.Fatal("Registry() returned nil")
	}

	// Record observations across all 8 required router metrics.
	tel.RecordRequest("prefix-kv-aware", "vllm-0", 200)
	tel.RecordRequest("prefix-kv-aware", "vllm-0", 200)
	tel.RecordRequest("round-robin", "vllm-1", 503)

	tel.ObserveRoutingDecision("prefix-kv-aware", 250*time.Microsecond)
	tel.ObservePrefixMatchRatio("prefix-kv-aware", 0.75)
	tel.ObserveTTFT("prefix-kv-aware", "vllm-0", 120*time.Millisecond)
	tel.ObserveTPOT("prefix-kv-aware", "vllm-0", 18*time.Millisecond)
	tel.ObserveE2ELatency("prefix-kv-aware", "vllm-0", 1500*time.Millisecond)
	tel.SetBackendInFlight("vllm-0", 4)
	tel.SetCircuitBreakerState("vllm-0", CircuitStateClosed)
	tel.SetCircuitBreakerState("vllm-1", CircuitStateOpen)
	tel.SetCircuitBreakerState("vllm-2", CircuitStateHalfOpen)

	families := scrapeMetrics(t, tel.MetricsHandler())

	requiredMetrics := []string{
		"infergrid_router_requests_total",
		"infergrid_router_routing_decision_seconds",
		"infergrid_router_predicted_prefix_match_ratio",
		"infergrid_router_ttft_seconds",
		"infergrid_router_tpot_seconds",
		"infergrid_router_e2e_latency_seconds",
		"infergrid_router_backend_inflight",
		"infergrid_router_circuit_breaker_state",
	}
	for _, name := range requiredMetrics {
		if _, ok := families[name]; !ok {
			t.Fatalf("missing required metric family %q in /metrics output", name)
		}
	}

	// 1. infergrid_router_requests_total{policy, replica, status_code}
	reqMetric := findMetricByLabels(families["infergrid_router_requests_total"], map[string]string{
		"policy":      "prefix-kv-aware",
		"replica":     "vllm-0",
		"status_code": "200",
	})
	if reqMetric == nil || reqMetric.GetCounter().GetValue() != 2 {
		t.Fatalf("requests_total{prefix-kv-aware,vllm-0,200} = %v, want 2", reqMetric)
	}
	reqErrMetric := findMetricByLabels(families["infergrid_router_requests_total"], map[string]string{
		"policy":      "round-robin",
		"replica":     "vllm-1",
		"status_code": "503",
	})
	if reqErrMetric == nil || reqErrMetric.GetCounter().GetValue() != 1 {
		t.Fatalf("requests_total{round-robin,vllm-1,503} = %v, want 1", reqErrMetric)
	}

	// 2. infergrid_router_routing_decision_seconds{policy}
	routeMetric := findMetricByLabels(families["infergrid_router_routing_decision_seconds"], map[string]string{
		"policy": "prefix-kv-aware",
	})
	if routeMetric == nil || routeMetric.GetHistogram().GetSampleCount() != 1 {
		t.Fatalf("routing_decision_seconds sample count mismatch: %v", routeMetric)
	}

	// 3. infergrid_router_predicted_prefix_match_ratio{policy} with buckets 0.0, 0.1, ..., 1.0
	prefixMetric := findMetricByLabels(families["infergrid_router_predicted_prefix_match_ratio"], map[string]string{
		"policy": "prefix-kv-aware",
	})
	if prefixMetric == nil || prefixMetric.GetHistogram().GetSampleCount() != 1 {
		t.Fatalf("predicted_prefix_match_ratio sample count mismatch: %v", prefixMetric)
	}
	wantBounds := []float64{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0}
	gotBuckets := prefixMetric.GetHistogram().GetBucket()
	// Prometheus text exposition appends the implicit +Inf bucket after all finite bounds.
	if len(gotBuckets) != len(wantBounds)+1 {
		t.Fatalf("prefix_match_ratio bucket count = %d, want %d (11 finite + +Inf)", len(gotBuckets), len(wantBounds)+1)
	}
	for i, wantUB := range wantBounds {
		if math.Abs(gotBuckets[i].GetUpperBound()-wantUB) > 1e-12 {
			t.Errorf("bucket[%d] upper bound = %v, want %v", i, gotBuckets[i].GetUpperBound(), wantUB)
		}
	}
	if !math.IsInf(gotBuckets[len(wantBounds)].GetUpperBound(), 1) {
		t.Errorf("final bucket upper bound = %v, want +Inf", gotBuckets[len(wantBounds)].GetUpperBound())
	}

	// 4, 5, 6. TTFT, TPOT, E2E latency histograms{policy, replica}
	for _, tc := range []struct {
		name    string
		wantSum float64
	}{
		{"infergrid_router_ttft_seconds", 0.120},
		{"infergrid_router_tpot_seconds", 0.018},
		{"infergrid_router_e2e_latency_seconds", 1.500},
	} {
		m := findMetricByLabels(families[tc.name], map[string]string{
			"policy":  "prefix-kv-aware",
			"replica": "vllm-0",
		})
		if m == nil || m.GetHistogram().GetSampleCount() != 1 {
			t.Fatalf("%s missing or bad count: %v", tc.name, m)
		}
		if math.Abs(m.GetHistogram().GetSampleSum()-tc.wantSum) > 1e-9 {
			t.Errorf("%s sum = %v, want %v", tc.name, m.GetHistogram().GetSampleSum(), tc.wantSum)
		}
	}

	// 7. infergrid_router_backend_inflight{replica}
	inflightMetric := findMetricByLabels(families["infergrid_router_backend_inflight"], map[string]string{
		"replica": "vllm-0",
	})
	if inflightMetric == nil || inflightMetric.GetGauge().GetValue() != 4 {
		t.Fatalf("backend_inflight{vllm-0} = %v, want 4", inflightMetric)
	}

	// 8. infergrid_router_circuit_breaker_state{replica} (0=closed, 1=open, 2=half-open)
	for replica, wantState := range map[string]float64{
		"vllm-0": 0,
		"vllm-1": 1,
		"vllm-2": 2,
	} {
		cbMetric := findMetricByLabels(families["infergrid_router_circuit_breaker_state"], map[string]string{
			"replica": replica,
		})
		if cbMetric == nil || cbMetric.GetGauge().GetValue() != wantState {
			t.Fatalf("circuit_breaker_state{%s} = %v, want %v", replica, cbMetric, wantState)
		}
	}

	// Removing replica metrics clears per-replica gauges.
	tel.RemoveReplicaMetrics("vllm-0")
	familiesAfter := scrapeMetrics(t, tel.MetricsHandler())
	if m := findMetricByLabels(familiesAfter["infergrid_router_backend_inflight"], map[string]string{"replica": "vllm-0"}); m != nil {
		t.Fatalf("expected vllm-0 inflight gauge to be deleted, still present: %v", m)
	}
	if m := findMetricByLabels(familiesAfter["infergrid_router_circuit_breaker_state"], map[string]string{"replica": "vllm-0"}); m != nil {
		t.Fatalf("expected vllm-0 circuit breaker gauge to be deleted, still present: %v", m)
	}
}

func TestTelemetry_NoopTracerLifecycleAndClamping(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	tel, err := New(ctx, config.TelemetryConfig{
		ServiceName:  "",
		OTLPEndpoint: "",
	})
	if err != nil {
		t.Fatalf("New noop telemetry error: %v", err)
	}

	tracer := tel.Tracer()
	if tracer == nil {
		t.Fatal("Tracer() returned nil")
	}

	spanCtx, span := tracer.Start(ctx, "infergrid.request")
	if span == nil {
		t.Fatal("Start returned nil span")
	}
	if span.IsRecording() {
		t.Fatal("expected noop tracer span to be non-recording when OTLPEndpoint is empty")
	}
	span.End()
	_ = spanCtx

	// Defensive clamping on negative durations and out-of-range ratios must not panic.
	tel.ObserveRoutingDecision("round-robin", -5*time.Millisecond)
	tel.ObservePrefixMatchRatio("round-robin", -0.5)
	tel.ObservePrefixMatchRatio("round-robin", 1.8)
	tel.ObservePrefixMatchRatio("round-robin", math.NaN())
	tel.ObserveTTFT("round-robin", "r0", -time.Second)
	tel.ObserveTPOT("round-robin", "r0", -time.Second)
	tel.ObserveE2ELatency("round-robin", "r0", -time.Second)

	families := scrapeMetrics(t, tel.MetricsHandler())
	pm := findMetricByLabels(families["infergrid_router_predicted_prefix_match_ratio"], map[string]string{
		"policy": "round-robin",
	})
	if pm == nil || pm.GetHistogram().GetSampleCount() != 3 {
		t.Fatalf("clamped prefix_match_ratio count = %v, want 3", pm)
	}
	// Sum of clamped (-0.5 -> 0.0) + (1.8 -> 1.0) + (NaN -> 0.0) == 1.0.
	if math.Abs(pm.GetHistogram().GetSampleSum()-1.0) > 1e-9 {
		t.Fatalf("clamped prefix_match_ratio sum = %v, want 1.0", pm.GetHistogram().GetSampleSum())
	}

	// Idempotent Shutdown must succeed cleanly.
	if err := tel.Shutdown(ctx); err != nil {
		t.Fatalf("first Shutdown error: %v", err)
	}
	if err := tel.Shutdown(ctx); err != nil {
		t.Fatalf("second Shutdown error: %v", err)
	}
}

func TestTelemetry_OTLPTracerConfiguration(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name     string
		endpoint string
		insecure bool
	}{
		{name: "bare host:port insecure", endpoint: "127.0.0.1:4317", insecure: true},
		{name: "http URL", endpoint: "http://127.0.0.1:4317", insecure: true},
		{name: "https URL", endpoint: "https://127.0.0.1:4317", insecure: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := context.Background()
			tel, err := New(ctx, config.TelemetryConfig{
				ServiceName:  "infergrid-router-test",
				OTLPEndpoint: tc.endpoint,
				OTLPInsecure: tc.insecure,
			})
			if err != nil {
				t.Fatalf("New OTLP telemetry(%q) error: %v", tc.endpoint, err)
			}

			// Creating (without exporting) a span confirms the SDK TracerProvider is active.
			_, span := tel.Tracer().Start(ctx, "infergrid.route")
			if !span.IsRecording() {
				t.Fatalf("expected SDK tracer span to be recording when OTLPEndpoint=%q", tc.endpoint)
			}
			// Do not enqueue spans to the batcher before shutdown so shutdown finishes quickly
			// without attempting network I/O against an unbound local port.
			shutCtx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
			defer cancel()
			if err := tel.Shutdown(shutCtx); err != nil {
				t.Fatalf("Shutdown(%q) error: %v", tc.endpoint, err)
			}
		})
	}
}

func TestTelemetry_ShutdownPropagatesErrorToRepeatedAndConcurrentCallers(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	tel, err := New(ctx, config.TelemetryConfig{ServiceName: "infergrid-router"})
	if err != nil {
		t.Fatalf("New error: %v", err)
	}

	// MetricsHandler should return the same cached http.Handler instance across calls.
	h1 := tel.MetricsHandler()
	h2 := tel.MetricsHandler()
	if h1 == nil || h2 == nil {
		t.Fatal("MetricsHandler returned nil")
	}

	sentinel := errors.New("exporter flush failed")
	var calls atomic.Int32
	tel.shutdownFn = func(context.Context) error {
		calls.Add(1)
		time.Sleep(10 * time.Millisecond)
		return sentinel
	}

	const goroutines = 8
	errs := make(chan error, goroutines)
	var wg sync.WaitGroup
	for range goroutines {
		wg.Add(1)
		go func() {
			defer wg.Done()
			errs <- tel.Shutdown(ctx)
		}()
	}
	wg.Wait()
	close(errs)

	for got := range errs {
		if !errors.Is(got, sentinel) {
			t.Fatalf("concurrent Shutdown err = %v, want %v", got, sentinel)
		}
	}

	// Subsequent sequential Shutdown call must also observe the cached error.
	if got := tel.Shutdown(ctx); !errors.Is(got, sentinel) {
		t.Fatalf("repeated Shutdown err = %v, want %v", got, sentinel)
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("shutdownFn invoked %d times, want 1", got)
	}
}
