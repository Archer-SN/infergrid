package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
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
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/Archer-SN/infergrid/router/internal/config"
	"github.com/Archer-SN/infergrid/router/internal/discovery"
	"github.com/Archer-SN/infergrid/router/internal/prefix"
	"github.com/Archer-SN/infergrid/router/internal/scheduler"
	"github.com/Archer-SN/infergrid/router/internal/telemetry"
)

type fakeDiscovery struct {
	mu        sync.RWMutex
	endpoints []discovery.Endpoint
	updates   chan []discovery.Endpoint
}

func newFakeDiscovery(eps ...discovery.Endpoint) *fakeDiscovery {
	cp := make([]discovery.Endpoint, len(eps))
	copy(cp, eps)
	return &fakeDiscovery{
		endpoints: cp,
		updates:   make(chan []discovery.Endpoint, 1),
	}
}

func (f *fakeDiscovery) Run(ctx context.Context) error {
	<-ctx.Done()
	return nil
}

func (f *fakeDiscovery) Endpoints() []discovery.Endpoint {
	f.mu.RLock()
	defer f.mu.RUnlock()
	cp := make([]discovery.Endpoint, len(f.endpoints))
	copy(cp, f.endpoints)
	return cp
}

func (f *fakeDiscovery) SetEndpoints(eps ...discovery.Endpoint) {
	f.mu.Lock()
	cp := make([]discovery.Endpoint, len(eps))
	copy(cp, eps)
	f.endpoints = cp
	f.mu.Unlock()
}

func (f *fakeDiscovery) Subscribe() <-chan []discovery.Endpoint {
	return f.updates
}

func scrapeTelemetry(t *testing.T, tel *telemetry.Telemetry) map[string]*dto.MetricFamily {
	t.Helper()
	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	rec := httptest.NewRecorder()
	tel.MetricsHandler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /metrics status = %d, want 200", rec.Code)
	}
	parser := expfmt.NewTextParser(model.UTF8Validation)
	fams, err := parser.TextToMetricFamilies(strings.NewReader(rec.Body.String()))
	if err != nil {
		t.Fatalf("parse /metrics: %v", err)
	}
	return fams
}

func findMetric(mf *dto.MetricFamily, labels map[string]string) *dto.Metric {
	if mf == nil {
		return nil
	}
	for _, m := range mf.GetMetric() {
		if len(m.GetLabel()) != len(labels) {
			continue
		}
		ok := true
		for _, lp := range m.GetLabel() {
			if labels[lp.GetName()] != lp.GetValue() {
				ok = false
				break
			}
		}
		if ok {
			return m
		}
	}
	return nil
}

func assertOpenAIError(t *testing.T, body []byte, wantType, wantSubstr string) {
	t.Helper()
	var env struct {
		Error struct {
			Message string `json:"message"`
			Type    string `json:"type"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &env); err != nil {
		t.Fatalf("expected OpenAI JSON error, unmarshal failed: %v (raw=%q)", err, string(body))
	}
	if env.Error.Type != wantType {
		t.Fatalf("error.type = %q, want %q (body=%s)", env.Error.Type, wantType, string(body))
	}
	if wantSubstr != "" && !strings.Contains(env.Error.Message, wantSubstr) {
		t.Fatalf("error.message = %q, want substring %q", env.Error.Message, wantSubstr)
	}
}

func TestCircuitBreakerTransitionsClosedOpenHalfOpen(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 12, 19, 12, 0, 0, 0, time.UTC)
	var clockMu sync.Mutex
	clock := func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return now
	}
	advance := func(d time.Duration) {
		clockMu.Lock()
		now = now.Add(d)
		clockMu.Unlock()
	}

	type transition struct {
		replica string
		state   BreakerState
	}
	var (
		mu          sync.Mutex
		transitions []transition
	)

	cfg := config.Default().Proxy
	cfg.CircuitFailureThreshold = 3
	cfg.CircuitBaseBackoff = 2 * time.Second
	cfg.CircuitMaxBackoff = 10 * time.Second

	b := NewBreakerWithClock(cfg, func(replicaID string, state BreakerState) {
		mu.Lock()
		transitions = append(transitions, transition{replica: replicaID, state: state})
		mu.Unlock()
	}, clock)

	const id = "vllm-0"
	if got := b.State(id); got != StateClosed {
		t.Fatalf("initial State = %v, want StateClosed", got)
	}
	if !b.Allow(id) {
		t.Fatal("initial Allow = false, want true")
	}

	// First 2 failures keep breaker Closed.
	b.RecordFailure(id)
	b.RecordFailure(id)
	if got := b.State(id); got != StateClosed {
		t.Fatalf("after 2 failures State = %v, want StateClosed", got)
	}

	// 3rd failure opens breaker with baseBackoff = 2s.
	b.RecordFailure(id)
	if got := b.State(id); got != StateOpen {
		t.Fatalf("after 3 failures State = %v, want StateOpen", got)
	}
	if b.IsAvailable(id) || b.Allow(id) {
		t.Fatal("breaker should reject while Open before backoff expiry")
	}

	// Still open at 1999ms.
	advance(1999 * time.Millisecond)
	if b.IsAvailable(id) || b.Allow(id) {
		t.Fatal("breaker should remain Open just before backoff expiry")
	}

	// At 2s, IsAvailable is true WITHOUT mutating state; first Allow transitions to HalfOpen.
	advance(1 * time.Millisecond)
	if !b.IsAvailable(id) {
		t.Fatal("IsAvailable should be true once openUntil has elapsed")
	}
	if got := b.State(id); got != StateOpen {
		t.Fatalf("IsAvailable must not mutate state; got %v, want StateOpen", got)
	}

	if !b.Allow(id) {
		t.Fatal("first Allow after backoff should succeed as HalfOpen probe")
	}
	if got := b.State(id); got != StateHalfOpen {
		t.Fatalf("State after probe admit = %v, want StateHalfOpen", got)
	}
	// Only 1 concurrent probe permitted!
	if b.Allow(id) {
		t.Fatal("second concurrent Allow in HalfOpen must return false")
	}
	if b.IsAvailable(id) {
		t.Fatal("IsAvailable must be false while HalfOpen probe is in flight")
	}

	// Cancelling a probe frees the slot without re-opening.
	b.CancelProbe(id)
	if !b.IsAvailable(id) {
		t.Fatal("IsAvailable should be true after CancelProbe")
	}
	if !b.Allow(id) {
		t.Fatal("Allow should admit next probe after CancelProbe")
	}

	// Probe failure re-opens with doubled backoff (4s).
	b.RecordFailure(id)
	if got := b.State(id); got != StateOpen {
		t.Fatalf("State after probe failure = %v, want StateOpen", got)
	}
	advance(3999 * time.Millisecond)
	if b.Allow(id) {
		t.Fatal("expected 4s doubled backoff to keep breaker Open at 3.999s")
	}
	advance(1 * time.Millisecond)
	if !b.Allow(id) {
		t.Fatal("expected probe admission at 4s")
	}

	// Next probe failure doubles to 8s.
	b.RecordFailure(id)
	advance(7999 * time.Millisecond)
	if b.Allow(id) {
		t.Fatal("expected 8s backoff to keep breaker Open at 7.999s")
	}
	advance(1 * time.Millisecond)
	if !b.Allow(id) {
		t.Fatal("expected probe admission at 8s")
	}

	// Next probe failure caps at maxBackoff (10s, not 16s).
	b.RecordFailure(id)
	advance(9999 * time.Millisecond)
	if b.Allow(id) {
		t.Fatal("expected capped 10s backoff to keep breaker Open at 9.999s")
	}
	advance(1 * time.Millisecond)
	if !b.Allow(id) {
		t.Fatal("expected probe admission at 10s maxBackoff")
	}

	// Probe success closes breaker and resets failures + backoff exponent.
	b.RecordSuccess(id)
	if got := b.State(id); got != StateClosed {
		t.Fatalf("State after probe success = %v, want StateClosed", got)
	}

	// Verify backoff exponent reset to baseBackoff (2s) on a fresh failure cycle.
	b.RecordFailure(id)
	b.RecordFailure(id)
	b.RecordFailure(id)
	if got := b.State(id); got != StateOpen {
		t.Fatalf("State after fresh 3 failures = %v, want StateOpen", got)
	}
	advance(2 * time.Second)
	if !b.Allow(id) {
		t.Fatal("expected backoff reset to baseBackoff (2s) after recovery")
	}

	// RemoveReplica cleans up retired replica state completely.
	b.RemoveReplica(id)
	if got := b.State(id); got != StateClosed {
		t.Fatalf("State after RemoveReplica = %v, want StateClosed", got)
	}
	if !b.Allow(id) {
		t.Fatal("Allow after RemoveReplica should return true")
	}

	// Verify state-change callback observed the exact state sequence.
	wantStates := []BreakerState{
		StateOpen,     // 3 failures
		StateHalfOpen, // 2s probe
		StateOpen,     // probe fail (4s)
		StateHalfOpen, // 4s probe
		StateOpen,     // probe fail (8s)
		StateHalfOpen, // 8s probe
		StateOpen,     // probe fail (10s cap)
		StateHalfOpen, // 10s probe
		StateClosed,   // recovery
		StateOpen,     // fresh 3 failures
		StateHalfOpen, // 2s probe
	}
	mu.Lock()
	defer mu.Unlock()
	if len(transitions) != len(wantStates) {
		t.Fatalf("transitions count = %d (%v), want %d (%v)", len(transitions), transitions, len(wantStates), wantStates)
	}
	for i, want := range wantStates {
		if transitions[i].replica != id || transitions[i].state != want {
			t.Fatalf("transition[%d] = %+v, want {%s %v}", i, transitions[i], id, want)
		}
	}
}

func TestCircuitBreakerConcurrentSafety(t *testing.T) {
	t.Parallel()

	cfg := config.Default().Proxy
	cfg.CircuitFailureThreshold = 2
	cfg.CircuitBaseBackoff = 5 * time.Millisecond
	cfg.CircuitMaxBackoff = 20 * time.Millisecond

	b := NewBreaker(cfg, func(string, BreakerState) {})
	replicas := []string{"r0", "r1", "r2"}

	var wg sync.WaitGroup
	for g := range 12 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range 200 {
				rep := replicas[(id+i)%len(replicas)]
				_ = b.IsAvailable(rep)
				if b.Allow(rep) {
					switch i % 4 {
					case 0:
						b.RecordSuccess(rep)
					case 1:
						b.RecordFailure(rep)
					case 2:
						b.CancelProbe(rep)
					default:
						b.RecordSuccess(rep)
					}
				}
				_ = b.State(rep)
				if i%50 == 0 {
					b.RemoveReplica("retired")
				}
			}
		}(g)
	}
	wg.Wait()
}

func TestProxyStreamsSSEWithoutBufferingAndTracksTTFTAndTPOT(t *testing.T) {
	t.Parallel()

	chunk1Sent := make(chan struct{})
	allowChunk2 := make(chan struct{})
	largeSuffix := strings.Repeat("x", 70*1024) // > 64 KiB to prove no bufio.Scanner 64K limit

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)

		// Initial role-only delta (empty content: must NOT trigger TTFT).
		_, _ = io.WriteString(w, "data: {\"id\":\"cmpl-1\",\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n")
		flusher.Flush()
		time.Sleep(15 * time.Millisecond)

		// First real content token -> triggers TTFT.
		_, _ = io.WriteString(w, "data: {\"id\":\"cmpl-1\",\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n")
		flusher.Flush()
		close(chunk1Sent)

		// Block until client proves it ALREADY received chunk 1 before chunk 2 is sent!
		<-allowChunk2
		time.Sleep(20 * time.Millisecond)

		// Second content token with >64 KiB payload (tests long SSE line safety).
		_, _ = io.WriteString(w, "data: {\"id\":\"cmpl-1\",\"choices\":[{\"delta\":{\"content\":\""+largeSuffix+"\"}}]}\n\n")
		flusher.Flush()
		time.Sleep(20 * time.Millisecond)

		// Third content token + [DONE].
		_, _ = io.WriteString(w, "data: {\"id\":\"cmpl-1\",\"choices\":[{\"delta\":{\"content\":\"!\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer backend.Close()

	cfg := config.Default()
	cfg.Discovery.StaticEndpoints = []string{backend.URL}

	tel, err := telemetry.New(context.Background(), cfg.Telemetry)
	if err != nil {
		t.Fatalf("telemetry.New: %v", err)
	}
	t.Cleanup(func() { _ = tel.Shutdown(context.Background()) })

	// Attach an in-memory OTel span recorder so we verify exact spans & events.
	spanRecorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	t.Cleanup(func() { _ = tp.Shutdown(context.Background()) })

	disc := newFakeDiscovery(discovery.Endpoint{ID: "vllm-0", Address: backend.URL})
	tracker := prefix.NewTracker(cfg.Prefix)
	sched := scheduler.New(cfg.Scoring, nil, tracker)
	breaker := NewBreaker(cfg.Proxy, func(replicaID string, state BreakerState) {
		tel.SetCircuitBreakerState(replicaID, int(state))
	})

	h := NewHandler(Dependencies{
		Config:    cfg,
		Discovery: disc,
		Scheduler: sched,
		Tracker:   tracker,
		Breaker:   breaker,
		Telemetry: tel,
		Tracer:    tp.Tracer("infergrid-test"),
	})

	proxySrv := httptest.NewServer(h)
	defer proxySrv.Close()

	reqBody := `{"model":"qwen-7b","stream":true,"messages":[{"role":"system","content":"` + strings.Repeat("shared system prompt context ", 20) + `"},{"role":"user","content":"say hello"}]}`
	req, err := http.NewRequest(http.MethodPost, proxySrv.URL+"/v1/chat/completions", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-InferGrid-Policy", config.PolicyPrefixKVAware)

	resp, err := proxySrv.Client().Do(req)
	if err != nil {
		t.Fatalf("Do SSE request: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if got := resp.Header.Get(HeaderReplica); got != "vllm-0" {
		t.Fatalf("%s = %q, want vllm-0", HeaderReplica, got)
	}
	if got := resp.Header.Get(HeaderPolicy); got != config.PolicyPrefixKVAware {
		t.Fatalf("%s = %q, want %s", HeaderPolicy, got, config.PolicyPrefixKVAware)
	}
	if got := resp.Header.Get(HeaderPrefixMatch); got != "0.000" {
		t.Fatalf("%s = %q, want 0.000 on cold cache", HeaderPrefixMatch, got)
	}
	if got := resp.Header.Get("X-Accel-Buffering"); got != "no" {
		t.Fatalf("X-Accel-Buffering = %q, want no", got)
	}
	if got := resp.Header.Get("Cache-Control"); got != "no-cache" {
		t.Fatalf("Cache-Control = %q, want no-cache", got)
	}

	// Read chunks incrementally and prove chunk 1 ("Hello") arrives BEFORE we unblock chunk 2!
	reader := bufio.NewReader(resp.Body)
	var receivedChunks []string
	unblocked := false
	for {
		line, readErr := reader.ReadString('\n')
		if strings.HasPrefix(line, "data:") {
			receivedChunks = append(receivedChunks, strings.TrimSpace(line))
			if !unblocked && strings.Contains(line, `"Hello"`) {
				<-chunk1Sent
				close(allowChunk2)
				unblocked = true
			}
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			t.Fatalf("read SSE stream: %v", readErr)
		}
	}

	if !unblocked {
		t.Fatal("never received chunk 1 incrementally before backend finished")
	}
	if len(receivedChunks) != 5 {
		t.Fatalf("received %d SSE data lines, want 5", len(receivedChunks))
	}
	if !strings.Contains(receivedChunks[2], largeSuffix) {
		t.Fatal("large >64 KiB SSE chunk was truncated or corrupted")
	}

	// Prefix tracker must now hold the warmed prefix blocks for vllm-0.
	blocks := prefix.ExtractAndChunk([]byte(reqBody), cfg.Prefix.BlockSizeBytes, cfg.Prefix.MaxPrefixBytes)
	ratios := tracker.MatchRatios(blocks, []string{"vllm-0"})
	if ratios["vllm-0"] != 1.0 {
		t.Fatalf("prefix tracker ratio after SSE completion = %v, want 1.0", ratios["vllm-0"])
	}

	// Verify Prometheus metrics recorded TTFT, TPOT, E2E, routing decision, prefix ratio, request count, inflight=0.
	fams := scrapeTelemetry(t, tel)
	if m := findMetric(fams["infergrid_router_ttft_seconds"], map[string]string{"policy": config.PolicyPrefixKVAware, "replica": "vllm-0"}); m == nil || m.GetHistogram().GetSampleCount() != 1 || m.GetHistogram().GetSampleSum() < 0.010 {
		t.Fatalf("unexpected TTFT metric: %v", m)
	}
	if m := findMetric(fams["infergrid_router_tpot_seconds"], map[string]string{"policy": config.PolicyPrefixKVAware, "replica": "vllm-0"}); m == nil || m.GetHistogram().GetSampleCount() != 1 || m.GetHistogram().GetSampleSum() <= 0 {
		t.Fatalf("unexpected TPOT metric: %v", m)
	}
	if m := findMetric(fams["infergrid_router_e2e_latency_seconds"], map[string]string{"policy": config.PolicyPrefixKVAware, "replica": "vllm-0"}); m == nil || m.GetHistogram().GetSampleCount() != 1 {
		t.Fatalf("unexpected E2E metric: %v", m)
	}
	if m := findMetric(fams["infergrid_router_routing_decision_seconds"], map[string]string{"policy": config.PolicyPrefixKVAware}); m == nil || m.GetHistogram().GetSampleCount() != 1 {
		t.Fatalf("unexpected routing_decision_seconds metric: %v", m)
	}
	if m := findMetric(fams["infergrid_router_predicted_prefix_match_ratio"], map[string]string{"policy": config.PolicyPrefixKVAware}); m == nil || m.GetHistogram().GetSampleCount() != 1 {
		t.Fatalf("unexpected predicted_prefix_match_ratio metric: %v", m)
	}
	if m := findMetric(fams["infergrid_router_requests_total"], map[string]string{"policy": config.PolicyPrefixKVAware, "replica": "vllm-0", "status_code": "200"}); m == nil || m.GetCounter().GetValue() != 1 {
		t.Fatalf("unexpected requests_total metric: %v", m)
	}
	if m := findMetric(fams["infergrid_router_backend_inflight"], map[string]string{"replica": "vllm-0"}); m == nil || m.GetGauge().GetValue() != 0 {
		t.Fatalf("expected backend_inflight gauge = 0 after completion, got %v", m)
	}

	// Verify OTel spans and first_token_received event + tpot_ms attribute.
	spans := spanRecorder.Ended()
	seenSpans := make(map[string]sdktrace.ReadOnlySpan, len(spans))
	for _, sp := range spans {
		seenSpans[sp.Name()] = sp
	}
	for _, wantName := range []string{"infergrid.request", "infergrid.route", "infergrid.upstream_stream"} {
		if _, ok := seenSpans[wantName]; !ok {
			t.Fatalf("missing OTel span %q; got %v", wantName, seenSpans)
		}
	}
	upstreamSpan := seenSpans["infergrid.upstream_stream"]
	foundFirstTokenEvent := false
	for _, ev := range upstreamSpan.Events() {
		if ev.Name == "first_token_received" {
			foundFirstTokenEvent = true
		}
	}
	if !foundFirstTokenEvent {
		t.Fatal("expected first_token_received event on infergrid.upstream_stream span")
	}
	foundTPOTAttr := false
	for _, attr := range upstreamSpan.Attributes() {
		if string(attr.Key) == "infergrid.tpot_ms" && attr.Value.AsFloat64() > 0 {
			foundTPOTAttr = true
		}
	}
	if !foundTPOTAttr {
		t.Fatalf("expected positive infergrid.tpot_ms attribute on upstream span; attrs=%+v", upstreamSpan.Attributes())
	}
}

func TestProxyPreservesRawBodyVerbatimAndHandlesNonStreamingJSON(t *testing.T) {
	t.Parallel()

	rawPayload := `{"guided_json": {"type": "object"},  "repetition_penalty": 1.15, "model": "qwen-7b", "prompt": "Explain PagedAttention block tables in vLLM in great detail please."}`
	var (
		gotBody   []byte
		gotAuth   string
		gotAccept string
		gotPath   string
	)
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		gotAuth = r.Header.Get("Authorization")
		gotAccept = r.Header.Get("Accept")
		gotBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"id":"cmpl-json","choices":[{"text":"ok"}]}`)
	}))
	defer backend.Close()

	cfg := config.Default()
	tel, err := telemetry.New(context.Background(), cfg.Telemetry)
	if err != nil {
		t.Fatalf("telemetry.New: %v", err)
	}
	t.Cleanup(func() { _ = tel.Shutdown(context.Background()) })

	disc := newFakeDiscovery(discovery.Endpoint{ID: "vllm-json", Address: backend.URL})
	tracker := prefix.NewTracker(cfg.Prefix)
	sched := scheduler.New(cfg.Scoring, nil, tracker)
	breaker := NewBreaker(cfg.Proxy, nil)

	h := NewHandler(Dependencies{
		Config:    cfg,
		Discovery: disc,
		Scheduler: sched,
		Tracker:   tracker,
		Breaker:   breaker,
		Telemetry: tel,
	})

	// Send twice: first cold (0.000), second warm (1.000).
	for i, wantRatio := range []string{"0.000", "1.000"} {
		req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(rawPayload))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer test-key")
		req.Header.Set("Accept", "application/json")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)

		if rec.Code != http.StatusOK {
			t.Fatalf("call %d status = %d, want 200 (body=%s)", i, rec.Code, rec.Body.String())
		}
		if !bytes.Equal(gotBody, []byte(rawPayload)) {
			t.Fatalf("forwarded body mutated!\ngot:  %q\nwant: %q", string(gotBody), rawPayload)
		}
		if gotPath != "/v1/completions" || gotAuth != "Bearer test-key" || gotAccept != "application/json" {
			t.Fatalf("unexpected forwarded request metadata: path=%q auth=%q accept=%q", gotPath, gotAuth, gotAccept)
		}
		if got := rec.Header().Get(HeaderPrefixMatch); got != wantRatio {
			t.Fatalf("call %d %s = %q, want %q", i, HeaderPrefixMatch, got, wantRatio)
		}
	}
}

func TestProxyRetriesPreFirstByteFailureOnNextReplica(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		failMode string
	}{
		{name: "connection drop before headers", failMode: "drop"},
		{name: "upstream 503", failMode: "503"},
		{name: "upstream 502", failMode: "502"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			var b1Calls atomic.Int32
			b1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				b1Calls.Add(1)
				switch tc.failMode {
				case "drop":
					hj, ok := w.(http.Hijacker)
					if !ok {
						t.Error("hijacker unsupported")
						return
					}
					conn, _, err := hj.Hijack()
					if err == nil {
						_ = conn.Close()
					}
				case "503":
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = io.WriteString(w, "overloaded")
				case "502":
					w.WriteHeader(http.StatusBadGateway)
					_, _ = io.WriteString(w, "bad gateway")
				}
			}))
			defer b1.Close()

			var b2Calls atomic.Int32
			b2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				b2Calls.Add(1)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				_, _ = io.WriteString(w, `{"id":"ok-from-b2","choices":[{"text":"hello"}]}`)
			}))
			defer b2.Close()

			cfg := config.Default()
			cfg.Proxy.CircuitFailureThreshold = 1
			tel, err := telemetry.New(context.Background(), cfg.Telemetry)
			if err != nil {
				t.Fatalf("telemetry.New: %v", err)
			}
			t.Cleanup(func() { _ = tel.Shutdown(context.Background()) })

			disc := newFakeDiscovery(
				discovery.Endpoint{ID: "vllm-bad", Address: b1.URL},
				discovery.Endpoint{ID: "vllm-good", Address: b2.URL},
			)
			tracker := prefix.NewTracker(cfg.Prefix)
			sched := scheduler.New(cfg.Scoring, nil, tracker)
			breaker := NewBreaker(cfg.Proxy, func(replicaID string, state BreakerState) {
				tel.SetCircuitBreakerState(replicaID, int(state))
			})

			h := NewHandler(Dependencies{
				Config:    cfg,
				Discovery: disc,
				Scheduler: sched,
				Tracker:   tracker,
				Breaker:   breaker,
				Telemetry: tel,
			})

			// Use round-robin so attempt 1 deterministically hits index 0 (vllm-bad).
			req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(`{"model":"m","prompt":"hello world test prompt"}`))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set(HeaderPolicy, config.PolicyRoundRobin)
			rec := httptest.NewRecorder()

			h.ServeHTTP(rec, req)

			if rec.Code != http.StatusOK {
				t.Fatalf("status = %d, want 200 (body=%s)", rec.Code, rec.Body.String())
			}
			if got := rec.Header().Get(HeaderReplica); got != "vllm-good" {
				t.Fatalf("%s = %q, want vllm-good", HeaderReplica, got)
			}
			if b1Calls.Load() != 1 || b2Calls.Load() != 1 {
				t.Fatalf("backend calls: b1=%d b2=%d, want 1 and 1", b1Calls.Load(), b2Calls.Load())
			}
			if breaker.State("vllm-bad") != StateOpen {
				t.Fatalf("vllm-bad breaker state = %v, want StateOpen", breaker.State("vllm-bad"))
			}
			if sched.InFlight("vllm-bad") != 0 || sched.InFlight("vllm-good") != 0 {
				t.Fatalf("leaked inFlight counters: bad=%d good=%d", sched.InFlight("vllm-bad"), sched.InFlight("vllm-good"))
			}
		})
	}
}

func TestProxyNeverRetriesMidStreamFailure(t *testing.T) {
	t.Parallel()

	var b2Calls atomic.Int32
	b1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Content-Length", "500") // Promises more bytes so abrupt close triggers UnexpectedEOF
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")
		w.(http.Flusher).Flush()
		if hj, ok := w.(http.Hijacker); ok {
			if conn, _, err := hj.Hijack(); err == nil {
				_ = conn.Close()
			}
		}
	}))
	defer b1.Close()

	b2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b2Calls.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer b2.Close()

	cfg := config.Default()
	cfg.Proxy.CircuitFailureThreshold = 1
	disc := newFakeDiscovery(
		discovery.Endpoint{ID: "vllm-0", Address: b1.URL},
		discovery.Endpoint{ID: "vllm-1", Address: b2.URL},
	)
	tracker := prefix.NewTracker(cfg.Prefix)
	sched := scheduler.New(cfg.Scoring, nil, tracker)
	breaker := NewBreaker(cfg.Proxy, nil)

	h := NewHandler(Dependencies{
		Config:    cfg,
		Discovery: disc,
		Scheduler: sched,
		Tracker:   tracker,
		Breaker:   breaker,
	})

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"m","stream":true,"messages":[{"role":"user","content":"hello world"}]}`))
	req.Header.Set(HeaderPolicy, config.PolicyRoundRobin)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (headers already flushed before mid-stream drop)", rec.Code)
	}
	if !strings.Contains(rec.Body.String(), `"partial"`) {
		t.Fatalf("expected partial SSE chunk in response body, got %q", rec.Body.String())
	}
	if b2Calls.Load() != 0 {
		t.Fatalf("mid-stream failure MUST NOT retry; b2 received %d calls", b2Calls.Load())
	}
	if breaker.State("vllm-0") != StateOpen {
		t.Fatalf("expected vllm-0 breaker to record mid-stream failure and open; got %v", breaker.State("vllm-0"))
	}
	if sched.InFlight("vllm-0") != 0 {
		t.Fatalf("leaked inFlight count: %d", sched.InFlight("vllm-0"))
	}
}

func TestProxyReturns504OnResponseHeaderTimeout(t *testing.T) {
	t.Parallel()

	unblock := make(chan struct{})
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-unblock:
		case <-r.Context().Done():
		}
	}))
	defer func() {
		close(unblock)
		slow.Close()
	}()

	cfg := config.Default()
	cfg.Proxy.ResponseHeaderTimeout = 60 * time.Millisecond
	cfg.Proxy.CircuitFailureThreshold = 1

	disc := newFakeDiscovery(discovery.Endpoint{ID: "vllm-slow", Address: slow.URL})
	sched := scheduler.New(cfg.Scoring, nil, nil)
	breaker := NewBreaker(cfg.Proxy, nil)
	tel, err := telemetry.New(context.Background(), cfg.Telemetry)
	if err != nil {
		t.Fatalf("telemetry.New: %v", err)
	}
	t.Cleanup(func() { _ = tel.Shutdown(context.Background()) })

	h := NewHandler(Dependencies{
		Config:    cfg,
		Discovery: disc,
		Scheduler: sched,
		Breaker:   breaker,
		Telemetry: tel,
	})

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"timeout test"}]}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusGatewayTimeout {
		t.Fatalf("status = %d, want 504 (body=%s)", rec.Code, rec.Body.String())
	}
	assertOpenAIError(t, rec.Body.Bytes(), "timeout_error", "timed out")
	if breaker.State("vllm-slow") != StateOpen {
		t.Fatalf("expected breaker to open on timeout; got %v", breaker.State("vllm-slow"))
	}
	if sched.InFlight("vllm-slow") != 0 {
		t.Fatalf("leaked inFlight = %d", sched.InFlight("vllm-slow"))
	}
}

func TestProxyRejectsInvalidPolicyHeaderAndOversizedBody(t *testing.T) {
	t.Parallel()

	cfg := config.Default()
	cfg.Proxy.MaxBodyBytes = 64

	disc := newFakeDiscovery(discovery.Endpoint{ID: "vllm-0", Address: "http://127.0.0.1:1"})
	sched := scheduler.New(cfg.Scoring, nil, nil)
	breaker := NewBreaker(cfg.Proxy, nil)

	h := NewHandler(Dependencies{
		Config:    cfg,
		Discovery: disc,
		Scheduler: sched,
		Breaker:   breaker,
	})

	// 1. Invalid X-InferGrid-Policy header -> 400 OpenAI JSON error.
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{}`))
	req.Header.Set(HeaderPolicy, "bogus-policy")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("invalid policy status = %d, want 400", rec.Code)
	}
	assertOpenAIError(t, rec.Body.Bytes(), "invalid_request_error", "round-robin, least-queue, prefix-kv-aware")

	// 2. Oversized request body -> 413 OpenAI JSON error.
	big := strings.Repeat("a", 128)
	req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(big))
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, req2)

	if rec2.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized body status = %d, want 413 (body=%s)", rec2.Code, rec2.Body.String())
	}
	assertOpenAIError(t, rec2.Body.Bytes(), "invalid_request_error", "maximum allowed size")

	// 3. Wrong method -> 405.
	req3 := httptest.NewRequest(http.MethodGet, "/v1/chat/completions", nil)
	rec3 := httptest.NewRecorder()
	h.ServeHTTP(rec3, req3)
	if rec3.Code != http.StatusMethodNotAllowed {
		t.Fatalf("wrong method status = %d, want 405", rec3.Code)
	}

	// 4. Unknown route -> 404.
	req4 := httptest.NewRequest(http.MethodGet, "/v1/does-not-exist", nil)
	rec4 := httptest.NewRecorder()
	h.ServeHTTP(rec4, req4)
	if rec4.Code != http.StatusNotFound {
		t.Fatalf("unknown route status = %d, want 404", rec4.Code)
	}
}

func TestProxyModelsAnd503WhenNoHealthyBackends(t *testing.T) {
	t.Parallel()

	modelsSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"object":"list","data":[{"id":"qwen-7b"}]}`)
	}))
	defer modelsSrv.Close()

	cfg := config.Default()
	disc := newFakeDiscovery() // Empty initially
	sched := scheduler.New(cfg.Scoring, nil, nil)
	breaker := NewBreaker(cfg.Proxy, nil)

	h := NewHandler(Dependencies{
		Config:    cfg,
		Discovery: disc,
		Scheduler: sched,
		Breaker:   breaker,
	})

	// 0 backends -> 503 on both /v1/models and /v1/chat/completions.
	for _, tc := range []struct {
		method string
		path   string
		body   string
	}{
		{http.MethodGet, "/v1/models", ""},
		{http.MethodPost, "/v1/chat/completions", `{"model":"m","messages":[{"role":"user","content":"hi there"}]}`},
	} {
		req := httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("%s %s with 0 backends status = %d, want 503", tc.method, tc.path, rec.Code)
		}
		assertOpenAIError(t, rec.Body.Bytes(), "server_error", "no healthy")
	}

	// Add healthy backend -> /v1/models proxies cleanly.
	disc.SetEndpoints(discovery.Endpoint{ID: "vllm-0", Address: modelsSrv.URL})
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /v1/models status = %d, want 200 (body=%s)", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"qwen-7b"`) {
		t.Fatalf("unexpected /v1/models body: %s", rec.Body.String())
	}
	if got := rec.Header().Get(HeaderReplica); got != "vllm-0" {
		t.Fatalf("%s = %q, want vllm-0", HeaderReplica, got)
	}
}

func TestHealthAndReadinessEndpointsAndDraining(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 12, 19, 12, 0, 0, 0, time.UTC)
	var clockMu sync.Mutex
	clock := func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return now
	}
	advance := func(d time.Duration) {
		clockMu.Lock()
		now = now.Add(d)
		clockMu.Unlock()
	}

	okBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"probe-ok"}`)
	}))
	defer okBackend.Close()

	cfg := config.Default()
	cfg.Proxy.CircuitFailureThreshold = 1
	cfg.Proxy.CircuitBaseBackoff = 2 * time.Second

	disc := newFakeDiscovery()
	sched := scheduler.New(cfg.Scoring, nil, nil)
	breaker := NewBreakerWithClock(cfg.Proxy, nil, clock)

	h := NewHandler(Dependencies{
		Config:    cfg,
		Discovery: disc,
		Scheduler: sched,
		Breaker:   breaker,
	})

	checkStatus := func(path string, want int) {
		t.Helper()
		req := httptest.NewRequest(http.MethodGet, path, nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != want {
			t.Fatalf("GET %s status = %d, want %d (body=%s)", path, rec.Code, want, rec.Body.String())
		}
	}

	// 0 backends: /healthz=200, /readyz=503.
	checkStatus("/healthz", http.StatusOK)
	checkStatus("/readyz", http.StatusServiceUnavailable)

	// 1 healthy backend: /readyz=200.
	disc.SetEndpoints(discovery.Endpoint{ID: "vllm-0", Address: okBackend.URL})
	checkStatus("/readyz", http.StatusOK)

	// Circuit opens -> /readyz=503.
	breaker.RecordFailure("vllm-0")
	checkStatus("/readyz", http.StatusServiceUnavailable)

	// Backoff expires -> /readyz=200 AND does NOT consume the HalfOpen probe slot!
	advance(2 * time.Second)
	checkStatus("/readyz", http.StatusOK)
	checkStatus("/readyz", http.StatusOK) // Repeated /readyz probes must stay 200 and not lock probeInFlight.

	// Real inference request should still be admitted as the HalfOpen probe and recover the breaker!
	req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(`{"model":"m","prompt":"probe recovery test"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("probe request after /readyz failed with status %d (body=%s)", rec.Code, rec.Body.String())
	}
	if breaker.State("vllm-0") != StateClosed {
		t.Fatalf("expected breaker to recover to StateClosed, got %v", breaker.State("vllm-0"))
	}

	// Draining flips BOTH /healthz and /readyz to 503.
	h.SetDraining(true)
	if !h.IsDraining() {
		t.Fatal("IsDraining() = false after SetDraining(true)")
	}
	checkStatus("/healthz", http.StatusServiceUnavailable)
	checkStatus("/readyz", http.StatusServiceUnavailable)
	h.CloseIdleConnections()
}

func TestBreakerDefaultsAndStateStrings(t *testing.T) {
	t.Parallel()

	if StateClosed.String() != "closed" ||
		StateOpen.String() != "open" ||
		StateHalfOpen.String() != "half-open" ||
		BreakerState(99).String() != "unknown" {
		t.Fatalf("unexpected BreakerState.String() outputs: %q %q %q %q",
			StateClosed.String(), StateOpen.String(), StateHalfOpen.String(), BreakerState(99).String())
	}

	b := NewBreakerWithClock(config.ProxyConfig{}, nil, nil)
	if b.Allow("") || b.IsAvailable("") {
		t.Fatal("empty replicaID must not be allowed")
	}
	if b.State("") != StateClosed {
		t.Fatal("empty replicaID state should default to StateClosed")
	}
	b.RecordSuccess("")
	b.RecordFailure("")
	b.CancelProbe("")
	b.RemoveReplica("")

	// RecordFailure when already Open must not panic or change state.
	b.RecordFailure("r0")
	b.RecordFailure("r0")
	b.RecordFailure("r0")
	b.RecordFailure("r0")
	if b.State("r0") != StateOpen {
		t.Fatalf("state = %v, want StateOpen", b.State("r0"))
	}
}

func TestProxyRetriesExhaustedAndUpstream4xx500Handling(t *testing.T) {
	t.Parallel()

	t.Run("all backends return 503 caps retries at 1", func(t *testing.T) {
		t.Parallel()
		var calls atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			w.WriteHeader(http.StatusServiceUnavailable)
		}))
		defer srv.Close()

		cfg := config.Default()
		disc := newFakeDiscovery(
			discovery.Endpoint{ID: "r0", Address: srv.URL},
			discovery.Endpoint{ID: "r1", Address: srv.URL},
			discovery.Endpoint{ID: "r2", Address: srv.URL},
		)
		h := NewHandler(Dependencies{
			Config:    cfg,
			Discovery: disc,
			Scheduler: scheduler.New(cfg.Scoring, nil, nil),
			Breaker:   NewBreaker(cfg.Proxy, nil),
		})

		req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(`{"model":"m","prompt":"all fail test prompt"}`))
		req.Header.Set(HeaderPolicy, config.PolicyRoundRobin)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)

		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("status = %d, want 503", rec.Code)
		}
		if calls.Load() != 2 {
			t.Fatalf("upstream calls = %d, want 2 (1 initial + max 1 retry)", calls.Load())
		}
		assertOpenAIError(t, rec.Body.Bytes(), "server_error", "unavailable")
	})

	t.Run("all backends drop connection returns 502", func(t *testing.T) {
		t.Parallel()
		dropSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if hj, ok := w.(http.Hijacker); ok {
				if conn, _, err := hj.Hijack(); err == nil {
					_ = conn.Close()
				}
			}
		}))
		defer dropSrv.Close()

		cfg := config.Default()
		disc := newFakeDiscovery(discovery.Endpoint{ID: "r0", Address: dropSrv.URL})
		h := NewHandler(Dependencies{
			Config:    cfg,
			Discovery: disc,
			Scheduler: scheduler.New(cfg.Scoring, nil, nil),
			Breaker:   NewBreaker(cfg.Proxy, nil),
		})

		req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(`{"model":"m","prompt":"drop test prompt"}`))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)

		if rec.Code != http.StatusBadGateway {
			t.Fatalf("status = %d, want 502", rec.Code)
		}
		assertOpenAIError(t, rec.Body.Bytes(), "server_error", "failed")
	})

	t.Run("upstream 400 keeps breaker closed and skips prefix tracking while 500 records failure", func(t *testing.T) {
		t.Parallel()
		var status atomic.Int32
		status.Store(http.StatusBadRequest)

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("Connection", "X-Custom-Hop")
			w.Header().Set("X-Custom-Hop", "strip-me")
			w.WriteHeader(int(status.Load()))
			_, _ = io.WriteString(w, `{"error":{"message":"upstream error","type":"invalid_request_error"}}`)
		}))
		defer srv.Close()

		cfg := config.Default()
		cfg.Proxy.CircuitFailureThreshold = 1
		tracker := prefix.NewTracker(cfg.Prefix)
		breaker := NewBreaker(cfg.Proxy, nil)
		disc := newFakeDiscovery(discovery.Endpoint{ID: "r0", Address: srv.URL})
		h := NewHandler(Dependencies{
			Config:    cfg,
			Discovery: disc,
			Scheduler: scheduler.New(cfg.Scoring, nil, tracker),
			Tracker:   tracker,
			Breaker:   breaker,
		})

		body := `{"model":"m","prompt":"bad parameter prompt that is long enough to hash"}`
		req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(body))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)

		if rec.Code != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400", rec.Code)
		}
		if rec.Header().Get("X-Custom-Hop") != "" {
			t.Fatalf("hop-by-hop Connection-nominated header was not stripped")
		}
		if breaker.State("r0") != StateClosed {
			t.Fatalf("400 response must not open circuit breaker; got %v", breaker.State("r0"))
		}
		if tracker.CachedBlocks("r0") != 0 {
			t.Fatalf("400 response must not warm prefix tracker; cached=%d", tracker.CachedBlocks("r0"))
		}

		// Now return 500 -> forwarded without retry, opens breaker (threshold=1).
		status.Store(http.StatusInternalServerError)
		req2 := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(body))
		rec2 := httptest.NewRecorder()
		h.ServeHTTP(rec2, req2)

		if rec2.Code != http.StatusInternalServerError {
			t.Fatalf("status = %d, want 500", rec2.Code)
		}
		if breaker.State("r0") != StateOpen {
			t.Fatalf("500 response must record breaker failure and open; got %v", breaker.State("r0"))
		}
	})
}

func TestProxyCompletionsSSETextTokensAndTracePropagation(t *testing.T) {
	t.Parallel()

	var gotTraceparent string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotTraceparent = r.Header.Get("Traceparent")
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)

		_, _ = io.WriteString(w, ": heartbeat comment\n\n")
		flusher.Flush()
		time.Sleep(10 * time.Millisecond)

		_, _ = io.WriteString(w, "data: {\"choices\":[{\"text\":\"foo\"}]}\n\n")
		flusher.Flush()
		time.Sleep(15 * time.Millisecond)

		_, _ = io.WriteString(w, "data: {\"choices\":[{\"text\":\"bar\"}]}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer srv.Close()

	cfg := config.Default()
	tel, err := telemetry.New(context.Background(), cfg.Telemetry)
	if err != nil {
		t.Fatalf("telemetry.New: %v", err)
	}
	t.Cleanup(func() { _ = tel.Shutdown(context.Background()) })

	spanRecorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	t.Cleanup(func() { _ = tp.Shutdown(context.Background()) })

	disc := newFakeDiscovery(discovery.Endpoint{ID: "r0", Address: srv.URL})
	h := NewHandler(Dependencies{
		Config:    cfg,
		Discovery: disc,
		Scheduler: scheduler.New(cfg.Scoring, nil, nil),
		Breaker:   NewBreaker(cfg.Proxy, nil),
		Telemetry: tel,
		Tracer:    tp.Tracer("test"),
	})

	req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(`{"model":"m","stream":true,"prompt":"complete this prompt"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if !strings.HasPrefix(gotTraceparent, "00-") {
		t.Fatalf("expected W3C traceparent header injected upstream, got %q", gotTraceparent)
	}

	fams := scrapeTelemetry(t, tel)
	if m := findMetric(fams["infergrid_router_ttft_seconds"], map[string]string{"policy": cfg.DefaultPolicy, "replica": "r0"}); m == nil || m.GetHistogram().GetSampleCount() != 1 {
		t.Fatalf("expected TTFT observation for /v1/completions text SSE, got %v", m)
	}
	if m := findMetric(fams["infergrid_router_tpot_seconds"], map[string]string{"policy": cfg.DefaultPolicy, "replica": "r0"}); m == nil || m.GetHistogram().GetSampleCount() != 1 {
		t.Fatalf("expected TPOT observation for /v1/completions text SSE, got %v", m)
	}
}

func TestProxyModelsRetryAndMethodValidation(t *testing.T) {
	t.Parallel()

	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer bad.Close()

	good := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"object":"list","data":[{"id":"qwen"}]}`)
	}))
	defer good.Close()

	cfg := config.Default()
	disc := newFakeDiscovery(
		discovery.Endpoint{ID: "r-bad", Address: bad.URL},
		discovery.Endpoint{ID: "r-good", Address: good.URL},
	)
	h := NewHandler(Dependencies{
		Config:    cfg,
		Discovery: disc,
		Scheduler: scheduler.New(cfg.Scoring, nil, nil),
		Breaker:   NewBreaker(cfg.Proxy, nil),
	})

	// /v1/models retries onto r-good when r-bad returns 503.
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || rec.Header().Get(HeaderReplica) != "r-good" {
		t.Fatalf("GET /v1/models retry failed: status=%d replica=%q", rec.Code, rec.Header().Get(HeaderReplica))
	}

	// Wrong HTTP methods on /v1/models, /healthz, /readyz -> 405.
	for _, path := range []string{"/v1/models", "/healthz", "/readyz"} {
		r := httptest.NewRequest(http.MethodPost, path, nil)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != http.StatusMethodNotAllowed {
			t.Fatalf("POST %s status = %d, want 405", path, w.Code)
		}
	}
}

func TestProxyClientCancellationReleasesHalfOpenProbe(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 12, 19, 12, 0, 0, 0, time.UTC)
	var mu sync.Mutex
	clock := func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}

	started := make(chan struct{})
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-started:
		default:
			close(started)
		}
		select {
		case <-release:
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true}`)
		case <-r.Context().Done():
		}
	}))
	defer func() {
		close(release)
		srv.Close()
	}()

	cfg := config.Default()
	cfg.Proxy.CircuitFailureThreshold = 1
	cfg.Proxy.CircuitBaseBackoff = 2 * time.Second

	breaker := NewBreakerWithClock(cfg.Proxy, nil, clock)
	breaker.RecordFailure("r0") // Opens breaker.
	mu.Lock()
	now = now.Add(2 * time.Second) // Backoff elapsed -> eligible for HalfOpen probe.
	mu.Unlock()

	disc := newFakeDiscovery(discovery.Endpoint{ID: "r0", Address: srv.URL})
	sched := scheduler.New(cfg.Scoring, nil, nil)
	h := NewHandler(Dependencies{
		Config:    cfg,
		Discovery: disc,
		Scheduler: sched,
		Breaker:   breaker,
	})

	reqCtx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(`{"model":"m","prompt":"cancel test"}`)).WithContext(reqCtx)
	rec := httptest.NewRecorder()

	done := make(chan struct{})
	go func() {
		defer close(done)
		h.ServeHTTP(rec, req)
	}()

	<-started
	cancel()
	<-done

	if sched.InFlight("r0") != 0 {
		t.Fatalf("leaked inFlight after client cancel: %d", sched.InFlight("r0"))
	}
	if !breaker.IsAvailable("r0") {
		t.Fatal("HalfOpen probe slot was leaked after client cancellation; expected IsAvailable=true")
	}
	if breaker.State("r0") != StateHalfOpen {
		t.Fatalf("expected breaker to stay HalfOpen after client abort, got %v", breaker.State("r0"))
	}
}

func TestProxyDrainingStreamAfterReplicaRetirementDoesNotResurrectState(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name string
		mode string // "500", "broken_sse", "200"
	}{
		{name: "draining 500 after retirement", mode: "500"},
		{name: "draining broken SSE after retirement", mode: "broken_sse"},
		{name: "draining 200 after retirement", mode: "200"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			const retiredID = "vllm-retiring"
			inFlightCh := make(chan struct{})
			releaseCh := make(chan struct{})

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tc.mode == "broken_sse" {
					w.Header().Set("Content-Type", "text/event-stream")
					w.Header().Set("Content-Length", "500")
					w.WriteHeader(http.StatusOK)
					_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"chunk\"}}]}\n\n")
					w.(http.Flusher).Flush()
					close(inFlightCh)
					<-releaseCh
					if hj, ok := w.(http.Hijacker); ok {
						if conn, _, err := hj.Hijack(); err == nil {
							_ = conn.Close()
						}
					}
					return
				}

				close(inFlightCh)
				<-releaseCh
				w.Header().Set("Content-Type", "application/json")
				if tc.mode == "500" {
					w.WriteHeader(http.StatusInternalServerError)
					_, _ = io.WriteString(w, `{"error":{"message":"oom","type":"server_error"}}`)
					return
				}
				w.WriteHeader(http.StatusOK)
				_, _ = io.WriteString(w, `{"id":"drained-ok","choices":[{"text":"done"}]}`)
			}))
			defer srv.Close()

			cfg := config.Default()
			cfg.Proxy.CircuitFailureThreshold = 1

			tel, err := telemetry.New(context.Background(), cfg.Telemetry)
			if err != nil {
				t.Fatalf("telemetry.New: %v", err)
			}
			t.Cleanup(func() { _ = tel.Shutdown(context.Background()) })

			disc := newFakeDiscovery(discovery.Endpoint{ID: retiredID, Address: srv.URL})
			tracker := prefix.NewTracker(cfg.Prefix)
			sched := scheduler.New(cfg.Scoring, nil, tracker)
			breaker := NewBreaker(cfg.Proxy, func(replicaID string, state BreakerState) {
				tel.SetCircuitBreakerState(replicaID, int(state))
			})
			tel.SetCircuitBreakerState(retiredID, int(StateClosed))

			h := NewHandler(Dependencies{
				Config:    cfg,
				Discovery: disc,
				Scheduler: sched,
				Tracker:   tracker,
				Breaker:   breaker,
				Telemetry: tel,
			})

			body := `{"model":"qwen-7b","prompt":"` + strings.Repeat("shared retiring prefix block ", 10) + `"}`
			rec := httptest.NewRecorder()
			done := make(chan struct{})
			go func() {
				defer close(done)
				req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(body))
				req.Header.Set("Content-Type", "application/json")
				h.ServeHTTP(rec, req)
			}()

			// Wait until request is actively in flight on the backend, then retire the replica.
			<-inFlightCh
			disc.SetEndpoints()
			tracker.RemoveReplica(retiredID)
			sched.RemoveReplica(retiredID)
			breaker.RemoveReplica(retiredID)
			tel.RemoveReplicaMetrics(retiredID)

			// Let the draining stream complete after retirement.
			close(releaseCh)
			<-done

			// Assert breaker map has NO resurrected orphaned entry.
			breaker.mu.Lock()
			_, breakerExists := breaker.replicas[retiredID]
			breaker.mu.Unlock()
			if breakerExists {
				t.Fatalf("draining %s resurrected orphaned entry in breaker.replicas for %q", tc.mode, retiredID)
			}

			// Assert prefix tracker has NO resurrected blocks.
			if got := tracker.CachedBlocks(retiredID); got != 0 {
				t.Fatalf("draining %s resurrected %d prefix blocks for retired replica %q", tc.mode, got, retiredID)
			}

			// Assert Prometheus gauges were NOT resurrected.
			fams := scrapeTelemetry(t, tel)
			if m := findMetric(fams["infergrid_router_circuit_breaker_state"], map[string]string{"replica": retiredID}); m != nil {
				t.Fatalf("draining %s resurrected circuit_breaker_state gauge for retired replica: %v", tc.mode, m)
			}
			if m := findMetric(fams["infergrid_router_backend_inflight"], map[string]string{"replica": retiredID}); m != nil {
				t.Fatalf("draining %s resurrected backend_inflight gauge for retired replica: %v", tc.mode, m)
			}
		})
	}
}
