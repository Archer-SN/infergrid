package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"

	"github.com/Archer-SN/infergrid/router/internal/config"
	"github.com/Archer-SN/infergrid/router/internal/discovery"
	"github.com/Archer-SN/infergrid/router/internal/prefix"
	"github.com/Archer-SN/infergrid/router/internal/scheduler"
	"github.com/Archer-SN/infergrid/router/internal/telemetry"
)

// Observability and routing control HTTP headers.
const (
	HeaderPolicy      = "X-InferGrid-Policy"
	HeaderReplica     = "X-InferGrid-Replica"
	HeaderPrefixMatch = "X-InferGrid-Prefix-Match"
)

const (
	defaultDialTimeout           = 3 * time.Second
	defaultResponseHeaderTimeout = 120 * time.Second
	defaultMaxBodyBytes          = 4 << 20 // 4 MiB
	defaultBlockSizeBytes        = 64
	defaultMaxPrefixBytes        = 65536
	maxInferenceAttempts         = 2 // 1 initial attempt + at most 1 pre-first-byte retry.
	sseReaderBufSize             = 4096
	copyBufSize                  = 32 << 10
)

var (
	tracePropagator = propagation.NewCompositeTextMapPropagator(
		propagation.TraceContext{},
		propagation.Baggage{},
	)
	hopByHopHeaders = map[string]struct{}{
		"Connection":          {},
		"Keep-Alive":          {},
		"Proxy-Authenticate":  {},
		"Proxy-Authorization": {},
		"Te":                  {},
		"Trailer":             {},
		"Trailers":            {},
		"Transfer-Encoding":   {},
		"Upgrade":             {},
	}
)

// Dependencies bundles the collaborators required by Handler.
type Dependencies struct {
	Config    config.Config
	Discovery discovery.Provider
	Scheduler *scheduler.Scheduler
	Tracker   *prefix.Tracker
	Breaker   *Breaker
	Telemetry *telemetry.Telemetry
	// Tracer optionally overrides Telemetry.Tracer() (useful for unit tests).
	Tracer trace.Tracer
	Logger *slog.Logger
}

// Handler serves the OpenAI-compatible inference reverse proxy, unbuffered SSE
// streaming with passive TTFT/TPOT observation, /v1/models, /healthz, and
// /readyz. All exported methods are safe for concurrent use.
type Handler struct {
	defaultPolicy  string
	blockSizeBytes int
	maxPrefixBytes int
	maxBodyBytes   int64

	discovery discovery.Provider
	scheduler *scheduler.Scheduler
	tracker   *prefix.Tracker
	breaker   *Breaker
	telemetry *telemetry.Telemetry
	tracer    trace.Tracer
	logger    *slog.Logger

	transport *http.Transport
	client    *http.Client

	draining atomic.Bool
}

// NewHandler constructs an HTTP proxy Handler wired to discovery, scheduling,
// prefix tracking, circuit breaking, and observability.
func NewHandler(deps Dependencies) *Handler {
	cfg := deps.Config

	defaultPolicy := cfg.DefaultPolicy
	if !config.IsValidPolicy(defaultPolicy) {
		defaultPolicy = config.PolicyPrefixKVAware
	}
	blockSize := cfg.Prefix.BlockSizeBytes
	if blockSize <= 0 {
		blockSize = defaultBlockSizeBytes
	}
	maxPrefix := cfg.Prefix.MaxPrefixBytes
	if maxPrefix <= 0 {
		maxPrefix = defaultMaxPrefixBytes
	}
	maxBody := cfg.Proxy.MaxBodyBytes
	if maxBody <= 0 {
		maxBody = defaultMaxBodyBytes
	}
	dialTimeout := cfg.Proxy.DialTimeout
	if dialTimeout <= 0 {
		dialTimeout = defaultDialTimeout
	}
	headerTimeout := cfg.Proxy.ResponseHeaderTimeout
	if headerTimeout <= 0 {
		headerTimeout = defaultResponseHeaderTimeout
	}

	breaker := deps.Breaker
	if breaker == nil {
		breaker = NewBreaker(cfg.Proxy, nil)
	}
	logger := deps.Logger
	if logger == nil {
		logger = slog.Default()
	}

	tr := deps.Tracer
	if tr == nil && deps.Telemetry != nil {
		tr = deps.Telemetry.Tracer()
	}
	if tr == nil {
		tr = noop.NewTracerProvider().Tracer("infergrid-router")
	}

	// Do NOT set http.Client.Timeout: a whole-request timeout would terminate
	// healthy long-running SSE streams mid-generation. ResponseHeaderTimeout
	// bounds prefill/header stalls while permitting arbitrarily long active
	// token streams until completion or client disconnect.
	transport := &http.Transport{
		Proxy: http.ProxyFromEnvironment,
		DialContext: (&net.Dialer{
			Timeout:   dialTimeout,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		ForceAttemptHTTP2:     false,
		MaxIdleConns:          256,
		MaxIdleConnsPerHost:   64,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   dialTimeout,
		ResponseHeaderTimeout: headerTimeout,
		ExpectContinueTimeout: 1 * time.Second,
		DisableCompression:    true,
	}

	return &Handler{
		defaultPolicy:  defaultPolicy,
		blockSizeBytes: blockSize,
		maxPrefixBytes: maxPrefix,
		maxBodyBytes:   maxBody,
		discovery:      deps.Discovery,
		scheduler:      deps.Scheduler,
		tracker:        deps.Tracker,
		breaker:        breaker,
		telemetry:      deps.Telemetry,
		tracer:         tr,
		logger:         logger,
		transport:      transport,
		client:         &http.Client{Transport: transport},
	}
}

// SetDraining toggles graceful shutdown draining mode. When true, both
// /healthz and /readyz return 503 Service Unavailable so Kubernetes removes
// the router pod from Service endpoints while in-flight SSE streams drain.
func (h *Handler) SetDraining(draining bool) {
	h.draining.Store(draining)
}

// IsDraining reports whether the router is currently draining for shutdown.
func (h *Handler) IsDraining() bool {
	return h.draining.Load()
}

// CloseIdleConnections releases idle upstream keep-alive connections during shutdown.
func (h *Handler) CloseIdleConnections() {
	h.client.CloseIdleConnections()
}

// ServeHTTP dispatches OpenAI inference routes and router health/readiness probes.
func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/v1/chat/completions", "/v1/completions":
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", http.MethodPost)
			writeOpenAIError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method not allowed; expected POST")
			return
		}
		h.handleInference(w, r)
	case "/v1/models":
		if r.Method != http.MethodGet {
			w.Header().Set("Allow", http.MethodGet)
			writeOpenAIError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method not allowed; expected GET")
			return
		}
		h.handleModels(w, r)
	case "/healthz":
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			writeOpenAIError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method not allowed; expected GET")
			return
		}
		h.handleHealthz(w)
	case "/readyz":
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			writeOpenAIError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method not allowed; expected GET")
			return
		}
		h.handleReadyz(w)
	default:
		writeOpenAIError(w, http.StatusNotFound, "invalid_request_error", fmt.Sprintf("unknown route %q", r.URL.Path))
	}
}

func (h *Handler) handleHealthz(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	if h.draining.Load() {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"status":"draining"}`+"\n")
		return
	}
	w.WriteHeader(http.StatusOK)
	_, _ = io.WriteString(w, `{"status":"ok"}`+"\n")
}

func (h *Handler) handleReadyz(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	if h.draining.Load() {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"status":"draining","healthy_backends":0}`+"\n")
		return
	}

	healthy := 0
	if h.discovery != nil {
		for _, ep := range h.discovery.Endpoints() {
			if h.breaker.IsAvailable(ep.ID) {
				healthy++
			}
		}
	}
	if healthy == 0 {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"status":"not_ready","healthy_backends":0}`+"\n")
		return
	}
	w.WriteHeader(http.StatusOK)
	_, _ = fmt.Fprintf(w, "{\"status\":\"ready\",\"healthy_backends\":%d}\n", healthy)
}

func (h *Handler) handleModels(w http.ResponseWriter, r *http.Request) {
	if h.discovery == nil {
		writeOpenAIError(w, http.StatusServiceUnavailable, "server_error", "no healthy backend replicas available")
		return
	}

	excluded := make(map[string]struct{}, maxInferenceAttempts)
	var (
		lastErr    error
		lastStatus int
	)

	for attempt := range maxInferenceAttempts {
		ep, ok := h.acquireFirstHealthy(excluded)
		if !ok {
			if attempt == 0 {
				writeOpenAIError(w, http.StatusServiceUnavailable, "server_error", "no healthy backend replicas available")
				return
			}
			break
		}

		targetURL := strings.TrimRight(ep.Address, "/") + r.URL.RequestURI()
		upReq, err := http.NewRequestWithContext(r.Context(), http.MethodGet, targetURL, nil)
		if err != nil {
			h.breaker.CancelProbe(ep.ID)
			writeOpenAIError(w, http.StatusInternalServerError, "server_error", "failed to construct upstream models request")
			return
		}
		copyForwardHeaders(upReq.Header, r.Header, false)

		resp, err := h.client.Do(upReq)
		if err != nil {
			if r.Context().Err() != nil {
				h.breaker.CancelProbe(ep.ID)
				if errors.Is(r.Context().Err(), context.DeadlineExceeded) {
					writeOpenAIError(w, http.StatusGatewayTimeout, "timeout_error", "request deadline exceeded while querying models")
				}
				return
			}
			h.recordBreakerFailure(ep.ID)
			if isResponseHeaderTimeout(err) {
				writeOpenAIError(w, http.StatusGatewayTimeout, "timeout_error", "upstream backend timed out waiting for response headers")
				return
			}
			lastErr = err
			lastStatus = 0
			excluded[ep.ID] = struct{}{}
			continue
		}

		if resp.StatusCode == http.StatusBadGateway || resp.StatusCode == http.StatusServiceUnavailable {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4<<10))
			_ = resp.Body.Close()
			h.recordBreakerFailure(ep.ID)
			lastStatus = resp.StatusCode
			lastErr = nil
			excluded[ep.ID] = struct{}{}
			continue
		}

		copyResponseHeaders(w.Header(), resp.Header)
		w.Header().Set(HeaderReplica, ep.ID)
		w.WriteHeader(resp.StatusCode)
		upstreamErr, _ := copyBody(w, resp.Body)
		_ = resp.Body.Close()

		switch {
		case resp.StatusCode >= 500:
			h.recordBreakerFailure(ep.ID)
		case upstreamErr != nil && r.Context().Err() == nil:
			h.recordBreakerFailure(ep.ID)
		case upstreamErr != nil:
			h.breaker.CancelProbe(ep.ID)
		default:
			h.recordBreakerSuccess(ep.ID)
		}
		return
	}

	h.writeUpstreamFailureError(w, lastStatus, lastErr)
}

func (h *Handler) handleInference(w http.ResponseWriter, r *http.Request) {
	policy := h.defaultPolicy
	if rawPolicy := strings.TrimSpace(r.Header.Get(HeaderPolicy)); rawPolicy != "" {
		if !config.IsValidPolicy(rawPolicy) {
			writeOpenAIError(
				w,
				http.StatusBadRequest,
				"invalid_request_error",
				fmt.Sprintf("invalid %s %q; valid values: %s, %s, %s",
					HeaderPolicy, rawPolicy,
					config.PolicyRoundRobin, config.PolicyLeastQueue, config.PolicyPrefixKVAware),
			)
			return
		}
		policy = rawPolicy
	}

	reqStart := time.Now()

	limitedBody := http.MaxBytesReader(w, r.Body, h.maxBodyBytes)
	body, err := io.ReadAll(limitedBody)
	if err != nil {
		var maxBytesErr *http.MaxBytesError
		if errors.As(err, &maxBytesErr) {
			writeOpenAIError(w, http.StatusRequestEntityTooLarge, "invalid_request_error",
				fmt.Sprintf("request body exceeds maximum allowed size of %d bytes", h.maxBodyBytes))
			return
		}
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "failed to read request body")
		return
	}

	blocks := prefix.ExtractAndChunk(body, h.blockSizeBytes, h.maxPrefixBytes)

	parentCtx := tracePropagator.Extract(r.Context(), propagation.HeaderCarrier(r.Header))
	reqCtx, rootSpan := h.tracer.Start(
		parentCtx,
		"infergrid.request",
		trace.WithSpanKind(trace.SpanKindServer),
		trace.WithAttributes(
			attribute.String("http.method", r.Method),
			attribute.String("http.target", r.URL.Path),
			attribute.String("infergrid.policy", policy),
			attribute.Int("infergrid.prefix_blocks", len(blocks)),
		),
	)
	defer rootSpan.End()

	excluded := make(map[string]struct{}, maxInferenceAttempts)
	var (
		lastErr     error
		lastStatus  int
		lastReplica string
	)

	for attempt := range maxInferenceAttempts {
		decision, selErr := h.selectAndAcquire(reqCtx, policy, blocks, excluded)
		if selErr != nil {
			if attempt == 0 {
				rootSpan.SetStatus(codes.Error, selErr.Error())
				h.recordRequest(policy, "none", http.StatusServiceUnavailable)
				writeOpenAIError(w, http.StatusServiceUnavailable, "server_error", "no healthy backend replicas available")
				return
			}
			break
		}

		replicaID := decision.Endpoint.ID
		streamCtx, streamSpan := h.tracer.Start(
			reqCtx,
			"infergrid.upstream_stream",
			trace.WithSpanKind(trace.SpanKindClient),
			trace.WithAttributes(
				attribute.String("infergrid.replica", replicaID),
				attribute.String("infergrid.policy", policy),
				attribute.Int("infergrid.attempt", attempt+1),
			),
		)

		targetURL := strings.TrimRight(decision.Endpoint.Address, "/") + r.URL.RequestURI()
		upReq, buildErr := http.NewRequestWithContext(streamCtx, r.Method, targetURL, bytes.NewReader(body))
		if buildErr != nil {
			h.breaker.CancelProbe(replicaID)
			h.releaseDecision(decision)
			streamSpan.RecordError(buildErr)
			streamSpan.SetStatus(codes.Error, buildErr.Error())
			streamSpan.End()
			rootSpan.SetStatus(codes.Error, buildErr.Error())
			h.recordRequest(policy, replicaID, http.StatusInternalServerError)
			writeOpenAIError(w, http.StatusInternalServerError, "server_error", "failed to construct upstream request")
			return
		}
		copyForwardHeaders(upReq.Header, r.Header, true)
		tracePropagator.Inject(streamCtx, propagation.HeaderCarrier(upReq.Header))

		resp, doErr := h.client.Do(upReq)
		if doErr != nil {
			if r.Context().Err() != nil {
				h.breaker.CancelProbe(replicaID)
				h.releaseDecision(decision)
				streamSpan.RecordError(doErr)
				streamSpan.SetStatus(codes.Error, "downstream client context ended")
				streamSpan.End()
				if errors.Is(r.Context().Err(), context.DeadlineExceeded) {
					rootSpan.RecordError(doErr)
					rootSpan.SetStatus(codes.Error, "downstream client deadline exceeded")
					h.recordRequest(policy, replicaID, http.StatusGatewayTimeout)
					h.observeE2ELatency(policy, replicaID, time.Since(reqStart))
					writeOpenAIError(w, http.StatusGatewayTimeout, "timeout_error", "request deadline exceeded while waiting for upstream backend")
				}
				return
			}

			h.recordBreakerFailure(replicaID)
			h.releaseDecision(decision)
			streamSpan.RecordError(doErr)
			streamSpan.SetStatus(codes.Error, doErr.Error())
			streamSpan.End()

			if isResponseHeaderTimeout(doErr) {
				rootSpan.SetStatus(codes.Error, doErr.Error())
				h.recordRequest(policy, replicaID, http.StatusGatewayTimeout)
				h.observeE2ELatency(policy, replicaID, time.Since(reqStart))
				writeOpenAIError(w, http.StatusGatewayTimeout, "timeout_error", "upstream backend timed out waiting for response headers")
				return
			}

			h.logger.Warn("pre-first-byte upstream connection error; considering retry",
				slog.String("replica", replicaID),
				slog.String("policy", policy),
				slog.Int("attempt", attempt+1),
				slog.String("error", doErr.Error()),
			)
			lastErr = doErr
			lastStatus = 0
			lastReplica = replicaID
			excluded[replicaID] = struct{}{}
			continue
		}

		// Safe pre-first-byte retry on 502/503 before any headers or bytes are
		// written to the downstream client.
		if resp.StatusCode == http.StatusBadGateway || resp.StatusCode == http.StatusServiceUnavailable {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4<<10))
			_ = resp.Body.Close()
			h.recordBreakerFailure(replicaID)
			h.releaseDecision(decision)
			streamSpan.SetAttributes(attribute.Int("http.status_code", resp.StatusCode))
			streamSpan.SetStatus(codes.Error, fmt.Sprintf("upstream returned retryable status %d", resp.StatusCode))
			streamSpan.End()

			h.logger.Warn("pre-first-byte retryable upstream status; considering retry",
				slog.String("replica", replicaID),
				slog.String("policy", policy),
				slog.Int("status", resp.StatusCode),
				slog.Int("attempt", attempt+1),
			)
			lastStatus = resp.StatusCode
			lastReplica = replicaID
			lastErr = nil
			excluded[replicaID] = struct{}{}
			continue
		}

		// Committed to forwarding this response; never retry after headers/bytes are written.
		h.forwardCommittedResponse(w, r, resp, decision, policy, blocks, reqStart, streamSpan, rootSpan)
		return
	}

	finalStatus := h.writeUpstreamFailureError(w, lastStatus, lastErr)
	if lastReplica == "" {
		lastReplica = "none"
	}
	rootSpan.SetStatus(codes.Error, fmt.Sprintf("upstream failed with status %d", finalStatus))
	h.recordRequest(policy, lastReplica, finalStatus)
	h.observeE2ELatency(policy, lastReplica, time.Since(reqStart))
}

func (h *Handler) forwardCommittedResponse(
	w http.ResponseWriter,
	r *http.Request,
	resp *http.Response,
	decision scheduler.Decision,
	policy string,
	blocks []uint64,
	reqStart time.Time,
	streamSpan trace.Span,
	rootSpan trace.Span,
) {
	replicaID := decision.Endpoint.ID
	defer func() {
		_ = resp.Body.Close()
		h.releaseDecision(decision)
		streamSpan.End()
	}()

	copyResponseHeaders(w.Header(), resp.Header)
	w.Header().Set(HeaderReplica, replicaID)
	w.Header().Set(HeaderPolicy, policy)
	w.Header().Set(HeaderPrefixMatch, fmt.Sprintf("%.3f", decision.PredictedPrefixRatio))

	isSSE := isEventStream(resp.Header.Get("Content-Type"))
	var (
		upstreamErr   error
		downstreamErr error
	)

	if isSSE {
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("X-Accel-Buffering", "no")
		w.Header().Del("Content-Length")
		w.WriteHeader(resp.StatusCode)
		flushWriter(w)
		upstreamErr, downstreamErr = h.streamSSE(w, resp.Body, resp.StatusCode, reqStart, policy, replicaID, streamSpan)
	} else {
		w.WriteHeader(resp.StatusCode)
		upstreamErr, downstreamErr = copyBody(w, resp.Body)
	}

	e2e := time.Since(reqStart)
	streamSpan.SetAttributes(
		attribute.Int("http.status_code", resp.StatusCode),
		attribute.Bool("infergrid.sse", isSSE),
	)
	rootSpan.SetAttributes(
		attribute.String("infergrid.replica", replicaID),
		attribute.Int("http.status_code", resp.StatusCode),
	)

	switch {
	case resp.StatusCode >= 200 && resp.StatusCode < 300:
		if upstreamErr != nil {
			if r.Context().Err() == nil {
				h.recordBreakerFailure(replicaID)
			} else {
				h.breaker.CancelProbe(replicaID)
			}
			streamSpan.RecordError(upstreamErr)
			streamSpan.SetStatus(codes.Error, upstreamErr.Error())
			rootSpan.SetStatus(codes.Error, upstreamErr.Error())
		} else {
			h.recordBreakerSuccess(replicaID)
			if downstreamErr == nil {
				h.recordPrefixBlocks(replicaID, blocks)
			}
		}
	case resp.StatusCode >= 500:
		h.recordBreakerFailure(replicaID)
		streamSpan.SetStatus(codes.Error, fmt.Sprintf("upstream returned status %d", resp.StatusCode))
		rootSpan.SetStatus(codes.Error, fmt.Sprintf("upstream returned status %d", resp.StatusCode))
	default:
		// 4xx/3xx responses indicate a healthy backend rejecting or redirecting
		// the request rather than a backend fault.
		h.recordBreakerSuccess(replicaID)
	}

	h.recordRequest(policy, replicaID, resp.StatusCode)
	h.observeE2ELatency(policy, replicaID, e2e)
}

func (h *Handler) streamSSE(
	w http.ResponseWriter,
	body io.Reader,
	statusCode int,
	reqStart time.Time,
	policy string,
	replicaID string,
	streamSpan trace.Span,
) (upstreamErr error, downstreamErr error) {
	reader := bufio.NewReaderSize(body, sseReaderBufSize)
	observeTokens := statusCode >= 200 && statusCode < 300

	var (
		firstTokenSeen bool
		ttft           time.Duration
		tokenCount     int
	)

	for {
		line, readErr := reader.ReadBytes('\n')
		if len(line) > 0 {
			if _, writeErr := w.Write(line); writeErr != nil {
				downstreamErr = writeErr
				break
			}
			flushWriter(w)

			if observeTokens && hasSSEContentToken(line) {
				tokenCount++
				if !firstTokenSeen {
					firstTokenSeen = true
					ttft = time.Since(reqStart)
					h.observeTTFT(policy, replicaID, ttft)
					streamSpan.AddEvent(
						"first_token_received",
						trace.WithAttributes(attribute.Float64("infergrid.ttft_ms", durationMillis(ttft))),
					)
				}
			}
		}
		if readErr != nil {
			if !errors.Is(readErr, io.EOF) {
				upstreamErr = readErr
			}
			break
		}
	}

	if observeTokens && upstreamErr == nil && downstreamErr == nil && firstTokenSeen && tokenCount >= 2 {
		postTTFT := time.Since(reqStart) - ttft
		if postTTFT < 0 {
			postTTFT = 0
		}
		tpot := postTTFT / time.Duration(tokenCount-1)
		h.observeTPOT(policy, replicaID, tpot)
		streamSpan.SetAttributes(
			attribute.Float64("infergrid.tpot_ms", durationMillis(tpot)),
			attribute.Int("infergrid.output_tokens", tokenCount),
		)
	}

	return upstreamErr, downstreamErr
}

func (h *Handler) selectAndAcquire(
	ctx context.Context,
	policy string,
	blocks []uint64,
	excluded map[string]struct{},
) (scheduler.Decision, error) {
	if h.discovery == nil || h.scheduler == nil {
		return scheduler.Decision{}, scheduler.ErrNoHealthyBackends
	}

	routeStart := time.Now()
	_, routeSpan := h.tracer.Start(ctx, "infergrid.route")
	defer routeSpan.End()

	for {
		all := h.discovery.Endpoints()
		healthy := make([]discovery.Endpoint, 0, len(all))
		for _, ep := range all {
			if _, skip := excluded[ep.ID]; skip {
				continue
			}
			if !h.breaker.IsAvailable(ep.ID) {
				continue
			}
			healthy = append(healthy, ep)
		}

		if len(healthy) == 0 {
			routeSpan.SetAttributes(
				attribute.String("infergrid.policy", policy),
				attribute.Int("infergrid.candidates", 0),
			)
			routeSpan.SetStatus(codes.Error, scheduler.ErrNoHealthyBackends.Error())
			return scheduler.Decision{}, scheduler.ErrNoHealthyBackends
		}

		decision, err := h.scheduler.Select(policy, healthy, blocks)
		if err != nil {
			routeSpan.RecordError(err)
			routeSpan.SetStatus(codes.Error, err.Error())
			return scheduler.Decision{}, err
		}

		// Atomically claim breaker admission on the winning replica only so
		// unchosen half-open candidates never leak their single probe slot.
		if !h.breaker.Allow(decision.Endpoint.ID) {
			h.releaseDecision(decision)
			excluded[decision.Endpoint.ID] = struct{}{}
			continue
		}

		h.syncBackendInFlightGauge(decision.Endpoint.ID)
		h.observeRoutingDecision(policy, time.Since(routeStart))
		h.observePrefixMatchRatio(policy, decision.PredictedPrefixRatio)

		routeSpan.SetAttributes(
			attribute.String("infergrid.policy", policy),
			attribute.Int("infergrid.candidates", len(healthy)),
			attribute.String("infergrid.replica", decision.Endpoint.ID),
			attribute.Float64("infergrid.score", decision.Score),
			attribute.Float64("infergrid.predicted_prefix_ratio", decision.PredictedPrefixRatio),
		)
		return decision, nil
	}
}

func (h *Handler) acquireFirstHealthy(excluded map[string]struct{}) (discovery.Endpoint, bool) {
	for _, ep := range h.discovery.Endpoints() {
		if _, skip := excluded[ep.ID]; skip {
			continue
		}
		if !h.breaker.IsAvailable(ep.ID) {
			continue
		}
		if h.breaker.Allow(ep.ID) {
			return ep, true
		}
		excluded[ep.ID] = struct{}{}
	}
	return discovery.Endpoint{}, false
}

func (h *Handler) releaseDecision(d scheduler.Decision) {
	if d.Release != nil {
		d.Release()
	}
	h.syncBackendInFlightGauge(d.Endpoint.ID)
}

func (h *Handler) syncBackendInFlightGauge(replicaID string) {
	if h.telemetry == nil || h.scheduler == nil || replicaID == "" {
		return
	}
	inFlight := h.scheduler.InFlight(replicaID)
	// Avoid resurrecting a deleted gauge time series when a retired pod's
	// last draining stream finishes after topology cleanup.
	if inFlight == 0 && !h.isDiscoveredReplica(replicaID) {
		return
	}
	h.telemetry.SetBackendInFlight(replicaID, inFlight)
}

func (h *Handler) isDiscoveredReplica(replicaID string) bool {
	if h.discovery == nil {
		return false
	}
	for _, ep := range h.discovery.Endpoints() {
		if ep.ID == replicaID {
			return true
		}
	}
	return false
}

func (h *Handler) recordBreakerFailure(replicaID string) {
	if !h.isDiscoveredReplica(replicaID) {
		return
	}
	h.breaker.RecordFailure(replicaID)
}

func (h *Handler) recordBreakerSuccess(replicaID string) {
	if !h.isDiscoveredReplica(replicaID) {
		return
	}
	h.breaker.RecordSuccess(replicaID)
}

func (h *Handler) recordPrefixBlocks(replicaID string, blocks []uint64) {
	if h.tracker == nil || len(blocks) == 0 || !h.isDiscoveredReplica(replicaID) {
		return
	}
	h.tracker.Record(replicaID, blocks)
}

func (h *Handler) writeUpstreamFailureError(w http.ResponseWriter, lastStatus int, lastErr error) int {
	switch {
	case lastErr != nil && isTimeoutError(lastErr):
		msg := "upstream backend timed out waiting for response headers"
		if isDialError(lastErr) {
			msg = "upstream backend dial timed out"
		}
		writeOpenAIError(w, http.StatusGatewayTimeout, "timeout_error", msg)
		return http.StatusGatewayTimeout
	case lastStatus == http.StatusServiceUnavailable:
		writeOpenAIError(w, http.StatusServiceUnavailable, "server_error", "upstream backend service unavailable")
		return http.StatusServiceUnavailable
	default:
		writeOpenAIError(w, http.StatusBadGateway, "server_error", "upstream backend request failed")
		return http.StatusBadGateway
	}
}

func (h *Handler) recordRequest(policy, replica string, statusCode int) {
	if h.telemetry != nil {
		h.telemetry.RecordRequest(policy, replica, statusCode)
	}
}

func (h *Handler) observeRoutingDecision(policy string, d time.Duration) {
	if h.telemetry != nil {
		h.telemetry.ObserveRoutingDecision(policy, d)
	}
}

func (h *Handler) observePrefixMatchRatio(policy string, ratio float64) {
	if h.telemetry != nil {
		h.telemetry.ObservePrefixMatchRatio(policy, ratio)
	}
}

func (h *Handler) observeTTFT(policy, replica string, d time.Duration) {
	if h.telemetry != nil {
		h.telemetry.ObserveTTFT(policy, replica, d)
	}
}

func (h *Handler) observeTPOT(policy, replica string, d time.Duration) {
	if h.telemetry != nil {
		h.telemetry.ObserveTPOT(policy, replica, d)
	}
}

func (h *Handler) observeE2ELatency(policy, replica string, d time.Duration) {
	if h.telemetry != nil {
		h.telemetry.ObserveE2ELatency(policy, replica, d)
	}
}

type sseChunkPayload struct {
	Choices []struct {
		Text  string `json:"text"`
		Delta struct {
			Content string `json:"content"`
		} `json:"delta"`
	} `json:"choices"`
}

func hasSSEContentToken(line []byte) bool {
	trimmed := bytes.TrimSpace(line)
	if !bytes.HasPrefix(trimmed, []byte("data:")) {
		return false
	}
	payload := bytes.TrimSpace(trimmed[len("data:"):])
	if len(payload) == 0 || bytes.Equal(payload, []byte("[DONE]")) {
		return false
	}
	var chunk sseChunkPayload
	if err := json.Unmarshal(payload, &chunk); err != nil {
		return false
	}
	if len(chunk.Choices) == 0 {
		return false
	}
	return chunk.Choices[0].Delta.Content != "" || chunk.Choices[0].Text != ""
}

type openAIErrorEnvelope struct {
	Error openAIErrorBody `json:"error"`
}

type openAIErrorBody struct {
	Message string `json:"message"`
	Type    string `json:"type"`
}

func writeOpenAIError(w http.ResponseWriter, statusCode int, errType, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(statusCode)
	_ = json.NewEncoder(w).Encode(openAIErrorEnvelope{
		Error: openAIErrorBody{
			Message: message,
			Type:    errType,
		},
	})
}

func copyForwardHeaders(dst, src http.Header, defaultJSONContentType bool) {
	if ct := src.Get("Content-Type"); ct != "" {
		dst.Set("Content-Type", ct)
	} else if defaultJSONContentType {
		dst.Set("Content-Type", "application/json")
	}
	for _, key := range []string{"Authorization", "Accept", "User-Agent", "X-Request-Id"} {
		if v := src.Get(key); v != "" {
			dst.Set(key, v)
		}
	}
}

func copyResponseHeaders(dst, src http.Header) {
	connTokens := make(map[string]struct{})
	for _, connVal := range src.Values("Connection") {
		for _, tok := range strings.Split(connVal, ",") {
			if canonical := http.CanonicalHeaderKey(strings.TrimSpace(tok)); canonical != "" {
				connTokens[canonical] = struct{}{}
			}
		}
	}

	for key, values := range src {
		canonical := http.CanonicalHeaderKey(key)
		if _, skip := hopByHopHeaders[canonical]; skip {
			continue
		}
		if _, skip := connTokens[canonical]; skip {
			continue
		}
		for _, v := range values {
			dst.Add(key, v)
		}
	}
}

func copyBody(dst io.Writer, src io.Reader) (readErr error, writeErr error) {
	buf := make([]byte, copyBufSize)
	for {
		n, rErr := src.Read(buf)
		if n > 0 {
			if _, wErr := dst.Write(buf[:n]); wErr != nil {
				return nil, wErr
			}
		}
		if rErr != nil {
			if errors.Is(rErr, io.EOF) {
				return nil, nil
			}
			return rErr, nil
		}
	}
}

func flushWriter(w http.ResponseWriter) {
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
		return
	}
	_ = http.NewResponseController(w).Flush()
}

func isEventStream(contentType string) bool {
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(contentType)), "text/event-stream")
}

func isDialError(err error) bool {
	var opErr *net.OpError
	return errors.As(err, &opErr) && opErr.Op == "dial"
}

func isResponseHeaderTimeout(err error) bool {
	if err == nil || isDialError(err) {
		return false
	}
	return isTimeoutError(err)
}

func isTimeoutError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var netErr net.Error
	return errors.As(err, &netErr) && netErr.Timeout()
}

func durationMillis(d time.Duration) float64 {
	return float64(d.Microseconds()) / 1000.0
}
