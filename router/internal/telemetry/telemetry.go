// Package telemetry provides the dedicated Prometheus metrics registry,
// metric recording helpers, HTTP /metrics handler, and OpenTelemetry tracer
// provider lifecycle for the InferGrid control-plane router.
package telemetry

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracegrpc"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	semconv "go.opentelemetry.io/otel/semconv/v1.26.0"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"

	"github.com/Archer-SN/infergrid/router/internal/config"
)

const defaultServiceName = "infergrid-router"

// Circuit breaker numeric gauge values exposed by
// infergrid_router_circuit_breaker_state{replica}.
const (
	CircuitStateClosed   = 0
	CircuitStateOpen     = 1
	CircuitStateHalfOpen = 2
)

var (
	routingDecisionBuckets = []float64{
		0.00001, 0.00005, 0.0001, 0.00025, 0.0005,
		0.001, 0.0025, 0.005, 0.01, 0.05,
	}
	prefixMatchRatioBuckets = []float64{
		0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
	}
	ttftBuckets = []float64{
		0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5,
		0.75, 1.0, 2.0, 5.0, 10.0, 30.0,
	}
	tpotBuckets = []float64{
		0.001, 0.0025, 0.005, 0.01, 0.015, 0.025,
		0.05, 0.075, 0.1, 0.2, 0.5,
	}
	e2eLatencyBuckets = []float64{
		0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5,
		5.0, 10.0, 20.0, 40.0, 80.0, 120.0,
	}
)

// Telemetry owns the router's isolated Prometheus registry, all eight
// infergrid_router_* metric vectors, and the OpenTelemetry TracerProvider.
// All exported methods are safe for concurrent use.
type Telemetry struct {
	registry       *prometheus.Registry
	metricsHandler http.Handler

	requestsTotal       *prometheus.CounterVec
	routingDecisionSecs *prometheus.HistogramVec
	prefixMatchRatio    *prometheus.HistogramVec
	ttftSecs            *prometheus.HistogramVec
	tpotSecs            *prometheus.HistogramVec
	e2eLatencySecs      *prometheus.HistogramVec
	backendInFlight     *prometheus.GaugeVec
	circuitBreakerState *prometheus.GaugeVec

	tracerProvider trace.TracerProvider
	tracer         trace.Tracer

	shutdownOnce sync.Once
	shutdownErr  error
	shutdownFn   func(context.Context) error
}

// New initializes a dedicated Prometheus registry with all InferGrid router
// metrics and configures an OpenTelemetry TracerProvider. When
// cfg.OTLPEndpoint is empty, a zero-overhead no-op TracerProvider is installed
// with no network activity.
func New(ctx context.Context, cfg config.TelemetryConfig) (*Telemetry, error) {
	serviceName := strings.TrimSpace(cfg.ServiceName)
	if serviceName == "" {
		serviceName = defaultServiceName
	}

	reg := prometheus.NewRegistry()

	t := &Telemetry{
		registry: reg,
		metricsHandler: promhttp.HandlerFor(reg, promhttp.HandlerOpts{
			Registry: reg,
		}),
		requestsTotal: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "infergrid_router_requests_total",
			Help: "Total number of inference requests handled by the router.",
		}, []string{"policy", "replica", "status_code"}),
		routingDecisionSecs: prometheus.NewHistogramVec(prometheus.HistogramOpts{
			Name:    "infergrid_router_routing_decision_seconds",
			Help:    "Time spent selecting a backend replica for an incoming request.",
			Buckets: routingDecisionBuckets,
		}, []string{"policy"}),
		prefixMatchRatio: prometheus.NewHistogramVec(prometheus.HistogramOpts{
			Name:    "infergrid_router_predicted_prefix_match_ratio",
			Help:    "Predicted longest contiguous KV-cache prefix match ratio for the winning replica.",
			Buckets: prefixMatchRatioBuckets,
		}, []string{"policy"}),
		ttftSecs: prometheus.NewHistogramVec(prometheus.HistogramOpts{
			Name:    "infergrid_router_ttft_seconds",
			Help:    "Time-to-first-token (TTFT) observed on streaming responses.",
			Buckets: ttftBuckets,
		}, []string{"policy", "replica"}),
		tpotSecs: prometheus.NewHistogramVec(prometheus.HistogramOpts{
			Name:    "infergrid_router_tpot_seconds",
			Help:    "Approximate time-per-output-token (TPOT) observed across streamed chunks.",
			Buckets: tpotBuckets,
		}, []string{"policy", "replica"}),
		e2eLatencySecs: prometheus.NewHistogramVec(prometheus.HistogramOpts{
			Name:    "infergrid_router_e2e_latency_seconds",
			Help:    "End-to-end request duration from ingress to final response byte.",
			Buckets: e2eLatencyBuckets,
		}, []string{"policy", "replica"}),
		backendInFlight: prometheus.NewGaugeVec(prometheus.GaugeOpts{
			Name: "infergrid_router_backend_inflight",
			Help: "Current number of active requests dispatched by the router to each backend replica.",
		}, []string{"replica"}),
		circuitBreakerState: prometheus.NewGaugeVec(prometheus.GaugeOpts{
			Name: "infergrid_router_circuit_breaker_state",
			Help: "Per-replica circuit breaker state (0=closed, 1=open, 2=half-open).",
		}, []string{"replica"}),
	}

	collectors := []prometheus.Collector{
		t.requestsTotal,
		t.routingDecisionSecs,
		t.prefixMatchRatio,
		t.ttftSecs,
		t.tpotSecs,
		t.e2eLatencySecs,
		t.backendInFlight,
		t.circuitBreakerState,
	}
	for _, c := range collectors {
		if err := reg.Register(c); err != nil {
			return nil, fmt.Errorf("register prometheus collector: %w", err)
		}
	}

	tp, shutdownFn, err := initTracerProvider(ctx, serviceName, cfg)
	if err != nil {
		return nil, err
	}
	t.tracerProvider = tp
	t.tracer = tp.Tracer(serviceName)
	t.shutdownFn = shutdownFn

	return t, nil
}

func initTracerProvider(
	ctx context.Context,
	serviceName string,
	cfg config.TelemetryConfig,
) (trace.TracerProvider, func(context.Context) error, error) {
	endpoint := strings.TrimSpace(cfg.OTLPEndpoint)
	if endpoint == "" {
		return noop.NewTracerProvider(), func(context.Context) error { return nil }, nil
	}

	opts := make([]otlptracegrpc.Option, 0, 2)
	switch {
	case strings.HasPrefix(endpoint, "http://"):
		host := strings.TrimRight(strings.TrimPrefix(endpoint, "http://"), "/")
		opts = append(opts, otlptracegrpc.WithEndpoint(host), otlptracegrpc.WithInsecure())
	case strings.HasPrefix(endpoint, "https://"):
		host := strings.TrimRight(strings.TrimPrefix(endpoint, "https://"), "/")
		opts = append(opts, otlptracegrpc.WithEndpoint(host))
	default:
		opts = append(opts, otlptracegrpc.WithEndpoint(endpoint))
		if cfg.OTLPInsecure {
			opts = append(opts, otlptracegrpc.WithInsecure())
		}
	}

	exporter, err := otlptracegrpc.New(ctx, opts...)
	if err != nil {
		return nil, nil, fmt.Errorf("create OTLP gRPC trace exporter for %q: %w", endpoint, err)
	}

	res := resource.NewWithAttributes(
		semconv.SchemaURL,
		semconv.ServiceName(serviceName),
	)
	sdkTP := sdktrace.NewTracerProvider(
		sdktrace.WithBatcher(exporter),
		sdktrace.WithResource(res),
	)
	return sdkTP, func(shutdownCtx context.Context) error {
		if err := sdkTP.Shutdown(shutdownCtx); err != nil {
			return fmt.Errorf("shutdown OTLP tracer provider: %w", err)
		}
		return nil
	}, nil
}

// Registry returns the dedicated Prometheus registry owned by this Telemetry
// instance.
func (t *Telemetry) Registry() *prometheus.Registry {
	return t.registry
}

// MetricsHandler returns the cached HTTP handler exposing the dedicated
// Prometheus registry in standard Prometheus text exposition format.
func (t *Telemetry) MetricsHandler() http.Handler {
	return t.metricsHandler
}

// RecordRequest increments infergrid_router_requests_total for the given
// scheduling policy, target replica, and HTTP status code.
func (t *Telemetry) RecordRequest(policy, replica string, statusCode int) {
	t.requestsTotal.WithLabelValues(policy, replica, strconv.Itoa(statusCode)).Inc()
}

// ObserveRoutingDecision records the elapsed duration of a scheduling decision.
func (t *Telemetry) ObserveRoutingDecision(policy string, d time.Duration) {
	t.routingDecisionSecs.WithLabelValues(policy).Observe(nonNegativeSeconds(d))
}

// ObservePrefixMatchRatio records the predicted prefix match ratio clamped to
// [0.0, 1.0] for the selected scheduling policy.
func (t *Telemetry) ObservePrefixMatchRatio(policy string, ratio float64) {
	t.prefixMatchRatio.WithLabelValues(policy).Observe(clamp01(ratio))
}

// ObserveTTFT records the observed time-to-first-token duration.
func (t *Telemetry) ObserveTTFT(policy, replica string, d time.Duration) {
	t.ttftSecs.WithLabelValues(policy, replica).Observe(nonNegativeSeconds(d))
}

// ObserveTPOT records the approximate time-per-output-token duration.
func (t *Telemetry) ObserveTPOT(policy, replica string, d time.Duration) {
	t.tpotSecs.WithLabelValues(policy, replica).Observe(nonNegativeSeconds(d))
}

// ObserveE2ELatency records the end-to-end request duration.
func (t *Telemetry) ObserveE2ELatency(policy, replica string, d time.Duration) {
	t.e2eLatencySecs.WithLabelValues(policy, replica).Observe(nonNegativeSeconds(d))
}

// SetBackendInFlight sets the current router-side in-flight request count gauge
// for replica.
func (t *Telemetry) SetBackendInFlight(replica string, count int64) {
	t.backendInFlight.WithLabelValues(replica).Set(float64(count))
}

// SetCircuitBreakerState sets the circuit breaker state gauge for replica
// (CircuitStateClosed=0, CircuitStateOpen=1, CircuitStateHalfOpen=2).
func (t *Telemetry) SetCircuitBreakerState(replica string, state int) {
	t.circuitBreakerState.WithLabelValues(replica).Set(float64(state))
}

// RemoveReplicaMetrics deletes per-replica gauge series when a backend replica
// disappears from service discovery so stale time series do not linger.
func (t *Telemetry) RemoveReplicaMetrics(replica string) {
	t.backendInFlight.DeleteLabelValues(replica)
	t.circuitBreakerState.DeleteLabelValues(replica)
}

// Tracer returns the configured OpenTelemetry Tracer (no-op when OTLP export
// is disabled).
func (t *Telemetry) Tracer() trace.Tracer {
	return t.tracer
}

// Shutdown flushes and shuts down the OpenTelemetry TracerProvider. Shutdown is
// safe to call multiple times or concurrently; every caller receives the error
// (if any) produced by the single underlying shutdown execution.
func (t *Telemetry) Shutdown(ctx context.Context) error {
	t.shutdownOnce.Do(func() {
		if t.shutdownFn != nil {
			t.shutdownErr = t.shutdownFn(ctx)
		}
	})
	return t.shutdownErr
}

func nonNegativeSeconds(d time.Duration) float64 {
	if d < 0 {
		return 0
	}
	return d.Seconds()
}

func clamp01(v float64) float64 {
	if math.IsNaN(v) || v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}
