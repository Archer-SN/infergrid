// Package metrics decodes vLLM Prometheus exposition text and continuously
// scrapes per-replica engine telemetry with staleness tracking.
package metrics

import (
	"fmt"
	"io"
	"math"

	dto "github.com/prometheus/client_model/go"
	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"
)

// ReplicaMetrics holds the latest vLLM engine telemetry scraped from one replica.
type ReplicaMetrics struct {
	KVCacheUsage       float64 // Clamped to [0.0, 1.0].
	RequestsRunning    float64
	RequestsWaiting    float64
	PrefixCacheHits    float64
	PrefixCacheQueries float64
}

// ParseVLLMMetrics decodes Prometheus text exposition from a vLLM /metrics
// endpoint. It prefers vLLM V1 (v0.8+) metric names such as
// vllm:kv_cache_usage_perc and falls back to vLLM V0 aliases such as
// vllm:gpu_cache_usage_perc when the primary metric is absent.
func ParseVLLMMetrics(r io.Reader) (ReplicaMetrics, error) {
	parser := expfmt.NewTextParser(model.UTF8Validation)
	families, err := parser.TextToMetricFamilies(r)
	if err != nil {
		return ReplicaMetrics{}, fmt.Errorf("decode prometheus exposition: %w", err)
	}

	var out ReplicaMetrics
	if v, ok := firstMetricValue(families, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"); ok {
		out.KVCacheUsage = clamp01(v)
	}
	if v, ok := sumMetricValues(families, "vllm:num_requests_running"); ok {
		out.RequestsRunning = v
	}
	if v, ok := sumMetricValues(families, "vllm:num_requests_waiting"); ok {
		out.RequestsWaiting = v
	}
	if v, ok := sumMetricValues(families, "vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"); ok {
		out.PrefixCacheHits = v
	}
	if v, ok := sumMetricValues(families, "vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"); ok {
		out.PrefixCacheQueries = v
	}
	return out, nil
}

func firstMetricValue(families map[string]*dto.MetricFamily, names ...string) (float64, bool) {
	for _, name := range names {
		mf, ok := families[name]
		if !ok || mf == nil {
			continue
		}
		for _, m := range mf.GetMetric() {
			if v, valid := extractValue(m); valid {
				return v, true
			}
		}
	}
	return 0, false
}

func sumMetricValues(families map[string]*dto.MetricFamily, names ...string) (float64, bool) {
	for _, name := range names {
		mf, ok := families[name]
		if !ok || mf == nil {
			continue
		}
		var (
			sum   float64
			found bool
		)
		for _, m := range mf.GetMetric() {
			if v, valid := extractValue(m); valid {
				sum += v
				found = true
			}
		}
		if found {
			return sum, true
		}
	}
	return 0, false
}

func extractValue(m *dto.Metric) (float64, bool) {
	if m == nil {
		return 0, false
	}
	var v float64
	switch {
	case m.Gauge != nil:
		v = m.Gauge.GetValue()
	case m.Counter != nil:
		v = m.Counter.GetValue()
	case m.Untyped != nil:
		v = m.Untyped.GetValue()
	default:
		return 0, false
	}
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	return v, true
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
