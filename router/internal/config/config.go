// Package config defines typed runtime configuration, defaults, YAML/env
// loading, and startup validation for the InferGrid router.
package config

import (
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

// Supported scheduling policy identifiers accepted in configuration and in
// per-request X-InferGrid-Policy headers.
const (
	PolicyRoundRobin    = "round-robin"
	PolicyLeastQueue    = "least-queue"
	PolicyPrefixKVAware = "prefix-kv-aware"
)

// Config holds all runtime settings for the InferGrid router.
type Config struct {
	ListenAddr      string          `yaml:"listen_addr"`
	MetricsAddr     string          `yaml:"metrics_addr"`
	DefaultPolicy   string          `yaml:"default_policy"`
	ShutdownTimeout time.Duration   `yaml:"shutdown_timeout"`
	Discovery       DiscoveryConfig `yaml:"discovery"`
	Scrape          ScrapeConfig    `yaml:"scrape"`
	Prefix          PrefixConfig    `yaml:"prefix"`
	Scoring         ScoringConfig   `yaml:"scoring"`
	Proxy           ProxyConfig     `yaml:"proxy"`
	Telemetry       TelemetryConfig `yaml:"telemetry"`
}

// DiscoveryConfig configures how backend vLLM replicas are discovered.
type DiscoveryConfig struct {
	Mode            string   `yaml:"mode"` // "static" or "k8s"
	StaticEndpoints []string `yaml:"static_endpoints"`
	K8sNamespace    string   `yaml:"k8s_namespace"`
	K8sServiceName  string   `yaml:"k8s_service_name"`
	K8sTargetPort   int      `yaml:"k8s_target_port"`
}

// ScrapeConfig controls per-replica vLLM /metrics polling and staleness tracking.
type ScrapeConfig struct {
	Interval       time.Duration `yaml:"interval"`
	Timeout        time.Duration `yaml:"timeout"`
	StaleThreshold int           `yaml:"stale_threshold"`
}

// PrefixConfig tunes prompt block chunking and per-replica shadow LRU tracking.
type PrefixConfig struct {
	BlockSizeBytes            int     `yaml:"block_size_bytes"`
	MaxPrefixBytes            int     `yaml:"max_prefix_bytes"`
	MaxBlocksPerReplica       int     `yaml:"max_blocks_per_replica"`
	EvictionPressureThreshold float64 `yaml:"eviction_pressure_threshold"`
}

// ScoringConfig holds weights and thresholds for the composite KV-aware scorer.
type ScoringConfig struct {
	PrefixWeight          float64 `yaml:"prefix_weight"`
	KVWeight              float64 `yaml:"kv_weight"`
	QueueWeight           float64 `yaml:"queue_weight"`
	QueueNorm             float64 `yaml:"queue_norm"`
	KVSaturationThreshold float64 `yaml:"kv_saturation_threshold"`
	SaturationPenalty     float64 `yaml:"saturation_penalty"`
	StalePenalty          float64 `yaml:"stale_penalty"`
}

// ProxyConfig configures upstream timeouts, request bounds, and circuit breaking.
type ProxyConfig struct {
	ResponseHeaderTimeout   time.Duration `yaml:"response_header_timeout"`
	DialTimeout             time.Duration `yaml:"dial_timeout"`
	CircuitFailureThreshold int           `yaml:"circuit_failure_threshold"`
	CircuitBaseBackoff      time.Duration `yaml:"circuit_base_backoff"`
	CircuitMaxBackoff       time.Duration `yaml:"circuit_max_backoff"`
	MaxBodyBytes            int64         `yaml:"max_body_bytes"`
}

// TelemetryConfig configures router service naming and OpenTelemetry export.
type TelemetryConfig struct {
	ServiceName  string `yaml:"service_name"`
	OTLPEndpoint string `yaml:"otlp_endpoint"`
	OTLPInsecure bool   `yaml:"otlp_insecure"`
}

// Default returns production-sane defaults matching the InferGrid design spec.
func Default() Config {
	return Config{
		ListenAddr:      ":8080",
		MetricsAddr:     ":9090",
		DefaultPolicy:   PolicyPrefixKVAware,
		ShutdownTimeout: 30 * time.Second,
		Discovery: DiscoveryConfig{
			Mode:           "static",
			K8sNamespace:   "infergrid",
			K8sServiceName: "vllm-headless",
			K8sTargetPort:  8000,
		},
		Scrape: ScrapeConfig{
			Interval:       500 * time.Millisecond,
			Timeout:        400 * time.Millisecond,
			StaleThreshold: 3,
		},
		Prefix: PrefixConfig{
			BlockSizeBytes:            64,
			MaxPrefixBytes:            65536,
			MaxBlocksPerReplica:       4096,
			EvictionPressureThreshold: 0.85,
		},
		Scoring: ScoringConfig{
			PrefixWeight:          1.0,
			KVWeight:              0.65,
			QueueWeight:           0.50,
			QueueNorm:             16.0,
			KVSaturationThreshold: 0.90,
			SaturationPenalty:     2.0,
			StalePenalty:          0.75,
		},
		Proxy: ProxyConfig{
			ResponseHeaderTimeout:   120 * time.Second,
			DialTimeout:             3 * time.Second,
			CircuitFailureThreshold: 3,
			CircuitBaseBackoff:      2 * time.Second,
			CircuitMaxBackoff:       30 * time.Second,
			MaxBodyBytes:            4 << 20, // 4 MiB
		},
		Telemetry: TelemetryConfig{
			ServiceName:  "infergrid-router",
			OTLPInsecure: true,
		},
	}
}

// Load reads defaults, overlays an optional YAML config file when path is
// non-empty, applies INFERGRID_* and OTEL_EXPORTER_OTLP_ENDPOINT environment
// overrides, and validates the resulting Config.
func Load(path string) (Config, error) {
	cfg := Default()
	if path != "" {
		raw, err := os.ReadFile(path)
		if err != nil {
			return Config{}, fmt.Errorf("read config %q: %w", path, err)
		}
		if err := yaml.Unmarshal(raw, &cfg); err != nil {
			return Config{}, fmt.Errorf("parse config %q: %w", path, err)
		}
	}
	if err := applyEnv(&cfg); err != nil {
		return Config{}, err
	}
	if err := cfg.Validate(); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

func applyEnv(cfg *Config) error {
	if v := os.Getenv("INFERGRID_LISTEN_ADDR"); v != "" {
		cfg.ListenAddr = v
	}
	if v := os.Getenv("INFERGRID_METRICS_ADDR"); v != "" {
		cfg.MetricsAddr = v
	}
	if v := os.Getenv("INFERGRID_DEFAULT_POLICY"); v != "" {
		cfg.DefaultPolicy = v
	}
	if v := os.Getenv("INFERGRID_DISCOVERY_MODE"); v != "" {
		cfg.Discovery.Mode = v
	}
	if v := os.Getenv("INFERGRID_STATIC_ENDPOINTS"); v != "" {
		parts := strings.Split(v, ",")
		endpoints := make([]string, 0, len(parts))
		for _, p := range parts {
			trimmed := strings.TrimSpace(p)
			if trimmed != "" {
				endpoints = append(endpoints, trimmed)
			}
		}
		cfg.Discovery.StaticEndpoints = endpoints
	}
	if v := os.Getenv("INFERGRID_K8S_NAMESPACE"); v != "" {
		cfg.Discovery.K8sNamespace = v
	}
	if v := os.Getenv("INFERGRID_K8S_SERVICE"); v != "" {
		cfg.Discovery.K8sServiceName = v
	}
	if v := os.Getenv("INFERGRID_K8S_TARGET_PORT"); v != "" {
		port, err := strconv.Atoi(strings.TrimSpace(v))
		if err != nil {
			return fmt.Errorf("parse INFERGRID_K8S_TARGET_PORT %q: %w", v, err)
		}
		cfg.Discovery.K8sTargetPort = port
	}
	if v := os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT"); v != "" {
		cfg.Telemetry.OTLPEndpoint = v
	}
	return nil
}

// IsValidPolicy reports whether policy is one of the supported scheduling policies.
func IsValidPolicy(policy string) bool {
	switch policy {
	case PolicyRoundRobin, PolicyLeastQueue, PolicyPrefixKVAware:
		return true
	default:
		return false
	}
}

// Validate verifies all configuration invariants so misconfigurations fail fast
// at router startup.
func (c Config) Validate() error {
	if c.ListenAddr == "" {
		return errors.New("listen_addr must not be empty")
	}
	if c.MetricsAddr == "" {
		return errors.New("metrics_addr must not be empty")
	}
	if c.ShutdownTimeout <= 0 {
		return errors.New("shutdown_timeout must be positive")
	}
	if !IsValidPolicy(c.DefaultPolicy) {
		return fmt.Errorf("invalid default_policy %q: must be one of %s, %s, %s",
			c.DefaultPolicy, PolicyRoundRobin, PolicyLeastQueue, PolicyPrefixKVAware)
	}
	switch c.Discovery.Mode {
	case "static":
		if len(c.Discovery.StaticEndpoints) == 0 {
			return errors.New("discovery.static_endpoints must contain at least one URL when mode=static")
		}
	case "k8s":
		if c.Discovery.K8sNamespace == "" || c.Discovery.K8sServiceName == "" {
			return errors.New("discovery.k8s_namespace and discovery.k8s_service_name are required when mode=k8s")
		}
		if c.Discovery.K8sTargetPort <= 0 || c.Discovery.K8sTargetPort > 65535 {
			return fmt.Errorf("discovery.k8s_target_port out of range: %d", c.Discovery.K8sTargetPort)
		}
	default:
		return fmt.Errorf("invalid discovery.mode %q: must be static or k8s", c.Discovery.Mode)
	}
	if c.Scrape.Interval <= 0 || c.Scrape.Timeout <= 0 {
		return errors.New("scrape.interval and scrape.timeout must be positive")
	}
	if c.Scrape.Timeout > c.Scrape.Interval {
		return errors.New("scrape.timeout must not exceed scrape.interval")
	}
	if c.Scrape.StaleThreshold < 1 {
		return errors.New("scrape.stale_threshold must be >= 1")
	}
	if c.Prefix.BlockSizeBytes < 8 || c.Prefix.MaxBlocksPerReplica < 16 {
		return errors.New("prefix.block_size_bytes must be >= 8 and max_blocks_per_replica >= 16")
	}
	if c.Prefix.MaxPrefixBytes < c.Prefix.BlockSizeBytes {
		return errors.New("prefix.max_prefix_bytes must be >= prefix.block_size_bytes")
	}
	if !(c.Prefix.EvictionPressureThreshold > 0 && c.Prefix.EvictionPressureThreshold < 1) {
		return errors.New("prefix.eviction_pressure_threshold must be in (0, 1)")
	}
	if !(c.Scoring.QueueNorm > 0 && !math.IsInf(c.Scoring.QueueNorm, 0)) {
		return errors.New("scoring.queue_norm must be finite and > 0")
	}
	if !(c.Scoring.KVSaturationThreshold > 0 && c.Scoring.KVSaturationThreshold < 1) {
		return errors.New("scoring.kv_saturation_threshold must be in (0, 1)")
	}
	if !isFiniteNonNegative(c.Scoring.PrefixWeight) ||
		!isFiniteNonNegative(c.Scoring.KVWeight) ||
		!isFiniteNonNegative(c.Scoring.QueueWeight) ||
		!isFiniteNonNegative(c.Scoring.SaturationPenalty) ||
		!isFiniteNonNegative(c.Scoring.StalePenalty) {
		return errors.New("scoring weights and penalties must be finite and >= 0")
	}
	if c.Proxy.DialTimeout <= 0 || c.Proxy.ResponseHeaderTimeout <= 0 {
		return errors.New("proxy.dial_timeout and proxy.response_header_timeout must be positive")
	}
	if c.Proxy.CircuitFailureThreshold < 1 {
		return errors.New("proxy.circuit_failure_threshold must be >= 1")
	}
	if c.Proxy.CircuitBaseBackoff <= 0 || c.Proxy.CircuitMaxBackoff < c.Proxy.CircuitBaseBackoff {
		return errors.New("proxy.circuit_base_backoff must be positive and <= proxy.circuit_max_backoff")
	}
	if c.Proxy.MaxBodyBytes <= 0 {
		return errors.New("proxy.max_body_bytes must be positive")
	}
	return nil
}

func isFiniteNonNegative(v float64) bool {
	return v >= 0 && !math.IsInf(v, 0) && !math.IsNaN(v)
}
