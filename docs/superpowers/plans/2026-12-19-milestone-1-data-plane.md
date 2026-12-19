# Milestone 1: Core Inference Data Plane, Simulator, Benchmark Lab & Foundational ADRs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the core InferGrid data plane — Go control-plane KV/prefix-aware router, faithful Python vLLM simulator, async benchmarking & Pareto plotting suite, and comprehensive foundational architecture docs/ADRs — proving quantitatively on a local multi-replica cluster that `prefix-kv-aware` routing reduces p99 TTFT and increases SLO goodput over `round-robin` and `least-queue`.

**Architecture:** The Go router (`router/`) is split into seven focused `internal/` packages communicating through minimal interfaces (`discovery.Provider`, `metrics.Store`, `prefix.Tracker`, `scheduler.Scheduler`, `proxy.Handler`, `telemetry.Provider`, `config.Config`). The Python vLLM simulator (`simulator/`) exposes exact OpenAI SSE endpoints and `vllm:*` Prometheus metrics backed by a bounded KV-cache block table and LRU prefix cache, enabling deterministic zero-cost verification via the Python async benchmark harness (`benchmark/`). Every component is developed test-first (TDD) with atomic Conventional Commits and thorough rationale documentation.

**Tech Stack:** Go (`go 1.24`, `k8s.io/client-go`, `prometheus/client_golang`, `prometheus/common/expfmt`, `go.opentelemetry.io/otel`, `gopkg.in/yaml.v3`), Python 3.12+ (`uv`, `fastapi`, `uvicorn`, `prometheus-client`, `httpx`, `pydantic`, `matplotlib`, `pytest`, `ruff`), Docker/Podman multi-stage builds.

---

## File Map (Milestone 1)

| Path | Responsibility |
|---|---|
| `docs/architecture.md` | Deep end-to-end architecture walkthrough, request lifecycle, scoring derivation, failure modes |
| `docs/adr/ADR-001-go-router-python-bench-sim.md` | Rationale for Go control-plane router + Python simulator/benchmark split |
| `docs/adr/ADR-002-radix-lru-kv-scoring.md` | Rationale for compressed prefix trie + dynamic-capacity LRU + composite KV scoring |
| `docs/adr/ADR-003-keda-kv-queue-autoscaling.md` | Rationale for KEDA scaling on vLLM KV-cache and waiting queue instead of CPU HPA |
| `docs/adr/ADR-004-faithful-vllm-simulator.md` | Rationale for zero-cost faithful vLLM simulator for deterministic CI & local verification |
| `docs/adr/ADR-005-gcp-l4-k3s-gitops.md` | Rationale for ephemeral GCP L4 Terraform + Ansible + K3s + Kustomize + ArgoCD |
| `router/go.mod`, `router/Dockerfile` | Go module definition and multi-stage static distroless container build |
| `router/internal/config/config.go` (+ `_test.go`) | YAML + env configuration loading, defaults, and strict validation |
| `router/internal/discovery/provider.go`, `static.go`, `k8s.go` (+ tests) | Backend `Endpoint` discovery via Static list and K8s `EndpointSlice` SharedInformer |
| `router/internal/metrics/parser.go`, `scraper.go` (+ tests) | Prometheus exposition parser and per-replica background `/metrics` scraper with staleness tracking |
| `router/internal/prefix/chunker.go`, `tracker.go` (+ tests) | Prompt canonicalization, 64-byte FNV-1a block chunking, prefix trie + per-replica dynamic-capacity LRU |
| `router/internal/scheduler/scheduler.go` (+ tests) | `round-robin`, `least-queue`, and `prefix-kv-aware` composite scoring with anti-thrashing & local in-flight tracking |
| `router/internal/telemetry/telemetry.go` (+ tests) | Router Prometheus metrics registry + OpenTelemetry tracer/span lifecycle |
| `router/internal/proxy/breaker.go`, `handler.go` (+ tests) | Per-replica circuit breaker, zero-copy SSE streaming proxy, TTFT/TPOT observation, pre-byte retry, `/healthz` & `/readyz` |
| `router/cmd/infergrid-router/main.go` | Binary wiring, signal handling, and graceful stream draining |
| `docs/components/router.md` | Complete router internals, configuration reference, and design rationale |
| `simulator/pyproject.toml`, `simulator/Dockerfile` | Python package config (`uv`) and slim runtime image |
| `simulator/src/infergrid_sim/config.py`, `kv_cache.py`, `metrics.py`, `engine.py`, `app.py` | Bounded KV-cache block table, LRU prefix cache, prefill/decode/preemption engine, FastAPI OpenAI SSE + `/metrics` |
| `simulator/tests/test_kv_cache.py`, `simulator/tests/test_app.py` | Unit and HTTP/SSE tests for prefix hits, eviction, preemption, and `vllm:*` metrics |
| `docs/components/simulator.md` | Simulator physics model, calibration parameters, and fidelity boundaries |
| `benchmark/pyproject.toml` | Python benchmark package config (`uv`) |
| `benchmark/src/infergrid_bench/stats.py`, `workloads.py`, `runner.py`, `plots.py`, `cli.py` | TTFT/TPOT/goodput math, shared-prefix/concurrency/burst drivers, async SSE client, Matplotlib Pareto/CDF plots, CLI |
| `benchmark/tests/test_stats.py`, `benchmark/tests/test_workloads.py` | Unit tests for percentile/goodput math and deterministic shared-prefix workload generation |
| `docs/components/benchmark.md` | Benchmark methodology, SLO definitions, and how to interpret Pareto plots |
| `scripts/run-local-benchmark.sh`, `Makefile` | Local multi-replica simulator + router runner and unified developer targets |

---

### Task 1: Foundational Architecture Guide & Architecture Decision Records (ADRs)

**Files:**
- Create: `docs/architecture.md`
- Create: `docs/adr/ADR-001-go-router-python-bench-sim.md`
- Create: `docs/adr/ADR-002-radix-lru-kv-scoring.md`
- Create: `docs/adr/ADR-003-keda-kv-queue-autoscaling.md`
- Create: `docs/adr/ADR-004-faithful-vllm-simulator.md`
- Create: `docs/adr/ADR-005-gcp-l4-k3s-gitops.md`

- [ ] **Step 1: Write `docs/architecture.md` and the five ADRs**

Write clear, deeply reasoned engineering documentation explaining:
- `docs/architecture.md`: Complete data-plane, control-plane, observability, and provisioning flow; exact scoring equation and why each term exists; failure modes (stale metrics, replica OOM, mid-stream failure, herding within scrape intervals) and how InferGrid mitigates each.
- `ADR-001`: Why Go for the inference router (sub-ms GC/goroutine SSE streaming, static distroless image, native `client-go` informers) vs. Python (GIL/memory overhead for high-concurrency proxy) while keeping Python for simulator/benchmarking (scientific plotting, rapid ML ecosystem integration).
- `ADR-002`: Why compressed prefix trie + per-replica dynamic-capacity LRU + composite KV-cache scoring beats pure round-robin (destroys prefix cache locality across $N$ replicas -> $1/N$ hit rate), pure consistent hashing (causes severe KV hotspot/OOM on popular prefixes), and pure least-queue (ignores prefill compute savings).
- `ADR-003`: Why KEDA scaling on `vllm:num_requests_waiting` and `vllm:gpu_cache_usage_perc` with a 180s scale-down stabilization window beats Kubernetes CPU/memory HPA (GPU-bound vLLM pods sit at low CPU while completely saturating VRAM KV blocks, and aggressive scale-down wastes 30–90s model-weight cold starts).
- `ADR-004`: Why building a faithful vLLM simulator with exact `vllm:*` metric schemas and block-level LRU prefix physics enables deterministic CI and zero-cost local E2E testing before spending cloud GPU credits.
- `ADR-005`: Why ephemeral Terraform GCP L4 VMs + Ansible (Linux/NVIDIA/DCGM/K3s) + Kustomize + ArgoCD beats clicking in GKE console (demonstrates bare-metal Linux/driver/containerd/DCGM fundamentals directly relevant to GPU cluster engineering while keeping cloud spend under \$10).

- [ ] **Step 2: Verify markdown links and check for placeholders**

Run:
```bash
cd /home/archer/.gemini/antigravity/scratch/infergrid
grep -rnE "TODO|TBD|FIXME" docs/ || echo "No placeholders found"
ls -la docs/ docs/adr/
```
Expected: `No placeholders found`, all 6 markdown files present and non-empty.

- [ ] **Step 3: Commit & push**

```bash
git add docs/architecture.md docs/adr/
git commit -m "docs(adr): add architecture guide and ADR-001 through ADR-005"
git push origin main
```

---

### Task 2: Initialize Go Router Module & Typed Configuration (`router/internal/config`)

**Files:**
- Create: `router/go.mod`
- Create: `router/internal/config/config.go`
- Create: `router/internal/config/config_test.go`

- [ ] **Step 1: Initialize `router/go.mod` and fetch core dependencies**

Run:
```bash
mkdir -p /home/archer/.gemini/antigravity/scratch/infergrid/router
cd /home/archer/.gemini/antigravity/scratch/infergrid/router
go mod init github.com/Archer-SN/infergrid/router
go mod edit -go=1.24
```

- [ ] **Step 2: Write the failing test `router/internal/config/config_test.go`**

```go
package config

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestDefaultConfigIsValid(t *testing.T) {
	cfg := Default()
	cfg.Discovery.Mode = "static"
	cfg.Discovery.StaticEndpoints = []string{"http://127.0.0.1:8001"}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("expected valid default config, got error: %v", err)
	}
}

func TestLoadFromYAMLAndEnvOverrides(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "router.yaml")
	yamlContent := `
listen_addr: ":9090"
default_policy: "least-queue"
discovery:
  mode: "static"
  static_endpoints:
    - "http://127.0.0.1:8001"
    - "http://127.0.0.1:8002"
scrape:
  interval: 250ms
  timeout: 200ms
  stale_threshold: 4
scoring:
  prefix_weight: 1.2
  kv_weight: 0.7
  queue_weight: 0.4
  queue_norm: 12
  kv_saturation_threshold: 0.88
`
	if err := os.WriteFile(path, []byte(yamlContent), 0o600); err != nil {
		t.Fatalf("write temp yaml: %v", err)
	}

	t.Setenv("INFERGRID_DEFAULT_POLICY", "prefix-kv-aware")
	t.Setenv("INFERGRID_LISTEN_ADDR", ":8085")

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load returned error: %v", err)
	}
	if cfg.ListenAddr != ":8085" {
		t.Fatalf("expected env override :8085, got %q", cfg.ListenAddr)
	}
	if cfg.DefaultPolicy != "prefix-kv-aware" {
		t.Fatalf("expected env override prefix-kv-aware, got %q", cfg.DefaultPolicy)
	}
	if cfg.Scrape.Interval != 250*time.Millisecond {
		t.Fatalf("expected scrape interval 250ms, got %v", cfg.Scrape.Interval)
	}
	if len(cfg.Discovery.StaticEndpoints) != 2 {
		t.Fatalf("expected 2 static endpoints, got %d", len(cfg.Discovery.StaticEndpoints))
	}
}

func TestValidateRejectsInvalidConfigs(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Config)
	}{
		{
			name: "invalid policy",
			mutate: func(c *Config) {
				c.DefaultPolicy = "random-walk"
			},
		},
		{
			name: "static mode with no endpoints",
			mutate: func(c *Config) {
				c.Discovery.Mode = "static"
				c.Discovery.StaticEndpoints = nil
			},
		},
		{
			name: "k8s mode missing service name",
			mutate: func(c *Config) {
				c.Discovery.Mode = "k8s"
				c.Discovery.K8sNamespace = "infergrid"
				c.Discovery.K8sServiceName = ""
			},
		},
		{
			name: "invalid kv saturation threshold",
			mutate: func(c *Config) {
				c.Scoring.KVSaturationThreshold = 1.5
			},
		},
		{
			name: "scrape timeout exceeds interval",
			mutate: func(c *Config) {
				c.Scrape.Interval = 200 * time.Millisecond
				c.Scrape.Timeout = 500 * time.Millisecond
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Default()
			cfg.Discovery.Mode = "static"
			cfg.Discovery.StaticEndpoints = []string{"http://127.0.0.1:8001"}
			tc.mutate(&cfg)
			if err := cfg.Validate(); err == nil {
				t.Fatalf("expected validation error for %s, got nil", tc.name)
			}
		})
	}
}
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cd /home/archer/.gemini/antigravity/scratch/infergrid/router && go test ./internal/config/...`
Expected: FAIL (`undefined: Default`, `undefined: Load`, `undefined: Config`).

- [ ] **Step 4: Implement `router/internal/config/config.go`**

```go
package config

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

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

type DiscoveryConfig struct {
	Mode            string   `yaml:"mode"` // "static" or "k8s"
	StaticEndpoints []string `yaml:"static_endpoints"`
	K8sNamespace    string   `yaml:"k8s_namespace"`
	K8sServiceName  string   `yaml:"k8s_service_name"`
	K8sTargetPort   int      `yaml:"k8s_target_port"`
}

type ScrapeConfig struct {
	Interval       time.Duration `yaml:"interval"`
	Timeout        time.Duration `yaml:"timeout"`
	StaleThreshold int           `yaml:"stale_threshold"`
}

type PrefixConfig struct {
	BlockSizeBytes            int     `yaml:"block_size_bytes"`
	MaxPrefixBytes            int     `yaml:"max_prefix_bytes"`
	MaxBlocksPerReplica       int     `yaml:"max_blocks_per_replica"`
	EvictionPressureThreshold float64 `yaml:"eviction_pressure_threshold"`
}

type ScoringConfig struct {
	PrefixWeight          float64 `yaml:"prefix_weight"`
	KVWeight              float64 `yaml:"kv_weight"`
	QueueWeight           float64 `yaml:"queue_weight"`
	QueueNorm             float64 `yaml:"queue_norm"`
	KVSaturationThreshold float64 `yaml:"kv_saturation_threshold"`
	SaturationPenalty     float64 `yaml:"saturation_penalty"`
	StalePenalty          float64 `yaml:"stale_penalty"`
}

type ProxyConfig struct {
	ResponseHeaderTimeout   time.Duration `yaml:"response_header_timeout"`
	DialTimeout             time.Duration `yaml:"dial_timeout"`
	CircuitFailureThreshold int           `yaml:"circuit_failure_threshold"`
	CircuitBaseBackoff      time.Duration `yaml:"circuit_base_backoff"`
	CircuitMaxBackoff       time.Duration `yaml:"circuit_max_backoff"`
	MaxBodyBytes            int64         `yaml:"max_body_bytes"`
}

type TelemetryConfig struct {
	ServiceName  string `yaml:"service_name"`
	OTLPEndpoint string `yaml:"otlp_endpoint"`
	OTLPInsecure bool   `yaml:"otlp_insecure"`
}

// Default returns production-sane defaults matching the design spec.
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

// Load reads defaults, overlays an optional YAML config file, overlays INFERGRID_* env vars,
// and validates the final Config.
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
	applyEnv(&cfg)
	if err := cfg.Validate(); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

func applyEnv(cfg *Config) {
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
	if v := os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT"); v != "" {
		cfg.Telemetry.OTLPEndpoint = v
	}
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

// Validate verifies all invariants so misconfigurations fail fast at startup.
func (c Config) Validate() error {
	if c.ListenAddr == "" {
		return errors.New("listen_addr must not be empty")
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
	if c.Prefix.EvictionPressureThreshold <= 0 || c.Prefix.EvictionPressureThreshold >= 1 {
		return errors.New("prefix.eviction_pressure_threshold must be in (0, 1)")
	}
	if c.Scoring.QueueNorm <= 0 {
		return errors.New("scoring.queue_norm must be > 0")
	}
	if c.Scoring.KVSaturationThreshold <= 0 || c.Scoring.KVSaturationThreshold >= 1 {
		return errors.New("scoring.kv_saturation_threshold must be in (0, 1)")
	}
	if c.Proxy.CircuitFailureThreshold < 1 {
		return errors.New("proxy.circuit_failure_threshold must be >= 1")
	}
	return nil
}
```

- [ ] **Step 5: Install `gopkg.in/yaml.v3` and run tests with race detector**

Run:
```bash
cd /home/archer/.gemini/antigravity/scratch/infergrid/router
go get gopkg.in/yaml.v3
go test -race -v ./internal/config/...
```
Expected: `PASS` for all 3 test functions.

- [ ] **Step 6: Commit & push**

```bash
git add router/go.mod router/go.sum router/internal/config/
git commit -m "feat(router): initialize Go module and add validated config loader"
git push origin main
```

---

### Task 3: Backend Discovery (`router/internal/discovery` — Static + K8s EndpointSlice)

**Files:**
- Create: `router/internal/discovery/provider.go`
- Create: `router/internal/discovery/static.go`
- Create: `router/internal/discovery/k8s.go`
- Create: `router/internal/discovery/discovery_test.go`

- [ ] **Step 1: Write the failing test `router/internal/discovery/discovery_test.go`**

```go
package discovery

import (
	"context"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	discoveryv1 "k8s.io/api/discovery/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"
)

func TestStaticProviderEmitsSortedEndpoints(t *testing.T) {
	p, err := NewStaticProvider([]string{"http://127.0.0.1:8002/", "http://127.0.0.1:8001"})
	if err != nil {
		t.Fatalf("NewStaticProvider: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	go func() { _ = p.Run(ctx) }()

	select {
	case eps := <-p.Subscribe():
		if len(eps) != 2 {
			t.Fatalf("expected 2 endpoints, got %d", len(eps))
		}
		if eps[0].Address != "http://127.0.0.1:8001" || eps[1].Address != "http://127.0.0.1:8002" {
			t.Fatalf("unexpected sorted addresses: %+v", eps)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for initial static snapshot")
	}
}

func TestEndpointSliceProviderFiltersReadyAndReactsToUpdates(t *testing.T) {
	ready := true
	notReady := false
	port := int32(8000)

	initialSlice := &discoveryv1.EndpointSlice{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "vllm-headless-abc",
			Namespace: "infergrid",
			Labels: map[string]string{
				discoveryv1.LabelServiceName: "vllm-headless",
			},
		},
		AddressType: discoveryv1.AddressTypeIPv4,
		Ports:       []discoveryv1.EndpointPort{{Port: &port}},
		Endpoints: []discoveryv1.Endpoint{
			{
				Addresses:  []string{"10.244.0.10"},
				Conditions: discoveryv1.EndpointConditions{Ready: &ready},
				TargetRef:  &corev1.ObjectReference{Name: "vllm-0"},
			},
			{
				Addresses:  []string{"10.244.0.11"},
				Conditions: discoveryv1.EndpointConditions{Ready: &notReady},
				TargetRef:  &corev1.ObjectReference{Name: "vllm-1"},
			},
		},
	}

	client := fake.NewSimpleClientset(initialSlice)
	provider := NewEndpointSliceProvider(client, "infergrid", "vllm-headless", 8000)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	sub := provider.Subscribe()
	go func() { _ = provider.Run(ctx) }()

	waitForCount := func(want int) []Endpoint {
		t.Helper()
		deadline := time.After(3 * time.Second)
		for {
			select {
			case eps := <-sub:
				if len(eps) == want {
					return eps
				}
			case <-deadline:
				t.Fatalf("timed out waiting for %d ready endpoints; current=%+v", want, provider.Endpoints())
			}
		}
	}

	eps := waitForCount(1)
	if eps[0].ID != "vllm-0" || eps[0].Address != "http://10.244.0.10:8000" {
		t.Fatalf("unexpected initial endpoint: %+v", eps[0])
	}

	// Mark vllm-1 ready and verify live update.
	updated := initialSlice.DeepCopy()
	updated.Endpoints[1].Conditions.Ready = &ready
	if _, err := client.DiscoveryV1().EndpointSlices("infergrid").Update(ctx, updated, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("update EndpointSlice: %v", err)
	}

	eps = waitForCount(2)
	if eps[0].ID != "vllm-0" || eps[1].ID != "vllm-1" {
		t.Fatalf("unexpected updated endpoints: %+v", eps)
	}
}
```

- [ ] **Step 2: Implement `provider.go`, `static.go`, and `k8s.go`**

`router/internal/discovery/provider.go`:
```go
package discovery

import "context"

// Endpoint represents one addressable vLLM replica.
type Endpoint struct {
	ID      string
	Address string
}

// Provider discovers ready backend replicas and notifies subscribers on topology changes.
type Provider interface {
	Run(ctx context.Context) error
	Endpoints() []Endpoint
	Subscribe() <-chan []Endpoint
}
```

`router/internal/discovery/static.go`:
```go
package discovery

import (
	"context"
	"fmt"
	"net/url"
	"sort"
	"strings"
	"sync"
)

type StaticProvider struct {
	mu        sync.RWMutex
	endpoints []Endpoint
	updates   chan []Endpoint
}

func NewStaticProvider(rawURLs []string) (*StaticProvider, error) {
	if len(rawURLs) == 0 {
		return nil, fmt.Errorf("at least one static endpoint is required")
	}
	eps := make([]Endpoint, 0, len(rawURLs))
	seen := make(map[string]struct{}, len(rawURLs))
	for _, raw := range rawURLs {
		trimmed := strings.TrimRight(strings.TrimSpace(raw), "/")
		parsed, err := url.Parse(trimmed)
		if err != nil || parsed.Scheme == "" || parsed.Host == "" {
			return nil, fmt.Errorf("invalid endpoint URL %q", raw)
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
	sort.Slice(eps, func(i, j int) bool { return eps[i].ID < eps[j].ID })
	return &StaticProvider{
		endpoints: eps,
		updates:   make(chan []Endpoint, 1),
	}, nil
}

func (p *StaticProvider) Run(ctx context.Context) error {
	p.updates <- p.Endpoints()
	<-ctx.Done()
	return nil
}

func (p *StaticProvider) Endpoints() []Endpoint {
	p.mu.RLock()
	defer p.mu.RUnlock()
	out := make([]Endpoint, len(p.endpoints))
	copy(out, p.endpoints)
	return out
}

func (p *StaticProvider) Subscribe() <-chan []Endpoint {
	return p.updates
}
```

`router/internal/discovery/k8s.go`:
```go
package discovery

import (
	"context"
	"fmt"
	"net"
	"sort"
	"strconv"
	"sync"
	"time"

	discoveryv1 "k8s.io/api/discovery/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/tools/clientcmd"
)

// EndpointSliceProvider watches Kubernetes EndpointSlices for a headless vLLM Service.
type EndpointSliceProvider struct {
	client      kubernetes.Interface
	namespace   string
	serviceName string
	defaultPort int

	mu        sync.RWMutex
	slices    map[string]*discoveryv1.EndpointSlice
	endpoints []Endpoint
	updates   chan []Endpoint
}

func NewInClusterOrKubeconfigClient() (kubernetes.Interface, error) {
	cfg, err := rest.InClusterConfig()
	if err != nil {
		loadingRules := clientcmd.NewDefaultClientConfigLoadingRules()
		cfg, err = clientcmd.NewNonInteractiveDeferredLoadingClientConfig(loadingRules, &clientcmd.ConfigOverrides{}).ClientConfig()
		if err != nil {
			return nil, fmt.Errorf("build kubernetes client config: %w", err)
		}
	}
	return kubernetes.NewForConfig(cfg)
}

func NewEndpointSliceProvider(client kubernetes.Interface, namespace, serviceName string, defaultPort int) *EndpointSliceProvider {
	return &EndpointSliceProvider{
		client:      client,
		namespace:   namespace,
		serviceName: serviceName,
		defaultPort: defaultPort,
		slices:      make(map[string]*discoveryv1.EndpointSlice),
		updates:     make(chan []Endpoint, 1),
	}
}

func (p *EndpointSliceProvider) Run(ctx context.Context) error {
	selector := labels.SelectorFromSet(labels.Set{
		discoveryv1.LabelServiceName: p.serviceName,
	}).String()

	factory := informers.NewSharedInformerFactoryWithOptions(
		p.client,
		30*time.Second,
		informers.WithNamespace(p.namespace),
		informers.WithTweakListOptions(func(opts *metav1.ListOptions) {
			opts.LabelSelector = selector
		}),
	)

	informer := factory.Discovery().V1().EndpointSlices().Informer()
	_, err := informer.AddEventHandler(cache.ResourceEventHandlerFuncs{
		AddFunc:    func(obj any) { p.upsertSlice(obj) },
		UpdateFunc: func(_, newObj any) { p.upsertSlice(newObj) },
		DeleteFunc: func(obj any) { p.deleteSlice(obj) },
	})
	if err != nil {
		return fmt.Errorf("register EndpointSlice handler: %w", err)
	}

	factory.Start(ctx.Done())
	if !cache.WaitForCacheSync(ctx.Done(), informer.HasSynced) {
		return fmt.Errorf("EndpointSlice informer cache failed to sync")
	}
	<-ctx.Done()
	return nil
}

func (p *EndpointSliceProvider) Endpoints() []Endpoint {
	p.mu.RLock()
	defer p.mu.RUnlock()
	out := make([]Endpoint, len(p.endpoints))
	copy(out, p.endpoints)
	return out
}

func (p *EndpointSliceProvider) Subscribe() <-chan []Endpoint {
	return p.updates
}

func (p *EndpointSliceProvider) upsertSlice(obj any) {
	slice, ok := obj.(*discoveryv1.EndpointSlice)
	if !ok {
		return
	}
	p.mu.Lock()
	p.slices[slice.Name] = slice.DeepCopy()
	snapshot := p.rebuildLocked()
	p.mu.Unlock()
	p.notify(snapshot)
}

func (p *EndpointSliceProvider) deleteSlice(obj any) {
	var slice *discoveryv1.EndpointSlice
	switch v := obj.(type) {
	case *discoveryv1.EndpointSlice:
		slice = v
	case cache.DeletedFinalStateUnknown:
		slice, _ = v.Obj.(*discoveryv1.EndpointSlice)
	}
	if slice == nil {
		return
	}
	p.mu.Lock()
	delete(p.slices, slice.Name)
	snapshot := p.rebuildLocked()
	p.mu.Unlock()
	p.notify(snapshot)
}

func (p *EndpointSliceProvider) rebuildLocked() []Endpoint {
	byID := make(map[string]Endpoint)
	for _, slice := range p.slices {
		port := p.defaultPort
		if len(slice.Ports) > 0 && slice.Ports[0].Port != nil && *slice.Ports[0].Port > 0 {
			port = int(*slice.Ports[0].Port)
		}
		for _, ep := range slice.Endpoints {
			if !isEndpointReady(ep.Conditions) || len(ep.Addresses) == 0 {
				continue
			}
			hostPort := net.JoinHostPort(ep.Addresses[0], strconv.Itoa(port))
			id := hostPort
			if ep.TargetRef != nil && ep.TargetRef.Name != "" {
				id = ep.TargetRef.Name
			}
			byID[id] = Endpoint{
				ID:      id,
				Address: "http://" + hostPort,
			}
		}
	}
	out := make([]Endpoint, 0, len(byID))
	for _, ep := range byID {
		out = append(out, ep)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	p.endpoints = out
	cp := make([]Endpoint, len(out))
	copy(cp, out)
	return cp
}

func isEndpointReady(cond discoveryv1.EndpointConditions) bool {
	if cond.Ready != nil && !*cond.Ready {
		return false
	}
	if cond.Serving != nil && !*cond.Serving {
		return false
	}
	if cond.Terminating != nil && *cond.Terminating {
		return false
	}
	return true
}

func (p *EndpointSliceProvider) notify(snapshot []Endpoint) {
	// Coalesce pending snapshot so slow consumers always get the latest topology.
	select {
	case <-p.updates:
	default:
	}
	p.updates <- snapshot
}
```

- [ ] **Step 3: Fetch `k8s.io/client-go` & run tests with `-race`**

Run:
```bash
cd /home/archer/.gemini/antigravity/scratch/infergrid/router
go get k8s.io/api@v0.32.3 k8s.io/apimachinery@v0.32.3 k8s.io/client-go@v0.32.3
go test -race -v ./internal/discovery/...
```
Expected: `PASS` for both Static and EndpointSlice tests.

- [ ] **Step 4: Commit & push**

```bash
git add router/go.mod router/go.sum router/internal/discovery/
git commit -m "feat(router): add static and Kubernetes EndpointSlice backend discovery"
git push origin main
```

---

### Task 4: Live vLLM Prometheus Metrics Scraper (`router/internal/metrics`)

**Files:**
- Create: `router/internal/metrics/parser.go`
- Create: `router/internal/metrics/scraper.go`
- Create: `router/internal/metrics/scraper_test.go`

- [ ] **Step 1: Write failing test `router/internal/metrics/scraper_test.go`**

Tests:
1. `TestParseVLLMMetrics` parses real vLLM v0.6+/v0.8+ exposition text (`vllm:gpu_cache_usage_perc`, `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total`) AND legacy `vllm:kv_cache_usage_perc` alias.
2. `TestScraperUpdatesAndMarksStale` starts an `httptest.Server` returning `/metrics`, verifies `Store.Get(id)` gets live values, then returns `500` and verifies `Stale` flips to `true` after `StaleThreshold` consecutive failures, and triggers the optional `onUpdate` callback (which feeds dynamic LRU eviction in the prefix tracker!).

- [ ] **Step 2: Implement `parser.go` and `scraper.go`**

`router/internal/metrics/parser.go`:
```go
package metrics

import (
	"fmt"
	"io"

	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"
)

// ReplicaMetrics holds the latest vLLM engine telemetry scraped from one replica.
type ReplicaMetrics struct {
	KVCacheUsage       float64 // [0.0, 1.0]
	RequestsRunning    float64
	RequestsWaiting    float64
	PrefixCacheHits    float64
	PrefixCacheQueries float64
}

// ParseVLLMMetrics decodes Prometheus text exposition from a vLLM /metrics endpoint.
func ParseVLLMMetrics(r io.Reader) (ReplicaMetrics, error) {
	parser := expfmt.NewTextParser(model.UTF8Validation)
	families, err := parser.TextToMetricFamilies(r)
	if err != nil {
		return ReplicaMetrics{}, fmt.Errorf("decode prometheus exposition: %w", err)
	}

	var out ReplicaMetrics
	if v, ok := firstMetricValue(families, "vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc"); ok {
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
```
*(Include `firstMetricValue`, `sumMetricValues`, `extractValue`, and `clamp01` helpers cleanly in `parser.go`.)*

`router/internal/metrics/scraper.go`:
- Defines `Snapshot` (`ReplicaMetrics`, `LastSuccess time.Time`, `ConsecutiveFailures int`, `Stale bool`, `HasData bool`).
- Defines `Store` interface (`Get(replicaID string) (Snapshot, bool)`).
- Defines `Scraper` managing one goroutine per discovered endpoint via `SetEndpoints(endpoints []discovery.Endpoint)`: spawns new goroutines for added endpoints, cancels goroutines and deletes snapshots for removed endpoints, scrapes `GET <addr>/metrics` on a ticker, and invokes an optional `OnUpdate(replicaID string, snap Snapshot)` hook.

- [ ] **Step 3: Fetch `github.com/prometheus/common` and run `go test -race -v ./internal/metrics/...`**

Run:
```bash
cd /home/archer/.gemini/antigravity/scratch/infergrid/router
go get github.com/prometheus/common
go test -race -v ./internal/metrics/...
```
Expected: `PASS`.

- [ ] **Step 4: Commit & push**

```bash
git add router/go.mod router/go.sum router/internal/metrics/
git commit -m "feat(router): add Prometheus vLLM metrics parser and per-replica scraper"
git push origin main
```

---

### Task 5: Compressed Prefix Trie & Dynamic-Capacity Per-Replica LRU Tracker (`router/internal/prefix`)

**Files:**
- Create: `router/internal/prefix/chunker.go`
- Create: `router/internal/prefix/tracker.go`
- Create: `router/internal/prefix/tracker_test.go`

- [ ] **Step 1: Write failing tests in `router/internal/prefix/tracker_test.go`**

Tests:
1. `TestExtractAndChunkChatCompletions`: Extracts canonicalized messages from `/v1/chat/completions` JSON and `/v1/completions` JSON, produces identical leading block hashes for requests sharing a long system prompt + different final user message, and caps input at `maxPrefixBytes`.
2. `TestTrackerLongestPrefixMatchRatio`: Records prefix blocks `[A, B, C, D]` on `replica-1` and `[A, B]` on `replica-2`; querying `[A, B, C, D]` returns `1.0` for `replica-1`, `0.5` for `replica-2`, and `0.0` for `replica-3`.
3. `TestTrackerLRUEvictionAtCapacity`: With `maxBlocksPerReplica = 4`, inserting 6 blocks on `replica-1` evicts the oldest 2 from both LRU and the trie (confirming pruned dead trie branches don't leak memory!).
4. `TestTrackerDynamicPressureEviction`: Calling `ApplyKVPressure("replica-1", 0.95)` when `evictionPressureThreshold = 0.85` proactively evicts oldest cached blocks from `replica-1`, lowering match ratio for cold prefixes while preserving recently accessed prefixes.
5. `TestTrackerRemoveReplicaPurgesTrie`: Calling `RemoveReplica("replica-1")` zeroes out all match ratios for `replica-1` without affecting `replica-2`.
6. `TestTrackerConcurrentSafety`: Concurrent goroutines calling `Record`, `MatchRatios`, `ApplyKVPressure`, and `RemoveReplica` pass cleanly under `go test -race`.

- [ ] **Step 2: Implement `chunker.go` and `tracker.go`**

- `chunker.go`: Parses OpenAI request JSON minimally (`model`, `messages` with `role` + string or content-parts array, or `prompt`), builds canonical byte buffer capped at `maxPrefixBytes`, slices into fixed `blockSizeBytes` (default 64) chunks, and computes chained FNV-1a 64-bit hashes (`h(i) = fnv64a(h(i-1) || block_i)`) so each block hash uniquely identifies the entire prefix up to block $i$ — matching vLLM's Automatic Prefix Caching block-hash semantics!
- `tracker.go`: Implements `Tracker`:
  - `trieNode`: `children map[uint64]*trieNode`, `parent *trieNode`, `key uint64`, `replicas map[string]struct{}`
  - `replicaLRU`: doubly linked list (`container/list`) of `*trieNode` entries per replica + `nodes map[*trieNode]*list.Element` for $O(1)$ touch/evict.
  - Methods: `Record(replicaID string, blocks []uint64)`, `MatchRatios(blocks []uint64, candidates []string) map[string]float64`, `ApplyKVPressure(replicaID string, kvUsage float64)`, `RemoveReplica(replicaID string)`, `CachedBlocks(replicaID string) int`.
  - Prunes empty leaf nodes upward on eviction/removal so trie memory stays strictly bounded by $O(\text{replicas} \times \text{maxBlocksPerReplica})$.

- [ ] **Step 3: Run `go test -race -v ./internal/prefix/...`**

Expected: `PASS` across all 6 test functions with zero race conditions.

- [ ] **Step 4: Commit & push**

```bash
git add router/internal/prefix/
git commit -m "feat(router): add chained-hash prefix trie and dynamic-pressure LRU KV tracker"
git push origin main
```

---

### Task 6: Pluggable Multi-Policy Scheduler (`router/internal/scheduler`)

**Files:**
- Create: `router/internal/scheduler/scheduler.go`
- Create: `router/internal/scheduler/scheduler_test.go`

- [ ] **Step 1: Write failing tests in `router/internal/scheduler/scheduler_test.go`**

Tests:
1. `TestRoundRobinCyclesEvenly`: Cycles cleanly across healthy candidates and skips ejected/unhealthy ones.
2. `TestLeastQueueIncludesLocalInFlight`: When scraped metrics are identical (`running=0, waiting=0`), calling `Acquire` once causes the next call to pick the other replica immediately (anti-herding!).
3. `TestPrefixKVAwarePrefersWarmPrefix`: With 2 replicas at similar KV/queue load, picks the replica with `prefix_match_ratio = 0.85` over `0.0`.
4. `TestPrefixKVAwareShedsSaturatedReplica`: Even when `replica-1` has `prefix_match_ratio = 1.0`, if `replica-1` has `kv_cache_usage = 0.98` (> saturation threshold `0.90`) and `replica-2` has `kv_cache_usage = 0.20`, the quadratic saturation penalty routes the request to `replica-2` to avoid KV thrashing/preemptions.
5. `TestPrefixKVAwarePenalizesStaleMetrics`: Prefers a fresh replica over a stale one.
6. `TestSelectReturnsErrNoHealthyBackends`: Returns sentinel `ErrNoHealthyBackends` when candidate list is empty.

- [ ] **Step 2: Implement `router/internal/scheduler/scheduler.go`**

Defines:
- `Decision` struct: `Endpoint discovery.Endpoint`, `Policy string`, `Score float64`, `PredictedPrefixRatio float64`, `Release func()` (decrements local in-flight counter once, idempotently via `sync.Once`).
- `Scheduler` struct taking `config.ScoringConfig`, `metrics.Store`, `*prefix.Tracker`.
- `Select(policy string, candidates []discovery.Endpoint, prefixBlocks []uint64) (Decision, error)` implementing `round-robin`, `least-queue`, and `prefix-kv-aware` with atomic per-replica `inFlight` map and deterministic low-inflight tie-breaking.

- [ ] **Step 3: Run `go test -race -v ./internal/scheduler/...`**

Expected: `PASS`.

- [ ] **Step 4: Commit & push**

```bash
git add router/internal/scheduler/
git commit -m "feat(router): add multi-policy scheduler with KV saturation shedding and anti-herding"
git push origin main
```

---

### Task 7: Prometheus Telemetry & OpenTelemetry Tracing (`router/internal/telemetry`)

**Files:**
- Create: `router/internal/telemetry/telemetry.go`
- Create: `router/internal/telemetry/telemetry_test.go`

- [ ] **Step 1: Write failing test `router/internal/telemetry/telemetry_test.go`**

Tests:
1. `TestNewTelemetryRegistersAllMetrics`: Creates isolated `prometheus.NewRegistry()`, records routing decision, prefix ratio, TTFT, E2E latency, inflight gauge, and circuit breaker state, then scrapes via `promhttp.HandlerFor` and asserts every `infergrid_router_*` metric name appears.
2. `TestInitTracerNoOpWhenEndpointEmpty`: Initializes OTel tracer with empty `OTLPEndpoint`, starts/ends a span, and calls `Shutdown` cleanly without network calls.

- [ ] **Step 2: Implement `router/internal/telemetry/telemetry.go`**

Registers all router Prometheus metrics on a dedicated `*prometheus.Registry` (clean test isolation + zero global registry pollution), exposes `MetricsHandler() http.Handler`, and initializes an OTel `TracerProvider` (using `otlptracegrpc` when `OTLPEndpoint != ""` and no-op tracer otherwise) with clean `Shutdown(ctx)`.

- [ ] **Step 3: Fetch Prometheus & OTel Go deps and run `go test -race -v ./internal/telemetry/...`**

Run:
```bash
cd /home/archer/.gemini/antigravity/scratch/infergrid/router
go get github.com/prometheus/client_golang go.opentelemetry.io/otel go.opentelemetry.io/otel/sdk go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracegrpc
go test -race -v ./internal/telemetry/...
```
Expected: `PASS`.

- [ ] **Step 4: Commit & push**

```bash
git add router/go.mod router/go.sum router/internal/telemetry/
git commit -m "feat(router): add Prometheus metrics registry and OpenTelemetry tracing"
git push origin main
```

---

### Task 8: Streaming SSE Reverse Proxy, Circuit Breaker & Router Main Binary (`router/internal/proxy`, `router/cmd/infergrid-router`)

**Files:**
- Create: `router/internal/proxy/breaker.go`
- Create: `router/internal/proxy/handler.go`
- Create: `router/internal/proxy/proxy_test.go`
- Create: `router/cmd/infergrid-router/main.go`
- Create: `router/Dockerfile`
- Create: `docs/components/router.md`

- [ ] **Step 1: Write failing tests in `router/internal/proxy/proxy_test.go`**

Tests:
1. `TestCircuitBreakerTransitionsClosedOpenHalfOpen`: Verifies 3 consecutive failures open the breaker, requests are rejected while open, backoff expiry transitions to half-open allowing 1 probe, success closes it, probe failure re-opens with doubled backoff capped at `maxBackoff`.
2. `TestProxyStreamsSSEWithoutBufferingAndTracksTTFT`: Spins up a mock SSE backend emitting 3 chunks with 20ms pauses; asserts client receives chunks incrementally, receives `X-InferGrid-Replica` and `X-InferGrid-Policy` response headers, records TTFT in Prometheus, and updates the prefix tracker on completion.
3. `TestProxyRetriesPreFirstByteFailureOnNextReplica`: Backend 1 closes connection / returns 503 immediately; router retries once against Backend 2 and returns `200 OK` seamlessly.
4. `TestProxyRejectsInvalidPolicyHeader`: Request with `X-InferGrid-Policy: bogus` returns `400 Bad Request` with OpenAI-compatible JSON error body.
5. `TestHealthAndReadinessEndpoints`: `/healthz` returns `200`, `/readyz` returns `503` when 0 healthy backends exist and `200` when >=1 healthy backend exists.

- [ ] **Step 2: Implement `breaker.go`, `handler.go`, `main.go`, `router/Dockerfile`, and `docs/components/router.md`**

Key details:
- `handler.go` proxies `POST /v1/chat/completions`, `POST /v1/completions`, and `GET /v1/models`.
- Adds debug/observability response headers `X-InferGrid-Replica`, `X-InferGrid-Policy`, and `X-InferGrid-Prefix-Match` (making A/B/C verification trivially inspectable via `curl -i` and benchmark logs!).
- Streams response line-by-line for `text/event-stream`, flushing on every chunk (`http.Flusher`) and detecting first non-empty content delta for TTFT metric + OTel span event `first_token_received`.
- `main.go` wires config, discovery (`static` or `k8s`), metrics scraper (with `OnUpdate` hook calling `prefixTracker.ApplyKVPressure`), scheduler, telemetry, proxy server (`:8080`), metrics server (`:9090`), and graceful `SIGTERM`/`SIGINT` shutdown draining active streams.
- `router/Dockerfile`: Multi-stage `golang:1.24-bookworm` static build (`CGO_ENABLED=0`) -> `gcr.io/distroless/static-debian12:nonroot`.
- `docs/components/router.md`: Comprehensive explanation of every internal package, scoring weights, circuit breaker states, config schema, and trade-offs.

- [ ] **Step 3: Run full Go test suite with race detector & coverage + verify `go build`**

Run:
```bash
cd /home/archer/.gemini/antigravity/scratch/infergrid/router
go test -race -cover ./...
go build -o /tmp/infergrid-router ./cmd/infergrid-router && rm /tmp/infergrid-router
```
Expected: All packages `PASS`, zero data races, binary builds cleanly.

- [ ] **Step 4: Commit & push**

```bash
git add router/ docs/components/router.md
git commit -m "feat(router): add SSE reverse proxy, circuit breaker, entrypoint, and docs"
git push origin main
```

---

### Task 9: Faithful vLLM Simulator (`simulator/`)

**Files:**
- Create: `simulator/pyproject.toml`
- Create: `simulator/Dockerfile`
- Create: `simulator/src/infergrid_sim/__init__.py`
- Create: `simulator/src/infergrid_sim/config.py`
- Create: `simulator/src/infergrid_sim/kv_cache.py`
- Create: `simulator/src/infergrid_sim/metrics.py`
- Create: `simulator/src/infergrid_sim/engine.py`
- Create: `simulator/src/infergrid_sim/app.py`
- Create: `simulator/tests/test_kv_cache.py`
- Create: `simulator/tests/test_app.py`
- Create: `docs/components/simulator.md`

- [ ] **Step 1: Initialize Python package with `uv` and write failing unit tests (`test_kv_cache.py`, `test_app.py`)**

Test requirements:
1. `test_kv_cache.py`:
   - `test_prefix_cache_hit_on_repeated_prefix`: Second request with same 10-block prefix achieves `matched_blocks == 10`, reducing uncached tokens to only the suffix.
   - `test_lru_eviction_under_block_capacity`: When cached + active blocks exceed `total_kv_blocks`, oldest unused prefix blocks are evicted first.
   - `test_preemption_triggered_when_active_blocks_exceed_capacity`: When concurrent active requests exhaust all blocks with no evictable idle cache blocks, `allocate_active` raises `PreemptionRequired` so the engine increments `vllm:num_preemptions_total` and re-queues.
2. `test_app.py`:
   - `test_chat_completions_streaming_sse_and_prefix_speedup`: Two streaming requests sharing a long system prompt yield valid OpenAI SSE chunks (`data: {...}` + `data: [DONE]`), and the second request hits the prefix cache (`vllm:prefix_cache_hits_total > 0`) with measurably faster TTFT.
   - `test_metrics_endpoint_exposes_exact_vllm_names`: `GET /metrics` contains `vllm:gpu_cache_usage_perc`, `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:num_preemptions_total`, `vllm:prefix_cache_queries_total`, `vllm:prefix_cache_hits_total`, `vllm:time_to_first_token_seconds`, and `vllm:time_per_output_token_seconds`.
   - `test_chaos_error_injection`: Optional `SIM_INJECT_ERROR_RATE=1.0` returns HTTP 500 for circuit-breaker tests.

- [ ] **Step 2: Implement `simulator/src/infergrid_sim/` modules and `docs/components/simulator.md`**

- `kv_cache.py`: Exact block-level KV pool (`OrderedDict[int, int]` LRU of idle cached prefix block hashes + active block refcounts). Uses identical 64-byte chained FNV-1a block hashing (configurable `tokens_per_block=16`) so the simulator's prefix physics closely mirror real vLLM Automatic Prefix Caching.
- `engine.py`: Async request scheduler using `asyncio.Semaphore(max_num_seqs)`, waiting-queue counter, realistic prefill sleep (`base_overhead_ms + uncached_tokens * prefill_ms_per_token`), decode loop (`base_itl_ms * (1 + contention * running)`), and preemption handling when KV blocks are exhausted.
- `metrics.py`: Dedicated `CollectorRegistry` registering exact `vllm:*` metric names matching vLLM v0.6+/v0.8+.
- `app.py`: FastAPI endpoints (`POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /metrics`, `GET /health`).

- [ ] **Step 3: Run `uv run pytest -v` and `uv run ruff check`**

Run:
```bash
cd /home/archer/.gemini/antigravity/scratch/infergrid/simulator
uv sync --all-extras
uv run pytest -v
uv run ruff check src tests
```
Expected: All tests `PASS`, zero lint errors.

- [ ] **Step 4: Commit & push**

```bash
git add simulator/ docs/components/simulator.md
git commit -m "feat(simulator): add faithful vLLM simulator with KV-cache prefix physics and metrics"
git push origin main
```

---

### Task 10: Async Benchmarking, SLO Goodput & Pareto Plotting Suite (`benchmark/`)

**Files:**
- Create: `benchmark/pyproject.toml`
- Create: `benchmark/src/infergrid_bench/__init__.py`
- Create: `benchmark/src/infergrid_bench/stats.py`
- Create: `benchmark/src/infergrid_bench/workloads.py`
- Create: `benchmark/src/infergrid_bench/runner.py`
- Create: `benchmark/src/infergrid_bench/plots.py`
- Create: `benchmark/src/infergrid_bench/cli.py`
- Create: `benchmark/tests/test_stats.py`
- Create: `benchmark/tests/test_workloads.py`
- Create: `docs/components/benchmark.md`

- [ ] **Step 1: Write failing tests (`test_stats.py`, `test_workloads.py`)**

Test requirements:
1. `test_stats.py`:
   - `test_percentile_and_summary_metrics`: Verifies p50, p95, p99 TTFT, TPOT, E2E latency, total output tok/s, and error rate against known synthetic `RequestResult` records.
   - `test_slo_goodput_calculation`: Verifies only successful requests satisfying *both* `ttft_ms <= slo_ttft_ms` AND `tpot_ms <= slo_tpot_ms` count toward goodput percentage and goodput RPS.
2. `test_workloads.py`:
   - `test_shared_prefix_workload_determinism`: Seeded generator creates exact $M$ distinct shared system prompts of target byte/token size paired with unique user queries, and reports expected prefix-sharing ratio.
   - `test_poisson_interarrival_times`: Seeded exponential arrivals average close to `1/rps`.

- [ ] **Step 2: Implement `benchmark/src/infergrid_bench/` modules and `docs/components/benchmark.md`**

- `runner.py`: Async `httpx.AsyncClient` SSE client sending `X-InferGrid-Policy` header, measuring exact monotonic `ttft_ms` (time from request start to first non-empty SSE content delta), `tpot_ms` (`(e2e_ms - ttft_ms) / max(output_tokens - 1, 1)`), `e2e_ms`, `replica` (from `X-InferGrid-Replica`), and `predicted_prefix_ratio` (from `X-InferGrid-Prefix-Match`).
- `plots.py`: Clean Matplotlib (headless `Agg` backend) plots with crisp typography:
  1. `pareto_throughput_vs_p99_ttft.png`: Output tok/s vs. p99 TTFT (ms) across `round-robin`, `least-queue`, and `prefix-kv-aware` with horizontal SLO line.
  2. `ttft_cdf_comparison.png`: Empirical CDF of TTFT across policies.
  3. `goodput_comparison.png`: Grouped bar chart of SLO Goodput (%) across concurrency/RPS levels.
- `cli.py`: `infergrid-bench compare` subcommand that sweeps policies and concurrency/RPS levels, writes `raw.jsonl`, `summary.json`, `report.md`, and the 3 PNG charts into `--output-dir`.

- [ ] **Step 3: Run `uv run pytest -v` and `uv run ruff check`**

Run:
```bash
cd /home/archer/.gemini/antigravity/scratch/infergrid/benchmark
uv sync --all-extras
uv run pytest -v
uv run ruff check src tests
```
Expected: All tests `PASS`, zero lint errors.

- [ ] **Step 4: Commit & push**

```bash
git add benchmark/ docs/components/benchmark.md
git commit -m "feat(benchmark): add async load generator, SLO goodput stats, and Pareto plotter"
git push origin main
```

---

### Task 11: Local Multi-Replica End-to-End Verification & Captured Milestone 1 Results

**Files:**
- Create: `scripts/run-local-benchmark.sh`
- Create: `Makefile`
- Create: `results/local-sim/` (generated `summary.json`, `report.md`, and PNG plots)

- [ ] **Step 1: Write `scripts/run-local-benchmark.sh` and `Makefile`**

`scripts/run-local-benchmark.sh`:
- Boots 3 local `infergrid-simulator` instances (`:8001`, `:8002`, `:8003`) with realistic shared-prefix prefill/decode parameters and bounded KV-cache blocks (`SIM_TOTAL_KV_BLOCKS=128`, `SIM_PREFILL_MS_PER_TOKEN=0.35`, `SIM_BASE_ITL_MS=12`).
- Boots `infergrid-router` (`:8080`, metrics `:9090`) pointed at the 3 replicas (`scrape.interval=250ms`).
- Waits for `/readyz` to return `200`, runs `infergrid-bench compare` across `round-robin`, `least-queue`, and `prefix-kv-aware` on a shared-prefix workload (e.g., 12 tenants, ~1,200-token system prompts, concurrency sweep `[6, 12, 18]`), asserts `prefix-kv-aware` achieves meaningfully lower p99 TTFT and higher SLO goodput than `round-robin`, saves artifacts to `results/local-sim/`, and cleanly traps `EXIT` to shut down all processes.

`Makefile`: Unified targets (`test-go`, `test-py`, `test`, `lint`, `bench-local`, `build-images`).

- [ ] **Step 2: Run full Milestone 1 verification (`make test && make bench-local`)**

Run:
```bash
cd /home/archer/.gemini/antigravity/scratch/infergrid
make test
make bench-local
cat results/local-sim/report.md
```
Expected:
- Go tests pass with `-race`.
- Python simulator & benchmark pytest suites pass.
- Local 3-replica benchmark completes cleanly and `results/local-sim/report.md` shows clear p99 TTFT reduction and SLO goodput improvement for `prefix-kv-aware` vs. `round-robin` and `least-queue`.

- [ ] **Step 3: Commit & push**

```bash
git add Makefile scripts/run-local-benchmark.sh results/local-sim/
git commit -m "test(e2e): add local multi-replica benchmark runner and captured Milestone 1 results"
git push origin main
```

---

## Plan Self-Review Checklist
- **Spec coverage (Milestone 1):** Covers all Milestone 1 spec requirements — `docs/architecture.md` + 5 ADRs, Go router (`config`, `discovery` Static+K8s `EndpointSlice`, `metrics` Prometheus `expfmt` scraper, `prefix` chained-hash trie + dynamic-pressure LRU, `scheduler` 3 policies + quadratic KV saturation shedding + anti-herding, `proxy` SSE streaming + TTFT/TPOT + circuit breaker + pre-byte retry + `/healthz`/`/readyz`, `telemetry` Prometheus + OTel), Python faithful vLLM simulator, Python async benchmark & Pareto suite, and local E2E proof.
- **Placeholder scan:** Zero `TODO`/`TBD` placeholders.
- **Type consistency:** `discovery.Endpoint`, `discovery.Provider`, `metrics.ReplicaMetrics`, `metrics.Snapshot`, `metrics.Store`, `prefix.Tracker`, `scheduler.Decision`, `config.Policy*` constants are consistent across every task.
- **Next Plans (after Milestone 1 is verified):**
  - Milestone 2 Plan: `k8s/` (Kustomize base + `local-kind` & `gpu-prod` overlays + KEDA), `observability/` (Prometheus alerts, Grafana dashboards, OTel Collector + Jaeger), `scripts/kind-up.sh` & `scripts/e2e-kind.sh`.
  - Milestone 3 Plan: `terraform/gcp-gpu-cluster/`, `ansible/` (4 GPU/K3s roles + lint), `gitops/` (ArgoCD App-of-Apps), `.github/workflows/ci.yml`.
  - Milestone 4 Plan: `docs/runbooks/` (4 SRE runbooks), `scripts/chaos-drill.sh`, real GCP L4 deployment & benchmark capture, and final showcase `README.md`.
