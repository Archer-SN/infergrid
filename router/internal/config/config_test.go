package config

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"
)

func TestDefaultConfigValuesAndValidity(t *testing.T) {
	cfg := Default()

	if cfg.ListenAddr != ":8080" {
		t.Errorf("ListenAddr = %q, want %q", cfg.ListenAddr, ":8080")
	}
	if cfg.MetricsAddr != ":9090" {
		t.Errorf("MetricsAddr = %q, want %q", cfg.MetricsAddr, ":9090")
	}
	if cfg.DefaultPolicy != PolicyPrefixKVAware {
		t.Errorf("DefaultPolicy = %q, want %q", cfg.DefaultPolicy, PolicyPrefixKVAware)
	}
	if cfg.ShutdownTimeout != 30*time.Second {
		t.Errorf("ShutdownTimeout = %v, want 30s", cfg.ShutdownTimeout)
	}

	if cfg.Discovery.Mode != "static" ||
		cfg.Discovery.K8sNamespace != "infergrid" ||
		cfg.Discovery.K8sServiceName != "vllm-headless" ||
		cfg.Discovery.K8sTargetPort != 8000 {
		t.Errorf("unexpected Discovery defaults: %+v", cfg.Discovery)
	}

	if cfg.Scrape.Interval != 500*time.Millisecond ||
		cfg.Scrape.Timeout != 400*time.Millisecond ||
		cfg.Scrape.StaleThreshold != 3 {
		t.Errorf("unexpected Scrape defaults: %+v", cfg.Scrape)
	}

	if cfg.Prefix.BlockSizeBytes != 64 ||
		cfg.Prefix.MaxPrefixBytes != 65536 ||
		cfg.Prefix.MaxBlocksPerReplica != 4096 ||
		cfg.Prefix.EvictionPressureThreshold != 0.85 {
		t.Errorf("unexpected Prefix defaults: %+v", cfg.Prefix)
	}

	if cfg.Scoring.PrefixWeight != 1.0 ||
		cfg.Scoring.KVWeight != 0.65 ||
		cfg.Scoring.QueueWeight != 0.50 ||
		cfg.Scoring.QueueNorm != 16.0 ||
		cfg.Scoring.KVSaturationThreshold != 0.90 ||
		cfg.Scoring.SaturationPenalty != 2.0 ||
		cfg.Scoring.StalePenalty != 0.75 {
		t.Errorf("unexpected Scoring defaults: %+v", cfg.Scoring)
	}

	if cfg.Proxy.ResponseHeaderTimeout != 120*time.Second ||
		cfg.Proxy.DialTimeout != 3*time.Second ||
		cfg.Proxy.CircuitFailureThreshold != 3 ||
		cfg.Proxy.CircuitBaseBackoff != 2*time.Second ||
		cfg.Proxy.CircuitMaxBackoff != 30*time.Second ||
		cfg.Proxy.MaxBodyBytes != 4<<20 {
		t.Errorf("unexpected Proxy defaults: %+v", cfg.Proxy)
	}

	if cfg.Telemetry.ServiceName != "infergrid-router" || !cfg.Telemetry.OTLPInsecure {
		t.Errorf("unexpected Telemetry defaults: %+v", cfg.Telemetry)
	}

	cfg.Discovery.StaticEndpoints = []string{"http://127.0.0.1:8001"}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("expected valid default config with static endpoint, got error: %v", err)
	}

	k8sCfg := Default()
	k8sCfg.Discovery.Mode = "k8s"
	if err := k8sCfg.Validate(); err != nil {
		t.Fatalf("expected valid default config in k8s mode, got error: %v", err)
	}
}

func TestIsValidPolicy(t *testing.T) {
	tests := []struct {
		policy string
		want   bool
	}{
		{PolicyRoundRobin, true},
		{PolicyLeastQueue, true},
		{PolicyPrefixKVAware, true},
		{"", false},
		{"random-walk", false},
		{"PREFIX-KV-AWARE", false},
	}

	for _, tc := range tests {
		t.Run(tc.policy, func(t *testing.T) {
			if got := IsValidPolicy(tc.policy); got != tc.want {
				t.Fatalf("IsValidPolicy(%q) = %v, want %v", tc.policy, got, tc.want)
			}
		})
	}
}

func TestLoadFromYAMLAndEnvOverrides(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "router.yaml")
	yamlContent := `
listen_addr: ":9091"
metrics_addr: ":9100"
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

	t.Setenv("INFERGRID_DEFAULT_POLICY", PolicyPrefixKVAware)
	t.Setenv("INFERGRID_LISTEN_ADDR", ":8085")
	t.Setenv("INFERGRID_METRICS_ADDR", ":9095")
	t.Setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "otel-collector:4317")

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load returned error: %v", err)
	}
	if cfg.ListenAddr != ":8085" {
		t.Errorf("ListenAddr = %q, want :8085", cfg.ListenAddr)
	}
	if cfg.MetricsAddr != ":9095" {
		t.Errorf("MetricsAddr = %q, want :9095", cfg.MetricsAddr)
	}
	if cfg.DefaultPolicy != PolicyPrefixKVAware {
		t.Errorf("DefaultPolicy = %q, want %q", cfg.DefaultPolicy, PolicyPrefixKVAware)
	}
	if cfg.Scrape.Interval != 250*time.Millisecond || cfg.Scrape.Timeout != 200*time.Millisecond || cfg.Scrape.StaleThreshold != 4 {
		t.Errorf("unexpected Scrape config from YAML: %+v", cfg.Scrape)
	}
	if cfg.Scoring.PrefixWeight != 1.2 || cfg.Scoring.QueueNorm != 12 || cfg.Scoring.KVSaturationThreshold != 0.88 {
		t.Errorf("unexpected Scoring config from YAML: %+v", cfg.Scoring)
	}
	wantEndpoints := []string{"http://127.0.0.1:8001", "http://127.0.0.1:8002"}
	if !reflect.DeepEqual(cfg.Discovery.StaticEndpoints, wantEndpoints) {
		t.Errorf("StaticEndpoints = %v, want %v", cfg.Discovery.StaticEndpoints, wantEndpoints)
	}
	if cfg.Telemetry.OTLPEndpoint != "otel-collector:4317" {
		t.Errorf("OTLPEndpoint = %q, want otel-collector:4317", cfg.Telemetry.OTLPEndpoint)
	}
}

func TestLoadWithoutFileAppliesDiscoveryEnvVars(t *testing.T) {
	t.Run("static endpoints from env", func(t *testing.T) {
		t.Setenv("INFERGRID_DISCOVERY_MODE", "static")
		t.Setenv("INFERGRID_STATIC_ENDPOINTS", " http://127.0.0.1:8001 , , http://127.0.0.1:8002 ")

		cfg, err := Load("")
		if err != nil {
			t.Fatalf("Load(\"\") returned error: %v", err)
		}
		want := []string{"http://127.0.0.1:8001", "http://127.0.0.1:8002"}
		if !reflect.DeepEqual(cfg.Discovery.StaticEndpoints, want) {
			t.Fatalf("StaticEndpoints = %v, want %v", cfg.Discovery.StaticEndpoints, want)
		}
	})

	t.Run("k8s discovery from env", func(t *testing.T) {
		t.Setenv("INFERGRID_DISCOVERY_MODE", "k8s")
		t.Setenv("INFERGRID_K8S_NAMESPACE", "ml-prod")
		t.Setenv("INFERGRID_K8S_SERVICE", "qwen-headless")
		t.Setenv("INFERGRID_K8S_TARGET_PORT", "8088")

		cfg, err := Load("")
		if err != nil {
			t.Fatalf("Load(\"\") in k8s mode returned error: %v", err)
		}
		if cfg.Discovery.K8sNamespace != "ml-prod" ||
			cfg.Discovery.K8sServiceName != "qwen-headless" ||
			cfg.Discovery.K8sTargetPort != 8088 {
			t.Fatalf("unexpected k8s discovery config: %+v", cfg.Discovery)
		}
	})
}

func TestLoadErrors(t *testing.T) {
	t.Run("missing file wraps os.ErrNotExist", func(t *testing.T) {
		_, err := Load(filepath.Join(t.TempDir(), "does-not-exist.yaml"))
		if err == nil {
			t.Fatal("expected error for missing file, got nil")
		}
		if !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected error wrapping os.ErrNotExist, got %v", err)
		}
	})

	t.Run("malformed yaml", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "bad.yaml")
		if err := os.WriteFile(path, []byte(":::not-yaml::: ["), 0o600); err != nil {
			t.Fatalf("write bad yaml: %v", err)
		}
		if _, err := Load(path); err == nil {
			t.Fatal("expected parse error for malformed YAML, got nil")
		}
	})

	t.Run("invalid k8s target port env", func(t *testing.T) {
		t.Setenv("INFERGRID_DISCOVERY_MODE", "k8s")
		t.Setenv("INFERGRID_K8S_TARGET_PORT", "not-a-number")
		if _, err := Load(""); err == nil {
			t.Fatal("expected error for non-integer INFERGRID_K8S_TARGET_PORT, got nil")
		}
	})

	t.Run("invalid merged config fails validation", func(t *testing.T) {
		t.Setenv("INFERGRID_DISCOVERY_MODE", "static")
		t.Setenv("INFERGRID_STATIC_ENDPOINTS", "")
		if _, err := Load(""); err == nil {
			t.Fatal("expected validation error when no static endpoints provided, got nil")
		}
	})
}

func TestValidateRejectsInvalidConfigs(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Config)
	}{
		{
			name:   "empty listen addr",
			mutate: func(c *Config) { c.ListenAddr = "" },
		},
		{
			name:   "empty metrics addr",
			mutate: func(c *Config) { c.MetricsAddr = "" },
		},
		{
			name:   "non-positive shutdown timeout",
			mutate: func(c *Config) { c.ShutdownTimeout = 0 },
		},
		{
			name:   "invalid policy",
			mutate: func(c *Config) { c.DefaultPolicy = "random-walk" },
		},
		{
			name:   "invalid discovery mode",
			mutate: func(c *Config) { c.Discovery.Mode = "consul" },
		},
		{
			name: "static mode with no endpoints",
			mutate: func(c *Config) {
				c.Discovery.Mode = "static"
				c.Discovery.StaticEndpoints = nil
			},
		},
		{
			name: "k8s mode missing namespace",
			mutate: func(c *Config) {
				c.Discovery.Mode = "k8s"
				c.Discovery.K8sNamespace = ""
			},
		},
		{
			name: "k8s mode missing service name",
			mutate: func(c *Config) {
				c.Discovery.Mode = "k8s"
				c.Discovery.K8sServiceName = ""
			},
		},
		{
			name: "k8s mode target port zero",
			mutate: func(c *Config) {
				c.Discovery.Mode = "k8s"
				c.Discovery.K8sTargetPort = 0
			},
		},
		{
			name: "k8s mode target port above 65535",
			mutate: func(c *Config) {
				c.Discovery.Mode = "k8s"
				c.Discovery.K8sTargetPort = 70000
			},
		},
		{
			name: "non-positive scrape interval",
			mutate: func(c *Config) {
				c.Scrape.Interval = 0
			},
		},
		{
			name: "non-positive scrape timeout",
			mutate: func(c *Config) {
				c.Scrape.Timeout = -10 * time.Millisecond
			},
		},
		{
			name: "scrape timeout exceeds interval",
			mutate: func(c *Config) {
				c.Scrape.Interval = 200 * time.Millisecond
				c.Scrape.Timeout = 500 * time.Millisecond
			},
		},
		{
			name:   "scrape stale threshold less than 1",
			mutate: func(c *Config) { c.Scrape.StaleThreshold = 0 },
		},
		{
			name:   "prefix block size too small",
			mutate: func(c *Config) { c.Prefix.BlockSizeBytes = 4 },
		},
		{
			name:   "prefix max prefix bytes smaller than block size",
			mutate: func(c *Config) { c.Prefix.MaxPrefixBytes = 32 },
		},
		{
			name:   "prefix max blocks per replica too small",
			mutate: func(c *Config) { c.Prefix.MaxBlocksPerReplica = 8 },
		},
		{
			name:   "prefix eviction pressure threshold zero",
			mutate: func(c *Config) { c.Prefix.EvictionPressureThreshold = 0 },
		},
		{
			name:   "prefix eviction pressure threshold one",
			mutate: func(c *Config) { c.Prefix.EvictionPressureThreshold = 1.0 },
		},
		{
			name:   "scoring queue norm zero",
			mutate: func(c *Config) { c.Scoring.QueueNorm = 0 },
		},
		{
			name:   "invalid kv saturation threshold above one",
			mutate: func(c *Config) { c.Scoring.KVSaturationThreshold = 1.5 },
		},
		{
			name:   "invalid kv saturation threshold zero",
			mutate: func(c *Config) { c.Scoring.KVSaturationThreshold = 0 },
		},
		{
			name:   "negative scoring weight",
			mutate: func(c *Config) { c.Scoring.KVWeight = -0.1 },
		},
		{
			name:   "proxy circuit failure threshold zero",
			mutate: func(c *Config) { c.Proxy.CircuitFailureThreshold = 0 },
		},
		{
			name: "proxy circuit max backoff less than base backoff",
			mutate: func(c *Config) {
				c.Proxy.CircuitBaseBackoff = 10 * time.Second
				c.Proxy.CircuitMaxBackoff = 2 * time.Second
			},
		},
		{
			name:   "proxy dial timeout zero",
			mutate: func(c *Config) { c.Proxy.DialTimeout = 0 },
		},
		{
			name:   "proxy response header timeout zero",
			mutate: func(c *Config) { c.Proxy.ResponseHeaderTimeout = 0 },
		},
		{
			name:   "proxy max body bytes zero",
			mutate: func(c *Config) { c.Proxy.MaxBodyBytes = 0 },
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
