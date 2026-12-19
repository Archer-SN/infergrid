// Command infergrid-router runs the InferGrid KV-cache- and prefix-aware
// control-plane reverse proxy for vLLM inference clusters.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"time"

	"github.com/Archer-SN/infergrid/router/internal/config"
	"github.com/Archer-SN/infergrid/router/internal/discovery"
	"github.com/Archer-SN/infergrid/router/internal/metrics"
	"github.com/Archer-SN/infergrid/router/internal/prefix"
	"github.com/Archer-SN/infergrid/router/internal/proxy"
	"github.com/Archer-SN/infergrid/router/internal/scheduler"
	"github.com/Archer-SN/infergrid/router/internal/telemetry"
)

const fallbackShutdownTimeout = 5 * time.Second

func main() {
	configPath := flag.String("config", "", "path to optional YAML configuration file")
	flag.Parse()

	logger := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{
		Level: slog.LevelInfo,
	}))
	slog.SetDefault(logger)

	cfg, err := config.Load(*configPath)
	if err != nil {
		logger.Error("failed to load configuration", slog.String("error", err.Error()))
		os.Exit(1)
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	rt, err := startRouter(ctx, cfg, logger)
	if err != nil {
		logger.Error("failed to start infergrid-router", slog.String("error", err.Error()))
		os.Exit(1)
	}

	if err := rt.wait(); err != nil {
		logger.Error("infergrid-router exited with error", slog.String("error", err.Error()))
		os.Exit(1)
	}
}

type runningRouter struct {
	proxyAddr   string
	metricsAddr string
	handler     *proxy.Handler

	doneCh chan struct{}
	err    error
}

func (r *runningRouter) wait() error {
	<-r.doneCh
	return r.err
}

type topologyReconciler struct {
	scraper *metrics.Scraper
	tracker *prefix.Tracker
	sched   *scheduler.Scheduler
	breaker *proxy.Breaker
	tel     *telemetry.Telemetry
	logger  *slog.Logger
}

// reconcile applies the latest discovery endpoint snapshot across the metrics
// scraper, shadow prefix trie, scheduler in-flight map, circuit breaker, and
// Prometheus gauges, purging all state belonging to retired replica IDs.
func (r *topologyReconciler) reconcile(prevIDs map[string]struct{}, eps []discovery.Endpoint) map[string]struct{} {
	nextIDs := make(map[string]struct{}, len(eps))
	for _, ep := range eps {
		if ep.ID == "" {
			continue
		}
		nextIDs[ep.ID] = struct{}{}
	}

	r.scraper.SetEndpoints(eps)

	for id := range nextIDs {
		if _, existed := prevIDs[id]; !existed {
			r.tel.SetBackendInFlight(id, r.sched.InFlight(id))
			r.tel.SetCircuitBreakerState(id, int(r.breaker.State(id)))
			r.logger.Info("registered backend replica", slog.String("replica", id))
		}
	}

	for id := range prevIDs {
		if _, stillPresent := nextIDs[id]; !stillPresent {
			r.tracker.RemoveReplica(id)
			r.sched.RemoveReplica(id)
			r.breaker.RemoveReplica(id)
			r.tel.RemoveReplicaMetrics(id)
			r.logger.Info("removed retired backend replica", slog.String("replica", id))
		}
	}

	return nextIDs
}

func buildDiscoveryProvider(cfg config.DiscoveryConfig) (discovery.Provider, error) {
	switch cfg.Mode {
	case "static":
		return discovery.NewStaticProvider(cfg.StaticEndpoints)
	case "k8s":
		client, err := discovery.NewInClusterOrKubeconfigClient()
		if err != nil {
			return nil, fmt.Errorf("create kubernetes client: %w", err)
		}
		return discovery.NewEndpointSliceProvider(
			client,
			cfg.K8sNamespace,
			cfg.K8sServiceName,
			cfg.K8sTargetPort,
		), nil
	default:
		return nil, fmt.Errorf("unsupported discovery mode %q", cfg.Mode)
	}
}

func startRouter(ctx context.Context, cfg config.Config, logger *slog.Logger) (*runningRouter, error) {
	if logger == nil {
		logger = slog.Default()
	}

	// Use a dedicated startup context so OTLP gRPC connections stay open until
	// graceful stream draining finishes and tel.Shutdown(shutdownCtx) runs.
	telInitCtx, telInitCancel := context.WithTimeout(context.Background(), 10*time.Second)
	tel, err := telemetry.New(telInitCtx, cfg.Telemetry)
	telInitCancel()
	if err != nil {
		return nil, fmt.Errorf("initialize telemetry: %w", err)
	}

	provider, err := buildDiscoveryProvider(cfg.Discovery)
	if err != nil {
		_ = tel.Shutdown(context.Background())
		return nil, fmt.Errorf("initialize discovery provider: %w", err)
	}

	tracker := prefix.NewTracker(cfg.Prefix)
	scraper := metrics.NewScraper(cfg.Scrape, func(replicaID string, snap metrics.Snapshot) {
		if snap.HasData {
			tracker.ApplyKVPressure(replicaID, snap.Metrics.KVCacheUsage)
		}
	})
	sched := scheduler.New(cfg.Scoring, scraper, tracker)
	breaker := proxy.NewBreaker(cfg.Proxy, func(replicaID string, state proxy.BreakerState) {
		for _, ep := range provider.Endpoints() {
			if ep.ID == replicaID {
				tel.SetCircuitBreakerState(replicaID, int(state))
				return
			}
		}
	})
	handler := proxy.NewHandler(proxy.Dependencies{
		Config:    cfg,
		Discovery: provider,
		Scheduler: sched,
		Tracker:   tracker,
		Breaker:   breaker,
		Telemetry: tel,
		Logger:    logger,
	})

	reconciler := &topologyReconciler{
		scraper: scraper,
		tracker: tracker,
		sched:   sched,
		breaker: breaker,
		tel:     tel,
		logger:  logger,
	}

	proxyLn, err := net.Listen("tcp", cfg.ListenAddr)
	if err != nil {
		scraper.Close()
		_ = tel.Shutdown(context.Background())
		return nil, fmt.Errorf("listen on proxy addr %q: %w", cfg.ListenAddr, err)
	}

	metricsLn, err := net.Listen("tcp", cfg.MetricsAddr)
	if err != nil {
		_ = proxyLn.Close()
		scraper.Close()
		_ = tel.Shutdown(context.Background())
		return nil, fmt.Errorf("listen on metrics addr %q: %w", cfg.MetricsAddr, err)
	}

	// Do NOT configure WriteTimeout on proxySrv: WriteTimeout kills long-lived
	// streaming SSE responses even while tokens are actively flowing.
	proxySrv := &http.Server{
		Addr:              cfg.ListenAddr,
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	metricsMux := http.NewServeMux()
	metricsMux.Handle("/metrics", tel.MetricsHandler())
	metricsSrv := &http.Server{
		Addr:              cfg.MetricsAddr,
		Handler:           metricsMux,
		ReadHeaderTimeout: 5 * time.Second,
		WriteTimeout:      15 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	bgCtx, bgCancel := context.WithCancel(context.Background())
	updates := provider.Subscribe()
	initialIDs := reconciler.reconcile(nil, provider.Endpoints())

	fatalCh := make(chan error, 3)
	var bgWG sync.WaitGroup

	// Topology synchronization loop: propagates discovered endpoints to the
	// scraper and purges retired pod state from all components.
	bgWG.Add(1)
	go func() {
		defer bgWG.Done()
		tracked := initialIDs
		for {
			select {
			case <-bgCtx.Done():
				return
			case eps, ok := <-updates:
				if !ok {
					return
				}
				tracked = reconciler.reconcile(tracked, eps)
			}
		}
	}()

	// Discovery provider loop (static snapshot or Kubernetes EndpointSlice informer).
	bgWG.Add(1)
	go func() {
		defer bgWG.Done()
		if runErr := provider.Run(bgCtx); runErr != nil && bgCtx.Err() == nil {
			fatalCh <- fmt.Errorf("discovery provider failed: %w", runErr)
		}
	}()

	// Proxy and Prometheus HTTP servers.
	go func() {
		if serveErr := proxySrv.Serve(proxyLn); serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			fatalCh <- fmt.Errorf("proxy HTTP server failed: %w", serveErr)
		}
	}()
	go func() {
		if serveErr := metricsSrv.Serve(metricsLn); serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			fatalCh <- fmt.Errorf("metrics HTTP server failed: %w", serveErr)
		}
	}()

	logger.Info("infergrid-router started",
		slog.String("listen_addr", proxyLn.Addr().String()),
		slog.String("metrics_addr", metricsLn.Addr().String()),
		slog.String("default_policy", cfg.DefaultPolicy),
		slog.String("discovery_mode", cfg.Discovery.Mode),
		slog.Duration("shutdown_timeout", cfg.ShutdownTimeout),
	)

	rt := &runningRouter{
		proxyAddr:   proxyLn.Addr().String(),
		metricsAddr: metricsLn.Addr().String(),
		handler:     handler,
		doneCh:      make(chan struct{}),
	}

	go func() {
		defer close(rt.doneCh)

		var runErr error
		select {
		case <-ctx.Done():
			logger.Info("shutdown signal received; draining active streams",
				slog.Duration("shutdown_timeout", cfg.ShutdownTimeout),
			)
		case fatalErr := <-fatalCh:
			runErr = fatalErr
			logger.Error("fatal runtime error; initiating shutdown", slog.String("error", fatalErr.Error()))
		}

		// Flip /healthz and /readyz to 503 immediately so Kubernetes stops
		// sending new traffic while active SSE streams drain.
		handler.SetDraining(true)

		shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), cfg.ShutdownTimeout)
		defer shutdownCancel()

		var errs []error
		if runErr != nil {
			errs = append(errs, runErr)
		}

		if err := proxySrv.Shutdown(shutdownCtx); err != nil {
			errs = append(errs, fmt.Errorf("shutdown proxy server: %w", err))
			_ = proxySrv.Close()
		}

		// If a wedged client stream exhausted shutdownCtx, grant a bounded
		// fallback window so metrics shutdown and final OTLP trace flush are
		// not starved by an already-expired context.
		metricsShutdownCtx, metricsShutdownCancel := ensureLiveContext(shutdownCtx, fallbackShutdownTimeout)
		if err := metricsSrv.Shutdown(metricsShutdownCtx); err != nil {
			errs = append(errs, fmt.Errorf("shutdown metrics server: %w", err))
			_ = metricsSrv.Close()
		}
		metricsShutdownCancel()

		handler.CloseIdleConnections()

		// Stop discovery + topology sync, then stop background metrics scrapers,
		// and finally flush OpenTelemetry trace batches.
		bgCancel()
		bgWG.Wait()
		scraper.Close()

		telShutdownCtx, telShutdownCancel := ensureLiveContext(shutdownCtx, fallbackShutdownTimeout)
		if err := tel.Shutdown(telShutdownCtx); err != nil {
			errs = append(errs, fmt.Errorf("shutdown telemetry: %w", err))
		}
		telShutdownCancel()

		rt.err = errors.Join(errs...)
		logger.Info("infergrid-router shutdown complete")
	}()

	return rt, nil
}

func ensureLiveContext(ctx context.Context, fallback time.Duration) (context.Context, context.CancelFunc) {
	if ctx.Err() == nil {
		return ctx, func() {}
	}
	return context.WithTimeout(context.Background(), fallback)
}
