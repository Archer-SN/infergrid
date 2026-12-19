package scheduler

import (
	"errors"
	"math"
	"sync"
	"testing"

	"github.com/Archer-SN/infergrid/router/internal/config"
	"github.com/Archer-SN/infergrid/router/internal/discovery"
	"github.com/Archer-SN/infergrid/router/internal/metrics"
	"github.com/Archer-SN/infergrid/router/internal/prefix"
)

type fakeMetricsStore struct {
	mu        sync.RWMutex
	snapshots map[string]metrics.Snapshot
}

func newFakeMetricsStore(snaps map[string]metrics.Snapshot) *fakeMetricsStore {
	cp := make(map[string]metrics.Snapshot, len(snaps))
	for k, v := range snaps {
		cp[k] = v
	}
	return &fakeMetricsStore{snapshots: cp}
}

func (f *fakeMetricsStore) Get(replicaID string) (metrics.Snapshot, bool) {
	f.mu.RLock()
	defer f.mu.RUnlock()
	snap, ok := f.snapshots[replicaID]
	return snap, ok
}

func testEndpoints(ids ...string) []discovery.Endpoint {
	eps := make([]discovery.Endpoint, len(ids))
	for i, id := range ids {
		eps[i] = discovery.Endpoint{
			ID:      id,
			Address: "http://10.0.0.1:800" + string(rune('0'+i)),
		}
	}
	return eps
}

func TestScheduler_EmptyCandidatesAndUnsupportedPolicy(t *testing.T) {
	t.Parallel()

	s := New(config.Default().Scoring, nil, nil)

	_, err := s.Select(config.PolicyPrefixKVAware, nil, []uint64{1, 2})
	if !errors.Is(err, ErrNoHealthyBackends) {
		t.Fatalf("empty candidates error = %v, want ErrNoHealthyBackends", err)
	}

	_, err = s.Select("unknown-policy", testEndpoints("r0"), nil)
	if !errors.Is(err, ErrUnsupportedPolicy) {
		t.Fatalf("unsupported policy error = %v, want ErrUnsupportedPolicy", err)
	}
}

func TestScheduler_RoundRobinCyclingAndIdempotentRelease(t *testing.T) {
	t.Parallel()

	tr := prefix.NewTracker(config.Default().Prefix)
	tr.Record("r1", []uint64{10, 20})
	s := New(config.Default().Scoring, nil, tr)
	eps := testEndpoints("r0", "r1", "r2")

	var decisions []Decision
	wantOrder := []string{"r0", "r1", "r2", "r0", "r1", "r2"}
	for i, wantID := range wantOrder {
		dec, err := s.Select(config.PolicyRoundRobin, eps, []uint64{10, 20})
		if err != nil {
			t.Fatalf("step %d Select error: %v", i, err)
		}
		if dec.Endpoint.ID != wantID {
			t.Fatalf("step %d selected %s, want %s", i, dec.Endpoint.ID, wantID)
		}
		if dec.Policy != config.PolicyRoundRobin {
			t.Fatalf("step %d policy = %q, want %q", i, dec.Policy, config.PolicyRoundRobin)
		}
		if wantID == "r1" && math.Abs(dec.PredictedPrefixRatio-1.0) > 1e-9 {
			t.Fatalf("step %d r1 predicted prefix ratio = %v, want 1.0", i, dec.PredictedPrefixRatio)
		}
		decisions = append(decisions, dec)
	}

	// Each of 3 replicas must have InFlight == 2 before releases.
	for _, ep := range eps {
		if got := s.InFlight(ep.ID); got != 2 {
			t.Fatalf("InFlight(%s) before release = %d, want 2", ep.ID, got)
		}
	}

	// Calling Release multiple times must be strictly idempotent.
	for _, dec := range decisions {
		dec.Release()
		dec.Release()
		dec.Release()
	}

	for _, ep := range eps {
		if got := s.InFlight(ep.ID); got != 0 {
			t.Fatalf("InFlight(%s) after idempotent releases = %d, want 0", ep.ID, got)
		}
	}
	if got := s.InFlight("never-seen"); got != 0 {
		t.Fatalf("InFlight(never-seen) = %d, want 0", got)
	}
}

func TestScheduler_LeastQueueAntiHerdingAndStalePenalty(t *testing.T) {
	t.Parallel()

	store := newFakeMetricsStore(map[string]metrics.Snapshot{
		"r0": {HasData: true, Metrics: metrics.ReplicaMetrics{RequestsRunning: 3, RequestsWaiting: 2}}, // queue=5
		"r1": {HasData: true, Metrics: metrics.ReplicaMetrics{RequestsRunning: 1, RequestsWaiting: 0}}, // queue=1
		"r2": {HasData: true, Metrics: metrics.ReplicaMetrics{RequestsRunning: 2, RequestsWaiting: 0}}, // queue=2
	})
	s := New(config.Default().Scoring, store, nil)
	eps := testEndpoints("r0", "r1", "r2")

	// First pick: r1 (effective queue 1 < 2 < 5). After pick, r1 becomes 1+1=2.
	d1, err := s.Select(config.PolicyLeastQueue, eps, nil)
	if err != nil {
		t.Fatalf("d1 Select error: %v", err)
	}
	if d1.Endpoint.ID != "r1" {
		t.Fatalf("d1 picked %s, want r1", d1.Endpoint.ID)
	}

	// Second pick before d1 releases: r1 has effective queue 2 (localInFlight=1),
	// r2 has effective queue 2 (localInFlight=0) -> low-InFlight tiebreak MUST pick r2!
	d2, err := s.Select(config.PolicyLeastQueue, eps, nil)
	if err != nil {
		t.Fatalf("d2 Select error: %v", err)
	}
	if d2.Endpoint.ID != "r2" {
		t.Fatalf("d2 picked %s, want r2 (anti-herding + low in-flight tiebreak)", d2.Endpoint.ID)
	}

	d1.Release()
	d2.Release()

	// Stale replica with frozen 0 queue must lose to a fresh replica with light queue.
	staleStore := newFakeMetricsStore(map[string]metrics.Snapshot{
		"r0": {HasData: true, Stale: true, Metrics: metrics.ReplicaMetrics{RequestsRunning: 0, RequestsWaiting: 0}},
		"r1": {HasData: true, Stale: false, Metrics: metrics.ReplicaMetrics{RequestsRunning: 2, RequestsWaiting: 0}},
	})
	sStale := New(config.Default().Scoring, staleStore, nil)
	d3, err := sStale.Select(config.PolicyLeastQueue, testEndpoints("r0", "r1"), nil)
	if err != nil {
		t.Fatalf("d3 Select error: %v", err)
	}
	defer d3.Release()
	if d3.Endpoint.ID != "r1" {
		t.Fatalf("stale test picked %s, want fresh r1", d3.Endpoint.ID)
	}
}

func TestScheduler_PrefixKVAware_WarmPrefixPreference(t *testing.T) {
	t.Parallel()

	cfg := config.Default()
	tr := prefix.NewTracker(cfg.Prefix)
	blocks := []uint64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	// r0 holds 9/10 blocks (0.90 prefix match); r1 is cold (0.00).
	tr.Record("r0", blocks[:9])

	store := newFakeMetricsStore(map[string]metrics.Snapshot{
		"r0": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.45, RequestsRunning: 3, RequestsWaiting: 1}},
		"r1": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.20, RequestsRunning: 2, RequestsWaiting: 0}},
	})

	s := New(cfg.Scoring, store, tr)
	dec, err := s.Select(config.PolicyPrefixKVAware, testEndpoints("r0", "r1"), blocks)
	if err != nil {
		t.Fatalf("Select error: %v", err)
	}
	defer dec.Release()

	if dec.Endpoint.ID != "r0" {
		t.Fatalf("selected %s (score=%.4f), want warm prefix replica r0", dec.Endpoint.ID, dec.Score)
	}
	if math.Abs(dec.PredictedPrefixRatio-0.90) > 1e-9 {
		t.Fatalf("PredictedPrefixRatio = %v, want 0.90", dec.PredictedPrefixRatio)
	}
	// Exact formula check from docs/architecture.md:
	// Score(r0) = 1.0*0.90 - 0.65*0.45 - 0.50*(4/16) = 0.4825
	wantScore := 1.0*0.90 - 0.65*0.45 - 0.50*(4.0/16.0)
	if math.Abs(dec.Score-wantScore) > 1e-9 {
		t.Fatalf("Score = %.6f, want %.6f", dec.Score, wantScore)
	}
}

func TestScheduler_PrefixKVAware_QuadraticSaturationShedding(t *testing.T) {
	t.Parallel()

	cfg := config.Default()
	tr := prefix.NewTracker(cfg.Prefix)
	blocks := []uint64{100, 200, 300, 400}
	// r0 holds 100% prefix match, but sits at 98% KV utilization (deep into quadratic barrier).
	tr.Record("r0", blocks)

	store := newFakeMetricsStore(map[string]metrics.Snapshot{
		"r0": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.98, RequestsRunning: 6, RequestsWaiting: 4}},
		"r1": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.30, RequestsRunning: 2, RequestsWaiting: 0}},
	})

	s := New(cfg.Scoring, store, tr)
	dec, err := s.Select(config.PolicyPrefixKVAware, testEndpoints("r0", "r1"), blocks)
	if err != nil {
		t.Fatalf("Select error: %v", err)
	}
	defer dec.Release()

	if dec.Endpoint.ID != "r1" {
		t.Fatalf("selected saturated replica %s (score=%.4f), want cool replica r1", dec.Endpoint.ID, dec.Score)
	}
	if dec.PredictedPrefixRatio != 0.0 {
		t.Fatalf("PredictedPrefixRatio for cold r1 = %v, want 0.0", dec.PredictedPrefixRatio)
	}

	// Even with empty queues on both replicas, 0.98 KV utilization MUST still shed away from 1.0 prefix match.
	zeroQueueStore := newFakeMetricsStore(map[string]metrics.Snapshot{
		"r0": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.98}},
		"r1": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.30}},
	})
	sZero := New(cfg.Scoring, zeroQueueStore, tr)
	dec2, err := sZero.Select(config.PolicyPrefixKVAware, testEndpoints("r0", "r1"), blocks)
	if err != nil {
		t.Fatalf("Select zeroQueue error: %v", err)
	}
	defer dec2.Release()
	if dec2.Endpoint.ID != "r1" {
		t.Fatalf("zero-queue saturation test selected %s, want r1", dec2.Endpoint.ID)
	}
}

func TestScheduler_PrefixKVAware_StalePenaltyAndColdStartDistribution(t *testing.T) {
	t.Parallel()

	cfg := config.Default()

	// r0 is stale (missed >= 3 scrapes) while r1 is fresh at modest KV usage.
	staleStore := newFakeMetricsStore(map[string]metrics.Snapshot{
		"r0": {HasData: true, Stale: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.10}},
		"r1": {HasData: true, Stale: false, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.40, RequestsRunning: 2}},
	})
	sStale := New(cfg.Scoring, staleStore, nil)
	dec, err := sStale.Select(config.PolicyPrefixKVAware, testEndpoints("r0", "r1"), nil)
	if err != nil {
		t.Fatalf("Select stale test error: %v", err)
	}
	dec.Release()
	if dec.Endpoint.ID != "r1" {
		t.Fatalf("selected stale %s, want fresh r1", dec.Endpoint.ID)
	}

	// Never-scraped failing replica (HasData=false, Stale=true) must also incur stale penalty.
	neverScrapedStore := newFakeMetricsStore(map[string]metrics.Snapshot{
		"r0": {HasData: false, Stale: true, ConsecutiveFailures: 3},
		"r1": {HasData: true, Stale: false, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.25}},
	})
	sNever := New(cfg.Scoring, neverScrapedStore, nil)
	decNever, err := sNever.Select(config.PolicyPrefixKVAware, testEndpoints("r0", "r1"), nil)
	if err != nil {
		t.Fatalf("Select never-scraped test error: %v", err)
	}
	decNever.Release()
	if decNever.Endpoint.ID != "r1" {
		t.Fatalf("selected never-scraped stale %s, want fresh r1", decNever.Endpoint.ID)
	}

	// Cold start with identical scores and zero in-flight distributes evenly across all replicas.
	sCold := New(cfg.Scoring, nil, nil)
	eps := testEndpoints("r0", "r1", "r2")
	counts := map[string]int{}
	for range 9 {
		d, err := sCold.Select(config.PolicyPrefixKVAware, eps, nil)
		if err != nil {
			t.Fatalf("cold start Select error: %v", err)
		}
		counts[d.Endpoint.ID]++
		d.Release()
	}
	for _, ep := range eps {
		if counts[ep.ID] != 3 {
			t.Fatalf("cold start distribution = %v, want 3 per replica", counts)
		}
	}

	// Burst arrivals without Release spread across replicas via local InFlight accounting.
	var burst []Decision
	seen := map[string]bool{}
	for range 3 {
		d, err := sCold.Select(config.PolicyPrefixKVAware, eps, nil)
		if err != nil {
			t.Fatalf("burst Select error: %v", err)
		}
		seen[d.Endpoint.ID] = true
		burst = append(burst, d)
	}
	for _, d := range burst {
		d.Release()
	}
	if len(seen) != 3 {
		t.Fatalf("burst without release herded onto %v, want all 3 distinct replicas", seen)
	}
}

func TestScheduler_ConcurrentSelectReleaseRace(t *testing.T) {
	t.Parallel()

	cfg := config.Default()
	tr := prefix.NewTracker(cfg.Prefix)
	tr.Record("r0", []uint64{1, 2, 3, 4})
	tr.Record("r1", []uint64{1, 2})

	store := newFakeMetricsStore(map[string]metrics.Snapshot{
		"r0": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.40, RequestsRunning: 2}},
		"r1": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.30, RequestsRunning: 1}},
		"r2": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.20, RequestsRunning: 0}},
	})

	s := New(cfg.Scoring, store, tr)
	eps := testEndpoints("r0", "r1", "r2")
	policies := []string{
		config.PolicyRoundRobin,
		config.PolicyLeastQueue,
		config.PolicyPrefixKVAware,
	}

	var wg sync.WaitGroup
	for g := range 12 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range 200 {
				policy := policies[(id+i)%len(policies)]
				dec, err := s.Select(policy, eps, []uint64{1, 2, 3, 4})
				if err != nil {
					t.Errorf("goroutine %d Select(%s) error: %v", id, policy, err)
					return
				}
				_ = s.InFlight(dec.Endpoint.ID)
				dec.Release()
				// Extra idempotent call under concurrency.
				dec.Release()
			}
		}(g)
	}
	wg.Wait()

	for _, ep := range eps {
		if got := s.InFlight(ep.ID); got != 0 {
			t.Fatalf("after concurrent stress, InFlight(%s) = %d, want 0", ep.ID, got)
		}
	}
}

func TestScheduler_ZeroConfigDefaultsAndClamping(t *testing.T) {
	t.Parallel()

	tr := prefix.NewTracker(config.Default().Prefix)
	tr.Record("r0", []uint64{1, 2})

	store := newFakeMetricsStore(map[string]metrics.Snapshot{
		"r0": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 1.5, RequestsRunning: -1}},
		"r1": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: -0.2, RequestsRunning: 0}},
	})

	// Zero QueueNorm and KVSaturationThreshold fall back cleanly without NaN/Inf.
	s := New(config.ScoringConfig{
		PrefixWeight:      1.0,
		KVWeight:          0.65,
		QueueWeight:       0.50,
		SaturationPenalty: 2.0,
		StalePenalty:      0.75,
	}, store, tr)

	dec, err := s.Select(config.PolicyPrefixKVAware, testEndpoints("r0", "r1"), []uint64{1, 2})
	if err != nil {
		t.Fatalf("Select prefix-kv-aware error: %v", err)
	}
	dec.Release()
	if math.IsNaN(dec.Score) || math.IsInf(dec.Score, 0) {
		t.Fatalf("score must be finite, got %v", dec.Score)
	}
	// r0 clamped to KV=1.0 -> penalty=2.0 -> loses to r1 clamped to KV=0.0.
	if dec.Endpoint.ID != "r1" {
		t.Fatalf("selected %s, want r1 after clamping r0 KV=1.5 to 1.0", dec.Endpoint.ID)
	}

	// Verify least-queue also reports PredictedPrefixRatio when tracker & blocks are supplied.
	decLQ, err := s.Select(config.PolicyLeastQueue, testEndpoints("r0", "r1"), []uint64{1, 2})
	if err != nil {
		t.Fatalf("Select least-queue error: %v", err)
	}
	decLQ.Release()
	if decLQ.Endpoint.ID == "r0" && math.Abs(decLQ.PredictedPrefixRatio-1.0) > 1e-9 {
		t.Fatalf("least-queue r0 PredictedPrefixRatio = %v, want 1.0", decLQ.PredictedPrefixRatio)
	}
}

func TestScheduler_PartialTieUniformSplit(t *testing.T) {
	t.Parallel()

	// 2 of 5 replicas (r0, r1) tie identically on score and localInFlight,
	// while r2, r3, r4 are strictly busier. Selections must split 50/50
	// between r0 and r1 rather than skewing 80/20 toward r0.
	store := newFakeMetricsStore(map[string]metrics.Snapshot{
		"r0": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.20, RequestsRunning: 1}},
		"r1": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.20, RequestsRunning: 1}},
		"r2": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.60, RequestsRunning: 4}},
		"r3": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.70, RequestsRunning: 5}},
		"r4": {HasData: true, Metrics: metrics.ReplicaMetrics{KVCacheUsage: 0.80, RequestsRunning: 6}},
	})
	eps := testEndpoints("r0", "r1", "r2", "r3", "r4")

	for _, policy := range []string{config.PolicyPrefixKVAware, config.PolicyLeastQueue} {
		t.Run(policy, func(t *testing.T) {
			t.Parallel()
			s := New(config.Default().Scoring, store, nil)
			counts := map[string]int{}
			const total = 100
			for range total {
				dec, err := s.Select(policy, eps, nil)
				if err != nil {
					t.Fatalf("Select(%s) error: %v", policy, err)
				}
				counts[dec.Endpoint.ID]++
				dec.Release()
			}
			if counts["r0"] != 50 || counts["r1"] != 50 || len(counts) != 2 {
				t.Fatalf("%s partial-tie distribution over %d runs = %v, want exact 50/50 split between r0 and r1", policy, total, counts)
			}
		})
	}
}

func TestScheduler_RemoveReplicaCleansMapSafelyWithActiveStreams(t *testing.T) {
	t.Parallel()

	s := New(config.Default().Scoring, nil, nil)
	eps := testEndpoints("r0", "r1")

	dec, err := s.Select(config.PolicyRoundRobin, eps, nil)
	if err != nil {
		t.Fatalf("Select error: %v", err)
	}
	if dec.Endpoint.ID != "r0" || s.InFlight("r0") != 1 {
		t.Fatalf("expected r0 selected with InFlight=1, got id=%s inflight=%d", dec.Endpoint.ID, s.InFlight("r0"))
	}

	// Removing r0 while a stream is still active deletes the map entry without breaking Release.
	s.RemoveReplica("r0")
	if got := s.InFlight("r0"); got != 0 {
		t.Fatalf("InFlight(r0) after RemoveReplica = %d, want 0", got)
	}
	// Release on the retired stream must be safe and must not resurrect r0 in s.inFlight.
	dec.Release()
	if got := s.InFlight("r0"); got != 0 {
		t.Fatalf("InFlight(r0) after Release of retired stream = %d, want 0", got)
	}

	// Removing empty or unknown replica ID is a safe no-op.
	s.RemoveReplica("")
	s.RemoveReplica("nonexistent")
}

func TestScheduler_NaNMetricsSafetyAndDeepLeastQueue(t *testing.T) {
	t.Parallel()

	// r0 reports NaN queue metrics; scheduler must skip NaN score cleanly and pick healthy r1.
	nanStore := newFakeMetricsStore(map[string]metrics.Snapshot{
		"r0": {HasData: true, Metrics: metrics.ReplicaMetrics{RequestsRunning: math.NaN(), KVCacheUsage: 0.10}},
		"r1": {HasData: true, Metrics: metrics.ReplicaMetrics{RequestsRunning: 2, KVCacheUsage: 0.40}},
	})
	for _, policy := range []string{config.PolicyPrefixKVAware, config.PolicyLeastQueue} {
		s := New(config.Default().Scoring, nanStore, nil)
		dec, err := s.Select(policy, testEndpoints("r0", "r1"), nil)
		if err != nil {
			t.Fatalf("Select(%s) with NaN metric error: %v", policy, err)
		}
		dec.Release()
		if dec.Endpoint.ID != "r1" {
			t.Fatalf("Select(%s) picked %s, want healthy r1 over NaN-scored r0", policy, dec.Endpoint.ID)
		}
		if math.IsNaN(dec.Score) {
			t.Fatalf("Select(%s) returned NaN score", policy)
		}
	}

	// least-queue must strictly differentiate queue depths exceeding QueueNorm (16).
	deepStore := newFakeMetricsStore(map[string]metrics.Snapshot{
		"r0": {HasData: true, Metrics: metrics.ReplicaMetrics{RequestsRunning: 16, RequestsWaiting: 20}}, // 36
		"r1": {HasData: true, Metrics: metrics.ReplicaMetrics{RequestsRunning: 16, RequestsWaiting: 8}},  // 24
		"r2": {HasData: true, Metrics: metrics.ReplicaMetrics{RequestsRunning: 16, RequestsWaiting: 14}}, // 30
	})
	sDeep := New(config.Default().Scoring, deepStore, nil)
	dec, err := sDeep.Select(config.PolicyLeastQueue, testEndpoints("r0", "r1", "r2"), nil)
	if err != nil {
		t.Fatalf("Select deep least-queue error: %v", err)
	}
	dec.Release()
	if dec.Endpoint.ID != "r1" {
		t.Fatalf("deep least-queue picked %s, want r1 (depth 24 < 30 < 36)", dec.Endpoint.ID)
	}
}
