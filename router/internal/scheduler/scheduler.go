// Package scheduler implements pluggable multi-policy backend selection
// (round-robin, least-queue, and prefix-kv-aware) with quadratic GPU KV-cache
// saturation shedding, scrape-staleness penalties, and synchronous local
// in-flight anti-herding accounting.
package scheduler

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"sync/atomic"

	"github.com/Archer-SN/infergrid/router/internal/config"
	"github.com/Archer-SN/infergrid/router/internal/discovery"
	"github.com/Archer-SN/infergrid/router/internal/metrics"
	"github.com/Archer-SN/infergrid/router/internal/prefix"
)

const (
	defaultQueueNorm             = 16.0
	defaultKVSaturationThreshold = 0.90
	scoreEpsilon                 = 1e-9
)

// ErrNoHealthyBackends is returned when Select is invoked with an empty
// candidate set.
var ErrNoHealthyBackends = errors.New("no healthy backends available")

// ErrUnsupportedPolicy is returned when Select receives an unrecognized
// scheduling policy name.
var ErrUnsupportedPolicy = errors.New("unsupported scheduling policy")

// Decision represents the outcome of a single routing selection together with
// an idempotent Release callback that decrements the chosen replica's local
// in-flight counter once the upstream stream completes.
type Decision struct {
	Endpoint             discovery.Endpoint
	Policy               string
	Score                float64
	PredictedPrefixRatio float64
	Release              func()
}

type scoredCandidate struct {
	endpoint      discovery.Endpoint
	score         float64
	prefixRatio   float64
	localInFlight int64
}

// Scheduler evaluates candidate vLLM endpoints under the requested routing
// policy while maintaining atomic per-replica local in-flight counters to
// prevent scrape-window herding. All exported methods are safe for concurrent use.
type Scheduler struct {
	cfg            config.ScoringConfig
	queueNorm      float64
	kvSatThreshold float64
	store          metrics.Store
	tracker        *prefix.Tracker

	rrCounter  atomic.Uint64
	tieBreaker atomic.Uint64

	mu       sync.RWMutex
	inFlight map[string]*atomic.Int64
}

// New constructs a Scheduler with the given scoring configuration, live vLLM
// metrics store, and shadow prefix-cache tracker. Nil store or tracker values
// are treated gracefully as zero-telemetry / zero-prefix-match inputs.
func New(cfg config.ScoringConfig, store metrics.Store, tracker *prefix.Tracker) *Scheduler {
	queueNorm := cfg.QueueNorm
	if !(queueNorm > 0 && !math.IsInf(queueNorm, 0)) {
		queueNorm = defaultQueueNorm
	}
	kvThreshold := cfg.KVSaturationThreshold
	if !(kvThreshold > 0 && kvThreshold < 1) {
		kvThreshold = defaultKVSaturationThreshold
	}
	return &Scheduler{
		cfg:            cfg,
		queueNorm:      queueNorm,
		kvSatThreshold: kvThreshold,
		store:          store,
		tracker:        tracker,
		inFlight:       make(map[string]*atomic.Int64),
	}
}

// Select picks one replica from candidates using policy and prefixBlocks,
// synchronously increments that replica's atomic in-flight counter before
// returning, and returns a Decision whose Release callback must be invoked
// when the upstream request finishes.
func (s *Scheduler) Select(policy string, candidates []discovery.Endpoint, prefixBlocks []uint64) (Decision, error) {
	if len(candidates) == 0 {
		return Decision{}, ErrNoHealthyBackends
	}

	var chosen scoredCandidate
	switch policy {
	case config.PolicyRoundRobin:
		chosen = s.selectRoundRobin(candidates, prefixBlocks)
	case config.PolicyLeastQueue:
		chosen = s.selectLeastQueue(candidates, prefixBlocks)
	case config.PolicyPrefixKVAware:
		chosen = s.selectPrefixKVAware(candidates, prefixBlocks)
	default:
		return Decision{}, fmt.Errorf("%w: %q", ErrUnsupportedPolicy, policy)
	}

	counter := s.inFlightCounter(chosen.endpoint.ID)
	counter.Add(1)

	var releaseOnce sync.Once
	release := func() {
		releaseOnce.Do(func() {
			counter.Add(-1)
		})
	}

	return Decision{
		Endpoint:             chosen.endpoint,
		Policy:               policy,
		Score:                chosen.score,
		PredictedPrefixRatio: chosen.prefixRatio,
		Release:              release,
	}, nil
}

// InFlight returns the router's current local in-flight request count for
// replicaID, suitable for updating Prometheus gauges and scoring queues.
func (s *Scheduler) InFlight(replicaID string) int64 {
	s.mu.RLock()
	counter := s.inFlight[replicaID]
	s.mu.RUnlock()
	if counter == nil {
		return 0
	}
	return counter.Load()
}

// RemoveReplica deletes replicaID from the local in-flight counter map when
// service discovery removes a pod, preventing unbounded map growth across KEDA
// scale-downs. Any previously dispatched Decision retains a direct pointer to
// its *atomic.Int64 counter and decrements it safely upon Release without
// resurrecting the retired map entry.
func (s *Scheduler) RemoveReplica(replicaID string) {
	if replicaID == "" {
		return
	}
	s.mu.Lock()
	delete(s.inFlight, replicaID)
	s.mu.Unlock()
}

func (s *Scheduler) inFlightCounter(replicaID string) *atomic.Int64 {
	s.mu.RLock()
	counter := s.inFlight[replicaID]
	s.mu.RUnlock()
	if counter != nil {
		return counter
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if counter = s.inFlight[replicaID]; counter != nil {
		return counter
	}
	counter = &atomic.Int64{}
	s.inFlight[replicaID] = counter
	return counter
}

func (s *Scheduler) selectRoundRobin(candidates []discovery.Endpoint, prefixBlocks []uint64) scoredCandidate {
	idx := int((s.rrCounter.Add(1) - 1) % uint64(len(candidates)))
	ep := candidates[idx]
	ratio := 0.0
	if s.tracker != nil && len(prefixBlocks) > 0 {
		ratio = s.tracker.MatchRatios(prefixBlocks, []string{ep.ID})[ep.ID]
	}
	return scoredCandidate{
		endpoint:    ep,
		score:       0,
		prefixRatio: ratio,
	}
}

func (s *Scheduler) selectLeastQueue(candidates []discovery.Endpoint, prefixBlocks []uint64) scoredCandidate {
	scored := make([]scoredCandidate, len(candidates))
	bestScore := math.Inf(-1)

	for i, ep := range candidates {
		localInFlight := s.InFlight(ep.ID)
		var (
			running float64
			waiting float64
			stale   bool
		)
		if snap, ok := s.getSnapshot(ep.ID); ok {
			stale = snap.Stale
			if snap.HasData {
				running = snap.Metrics.RequestsRunning
				waiting = snap.Metrics.RequestsWaiting
			}
		}

		effectiveQueue := running + waiting + float64(localInFlight)
		if effectiveQueue < 0 {
			effectiveQueue = 0
		}

		// Express queue depth as an unclamped negative normalized score so
		// lower effectiveQueue strictly dominates at any depth while stale
		// replicas incur the configured staleness penalty.
		score := -(effectiveQueue / s.queueNorm)
		if stale {
			score -= s.cfg.StalePenalty
		}

		scored[i] = scoredCandidate{
			endpoint:      ep,
			score:         score,
			localInFlight: localInFlight,
		}
		if score > bestScore {
			bestScore = score
		}
	}

	winner := s.pickWinner(scored, bestScore)
	if s.tracker != nil && len(prefixBlocks) > 0 {
		winner.prefixRatio = s.tracker.MatchRatios(prefixBlocks, []string{winner.endpoint.ID})[winner.endpoint.ID]
	}
	return winner
}

func (s *Scheduler) selectPrefixKVAware(candidates []discovery.Endpoint, prefixBlocks []uint64) scoredCandidate {
	var matchRatios map[string]float64
	if s.tracker != nil && len(prefixBlocks) > 0 {
		ids := make([]string, len(candidates))
		for i, ep := range candidates {
			ids[i] = ep.ID
		}
		matchRatios = s.tracker.MatchRatios(prefixBlocks, ids)
	}

	scored := make([]scoredCandidate, len(candidates))
	bestScore := math.Inf(-1)

	for i, ep := range candidates {
		localInFlight := s.InFlight(ep.ID)
		prefixRatio := 0.0
		if matchRatios != nil {
			prefixRatio = matchRatios[ep.ID]
		}

		var (
			kvUtil  float64
			running float64
			waiting float64
			stale   bool
		)
		if snap, ok := s.getSnapshot(ep.ID); ok {
			stale = snap.Stale
			if snap.HasData {
				kvUtil = clamp01(snap.Metrics.KVCacheUsage)
				running = snap.Metrics.RequestsRunning
				waiting = snap.Metrics.RequestsWaiting
			}
		}

		effectiveQueue := running + waiting + float64(localInFlight)
		if effectiveQueue < 0 {
			effectiveQueue = 0
		}
		queueTerm := math.Min(1.0, effectiveQueue/s.queueNorm)

		var penalty float64
		if kvUtil > s.kvSatThreshold {
			excess := (kvUtil - s.kvSatThreshold) / (1.0 - s.kvSatThreshold)
			penalty += s.cfg.SaturationPenalty * excess * excess
		}
		if stale {
			penalty += s.cfg.StalePenalty
		}

		score := s.cfg.PrefixWeight*prefixRatio -
			s.cfg.KVWeight*kvUtil -
			s.cfg.QueueWeight*queueTerm -
			penalty

		scored[i] = scoredCandidate{
			endpoint:      ep,
			score:         score,
			prefixRatio:   prefixRatio,
			localInFlight: localInFlight,
		}
		if score > bestScore {
			bestScore = score
		}
	}

	return s.pickWinner(scored, bestScore)
}

// pickWinner chooses among all candidates within scoreEpsilon of bestScore by
// lowest localInFlight first, then rotates uniformly across only the exact
// tied winners so partial ties distribute evenly regardless of slice position.
func (s *Scheduler) pickWinner(scored []scoredCandidate, bestScore float64) scoredCandidate {
	ties := make([]scoredCandidate, 0, len(scored))
	var minInFlight int64

	for _, cand := range scored {
		if math.IsNaN(cand.score) || bestScore-cand.score > scoreEpsilon {
			continue
		}
		if len(ties) == 0 || cand.localInFlight < minInFlight {
			minInFlight = cand.localInFlight
			ties = append(ties[:0], cand)
		} else if cand.localInFlight == minInFlight {
			ties = append(ties, cand)
		}
	}

	switch len(ties) {
	case 0:
		return scored[0]
	case 1:
		return ties[0]
	default:
		idx := int((s.tieBreaker.Add(1) - 1) % uint64(len(ties)))
		return ties[idx]
	}
}

func (s *Scheduler) getSnapshot(replicaID string) (metrics.Snapshot, bool) {
	if s.store == nil {
		return metrics.Snapshot{}, false
	}
	return s.store.Get(replicaID)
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
