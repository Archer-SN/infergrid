// Package proxy implements the per-replica circuit breaker, unbuffered SSE
// reverse proxy, passive TTFT/TPOT observation, safe pre-first-byte retry,
// and health/readiness endpoints for the InferGrid router.
package proxy

import (
	"sync"
	"time"

	"github.com/Archer-SN/infergrid/router/internal/config"
	"github.com/Archer-SN/infergrid/router/internal/telemetry"
)

const (
	defaultCircuitFailureThreshold = 3
	defaultCircuitBaseBackoff      = 2 * time.Second
	defaultCircuitMaxBackoff       = 30 * time.Second
)

// BreakerState represents the circuit breaker state for a single backend
// replica. Numeric values align with Prometheus gauge
// infergrid_router_circuit_breaker_state (0=closed, 1=open, 2=half-open).
type BreakerState int

const (
	// StateClosed allows normal traffic to the replica.
	StateClosed BreakerState = telemetry.CircuitStateClosed
	// StateOpen rejects traffic until the replica's backoff window elapses.
	StateOpen BreakerState = telemetry.CircuitStateOpen
	// StateHalfOpen admits a single concurrent probe request to test recovery.
	StateHalfOpen BreakerState = telemetry.CircuitStateHalfOpen
)

// String returns a human-readable circuit state label.
func (s BreakerState) String() string {
	switch s {
	case StateClosed:
		return "closed"
	case StateOpen:
		return "open"
	case StateHalfOpen:
		return "half-open"
	default:
		return "unknown"
	}
}

type replicaBreaker struct {
	state         BreakerState
	failures      int
	backoffExp    int
	openUntil     time.Time
	probeInFlight bool
}

// Breaker tracks per-replica circuit breaker state with exponential backoff
// and single-probe half-open recovery. All exported methods are safe for
// concurrent use.
type Breaker struct {
	// OnStateChange is invoked outside internal locks whenever a replica's
	// circuit state transitions. When set directly, configure before concurrent use.
	OnStateChange func(replicaID string, state BreakerState)

	failureThreshold int
	baseBackoff      time.Duration
	maxBackoff       time.Duration
	now              func() time.Time

	mu       sync.Mutex
	replicas map[string]*replicaBreaker
}

// NewBreaker constructs a Breaker configured from cfg using wall-clock time.
func NewBreaker(cfg config.ProxyConfig, onStateChange func(replicaID string, state BreakerState)) *Breaker {
	return NewBreakerWithClock(cfg, onStateChange, time.Now)
}

// NewBreakerWithClock constructs a Breaker with an injectable clock for
// deterministic unit testing.
func NewBreakerWithClock(
	cfg config.ProxyConfig,
	onStateChange func(replicaID string, state BreakerState),
	now func() time.Time,
) *Breaker {
	threshold := cfg.CircuitFailureThreshold
	if threshold < 1 {
		threshold = defaultCircuitFailureThreshold
	}
	base := cfg.CircuitBaseBackoff
	if base <= 0 {
		base = defaultCircuitBaseBackoff
	}
	maxBackoff := cfg.CircuitMaxBackoff
	if maxBackoff <= 0 {
		maxBackoff = defaultCircuitMaxBackoff
	}
	if maxBackoff < base {
		maxBackoff = base
	}
	if now == nil {
		now = time.Now
	}

	return &Breaker{
		OnStateChange:    onStateChange,
		failureThreshold: threshold,
		baseBackoff:      base,
		maxBackoff:       maxBackoff,
		now:              now,
		replicas:         make(map[string]*replicaBreaker),
	}
}

// IsAvailable performs a read-only check of whether replicaID can currently
// accept traffic or a half-open recovery probe without mutating breaker state
// or consuming a half-open probe slot. Use IsAvailable for /readyz checks and
// candidate pre-filtering before calling Allow on the selected replica.
func (b *Breaker) IsAvailable(replicaID string) bool {
	if replicaID == "" {
		return false
	}

	b.mu.Lock()
	defer b.mu.Unlock()

	rb := b.replicas[replicaID]
	if rb == nil || rb.state == StateClosed {
		return true
	}
	switch rb.state {
	case StateOpen:
		return !b.now().Before(rb.openUntil)
	case StateHalfOpen:
		return !rb.probeInFlight
	default:
		return false
	}
}

// Allow decides whether a request may be dispatched to replicaID.
// When an Open replica's backoff has elapsed, Allow atomically transitions it
// to HalfOpen and claims the single concurrent probe slot; callers that obtain
// true MUST subsequently invoke RecordSuccess, RecordFailure, or CancelProbe.
func (b *Breaker) Allow(replicaID string) bool {
	if replicaID == "" {
		return false
	}

	b.mu.Lock()
	rb := b.replicas[replicaID]
	if rb == nil || rb.state == StateClosed {
		b.mu.Unlock()
		return true
	}

	switch rb.state {
	case StateOpen:
		if b.now().Before(rb.openUntil) {
			b.mu.Unlock()
			return false
		}
		rb.state = StateHalfOpen
		rb.probeInFlight = true
		cb := b.OnStateChange
		b.mu.Unlock()
		if cb != nil {
			cb(replicaID, StateHalfOpen)
		}
		return true
	case StateHalfOpen:
		if rb.probeInFlight {
			b.mu.Unlock()
			return false
		}
		rb.probeInFlight = true
		b.mu.Unlock()
		return true
	default:
		b.mu.Unlock()
		return false
	}
}

// RecordSuccess transitions replicaID to StateClosed, resetting its consecutive
// failure streak, backoff exponent, and half-open probe flag.
func (b *Breaker) RecordSuccess(replicaID string) {
	if replicaID == "" {
		return
	}

	b.mu.Lock()
	rb := b.replicas[replicaID]
	if rb == nil {
		b.mu.Unlock()
		return
	}
	prev := rb.state
	rb.state = StateClosed
	rb.failures = 0
	rb.backoffExp = 0
	rb.openUntil = time.Time{}
	rb.probeInFlight = false
	cb := b.OnStateChange
	b.mu.Unlock()

	if prev != StateClosed && cb != nil {
		cb(replicaID, StateClosed)
	}
}

// RecordFailure increments replicaID's consecutive failure count. If replicaID
// is currently HalfOpen or reaches failureThreshold while Closed, it transitions
// to StateOpen with exponential backoff capped at maxBackoff.
func (b *Breaker) RecordFailure(replicaID string) {
	if replicaID == "" {
		return
	}

	b.mu.Lock()
	rb := b.replicas[replicaID]
	if rb == nil {
		rb = &replicaBreaker{state: StateClosed}
		b.replicas[replicaID] = rb
	}

	prev := rb.state
	rb.failures++

	switch rb.state {
	case StateHalfOpen:
		backoff := b.computeBackoff(rb.backoffExp)
		if backoff < b.maxBackoff {
			rb.backoffExp++
		}
		rb.openUntil = b.now().Add(backoff)
		rb.state = StateOpen
		rb.probeInFlight = false
	case StateClosed:
		if rb.failures >= b.failureThreshold {
			backoff := b.computeBackoff(rb.backoffExp)
			if backoff < b.maxBackoff {
				rb.backoffExp++
			}
			rb.openUntil = b.now().Add(backoff)
			rb.state = StateOpen
			rb.probeInFlight = false
		}
	case StateOpen:
		// Already open; ignore concurrent straggler failures so they do not
		// advance exponential backoff before a half-open probe is attempted.
	}

	next := rb.state
	cb := b.OnStateChange
	b.mu.Unlock()

	if next != prev && cb != nil {
		cb(replicaID, next)
	}
}

// CancelProbe releases an in-flight half-open probe slot without changing
// circuit state when an admitted request aborts before observing a backend
// outcome (for example, downstream client disconnect prior to upstream reply).
func (b *Breaker) CancelProbe(replicaID string) {
	if replicaID == "" {
		return
	}

	b.mu.Lock()
	if rb := b.replicas[replicaID]; rb != nil && rb.state == StateHalfOpen {
		rb.probeInFlight = false
	}
	b.mu.Unlock()
}

// State returns the current circuit breaker state for replicaID. Unknown
// replicas default to StateClosed without allocating map entries.
func (b *Breaker) State(replicaID string) BreakerState {
	if replicaID == "" {
		return StateClosed
	}

	b.mu.Lock()
	defer b.mu.Unlock()

	rb := b.replicas[replicaID]
	if rb == nil {
		return StateClosed
	}
	return rb.state
}

// RemoveReplica deletes retired replicaID state from the breaker map when
// service discovery removes a pod, preventing unbounded memory growth.
func (b *Breaker) RemoveReplica(replicaID string) {
	if replicaID == "" {
		return
	}

	b.mu.Lock()
	delete(b.replicas, replicaID)
	b.mu.Unlock()
}

func (b *Breaker) computeBackoff(exp int) time.Duration {
	backoff := b.baseBackoff
	for range exp {
		if backoff >= b.maxBackoff || backoff > b.maxBackoff/2 {
			return b.maxBackoff
		}
		backoff *= 2
	}
	if backoff > b.maxBackoff {
		return b.maxBackoff
	}
	return backoff
}
