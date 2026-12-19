package prefix

import (
	"container/list"
	"math"
	"sync"

	"github.com/Archer-SN/infergrid/router/internal/config"
)

const (
	defaultMaxBlocksPerReplica       = 4096
	defaultEvictionPressureThreshold = 0.85
	kvPressureBaselineOffset         = 0.05
	minKVKeepFraction                = 0.10
)

type trieNode struct {
	key      uint64
	parent   *trieNode
	children map[uint64]*trieNode
	replicas map[string]struct{}
}

type replicaState struct {
	// Front holds the most-recently-used parent block; Back holds the oldest
	// leaf block so eviction always removes tail blocks before ancestor blocks.
	lru   *list.List
	index map[*trieNode]*list.Element
}

// Tracker models per-replica KV-cache prefix residency using a fixed-stride
// block-prefix trie paired with a bounded, pressure-responsive per-replica LRU.
// All exported methods are safe for concurrent use.
type Tracker struct {
	mu                        sync.RWMutex
	root                      *trieNode
	replicas                  map[string]*replicaState
	maxBlocksPerReplica       int
	evictionPressureThreshold float64
	nodeCount                 int
}

// NewTracker constructs a Tracker sized and configured according to cfg.
func NewTracker(cfg config.PrefixConfig) *Tracker {
	maxBlocks := cfg.MaxBlocksPerReplica
	if maxBlocks <= 0 {
		maxBlocks = defaultMaxBlocksPerReplica
	}
	threshold := cfg.EvictionPressureThreshold
	if !(threshold > 0 && threshold < 1) {
		threshold = defaultEvictionPressureThreshold
	}
	return &Tracker{
		root: &trieNode{
			children: make(map[uint64]*trieNode),
		},
		replicas:                  make(map[string]*replicaState),
		maxBlocksPerReplica:       maxBlocks,
		evictionPressureThreshold: threshold,
	}
}

// Record inserts or refreshes the contiguous prefix block chain for replicaID
// and evicts oldest LRU entries whenever replicaID exceeds MaxBlocksPerReplica,
// pruning empty trie branches upward so memory remains strictly bounded.
func (t *Tracker) Record(replicaID string, blocks []uint64) {
	if replicaID == "" || len(blocks) == 0 {
		return
	}
	if len(blocks) > t.maxBlocksPerReplica {
		blocks = blocks[:t.maxBlocksPerReplica]
	}

	t.mu.Lock()
	defer t.mu.Unlock()

	state := t.replicas[replicaID]
	if state == nil {
		state = &replicaState{
			lru:   list.New(),
			index: make(map[*trieNode]*list.Element),
		}
		t.replicas[replicaID] = state
	}

	path := make([]*trieNode, len(blocks))
	curr := t.root
	for i, blockHash := range blocks {
		next := curr.children[blockHash]
		if next == nil {
			next = &trieNode{
				key:      blockHash,
				parent:   curr,
				children: make(map[uint64]*trieNode),
				replicas: make(map[string]struct{}),
			}
			curr.children[blockHash] = next
			t.nodeCount++
		}
		next.replicas[replicaID] = struct{}{}
		path[i] = next
		curr = next
	}

	// Touch nodes leaf-to-root so every ancestor sits strictly closer to the
	// LRU front than its descendants. Evicting from Back therefore always drops
	// leaf/tail blocks first, preserving contiguous cached prefixes.
	for i := len(path) - 1; i >= 0; i-- {
		node := path[i]
		if elem, ok := state.index[node]; ok {
			state.lru.MoveToFront(elem)
		} else {
			state.index[node] = state.lru.PushFront(node)
		}
	}

	t.evictToTargetLocked(replicaID, state, t.maxBlocksPerReplica)
}

// MatchRatios computes the longest contiguous prefix match ratio in [0.0, 1.0]
// for every replica in candidates in O(len(blocks)) trie hops.
func (t *Tracker) MatchRatios(blocks []uint64, candidates []string) map[string]float64 {
	ratios := make(map[string]float64, len(candidates))
	if len(candidates) == 0 {
		return ratios
	}

	active := make([]string, 0, len(candidates))
	for _, id := range candidates {
		if _, seen := ratios[id]; !seen {
			ratios[id] = 0.0
			active = append(active, id)
		}
	}
	if len(blocks) == 0 {
		return ratios
	}

	t.mu.RLock()
	defer t.mu.RUnlock()

	total := float64(len(blocks))
	curr := t.root
	for i, blockHash := range blocks {
		next := curr.children[blockHash]
		if next == nil {
			break
		}
		// Only candidates still active at depth i can advance to depth i+1,
		// enforcing strict contiguous prefix matching from block 0.
		n := 0
		for _, id := range active {
			if _, ok := next.replicas[id]; ok {
				ratios[id] = float64(i+1) / total
				active[n] = id
				n++
			}
		}
		active = active[:n]
		if len(active) == 0 {
			break
		}
		curr = next
	}
	return ratios
}

// ApplyKVPressure idempotently clamps replicaID's shadow LRU capacity when live
// vLLM KV-cache utilization reaches or exceeds EvictionPressureThreshold.
// Repeated calls at steady pressure do not shrink the cache below the computed
// target capacity, preventing geometric cache drain across 500 ms metric polls.
func (t *Tracker) ApplyKVPressure(replicaID string, kvUsage float64) {
	if replicaID == "" || math.IsNaN(kvUsage) || kvUsage < t.evictionPressureThreshold {
		return
	}

	baseline := math.Max(0.0, t.evictionPressureThreshold-kvPressureBaselineOffset)
	keepFraction := 1.0 - (kvUsage - baseline)
	if keepFraction < minKVKeepFraction {
		keepFraction = minKVKeepFraction
	} else if keepFraction > 1.0 {
		keepFraction = 1.0
	}
	// Add 1e-9 epsilon before Floor to absorb 1-ULP IEEE-754 drift (for example,
	// 0.85 - 0.05 = 0.7999999999999999) without rounding up genuine fractions.
	target := int(math.Floor(keepFraction*float64(t.maxBlocksPerReplica) + 1e-9))

	t.mu.Lock()
	defer t.mu.Unlock()

	state := t.replicas[replicaID]
	if state == nil {
		return
	}
	t.evictToTargetLocked(replicaID, state, target)
}

// RemoveReplica purges all prefix memberships belonging to replicaID, prunes
// any empty trie branches upward, and releases replicaID's LRU state.
func (t *Tracker) RemoveReplica(replicaID string) {
	if replicaID == "" {
		return
	}

	t.mu.Lock()
	defer t.mu.Unlock()

	state := t.replicas[replicaID]
	if state == nil {
		return
	}
	for elem := state.lru.Back(); elem != nil; elem = elem.Prev() {
		node := elem.Value.(*trieNode)
		delete(node.replicas, replicaID)
		t.pruneUpwardLocked(node)
	}
	delete(t.replicas, replicaID)
}

// CachedBlocks returns the current number of prefix blocks tracked for replicaID.
func (t *Tracker) CachedBlocks(replicaID string) int {
	t.mu.RLock()
	defer t.mu.RUnlock()

	state := t.replicas[replicaID]
	if state == nil {
		return 0
	}
	return state.lru.Len()
}

// TrieNodeCount returns the number of active non-root nodes currently allocated
// in the prefix trie.
func (t *Tracker) TrieNodeCount() int {
	t.mu.RLock()
	defer t.mu.RUnlock()

	return t.nodeCount
}

func (t *Tracker) evictToTargetLocked(replicaID string, state *replicaState, target int) {
	if target < 0 {
		target = 0
	}
	for state.lru.Len() > target {
		oldest := state.lru.Back()
		if oldest == nil {
			break
		}
		state.lru.Remove(oldest)
		node := oldest.Value.(*trieNode)
		delete(state.index, node)
		delete(node.replicas, replicaID)
		t.pruneUpwardLocked(node)
	}
}

func (t *Tracker) pruneUpwardLocked(node *trieNode) {
	for node != nil && node != t.root {
		if len(node.replicas) > 0 || len(node.children) > 0 {
			return
		}
		parent := node.parent
		if parent != nil {
			delete(parent.children, node.key)
		}
		node.parent = nil
		t.nodeCount--
		node = parent
	}
}
