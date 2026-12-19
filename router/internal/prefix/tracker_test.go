package prefix

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"hash/fnv"
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/Archer-SN/infergrid/router/internal/config"
)

func TestExtractAndChunk_ChatAndCompletions(t *testing.T) {
	t.Parallel()

	longText := strings.Repeat("The quick brown fox jumps over the lazy dog. ", 6) // 270 bytes

	tests := []struct {
		name           string
		body           string
		blockSizeBytes int
		maxPrefixBytes int
		wantNonEmpty   bool
		minBlocks      int
		maxBlocks      int
	}{
		{
			name:           "chat string content",
			body:           fmt.Sprintf(`{"model":"qwen-7b","messages":[{"role":"system","content":%q},{"role":"user","content":"Summarize this."}]}`, longText),
			blockSizeBytes: 64,
			maxPrefixBytes: 4096,
			wantNonEmpty:   true,
			minBlocks:      4,
			maxBlocks:      6,
		},
		{
			name: "chat multimodal content parts",
			body: fmt.Sprintf(
				`{"model":"qwen-7b","messages":[{"role":"system","content":[{"type":"text","text":%q},{"type":"image_url","image_url":{"url":"https://example.com/img.png"}}]},{"role":"user","content":[{"type":"text","text":"Describe the scene."}]}]}`,
				longText,
			),
			blockSizeBytes: 64,
			maxPrefixBytes: 4096,
			wantNonEmpty:   true,
			minBlocks:      4,
			maxBlocks:      6,
		},
		{
			name:           "completions string prompt",
			body:           fmt.Sprintf(`{"model":"qwen-7b","prompt":%q}`, longText),
			blockSizeBytes: 64,
			maxPrefixBytes: 4096,
			wantNonEmpty:   true,
			minBlocks:      4,
			maxBlocks:      5,
		},
		{
			name:           "completions string array prompt",
			body:           fmt.Sprintf(`{"model":"qwen-7b","prompt":[%q,"follow up question"]}`, longText),
			blockSizeBytes: 64,
			maxPrefixBytes: 4096,
			wantNonEmpty:   true,
			minBlocks:      4,
			maxBlocks:      6,
		},
		{
			name:           "short prompt >= 8 bytes yields single trailing block",
			body:           `{"prompt":"Hello infergrid world!"}`,
			blockSizeBytes: 64,
			maxPrefixBytes: 4096,
			wantNonEmpty:   true,
			minBlocks:      1,
			maxBlocks:      1,
		},
		{
			name:           "maxPrefixBytes cap limits output blocks",
			body:           fmt.Sprintf(`{"prompt":%q}`, strings.Repeat("a", 1024)),
			blockSizeBytes: 64,
			maxPrefixBytes: 128,
			wantNonEmpty:   true,
			minBlocks:      2,
			maxBlocks:      2,
		},
		{
			name:           "non-JSON body returns nil",
			body:           `not json at all <<<`,
			blockSizeBytes: 64,
			maxPrefixBytes: 4096,
			wantNonEmpty:   false,
		},
		{
			name:           "empty body returns nil",
			body:           ``,
			blockSizeBytes: 64,
			maxPrefixBytes: 4096,
			wantNonEmpty:   false,
		},
		{
			name:           "empty JSON object returns nil",
			body:           `{}`,
			blockSizeBytes: 64,
			maxPrefixBytes: 4096,
			wantNonEmpty:   false,
		},
		{
			name:           "model only without prompt or messages returns nil",
			body:           `{"model":"qwen-7b"}`,
			blockSizeBytes: 64,
			maxPrefixBytes: 4096,
			wantNonEmpty:   false,
		},
		{
			name:           "empty messages array returns nil",
			body:           `{"model":"qwen-7b","messages":[]}`,
			blockSizeBytes: 64,
			maxPrefixBytes: 4096,
			wantNonEmpty:   false,
		},
		{
			name:           "messages with empty content returns nil",
			body:           `{"model":"qwen-7b","messages":[{"role":"user","content":""}]}`,
			blockSizeBytes: 64,
			maxPrefixBytes: 4096,
			wantNonEmpty:   false,
		},
		{
			name:           "empty prompt string returns nil",
			body:           `{"model":"qwen-7b","prompt":""}`,
			blockSizeBytes: 64,
			maxPrefixBytes: 4096,
			wantNonEmpty:   false,
		},
		{
			name:           "too short prompt below 8 bytes returns nil",
			body:           `{"prompt":"hi"}`,
			blockSizeBytes: 64,
			maxPrefixBytes: 4096,
			wantNonEmpty:   false,
		},
		{
			name:           "invalid blockSizeBytes returns nil",
			body:           fmt.Sprintf(`{"prompt":%q}`, longText),
			blockSizeBytes: 0,
			maxPrefixBytes: 4096,
			wantNonEmpty:   false,
		},
		{
			name:           "invalid maxPrefixBytes returns nil",
			body:           fmt.Sprintf(`{"prompt":%q}`, longText),
			blockSizeBytes: 64,
			maxPrefixBytes: 0,
			wantNonEmpty:   false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			bodyBytes := []byte(tc.body)
			origCopy := append([]byte(nil), bodyBytes...)

			got := ExtractAndChunk(bodyBytes, tc.blockSizeBytes, tc.maxPrefixBytes)

			if !bytes.Equal(bodyBytes, origCopy) {
				t.Fatalf("ExtractAndChunk mutated caller body slice")
			}
			if !tc.wantNonEmpty {
				if len(got) != 0 {
					t.Fatalf("expected nil/empty blocks, got %d blocks: %v", len(got), got)
				}
				return
			}
			if len(got) < tc.minBlocks || len(got) > tc.maxBlocks {
				t.Fatalf("got %d blocks, expected in [%d, %d]", len(got), tc.minBlocks, tc.maxBlocks)
			}
		})
	}
}

func TestExtractAndChunk_MultimodalMatchesStringContent(t *testing.T) {
	t.Parallel()

	sysPrompt := strings.Repeat("You are an expert distributed systems engineer. ", 5)
	strBody := []byte(fmt.Sprintf(
		`{"model":"qwen-7b","messages":[{"role":"system","content":%q},{"role":"user","content":"Explain Paxos."}]}`,
		sysPrompt,
	))
	partsBody := []byte(fmt.Sprintf(
		`{"model":"qwen-7b","messages":[{"role":"system","content":[{"type":"text","text":%q}]},{"role":"user","content":[{"type":"text","text":"Explain Paxos."}]}]}`,
		sysPrompt,
	))

	gotStr := ExtractAndChunk(strBody, 64, 4096)
	gotParts := ExtractAndChunk(partsBody, 64, 4096)

	if len(gotStr) == 0 || len(gotStr) != len(gotParts) {
		t.Fatalf("block lengths differ: string=%d, parts=%d", len(gotStr), len(gotParts))
	}
	for i := range gotStr {
		if gotStr[i] != gotParts[i] {
			t.Fatalf("block %d hash mismatch: string=%x, parts=%x", i, gotStr[i], gotParts[i])
		}
	}
}

func TestExtractAndChunk_SharedSystemPromptAndCausalChaining(t *testing.T) {
	t.Parallel()

	// 256-byte shared system prompt -> spans at least 4 full 64-byte blocks.
	sysPrompt := strings.Repeat("SYSTEM_CONTEXT_SHARED_PREFIX_BLOCK_0123456789ABCDEF_", 5) // 260 bytes

	req1 := []byte(fmt.Sprintf(
		`{"model":"qwen-7b","messages":[{"role":"system","content":%q},{"role":"user","content":"Question Alpha about Kubernetes EndpointSlices"}]}`,
		sysPrompt,
	))
	req2 := []byte(fmt.Sprintf(
		`{"model":"qwen-7b","messages":[{"role":"system","content":%q},{"role":"user","content":"Question Beta about PagedAttention KV blocks"}]}`,
		sysPrompt,
	))

	h1 := ExtractAndChunk(req1, 64, 4096)
	h2 := ExtractAndChunk(req2, 64, 4096)

	if len(h1) < 5 || len(h2) < 5 {
		t.Fatalf("expected >= 5 blocks for both requests, got %d and %d", len(h1), len(h2))
	}

	// First 4 full 64-byte blocks lie entirely within model + system prompt.
	for i := range 4 {
		if h1[i] != h2[i] {
			t.Fatalf("leading block %d differed on shared system prompt: %x != %x", i, h1[i], h2[i])
		}
	}

	// Final block contains diverging user queries and must differ.
	if h1[len(h1)-1] == h2[len(h2)-1] {
		t.Fatalf("expected final block hashes to differ for distinct user queries")
	}

	// Verify exact chained FNV-1a semantics on a controlled 2-block completion prompt without model.
	block0 := strings.Repeat("A", 64)
	block1 := strings.Repeat("B", 64)
	promptBody := []byte(fmt.Sprintf(`{"prompt":%q}`, block0+block1))
	got := ExtractAndChunk(promptBody, 64, 4096)
	if len(got) != 2 {
		t.Fatalf("expected 2 blocks, got %d", len(got))
	}

	fnv0 := fnv.New64a()
	_, _ = fnv0.Write([]byte(block0))
	want0 := fnv0.Sum64()

	var prevLE [8]byte
	binary.LittleEndian.PutUint64(prevLE[:], want0)
	fnv1 := fnv.New64a()
	_, _ = fnv1.Write(prevLE[:])
	_, _ = fnv1.Write([]byte(block1))
	want1 := fnv1.Sum64()

	if got[0] != want0 || got[1] != want1 {
		t.Fatalf("chained FNV-1a mismatch: got [%x, %x], want [%x, %x]", got[0], got[1], want0, want1)
	}

	// Causal prefix commitment: changing block0 while keeping block1 identical MUST change block1's hash.
	otherPrompt := []byte(fmt.Sprintf(`{"prompt":%q}`, strings.Repeat("C", 64)+block1))
	gotOther := ExtractAndChunk(otherPrompt, 64, 4096)
	if len(gotOther) != 2 {
		t.Fatalf("expected 2 blocks for otherPrompt, got %d", len(gotOther))
	}
	if gotOther[1] == got[1] {
		t.Fatalf("expected block 1 hash to commit causally to block 0, but hashes collided: %x", gotOther[1])
	}
}

func TestTracker_MatchRatios(t *testing.T) {
	t.Parallel()

	tr := NewTracker(config.PrefixConfig{
		BlockSizeBytes:            64,
		MaxPrefixBytes:            4096,
		MaxBlocksPerReplica:       64,
		EvictionPressureThreshold: 0.85,
	})

	tr.Record("r1", []uint64{10, 20, 30, 40})
	tr.Record("r2", []uint64{10, 20, 99, 88})
	tr.Record("r3", []uint64{77, 20, 30, 40}) // diverges at block 0 -> contiguous match must be 0.0

	candidates := []string{"r1", "r2", "r3", "r4"}
	ratios := tr.MatchRatios([]uint64{10, 20, 30, 40}, candidates)

	want := map[string]float64{
		"r1": 1.0,
		"r2": 0.5,
		"r3": 0.0,
		"r4": 0.0,
	}
	if len(ratios) != len(want) {
		t.Fatalf("got %d entries, want %d: %v", len(ratios), len(want), ratios)
	}
	for id, wantVal := range want {
		if math.Abs(ratios[id]-wantVal) > 1e-9 {
			t.Errorf("replica %s ratio = %v, want %v", id, ratios[id], wantVal)
		}
	}

	// Empty blocks must return 0.0 for all candidates.
	emptyRatios := tr.MatchRatios(nil, candidates)
	for _, id := range candidates {
		if emptyRatios[id] != 0.0 {
			t.Errorf("empty blocks: replica %s ratio = %v, want 0.0", id, emptyRatios[id])
		}
	}
}

func TestTracker_LRUEvictionAndTriePruning(t *testing.T) {
	t.Parallel()

	tr := NewTracker(config.PrefixConfig{
		BlockSizeBytes:            64,
		MaxPrefixBytes:            4096,
		MaxBlocksPerReplica:       6,
		EvictionPressureThreshold: 0.85,
	})

	if tr.TrieNodeCount() != 0 {
		t.Fatalf("fresh tracker TrieNodeCount = %d, want 0", tr.TrieNodeCount())
	}

	// Insert 4-block prefix A on r1.
	tr.Record("r1", []uint64{1, 2, 3, 4})
	if got := tr.CachedBlocks("r1"); got != 4 {
		t.Fatalf("CachedBlocks(r1) = %d, want 4", got)
	}
	if got := tr.TrieNodeCount(); got != 4 {
		t.Fatalf("TrieNodeCount = %d, want 4", got)
	}

	// Insert 4-block prefix B on r1 -> total 8 exceeds cap 6 -> evicts 2 oldest blocks from A (tail blocks 4, 3).
	tr.Record("r1", []uint64{5, 6, 7, 8})
	if got := tr.CachedBlocks("r1"); got != 6 {
		t.Fatalf("CachedBlocks(r1) = %d, want 6", got)
	}
	if got := tr.TrieNodeCount(); got != 6 {
		t.Fatalf("TrieNodeCount = %d, want 6 (pruned 2 dead leaves)", got)
	}

	// Contiguous prefix [1, 2] of A should remain intact (0.50 ratio), while B is 1.0.
	if rA := tr.MatchRatios([]uint64{1, 2, 3, 4}, []string{"r1"})["r1"]; math.Abs(rA-0.5) > 1e-9 {
		t.Fatalf("MatchRatio(A) = %v, want 0.5", rA)
	}
	if rB := tr.MatchRatios([]uint64{5, 6, 7, 8}, []string{"r1"})["r1"]; math.Abs(rB-1.0) > 1e-9 {
		t.Fatalf("MatchRatio(B) = %v, want 1.0", rB)
	}

	// Record r2 sharing prefix B so B's nodes cannot be pruned when r1 evicts B.
	tr.Record("r2", []uint64{5, 6, 7, 8})
	if got := tr.TrieNodeCount(); got != 6 {
		t.Fatalf("TrieNodeCount with shared prefix = %d, want 6", got)
	}

	// Record 6-block prefix C on r1 -> completely evicts A and B from r1.
	// A's remaining 2 nodes must be pruned (only r1 had them), while B's 4 nodes stay for r2.
	tr.Record("r1", []uint64{101, 102, 103, 104, 105, 106})
	if got := tr.CachedBlocks("r1"); got != 6 {
		t.Fatalf("CachedBlocks(r1) = %d, want 6", got)
	}
	if got := tr.TrieNodeCount(); got != 10 { // 6 (C on r1) + 4 (B on r2)
		t.Fatalf("TrieNodeCount = %d, want 10", got)
	}
	if rA := tr.MatchRatios([]uint64{1, 2, 3, 4}, []string{"r1"})["r1"]; rA != 0.0 {
		t.Fatalf("MatchRatio(A) after full eviction = %v, want 0.0", rA)
	}
	if rB := tr.MatchRatios([]uint64{5, 6, 7, 8}, []string{"r1", "r2"}); rB["r1"] != 0.0 || rB["r2"] != 1.0 {
		t.Fatalf("MatchRatio(B) = %v, want r1=0.0 r2=1.0", rB)
	}
}

func TestTracker_ApplyKVPressure_IdempotentClamp(t *testing.T) {
	t.Parallel()

	tr := NewTracker(config.PrefixConfig{
		BlockSizeBytes:            64,
		MaxPrefixBytes:            65536,
		MaxBlocksPerReplica:       100,
		EvictionPressureThreshold: 0.85,
	})

	// Populate 100 blocks (10 distinct prefixes of length 10) for r1.
	for p := range 10 {
		blocks := make([]uint64, 10)
		for i := range 10 {
			blocks[i] = uint64(p*100 + i + 1)
		}
		tr.Record("r1", blocks)
	}
	if got := tr.CachedBlocks("r1"); got != 100 {
		t.Fatalf("initial CachedBlocks(r1) = %d, want 100", got)
	}
	if got := tr.TrieNodeCount(); got != 100 {
		t.Fatalf("initial TrieNodeCount = %d, want 100", got)
	}

	// Unknown replica -> no-op.
	tr.ApplyKVPressure("unknown", 0.95)
	if got := tr.CachedBlocks("r1"); got != 100 {
		t.Fatalf("unknown replica affected r1: got %d, want 100", got)
	}

	// Below threshold (0.84 < 0.85) -> no-op.
	tr.ApplyKVPressure("r1", 0.84)
	if got := tr.CachedBlocks("r1"); got != 100 {
		t.Fatalf("below threshold evicted blocks: got %d, want 100", got)
	}

	// NaN -> no-op.
	tr.ApplyKVPressure("r1", math.NaN())
	if got := tr.CachedBlocks("r1"); got != 100 {
		t.Fatalf("NaN usage evicted blocks: got %d, want 100", got)
	}

	// First call at 0.92 -> keepFraction = 1.0 - (0.92 - 0.80) = 0.88 -> target = 88.
	tr.ApplyKVPressure("r1", 0.92)
	if got := tr.CachedBlocks("r1"); got != 88 {
		t.Fatalf("first ApplyKVPressure(0.92): CachedBlocks = %d, want 88", got)
	}
	if got := tr.TrieNodeCount(); got != 88 {
		t.Fatalf("first ApplyKVPressure(0.92): TrieNodeCount = %d, want 88", got)
	}

	// Repeated calls at steady 0.92 MUST be strictly idempotent (no geometric drain).
	for i := range 5 {
		tr.ApplyKVPressure("r1", 0.92)
		if got := tr.CachedBlocks("r1"); got != 88 {
			t.Fatalf("repeat %d ApplyKVPressure(0.92): CachedBlocks = %d, want 88 (must not drain further)", i+2, got)
		}
		if got := tr.TrieNodeCount(); got != 88 {
			t.Fatalf("repeat %d ApplyKVPressure(0.92): TrieNodeCount = %d, want 88", i+2, got)
		}
	}

	// Rising pressure to 0.95 -> keepFraction = 0.85 -> target = 85.
	tr.ApplyKVPressure("r1", 0.95)
	if got := tr.CachedBlocks("r1"); got != 85 {
		t.Fatalf("ApplyKVPressure(0.95): CachedBlocks = %d, want 85", got)
	}
	if got := tr.TrieNodeCount(); got != 85 {
		t.Fatalf("ApplyKVPressure(0.95): TrieNodeCount = %d, want 85", got)
	}

	// Lower pressure above threshold (0.90 -> target 90 > current 85) must not evict anything.
	tr.ApplyKVPressure("r1", 0.90)
	if got := tr.CachedBlocks("r1"); got != 85 {
		t.Fatalf("ApplyKVPressure(0.90) with 85 blocks: CachedBlocks = %d, want 85", got)
	}

	// Extreme pressure clamps keepFraction to floor 0.10 -> target = 10.
	tr.ApplyKVPressure("r1", 2.0)
	if got := tr.CachedBlocks("r1"); got != 10 {
		t.Fatalf("ApplyKVPressure(2.0): CachedBlocks = %d, want 10", got)
	}
	if got := tr.TrieNodeCount(); got != 10 {
		t.Fatalf("ApplyKVPressure(2.0): TrieNodeCount = %d, want 10", got)
	}
}

func TestTracker_RemoveReplica(t *testing.T) {
	t.Parallel()

	tr := NewTracker(config.PrefixConfig{
		BlockSizeBytes:            64,
		MaxPrefixBytes:            4096,
		MaxBlocksPerReplica:       64,
		EvictionPressureThreshold: 0.85,
	})

	tr.Record("r1", []uint64{1, 2, 3, 4})
	tr.Record("r2", []uint64{1, 2, 5, 6})
	// Shared: [1, 2]; r1-only: [3, 4]; r2-only: [5, 6] => 6 total nodes.
	if got := tr.TrieNodeCount(); got != 6 {
		t.Fatalf("TrieNodeCount = %d, want 6", got)
	}

	tr.RemoveReplica("r1")
	if got := tr.CachedBlocks("r1"); got != 0 {
		t.Fatalf("CachedBlocks(r1) after remove = %d, want 0", got)
	}
	if got := tr.TrieNodeCount(); got != 4 {
		t.Fatalf("TrieNodeCount after removing r1 = %d, want 4", got)
	}
	ratios := tr.MatchRatios([]uint64{1, 2, 5, 6}, []string{"r1", "r2"})
	if ratios["r1"] != 0.0 || ratios["r2"] != 1.0 {
		t.Fatalf("unexpected ratios after removing r1: %v", ratios)
	}

	// Removing unknown replica is a safe no-op.
	tr.RemoveReplica("nonexistent")

	tr.RemoveReplica("r2")
	if got := tr.CachedBlocks("r2"); got != 0 {
		t.Fatalf("CachedBlocks(r2) after remove = %d, want 0", got)
	}
	if got := tr.TrieNodeCount(); got != 0 {
		t.Fatalf("TrieNodeCount after removing all replicas = %d, want 0", got)
	}
}

func TestTracker_EdgeCasesAndDefaults(t *testing.T) {
	t.Parallel()

	// Zero-value config falls back to production defaults safely.
	trDefault := NewTracker(config.PrefixConfig{})
	trDefault.Record("", []uint64{1, 2})
	trDefault.Record("r1", nil)
	trDefault.RemoveReplica("")
	if trDefault.TrieNodeCount() != 0 {
		t.Fatalf("expected 0 nodes after no-op calls, got %d", trDefault.TrieNodeCount())
	}
	if got := trDefault.MatchRatios([]uint64{1, 2}, nil); len(got) != 0 {
		t.Fatalf("expected empty map for nil candidates, got %v", got)
	}

	// Recording a single sequence longer than MaxBlocksPerReplica must retain
	// the leading contiguous prefix and prune the trailing overflow blocks.
	trSmall := NewTracker(config.PrefixConfig{
		MaxBlocksPerReplica:       3,
		EvictionPressureThreshold: 0.85,
	})
	trSmall.Record("r1", []uint64{10, 20, 30, 40, 50})
	if got := trSmall.CachedBlocks("r1"); got != 3 {
		t.Fatalf("CachedBlocks(r1) = %d, want 3", got)
	}
	if got := trSmall.TrieNodeCount(); got != 3 {
		t.Fatalf("TrieNodeCount = %d, want 3", got)
	}
	ratios := trSmall.MatchRatios([]uint64{10, 20, 30, 40, 50}, []string{"r1", "r1"})
	if math.Abs(ratios["r1"]-0.6) > 1e-9 {
		t.Fatalf("expected leading 3/5 (0.6) match ratio, got %v", ratios["r1"])
	}

	// Re-recording an existing prefix refreshes its LRU order without duplicating nodes.
	trSmall.Record("r1", []uint64{10, 20, 30})
	if got := trSmall.CachedBlocks("r1"); got != 3 || trSmall.TrieNodeCount() != 3 {
		t.Fatalf("re-recording altered counts: cached=%d nodes=%d", trSmall.CachedBlocks("r1"), trSmall.TrieNodeCount())
	}

	// Null prompt, null content, and image-only multimodal messages return nil.
	for _, body := range []string{
		`{"prompt":null}`,
		`{"prompt":["",""]}`,
		`{"messages":[{"role":"user","content":null}]}`,
		`{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}`,
	} {
		if got := ExtractAndChunk([]byte(body), 64, 4096); len(got) != 0 {
			t.Errorf("ExtractAndChunk(%s) = %v, want nil", body, got)
		}
	}

	// Multi-part text concatenation in a single multimodal message, plus budget cap truncation.
	multiParts := []byte(`{"messages":[{"role":"user","content":[{"type":"text","text":"First long text segment for prefix caching."},{"type":"text","text":"Second long text segment for prefix caching."},{"type":"text","text":"Third segment beyond tight cap."}]}]}`)
	if got := ExtractAndChunk(multiParts, 64, 4096); len(got) == 0 {
		t.Fatalf("expected non-empty hashes for multi-part text message")
	}
	if got := ExtractAndChunk(multiParts, 16, 48); len(got) != 3 {
		t.Fatalf("bounded multi-part extraction yielded %d blocks, want 3 (48/16)", len(got))
	}
	// Multi-message request exceeding maxPrefixBytes must stop scanning once budget is filled.
	manyMsgs := []byte(fmt.Sprintf(
		`{"messages":[{"role":"system","content":%q},{"role":"user","content":%q},{"role":"assistant","content":%q}]}`,
		strings.Repeat("x", 100), strings.Repeat("y", 100), strings.Repeat("z", 100),
	))
	if got := ExtractAndChunk(manyMsgs, 32, 64); len(got) != 2 {
		t.Fatalf("bounded multi-message extraction yielded %d blocks, want 2 (64/32)", len(got))
	}

	// Malformed/non-string content and prompt JSON shapes return nil safely.
	for _, body := range []string{
		`{"prompt":12345}`,
		`{"prompt":{"nested":"object"}}`,
		`{"messages":[{"role":"user","content":12345}]}`,
		`{"messages":[{"role":"user","content":{"nested":"object"}}]}`,
	} {
		if got := ExtractAndChunk([]byte(body), 64, 4096); len(got) != 0 {
			t.Errorf("ExtractAndChunk(%s) = %v, want nil", body, got)
		}
	}

	// Branching prefixes on the same replica: sharing [1, 2] with two branches [3, 4] and [5, 6]
	// must evict oldest branch leaves first while preserving the shared root [1, 2].
	trBranch := NewTracker(config.PrefixConfig{
		MaxBlocksPerReplica:       5,
		EvictionPressureThreshold: 0.70, // custom threshold -> baseline 0.65
	})
	trBranch.Record("r1", []uint64{1, 2, 3, 4})
	trBranch.Record("r1", []uint64{1, 2, 5, 6})
	// Shared [1, 2] + branch2 [5, 6] + surviving [3] = 5 blocks; leaf [4] evicted and pruned.
	if got := trBranch.CachedBlocks("r1"); got != 5 || trBranch.TrieNodeCount() != 5 {
		t.Fatalf("branching trie counts: cached=%d nodes=%d, want 5/5", trBranch.CachedBlocks("r1"), trBranch.TrieNodeCount())
	}
	if r2 := trBranch.MatchRatios([]uint64{1, 2, 5, 6}, []string{"r1"})["r1"]; math.Abs(r2-1.0) > 1e-9 {
		t.Fatalf("newer branch ratio = %v, want 1.0", r2)
	}
	if r1 := trBranch.MatchRatios([]uint64{1, 2, 3, 4}, []string{"r1"})["r1"]; math.Abs(r1-0.75) > 1e-9 {
		t.Fatalf("older branch ratio = %v, want 0.75", r1)
	}

	// Custom EvictionPressureThreshold=0.70 derives baseline=0.65 (not hardcoded 0.80).
	trCustom := NewTracker(config.PrefixConfig{
		MaxBlocksPerReplica:       10,
		EvictionPressureThreshold: 0.70,
	})
	trCustom.Record("r1", []uint64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
	trCustom.ApplyKVPressure("r1", math.Inf(-1))
	if got := trCustom.CachedBlocks("r1"); got != 10 {
		t.Fatalf("-Inf KV pressure altered cached blocks: got %d, want 10", got)
	}
	// At kvUsage=0.75 with baseline=0.65: keepFraction = 1.0 - 0.10 = 0.90 -> target = 9.
	trCustom.ApplyKVPressure("r1", 0.75)
	if got := trCustom.CachedBlocks("r1"); got != 9 {
		t.Fatalf("custom threshold ApplyKVPressure(0.75): cached=%d, want 9", got)
	}
	// +Inf clamps to keepFraction=0.10 -> target = floor(1.0) = 1.
	trCustom.ApplyKVPressure("r1", math.Inf(1))
	if got := trCustom.CachedBlocks("r1"); got != 1 || trCustom.TrieNodeCount() != 1 {
		t.Fatalf("+Inf KV pressure: cached=%d nodes=%d, want 1/1", trCustom.CachedBlocks("r1"), trCustom.TrieNodeCount())
	}
}

func TestTracker_ConcurrentAccessRace(t *testing.T) {
	t.Parallel()

	tr := NewTracker(config.PrefixConfig{
		BlockSizeBytes:            64,
		MaxPrefixBytes:            4096,
		MaxBlocksPerReplica:       64,
		EvictionPressureThreshold: 0.85,
	})

	replicas := []string{"r0", "r1", "r2", "r3"}
	prefixes := make([][]uint64, 16)
	for i := range prefixes {
		seq := make([]uint64, 8)
		seq[0] = uint64(i % 4) // shared roots
		seq[1] = uint64(10 + i%8)
		for j := 2; j < 8; j++ {
			seq[j] = uint64(100*i + j)
		}
		prefixes[i] = seq
	}

	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for step := range 200 {
				rep := replicas[(id+step)%len(replicas)]
				p := prefixes[(id*7+step)%len(prefixes)]
				switch step % 5 {
				case 0, 1:
					tr.Record(rep, p)
				case 2:
					ratios := tr.MatchRatios(p, replicas)
					for _, r := range ratios {
						if r < 0 || r > 1 {
							t.Errorf("ratio out of [0,1]: %v", r)
						}
					}
				case 3:
					tr.ApplyKVPressure(rep, 0.85+float64(step%15)*0.01)
				case 4:
					if step%25 == 4 {
						tr.RemoveReplica(rep)
					} else {
						_ = tr.CachedBlocks(rep)
						_ = tr.TrieNodeCount()
					}
				}
			}
		}(g)
	}
	wg.Wait()

	for _, rep := range replicas {
		tr.RemoveReplica(rep)
	}
	if got := tr.TrieNodeCount(); got != 0 {
		t.Fatalf("TrieNodeCount after full cleanup = %d, want 0", got)
	}
}
