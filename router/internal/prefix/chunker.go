// Package prefix canonicalizes OpenAI inference prompts into chained 64-bit
// FNV-1a block hashes and tracks per-replica KV-cache prefix residency in a
// fixed-stride block-prefix trie with dynamic-capacity LRU eviction.
package prefix

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"hash/fnv"
	"strings"
)

// minTrailingBlockBytes is the minimum length of a trailing partial chunk (less
// than blockSizeBytes) that will still be hashed as a final block. Short prompts
// of at least 8 bytes remain routable while tiny trailing boundary fragments do
// not pollute the prefix trie.
const minTrailingBlockBytes = 8

type prefixPayload struct {
	Model    string          `json:"model"`
	Messages []prefixMessage `json:"messages"`
	Prompt   json.RawMessage `json:"prompt"`
}

type prefixMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type contentPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

// ExtractAndChunk minimally parses an OpenAI /v1/chat/completions or
// /v1/completions JSON body without mutating body, canonicalizes the prompt
// prefix up to maxPrefixBytes, slices it into fixed blockSizeBytes chunks
// (plus one trailing partial chunk when its length is >= 8 bytes), and returns
// chained 64-bit FNV-1a block hashes:
//
//	h[0] = fnv64a(block[0])
//	h[i] = fnv64a(uint64LE(h[i-1]) || block[i])
//
// Because each hash commits causally to all preceding blocks, requests sharing
// a long system prompt with different trailing user queries yield identical
// leading block hashes. Invalid JSON, empty prompts, prompts shorter than 8
// canonical bytes, or non-positive sizing parameters return nil without error
// so routing never fails on unexpected request shapes.
func ExtractAndChunk(body []byte, blockSizeBytes int, maxPrefixBytes int) []uint64 {
	if len(body) == 0 || blockSizeBytes <= 0 || maxPrefixBytes <= 0 {
		return nil
	}

	canonical := canonicalizePrompt(body, maxPrefixBytes)
	if len(canonical) < minTrailingBlockBytes {
		return nil
	}

	fullBlocks := len(canonical) / blockSizeBytes
	remainder := len(canonical) % blockSizeBytes
	totalBlocks := fullBlocks
	if remainder >= minTrailingBlockBytes {
		totalBlocks++
	}
	if totalBlocks == 0 {
		return nil
	}

	hashes := make([]uint64, 0, totalBlocks)
	hasher := fnv.New64a()
	var (
		prev    uint64
		prevBuf [8]byte
	)

	hashChunk := func(chunk []byte, idx int) uint64 {
		hasher.Reset()
		if idx > 0 {
			binary.LittleEndian.PutUint64(prevBuf[:], prev)
			_, _ = hasher.Write(prevBuf[:])
		}
		_, _ = hasher.Write(chunk)
		return hasher.Sum64()
	}

	for i := range fullBlocks {
		off := i * blockSizeBytes
		prev = hashChunk(canonical[off:off+blockSizeBytes], i)
		hashes = append(hashes, prev)
	}
	if remainder >= minTrailingBlockBytes {
		prev = hashChunk(canonical[fullBlocks*blockSizeBytes:], fullBlocks)
		hashes = append(hashes, prev)
	}
	return hashes
}

func canonicalizePrompt(body []byte, maxPrefixBytes int) []byte {
	var payload prefixPayload
	if err := json.Unmarshal(body, &payload); err != nil {
		return nil
	}

	initCap := len(body)
	if initCap > maxPrefixBytes {
		initCap = maxPrefixBytes
	}
	buf := make([]byte, 0, initCap)
	if payload.Model != "" {
		buf = appendBoundedString(buf, payload.Model, maxPrefixBytes)
		buf = appendBoundedByte(buf, 0, maxPrefixBytes)
	}

	hasText := false
	switch {
	case len(payload.Messages) > 0:
		for _, msg := range payload.Messages {
			if len(buf) >= maxPrefixBytes {
				break
			}
			textBudget := maxPrefixBytes - len(buf) - len(msg.Role) - 1
			text := extractMessageText(msg.Content, textBudget)
			if text != "" {
				hasText = true
			}
			if msg.Role == "" && text == "" {
				continue
			}
			buf = appendBoundedString(buf, msg.Role, maxPrefixBytes)
			buf = appendBoundedByte(buf, '\n', maxPrefixBytes)
			buf = appendBoundedString(buf, text, maxPrefixBytes)
			buf = appendBoundedByte(buf, 0, maxPrefixBytes)
		}
	case len(payload.Prompt) > 0:
		trimmed := bytes.TrimSpace(payload.Prompt)
		if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
			return nil
		}
		var single string
		if err := json.Unmarshal(trimmed, &single); err == nil {
			if single != "" {
				hasText = true
				buf = appendBoundedString(buf, single, maxPrefixBytes)
			}
		} else {
			var multi []string
			if err := json.Unmarshal(trimmed, &multi); err == nil {
				for i, s := range multi {
					if len(buf) >= maxPrefixBytes {
						break
					}
					if s != "" {
						hasText = true
					}
					if i > 0 {
						buf = appendBoundedByte(buf, 0, maxPrefixBytes)
					}
					buf = appendBoundedString(buf, s, maxPrefixBytes)
				}
			}
		}
	default:
		return nil
	}

	if !hasText {
		return nil
	}
	return buf
}

func extractMessageText(raw json.RawMessage, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return ""
	}
	var text string
	if err := json.Unmarshal(trimmed, &text); err == nil {
		if len(text) > maxBytes {
			return text[:maxBytes]
		}
		return text
	}
	var parts []contentPart
	if err := json.Unmarshal(trimmed, &parts); err != nil {
		return ""
	}
	var b strings.Builder
	for _, part := range parts {
		if b.Len() >= maxBytes {
			break
		}
		if part.Type != "text" && part.Type != "input_text" && part.Type != "" {
			continue
		}
		if part.Text == "" {
			continue
		}
		if b.Len() > 0 {
			b.WriteByte('\n')
		}
		rem := maxBytes - b.Len()
		if rem <= 0 {
			break
		}
		if len(part.Text) > rem {
			b.WriteString(part.Text[:rem])
			break
		}
		b.WriteString(part.Text)
	}
	return b.String()
}

func appendBoundedString(dst []byte, s string, maxLen int) []byte {
	rem := maxLen - len(dst)
	if rem <= 0 || len(s) == 0 {
		return dst
	}
	if len(s) > rem {
		s = s[:rem]
	}
	return append(dst, s...)
}

func appendBoundedByte(dst []byte, b byte, maxLen int) []byte {
	if len(dst) >= maxLen {
		return dst
	}
	return append(dst, b)
}
