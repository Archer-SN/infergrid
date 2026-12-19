// Package discovery discovers ready backend vLLM replicas from static URL
// lists or Kubernetes EndpointSlices and broadcasts topology snapshots.
package discovery

import "context"

// Endpoint represents one addressable backend vLLM replica.
type Endpoint struct {
	// ID is a stable replica identifier (Kubernetes pod name or host:port).
	ID string
	// Address is the normalized base HTTP URL (for example, "http://10.244.0.12:8000").
	Address string
}

// Provider discovers ready backend replicas and notifies subscribers whenever
// the set of ready endpoints changes.
type Provider interface {
	// Run starts discovery until ctx is cancelled.
	Run(ctx context.Context) error
	// Endpoints returns a sorted defensive copy of the latest ready endpoints.
	Endpoints() []Endpoint
	// Subscribe returns a channel that receives coalesced endpoint snapshots.
	Subscribe() <-chan []Endpoint
}
