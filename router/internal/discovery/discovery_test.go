package discovery

import (
	"context"
	"sync"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	discoveryv1 "k8s.io/api/discovery/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/watch"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
	"k8s.io/client-go/tools/cache"
)

func boolPtr(v bool) *bool { return &v }

func TestStaticProviderEmitsSortedAndDeduplicatedEndpoints(t *testing.T) {
	p, err := NewStaticProvider([]string{
		" http://127.0.0.1:8002/ ",
		"http://127.0.0.1:8001",
		"http://127.0.0.1:8002",
	})
	if err != nil {
		t.Fatalf("NewStaticProvider: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- p.Run(ctx) }()

	select {
	case eps := <-p.Subscribe():
		if len(eps) != 2 {
			t.Fatalf("expected 2 deduplicated endpoints, got %d: %+v", len(eps), eps)
		}
		if eps[0].ID != "127.0.0.1:8001" || eps[0].Address != "http://127.0.0.1:8001" {
			t.Fatalf("unexpected eps[0]: %+v", eps[0])
		}
		if eps[1].ID != "127.0.0.1:8002" || eps[1].Address != "http://127.0.0.1:8002" {
			t.Fatalf("unexpected eps[1]: %+v", eps[1])
		}
		// Mutating returned slice must not mutate provider state.
		eps[0].Address = "http://mutated"
		current := p.Endpoints()
		if current[0].Address != "http://127.0.0.1:8001" {
			t.Fatalf("provider state mutated through returned slice: %+v", current)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for initial static snapshot")
	}

	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Run returned unexpected error on cancel: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Run did not exit after context cancellation")
	}
}

func TestStaticProviderRejectsInvalidInputs(t *testing.T) {
	tests := []struct {
		name string
		urls []string
	}{
		{name: "empty slice", urls: nil},
		{name: "missing scheme", urls: []string{"127.0.0.1:8001"}},
		{name: "unsupported scheme", urls: []string{"ftp://127.0.0.1:8001"}},
		{name: "missing host", urls: []string{"http://"}},
		{name: "blank entry", urls: []string{"   "}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewStaticProvider(tc.urls); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}
}

func TestIsEndpointReadyStrictConditions(t *testing.T) {
	tests := []struct {
		name string
		cond discoveryv1.EndpointConditions
		want bool
	}{
		{
			name: "ready true only",
			cond: discoveryv1.EndpointConditions{Ready: boolPtr(true)},
			want: true,
		},
		{
			name: "ready true serving true terminating false",
			cond: discoveryv1.EndpointConditions{
				Ready:       boolPtr(true),
				Serving:     boolPtr(true),
				Terminating: boolPtr(false),
			},
			want: true,
		},
		{
			name: "ready nil must be excluded",
			cond: discoveryv1.EndpointConditions{},
			want: false,
		},
		{
			name: "ready nil even when serving true must be excluded",
			cond: discoveryv1.EndpointConditions{
				Serving:     boolPtr(true),
				Terminating: boolPtr(false),
			},
			want: false,
		},
		{
			name: "ready false must be excluded",
			cond: discoveryv1.EndpointConditions{Ready: boolPtr(false)},
			want: false,
		},
		{
			name: "ready true serving false must be excluded",
			cond: discoveryv1.EndpointConditions{
				Ready:   boolPtr(true),
				Serving: boolPtr(false),
			},
			want: false,
		},
		{
			name: "ready true terminating true must be excluded",
			cond: discoveryv1.EndpointConditions{
				Ready:       boolPtr(true),
				Terminating: boolPtr(true),
			},
			want: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := isEndpointReady(tc.cond); got != tc.want {
				t.Fatalf("isEndpointReady(%+v) = %v, want %v", tc.cond, got, tc.want)
			}
		})
	}
}

func TestEndpointSliceProviderFiltersReadyAndReactsToUpdatesAndDeletes(t *testing.T) {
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
				Conditions: discoveryv1.EndpointConditions{Ready: boolPtr(true)},
				TargetRef:  &corev1.ObjectReference{Name: "vllm-0"},
			},
			{
				Addresses:  []string{"10.244.0.11"},
				Conditions: discoveryv1.EndpointConditions{Ready: boolPtr(false)},
				TargetRef:  &corev1.ObjectReference{Name: "vllm-1"},
			},
			{
				Addresses:  []string{"10.244.0.12"},
				Conditions: discoveryv1.EndpointConditions{Ready: nil},
				TargetRef:  &corev1.ObjectReference{Name: "vllm-nil-ready"},
			},
			{
				Addresses: []string{"10.244.0.13"},
				Conditions: discoveryv1.EndpointConditions{
					Ready:       boolPtr(true),
					Terminating: boolPtr(true),
				},
				TargetRef: &corev1.ObjectReference{Name: "vllm-terminating"},
			},
			{
				Addresses: []string{"10.244.0.14"},
				Conditions: discoveryv1.EndpointConditions{
					Ready:   boolPtr(true),
					Serving: boolPtr(false),
				},
				TargetRef: &corev1.ObjectReference{Name: "vllm-not-serving"},
			},
		},
	}

	unrelatedSlice := &discoveryv1.EndpointSlice{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "other-svc-xyz",
			Namespace: "infergrid",
			Labels: map[string]string{
				discoveryv1.LabelServiceName: "other-service",
			},
		},
		AddressType: discoveryv1.AddressTypeIPv4,
		Ports:       []discoveryv1.EndpointPort{{Port: &port}},
		Endpoints: []discoveryv1.Endpoint{
			{
				Addresses:  []string{"10.244.0.99"},
				Conditions: discoveryv1.EndpointConditions{Ready: boolPtr(true)},
				TargetRef:  &corev1.ObjectReference{Name: "other-0"},
			},
		},
	}

	client := fake.NewSimpleClientset(initialSlice, unrelatedSlice)
	watchReady := make(chan struct{})
	var watchOnce sync.Once
	client.PrependWatchReactor("endpointslices", func(action k8stesting.Action) (bool, watch.Interface, error) {
		gvr := discoveryv1.SchemeGroupVersion.WithResource("endpointslices")
		w, err := client.Tracker().Watch(gvr, action.GetNamespace())
		if err == nil {
			watchOnce.Do(func() { close(watchReady) })
		}
		return true, w, err
	})

	provider := NewEndpointSliceProvider(client, "infergrid", "vllm-headless", 8000)

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)

	sub := provider.Subscribe()
	go func() { done <- provider.Run(ctx) }()

	waitForCondition := func(desc string, match func([]Endpoint) bool) []Endpoint {
		t.Helper()
		deadline := time.After(3 * time.Second)
		for {
			select {
			case eps := <-sub:
				if match(eps) {
					return eps
				}
			case <-deadline:
				t.Fatalf("timed out waiting for %s; current=%+v", desc, provider.Endpoints())
			}
		}
	}

	// Only vllm-0 satisfies Ready==true && Serving!=false && Terminating!=true.
	eps := waitForCondition("initial 1 ready endpoint", func(eps []Endpoint) bool {
		return len(eps) == 1 && eps[0].ID == "vllm-0"
	})
	if eps[0].Address != "http://10.244.0.10:8000" {
		t.Fatalf("unexpected initial endpoint address: %+v", eps[0])
	}

	// Ensure the informer watch is registered in the fake tracker before mutating,
	// since fake.Clientset does not replay historical events between List and Watch.
	select {
	case <-watchReady:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for EndpointSlice watch to register")
	}

	// Live Create (watch.Added -> AddFunc): add a second EndpointSlice for the
	// same service and verify multi-slice union on both Subscribe() and Endpoints().
	secondSlice := &discoveryv1.EndpointSlice{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "vllm-headless-def",
			Namespace: "infergrid",
			Labels: map[string]string{
				discoveryv1.LabelServiceName: "vllm-headless",
			},
		},
		AddressType: discoveryv1.AddressTypeIPv4,
		Ports:       []discoveryv1.EndpointPort{{Port: &port}},
		Endpoints: []discoveryv1.Endpoint{
			{
				Addresses:  []string{"10.244.0.20"},
				Conditions: discoveryv1.EndpointConditions{Ready: boolPtr(true)},
				TargetRef:  &corev1.ObjectReference{Name: "vllm-2"},
			},
			{
				Addresses:  []string{"10.244.0.21"},
				Conditions: discoveryv1.EndpointConditions{Ready: nil},
				TargetRef:  &corev1.ObjectReference{Name: "vllm-2-nil-ready"},
			},
		},
	}
	if _, err := client.DiscoveryV1().EndpointSlices("infergrid").Create(ctx, secondSlice, metav1.CreateOptions{}); err != nil {
		t.Fatalf("create second EndpointSlice: %v", err)
	}
	eps = waitForCondition("multi-slice union after live Create", func(eps []Endpoint) bool {
		return len(eps) == 2 && eps[0].ID == "vllm-0" && eps[1].ID == "vllm-2"
	})
	if eps[1].Address != "http://10.244.0.20:8000" {
		t.Fatalf("unexpected endpoint from second slice: %+v", eps[1])
	}
	cached := provider.Endpoints()
	if len(cached) != 2 || cached[0].ID != "vllm-0" || cached[1].ID != "vllm-2" {
		t.Fatalf("provider.Endpoints() did not reflect multi-slice union: %+v", cached)
	}

	// Mark vllm-1 ready and verify live Update event merges into the 3-endpoint union.
	updated := initialSlice.DeepCopy()
	updated.Endpoints[1].Conditions.Ready = boolPtr(true)
	if _, err := client.DiscoveryV1().EndpointSlices("infergrid").Update(ctx, updated, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("update EndpointSlice (mark vllm-1 ready): %v", err)
	}
	eps = waitForCondition("3 ready endpoints across both slices after update", func(eps []Endpoint) bool {
		return len(eps) == 3
	})
	if eps[0].ID != "vllm-0" || eps[1].ID != "vllm-1" || eps[2].ID != "vllm-2" {
		t.Fatalf("unexpected updated multi-slice endpoints: %+v", eps)
	}

	// Mark vllm-0 terminating and verify live Update removes it while preserving vllm-1 and vllm-2.
	draining := updated.DeepCopy()
	draining.Endpoints[0].Conditions.Terminating = boolPtr(true)
	if _, err := client.DiscoveryV1().EndpointSlices("infergrid").Update(ctx, draining, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("update EndpointSlice (mark vllm-0 terminating): %v", err)
	}
	eps = waitForCondition("vllm-0 excluded when terminating", func(eps []Endpoint) bool {
		return len(eps) == 2 && eps[0].ID == "vllm-1" && eps[1].ID == "vllm-2"
	})
	if eps[0].Address != "http://10.244.0.11:8000" || eps[1].Address != "http://10.244.0.20:8000" {
		t.Fatalf("unexpected remaining endpoints: %+v", eps)
	}

	// Delete the first EndpointSlice and verify the second slice's endpoint survives.
	if err := client.DiscoveryV1().EndpointSlices("infergrid").Delete(ctx, initialSlice.Name, metav1.DeleteOptions{}); err != nil {
		t.Fatalf("delete initial EndpointSlice: %v", err)
	}
	eps = waitForCondition("only second slice endpoint remains after first delete", func(eps []Endpoint) bool {
		return len(eps) == 1 && eps[0].ID == "vllm-2"
	})
	if eps[0].Address != "http://10.244.0.20:8000" {
		t.Fatalf("unexpected surviving endpoint after first delete: %+v", eps[0])
	}

	// Delete the second EndpointSlice and verify live Delete empties the endpoint list.
	if err := client.DiscoveryV1().EndpointSlices("infergrid").Delete(ctx, secondSlice.Name, metav1.DeleteOptions{}); err != nil {
		t.Fatalf("delete second EndpointSlice: %v", err)
	}
	eps = waitForCondition("0 endpoints after both slices deleted", func(eps []Endpoint) bool {
		return len(eps) == 0
	})
	if len(provider.Endpoints()) != 0 {
		t.Fatalf("expected 0 cached endpoints after delete, got %+v", provider.Endpoints())
	}

	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Run returned unexpected error on cancel: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("Run did not exit cleanly after context cancel")
	}
}

func TestEndpointSliceProviderFallbackPortIDAndTombstone(t *testing.T) {
	provider := NewEndpointSliceProvider(fake.NewSimpleClientset(), "infergrid", "vllm-headless", 8080)

	slice := &discoveryv1.EndpointSlice{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "vllm-headless-defaultport",
			Namespace: "infergrid",
			Labels: map[string]string{
				discoveryv1.LabelServiceName: "vllm-headless",
			},
		},
		AddressType: discoveryv1.AddressTypeIPv4,
		Endpoints: []discoveryv1.Endpoint{
			{
				Addresses:  []string{"10.244.1.5"},
				Conditions: discoveryv1.EndpointConditions{Ready: boolPtr(true)},
			},
			{
				// Missing addresses must be skipped safely.
				Addresses:  nil,
				Conditions: discoveryv1.EndpointConditions{Ready: boolPtr(true)},
				TargetRef:  &corev1.ObjectReference{Name: "vllm-no-ip"},
			},
		},
	}

	provider.upsertSlice(slice)
	eps := provider.Endpoints()
	if len(eps) != 1 {
		t.Fatalf("expected 1 endpoint, got %+v", eps)
	}
	if eps[0].ID != "10.244.1.5:8080" || eps[0].Address != "http://10.244.1.5:8080" {
		t.Fatalf("unexpected fallback endpoint: %+v", eps[0])
	}

	// Verify tombstone delete works cleanly.
	provider.deleteSlice(cache.DeletedFinalStateUnknown{Key: "infergrid/" + slice.Name, Obj: slice})
	if got := provider.Endpoints(); len(got) != 0 {
		t.Fatalf("expected 0 endpoints after tombstone delete, got %+v", got)
	}
}

func TestEndpointSliceProviderCoalescesSlowConsumerSnapshots(t *testing.T) {
	provider := NewEndpointSliceProvider(fake.NewSimpleClientset(), "infergrid", "vllm-headless", 8000)

	makeSlice := func(ip, pod string) *discoveryv1.EndpointSlice {
		return &discoveryv1.EndpointSlice{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "vllm-headless-coalesce",
				Namespace: "infergrid",
				Labels: map[string]string{
					discoveryv1.LabelServiceName: "vllm-headless",
				},
			},
			AddressType: discoveryv1.AddressTypeIPv4,
			Endpoints: []discoveryv1.Endpoint{
				{
					Addresses:  []string{ip},
					Conditions: discoveryv1.EndpointConditions{Ready: boolPtr(true)},
					TargetRef:  &corev1.ObjectReference{Name: pod},
				},
			},
		}
	}

	// Emit multiple updates without reading from Subscribe() yet; must not block
	// and must coalesce to the newest snapshot.
	provider.upsertSlice(makeSlice("10.244.0.1", "vllm-old"))
	provider.upsertSlice(makeSlice("10.244.0.2", "vllm-mid"))
	provider.upsertSlice(makeSlice("10.244.0.3", "vllm-latest"))

	select {
	case eps := <-provider.Subscribe():
		if len(eps) != 1 || eps[0].ID != "vllm-latest" || eps[0].Address != "http://10.244.0.3:8000" {
			t.Fatalf("expected coalesced latest snapshot vllm-latest, got %+v", eps)
		}
	case <-time.After(time.Second):
		t.Fatal("timed out reading coalesced snapshot")
	}
}
