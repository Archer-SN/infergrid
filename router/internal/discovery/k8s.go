package discovery

import (
	"context"
	"fmt"
	"net"
	"sort"
	"strconv"
	"sync"
	"time"

	discoveryv1 "k8s.io/api/discovery/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/tools/clientcmd"
)

var _ Provider = (*EndpointSliceProvider)(nil)

// EndpointSliceProvider watches Kubernetes discovery.k8s.io/v1 EndpointSlices
// belonging to a headless vLLM Service and maintains a sorted ready endpoint set.
type EndpointSliceProvider struct {
	client      kubernetes.Interface
	namespace   string
	serviceName string
	defaultPort int

	mu        sync.RWMutex
	slices    map[string]*discoveryv1.EndpointSlice
	endpoints []Endpoint
	updates   chan []Endpoint
}

// NewInClusterOrKubeconfigClient constructs a Kubernetes clientset using
// in-cluster ServiceAccount credentials when available, falling back to
// standard kubeconfig loading rules for out-of-cluster execution.
func NewInClusterOrKubeconfigClient() (kubernetes.Interface, error) {
	cfg, err := rest.InClusterConfig()
	if err != nil {
		loadingRules := clientcmd.NewDefaultClientConfigLoadingRules()
		cfg, err = clientcmd.NewNonInteractiveDeferredLoadingClientConfig(
			loadingRules,
			&clientcmd.ConfigOverrides{},
		).ClientConfig()
		if err != nil {
			return nil, fmt.Errorf("build kubernetes client config: %w", err)
		}
	}
	client, err := kubernetes.NewForConfig(cfg)
	if err != nil {
		return nil, fmt.Errorf("create kubernetes client: %w", err)
	}
	return client, nil
}

// NewEndpointSliceProvider creates a Provider watching EndpointSlices labeled
// with kubernetes.io/service-name=<serviceName> in namespace.
func NewEndpointSliceProvider(
	client kubernetes.Interface,
	namespace, serviceName string,
	defaultPort int,
) *EndpointSliceProvider {
	return &EndpointSliceProvider{
		client:      client,
		namespace:   namespace,
		serviceName: serviceName,
		defaultPort: defaultPort,
		slices:      make(map[string]*discoveryv1.EndpointSlice),
		updates:     make(chan []Endpoint, 1),
	}
}

// Run starts the EndpointSlice SharedInformer, waits for initial cache sync,
// and blocks until ctx is cancelled, shutting down informer goroutines cleanly.
func (p *EndpointSliceProvider) Run(ctx context.Context) error {
	selector := labels.SelectorFromSet(labels.Set{
		discoveryv1.LabelServiceName: p.serviceName,
	}).String()

	factory := informers.NewSharedInformerFactoryWithOptions(
		p.client,
		30*time.Second,
		informers.WithNamespace(p.namespace),
		informers.WithTweakListOptions(func(opts *metav1.ListOptions) {
			opts.LabelSelector = selector
		}),
	)

	informer := factory.Discovery().V1().EndpointSlices().Informer()
	_, err := informer.AddEventHandler(cache.ResourceEventHandlerFuncs{
		AddFunc:    func(obj any) { p.upsertSlice(obj) },
		UpdateFunc: func(_, newObj any) { p.upsertSlice(newObj) },
		DeleteFunc: func(obj any) { p.deleteSlice(obj) },
	})
	if err != nil {
		return fmt.Errorf("register EndpointSlice event handler: %w", err)
	}

	informerCtx, cancelInformer := context.WithCancel(ctx)
	defer func() {
		cancelInformer()
		factory.Shutdown()
	}()

	factory.Start(informerCtx.Done())
	if !cache.WaitForCacheSync(informerCtx.Done(), informer.HasSynced) {
		if informer.HasSynced() {
			return nil
		}
		return fmt.Errorf("EndpointSlice informer cache failed to sync: %w", informerCtx.Err())
	}

	<-ctx.Done()
	return nil
}

// Endpoints returns a sorted defensive copy of the currently ready endpoints.
func (p *EndpointSliceProvider) Endpoints() []Endpoint {
	p.mu.RLock()
	defer p.mu.RUnlock()
	out := make([]Endpoint, len(p.endpoints))
	copy(out, p.endpoints)
	return out
}

// Subscribe returns a channel delivering coalesced ready-endpoint snapshots.
func (p *EndpointSliceProvider) Subscribe() <-chan []Endpoint {
	return p.updates
}

func (p *EndpointSliceProvider) upsertSlice(obj any) {
	slice, ok := obj.(*discoveryv1.EndpointSlice)
	if !ok {
		return
	}
	if slice.Labels[discoveryv1.LabelServiceName] != p.serviceName {
		return
	}

	p.mu.Lock()
	p.slices[slice.Name] = slice.DeepCopy()
	snapshot := p.rebuildLocked()
	p.notifyLocked(snapshot)
	p.mu.Unlock()
}

func (p *EndpointSliceProvider) deleteSlice(obj any) {
	var slice *discoveryv1.EndpointSlice
	switch v := obj.(type) {
	case *discoveryv1.EndpointSlice:
		slice = v
	case cache.DeletedFinalStateUnknown:
		slice, _ = v.Obj.(*discoveryv1.EndpointSlice)
	}
	if slice == nil {
		return
	}

	p.mu.Lock()
	delete(p.slices, slice.Name)
	snapshot := p.rebuildLocked()
	p.notifyLocked(snapshot)
	p.mu.Unlock()
}

func (p *EndpointSliceProvider) rebuildLocked() []Endpoint {
	byID := make(map[string]Endpoint)
	for _, slice := range p.slices {
		port := p.defaultPort
		if len(slice.Ports) > 0 && slice.Ports[0].Port != nil && *slice.Ports[0].Port > 0 {
			port = int(*slice.Ports[0].Port)
		}
		for _, ep := range slice.Endpoints {
			if !isEndpointReady(ep.Conditions) || len(ep.Addresses) == 0 {
				continue
			}
			hostPort := net.JoinHostPort(ep.Addresses[0], strconv.Itoa(port))
			id := hostPort
			if ep.TargetRef != nil && ep.TargetRef.Name != "" {
				id = ep.TargetRef.Name
			}
			byID[id] = Endpoint{
				ID:      id,
				Address: "http://" + hostPort,
			}
		}
	}

	out := make([]Endpoint, 0, len(byID))
	for _, ep := range byID {
		out = append(out, ep)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].ID == out[j].ID {
			return out[i].Address < out[j].Address
		}
		return out[i].ID < out[j].ID
	})
	p.endpoints = out

	cp := make([]Endpoint, len(out))
	copy(cp, out)
	return cp
}

// isEndpointReady enforces strict Kubernetes EndpointSlice readiness:
// Ready must explicitly be true (nil or false are excluded), Serving must not
// be false, and Terminating must not be true.
func isEndpointReady(cond discoveryv1.EndpointConditions) bool {
	if cond.Ready == nil || !*cond.Ready {
		return false
	}
	if cond.Serving != nil && !*cond.Serving {
		return false
	}
	if cond.Terminating != nil && *cond.Terminating {
		return false
	}
	return true
}

// notifyLocked coalesces pending snapshots in p.updates so slow consumers
// always observe the latest topology without blocking informer callbacks.
// Caller must hold p.mu.
func (p *EndpointSliceProvider) notifyLocked(snapshot []Endpoint) {
	select {
	case <-p.updates:
	default:
	}
	p.updates <- snapshot
}
