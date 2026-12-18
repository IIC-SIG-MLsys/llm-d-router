/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Package multiplicativecost implements the multiplicative-cost-scorer plugin,
// following the LMetric idea (OSDI'26): pick the endpoint minimizing
//
//	newPrefillTokens(endpoint) * batchSize(endpoint)
//
// where newPrefillTokens is the number of prompt tokens that would still need
// prefill on the endpoint after its cached prefix, and batchSize is the number
// of requests currently running on the endpoint plus the incoming request.
package multiplicativecost

import (
	"context"
	"encoding/json"
	"fmt"
	"math"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

// PluginType is the registered plugin type name.
const PluginType = "multiplicative-cost-scorer"

// Config defines the parameters for the multiplicative cost scorer.
type Config struct {
	// PrefixMatchInfoProducerName is the data producer that provides
	// PrefixCacheMatchInfo (same meaning as for prefix-cache-scorer).
	PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName,omitempty"`
	// MinNewPrefillTokens is the floor applied to new prefill tokens so that a
	// fully cached prompt still has a non-zero cost (defaults to 1).
	MinNewPrefillTokens float64 `json:"minNewPrefillTokens,omitempty"`
}

// Plugin implements the multiplicative scoring logic.
type Plugin struct {
	typedName      plugin.TypedName
	prefixMatchKey plugin.DataKey
	minNewPrefill  float64
}

var (
	_ fwksched.Scorer = &Plugin{}
)

// Factory creates the multiplicative cost scorer plugin.
func Factory(name string, decoder *json.Decoder, _ plugin.Handle) (plugin.Plugin, error) {
	var cfg Config
	if decoder != nil {
		if err := decoder.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to decode multiplicative cost scorer parameters: %w", err)
		}
	}
	minNewPrefill := cfg.MinNewPrefillTokens
	if minNewPrefill <= 0 || math.IsNaN(minNewPrefill) || math.IsInf(minNewPrefill, 0) {
		minNewPrefill = 1
	}
	return &Plugin{
		typedName:      plugin.TypedName{Type: PluginType, Name: name},
		prefixMatchKey: attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(cfg.PrefixMatchInfoProducerName),
		minNewPrefill:  minNewPrefill,
	}, nil
}

// TypedName returns the type and name of this plugin instance.
func (p *Plugin) TypedName() plugin.TypedName {
	return p.typedName
}

// Category marks the preference the scorer applies.
func (p *Plugin) Category() fwksched.ScorerCategory {
	return fwksched.Balance
}

// Produces returns the data produced by the plugin.
func (p *Plugin) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{}
}

// Consumes returns the data consumed by the plugin.
func (p *Plugin) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{
		Required: map[plugin.DataKey]any{p.prefixMatchKey: attrprefix.PrefixCacheMatchInfo{}},
	}
}

// Score computes min-cost/cost style scores in [0,1] for the candidate endpoints.
func (p *Plugin) Score(ctx context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	logger := log.FromContext(ctx)
	type candidate struct {
		endpoint   fwksched.Endpoint
		newPrefill float64
		batchSize  float64
		cost       float64
		valid      bool
	}
	cands := make([]candidate, 0, len(endpoints))
	minCost := math.Inf(1)

	for _, endpoint := range endpoints {
		c := candidate{endpoint: endpoint, valid: false}
		info, ok := endpoint.Get(p.prefixMatchKey.String())
		if !ok {
			logger.V(logutil.DEFAULT).Error(nil, "PrefixCacheMatchInfo not found for endpoint in multiplicative scorer", "endpoint", endpoint.GetMetadata().NamespacedName, "key", p.prefixMatchKey.String())
			cands = append(cands, c)
			continue
		}
		prefixInfo, ok := info.(*attrprefix.PrefixCacheMatchInfo)
		if !ok || prefixInfo == nil {
			logger.V(logutil.DEFAULT).Error(nil, "PrefixCacheMatchInfo has unexpected type in multiplicative scorer", "endpoint", endpoint.GetMetadata().NamespacedName)
			cands = append(cands, c)
			continue
		}

		unmatchedBlocks := prefixInfo.TotalBlocks() - prefixInfo.CachedBlockCount()
		if unmatchedBlocks < 0 {
			unmatchedBlocks = 0
		}
		blockSize := prefixInfo.BlockSizeTokens()
		if blockSize <= 0 {
			blockSize = 1
		}
		newPrefill := float64(unmatchedBlocks) * float64(blockSize)
		if newPrefill < p.minNewPrefill {
			newPrefill = p.minNewPrefill
		}

		// The incoming request will join the running batch, so an idle
		// endpoint has batch size 1 (not 0).
		batchSize := float64(endpoint.GetMetrics().RunningRequestsSize) + 1
		if batchSize < 1 {
			batchSize = 1
		}

		c.newPrefill = newPrefill
		c.batchSize = batchSize
		c.cost = newPrefill * batchSize
		c.valid = true
		if c.cost < minCost {
			minCost = c.cost
		}
		cands = append(cands, c)
	}

	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	debug := logger.V(logutil.DEBUG)
	for _, c := range cands {
		if !c.valid || math.IsInf(minCost, 1) || c.cost <= 0 || math.IsNaN(c.cost) {
			scores[c.endpoint] = 0
			continue
		}
		score := minCost / c.cost
		if score > 1 {
			score = 1
		}
		if math.IsNaN(score) || math.IsInf(score, 0) {
			score = 0
		}
		scores[c.endpoint] = score
		debug.Info("Multiplicative cost score",
			"endpoint", c.endpoint.GetMetadata().NamespacedName,
			"newPrefillTokens", c.newPrefill,
			"batchSize", c.batchSize,
			"cost", c.cost,
			"score", score)
	}
	return scores
}
