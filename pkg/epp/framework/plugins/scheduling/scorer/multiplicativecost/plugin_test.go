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

package multiplicativecost

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

func makeEndpoint(t *testing.T, name string, running int, matchTokens, totalTokens int, withInfo bool) fwksched.Endpoint {
	t.Helper()
	meta := &fwkdl.EndpointMetadata{NamespacedName: types.NamespacedName{Namespace: "default", Name: name}}
	ep := fwksched.NewEndpoint(meta, &fwkdl.Metrics{RunningRequestsSize: running}, nil)
	if withInfo {
		key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("distkv-locality-producer")
		ep.Put(key.String(), attrprefix.NewPrefixCacheMatchInfo(matchTokens, totalTokens, 1))
	}
	return ep
}

func newTestPlugin() *Plugin {
	return &Plugin{
		typedName:      plugin.TypedName{Type: PluginType, Name: PluginType},
		prefixMatchKey: attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("distkv-locality-producer"),
		minNewPrefill:  1,
	}
}

func TestMultiplicativeCostScorer(t *testing.T) {
	tests := []struct {
		name  string
		a     fwksched.Endpoint
		b     fwksched.Endpoint
		wantA float64
		wantB float64
	}{
		{
			name:  "same idle batch: prefer cached endpoint",
			a:     makeEndpoint(t, "a", 0, 768, 1006, true),
			b:     makeEndpoint(t, "b", 0, 0, 1006, true),
			wantA: 1.0,
			wantB: 238.0 / 1006.0,
		},
		{
			name:  "hot cache but busy endpoint loses to idle miss",
			a:     makeEndpoint(t, "a", 7, 768, 1006, true), // 238 * 8 = 1904
			b:     makeEndpoint(t, "b", 0, 0, 1006, true),   // 1006 * 1 = 1006
			wantA: 1006.0 / 1904.0,
			wantB: 1.0,
		},
		{
			name:  "hot cache and light load stays on cached endpoint",
			a:     makeEndpoint(t, "a", 1, 768, 1006, true), // 238 * 2 = 476
			b:     makeEndpoint(t, "b", 0, 0, 1006, true),   // 1006
			wantA: 1.0,
			wantB: 476.0 / 1006.0,
		},
		{
			name:  "fully cached prompt still prefers less loaded endpoint",
			a:     makeEndpoint(t, "a", 4, 1006, 1006, true), // floored 1 * 5 = 5
			b:     makeEndpoint(t, "b", 0, 1006, 1006, true), // 1 * 1 = 1
			wantA: 1.0 / 5.0,
			wantB: 1.0,
		},
		{
			name:  "equal costs tie at score 1",
			a:     makeEndpoint(t, "a", 0, 500, 1000, true),
			b:     makeEndpoint(t, "b", 0, 500, 1000, true),
			wantA: 1.0,
			wantB: 1.0,
		},
		{
			name:  "missing prefix info gets zero",
			a:     makeEndpoint(t, "a", 0, 0, 0, false),
			b:     makeEndpoint(t, "b", 0, 0, 1006, true),
			wantA: 0.0,
			wantB: 1.0,
		},
	}

	p := newTestPlugin()
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			scores := p.Score(context.Background(), &fwksched.InferenceRequest{}, []fwksched.Endpoint{tc.a, tc.b})
			assert.InDelta(t, tc.wantA, scores[tc.a], 1e-9)
			assert.InDelta(t, tc.wantB, scores[tc.b], 1e-9)
		})
	}
}

func TestFactoryDefaults(t *testing.T) {
	p, err := Factory("m", nil, nil)
	assert.NoError(t, err)
	mp := p.(*Plugin)
	assert.Equal(t, PluginType, mp.TypedName().Type)
	assert.Equal(t, "m", mp.TypedName().Name)
	assert.Equal(t, 1.0, mp.minNewPrefill)
	assert.Equal(t, fwksched.Balance, mp.Category())
}
