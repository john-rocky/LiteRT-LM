// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_WINDOWED_CAST_EMBEDDER_TEST_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_WINDOWED_CAST_EMBEDDER_TEST_UTIL_H_

#include <cstdint>
#include <vector>

// `third_party/tensorflow/lite/schema/schema_generated.h` is used directly for
// OSS/Copybara compatibility.
#include "tflite/schema/schema_generated.h"  // from @litert  // NOLINT(misc-include-cleaner)

namespace litert::lm {

// Returns a TFLite model with a single `serving_default` signature that casts
// its input `tokens` of shape [1, 1, window_size] and type `input_type` to its
// float32 output `embeddings` of the same shape.
//
// With an int32 input, the model is a (windowed) text embedder whose embedding
// of each token is its token window [t - (window_size - 1), ..., t] as floats,
// which makes the windows that callers pass to it observable in tests. With
// `window_size` 1, it is a single-token embedder whose embedding is the token.
std::vector<uint8_t> BuildWindowedCastEmbedderModelBuffer(
    int32_t window_size,
    tflite::TensorType input_type = tflite::TensorType_INT32);

// Like BuildWindowedCastEmbedderModelBuffer(), but with input and output
// tensors of shape `dims`.
std::vector<uint8_t> BuildCastEmbedderModelBufferWithDims(
    const std::vector<int32_t>& dims,
    tflite::TensorType input_type = tflite::TensorType_INT32);

// A batched prefill signature of the model built by
// BuildBatchedCastEmbedderModelBuffer().
struct BatchedCastSignature {
  // Number of tokens the signature embeds at once.
  int32_t tokens;
  // Added to every value the signature outputs, so that tests can tell which
  // signature embedded a token.
  float offset = 0.0f;
  // Token window of the signature; 0 means the per-token signature's window.
  int32_t window_size = 0;
};

// Returns a TFLite model with the per-token signature `decode_embedder` of
// BuildWindowedCastEmbedderModelBuffer(window_size) and, for each entry of
// `batched`, a signature `prefill_embedder_<tokens>` whose int32 input
// `tokens` has shape [1, tokens + window - 1] and whose float32 output
// `embeddings` has shape [1, tokens, window]: row i is the token window
// input[i, ..., i + window - 1] as floats, plus `offset`. With
// `batched_first`, the batched signatures come before the per-token one.
std::vector<uint8_t> BuildBatchedCastEmbedderModelBuffer(
    int32_t window_size, const std::vector<BatchedCastSignature>& batched,
    bool batched_first = false);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_EMBEDDING_LOOKUP_WINDOWED_CAST_EMBEDDER_TEST_UTIL_H_
