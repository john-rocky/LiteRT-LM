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

#include "runtime/components/embedding_lookup/windowed_cast_embedder_test_util.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
// `third_party/tensorflow/lite/schema/schema_generated.h` is used directly for
// OSS/Copybara compatibility.
#include "tflite/schema/schema_generated.h"  // from @litert  // NOLINT(misc-include-cleaner)

namespace litert::lm {

// NOLINTBEGIN(misc-include-cleaner)
std::vector<uint8_t> BuildWindowedCastEmbedderModelBuffer(
    int32_t window_size, tflite::TensorType input_type) {
  return BuildCastEmbedderModelBufferWithDims({1, 1, window_size}, input_type);
}

std::vector<uint8_t> BuildCastEmbedderModelBufferWithDims(
    const std::vector<int32_t>& dims, tflite::TensorType input_type) {
  flatbuffers::FlatBufferBuilder builder;

  auto opcode =
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_CAST);
  auto opcodes_vec = builder.CreateVector({opcode});
  auto empty_buffer = tflite::CreateBuffer(builder);
  auto buffers_vec = builder.CreateVector({empty_buffer});

  auto input_tensor =
      tflite::CreateTensor(builder, builder.CreateVector(dims), input_type,
                           /*buffer=*/0, builder.CreateString("tokens"));
  auto output_tensor = tflite::CreateTensor(
      builder, builder.CreateVector(dims), tflite::TensorType_FLOAT32,
      /*buffer=*/0, builder.CreateString("embeddings"));
  auto tensors_vec = builder.CreateVector({input_tensor, output_tensor});

  std::vector<int32_t> op_inputs = {0};
  std::vector<int32_t> op_outputs = {1};
  auto cast_options = tflite::CreateCastOptions(builder, input_type,
                                                tflite::TensorType_FLOAT32);
  auto op = tflite::CreateOperator(
      builder, /*opcode_index=*/0, builder.CreateVector(op_inputs),
      builder.CreateVector(op_outputs), tflite::BuiltinOptions_CastOptions,
      cast_options.Union());
  auto ops_vec = builder.CreateVector({op});

  std::vector<int32_t> sg_inputs = {0};
  std::vector<int32_t> sg_outputs = {1};
  auto subgraph = tflite::CreateSubGraph(
      builder, tensors_vec, builder.CreateVector(sg_inputs),
      builder.CreateVector(sg_outputs), ops_vec, builder.CreateString("main"));
  auto subgraphs_vec = builder.CreateVector({subgraph});

  auto input_map =
      tflite::CreateTensorMap(builder, builder.CreateString("tokens"), 0);
  auto output_map =
      tflite::CreateTensorMap(builder, builder.CreateString("embeddings"), 1);
  auto sig_def = tflite::CreateSignatureDef(
      builder, builder.CreateVector({input_map}),
      builder.CreateVector({output_map}),
      builder.CreateString("serving_default"), /*subgraph_index=*/0);
  auto sig_defs_vec = builder.CreateVector({sig_def});

  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, subgraphs_vec,
      builder.CreateString("windowed_cast_embedder"), buffers_vec,
      /*metadata_buffer=*/0, /*metadata=*/0, sig_defs_vec);
  builder.Finish(model, "TFL3");
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

std::vector<uint8_t> BuildBatchedCastEmbedderModelBuffer(
    int32_t window_size, const std::vector<BatchedCastSignature>& batched,
    bool batched_first) {
  flatbuffers::FlatBufferBuilder builder;
  constexpr uint32_t kCast = 0;
  constexpr uint32_t kGather = 1;
  constexpr uint32_t kAdd = 2;
  auto opcodes_vec = builder.CreateVector(
      {tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_CAST),
       tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_GATHER),
       tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD)});

  // Buffer 0 is empty; each batched signature adds its gather indices and its
  // offset.
  auto create_data_buffer = [&](const void* data, size_t size) {
    builder.ForceVectorAlignment(size, sizeof(uint8_t), 16);
    auto bytes =
        builder.CreateVector(reinterpret_cast<const uint8_t*>(data), size);
    return tflite::CreateBuffer(builder, bytes);
  };
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(builder)};

  struct Graph {
    flatbuffers::Offset<tflite::SubGraph> subgraph;
    std::string key;
  };
  std::vector<Graph> batched_graphs;
  for (const BatchedCastSignature& signature : batched) {
    const int32_t window =
        signature.window_size > 0 ? signature.window_size : window_size;
    const int32_t tokens = signature.tokens;
    std::vector<int32_t> indices;
    for (int32_t i = 0; i < tokens; ++i) {
      for (int32_t j = 0; j < window; ++j) {
        indices.push_back(i + j);
      }
    }
    const uint32_t indices_buffer = buffers.size();
    buffers.push_back(create_data_buffer(indices.data(),
                                         indices.size() * sizeof(int32_t)));
    const uint32_t offset_buffer = buffers.size();
    buffers.push_back(
        create_data_buffer(&signature.offset, sizeof(signature.offset)));

    const std::vector<int32_t> input_dims = {1, tokens + window - 1};
    const std::vector<int32_t> indices_dims = {tokens, window};
    const std::vector<int32_t> output_dims = {1, tokens, window};
    const std::vector<int32_t> scalar_dims = {1};
    auto tensors_vec = builder.CreateVector({
        tflite::CreateTensor(builder, builder.CreateVector(input_dims),
                             tflite::TensorType_INT32, /*buffer=*/0,
                             builder.CreateString("tokens")),
        tflite::CreateTensor(builder, builder.CreateVector(indices_dims),
                             tflite::TensorType_INT32, indices_buffer,
                             builder.CreateString("indices")),
        tflite::CreateTensor(builder, builder.CreateVector(output_dims),
                             tflite::TensorType_INT32, /*buffer=*/0,
                             builder.CreateString("windows")),
        tflite::CreateTensor(builder, builder.CreateVector(output_dims),
                             tflite::TensorType_FLOAT32, /*buffer=*/0,
                             builder.CreateString("windows_float")),
        tflite::CreateTensor(builder, builder.CreateVector(scalar_dims),
                             tflite::TensorType_FLOAT32, offset_buffer,
                             builder.CreateString("offset")),
        tflite::CreateTensor(builder, builder.CreateVector(output_dims),
                             tflite::TensorType_FLOAT32, /*buffer=*/0,
                             builder.CreateString("embeddings")),
    });
    auto gather = tflite::CreateOperator(
        builder, kGather, builder.CreateVector<int32_t>({0, 1}),
        builder.CreateVector<int32_t>({2}),
        tflite::BuiltinOptions_GatherOptions,
        tflite::CreateGatherOptions(builder, /*axis=*/1).Union());
    auto cast = tflite::CreateOperator(
        builder, kCast, builder.CreateVector<int32_t>({2}),
        builder.CreateVector<int32_t>({3}), tflite::BuiltinOptions_CastOptions,
        tflite::CreateCastOptions(builder, tflite::TensorType_INT32,
                                  tflite::TensorType_FLOAT32)
            .Union());
    auto add = tflite::CreateOperator(
        builder, kAdd, builder.CreateVector<int32_t>({3, 4}),
        builder.CreateVector<int32_t>({5}), tflite::BuiltinOptions_AddOptions,
        tflite::CreateAddOptions(builder).Union());
    const std::string key = "prefill_embedder_" + std::to_string(tokens);
    batched_graphs.push_back(
        {tflite::CreateSubGraph(builder, tensors_vec,
                                builder.CreateVector<int32_t>({0}),
                                builder.CreateVector<int32_t>({5}),
                                builder.CreateVector({gather, cast, add}),
                                builder.CreateString(key)),
         key});
  }

  // The per-token signature: tokens [1, 1, window_size] -> CAST.
  const std::vector<int32_t> dims = {1, 1, window_size};
  auto per_token_tensors = builder.CreateVector(
      {tflite::CreateTensor(builder, builder.CreateVector(dims),
                            tflite::TensorType_INT32, /*buffer=*/0,
                            builder.CreateString("tokens")),
       tflite::CreateTensor(builder, builder.CreateVector(dims),
                            tflite::TensorType_FLOAT32, /*buffer=*/0,
                            builder.CreateString("embeddings"))});
  auto per_token_cast = tflite::CreateOperator(
      builder, kCast, builder.CreateVector<int32_t>({0}),
      builder.CreateVector<int32_t>({1}), tflite::BuiltinOptions_CastOptions,
      tflite::CreateCastOptions(builder, tflite::TensorType_INT32,
                                tflite::TensorType_FLOAT32)
          .Union());
  Graph per_token = {
      tflite::CreateSubGraph(builder, per_token_tensors,
                             builder.CreateVector<int32_t>({0}),
                             builder.CreateVector<int32_t>({1}),
                             builder.CreateVector({per_token_cast}),
                             builder.CreateString("decode_embedder")),
      "decode_embedder"};

  std::vector<Graph> graphs;
  if (!batched_first) {
    graphs.push_back(per_token);
  }
  graphs.insert(graphs.end(), batched_graphs.begin(), batched_graphs.end());
  if (batched_first) {
    graphs.push_back(per_token);
  }

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> signature_defs;
  for (size_t i = 0; i < graphs.size(); ++i) {
    subgraphs.push_back(graphs[i].subgraph);
    const int32_t output_index = graphs[i].key == "decode_embedder" ? 1 : 5;
    signature_defs.push_back(tflite::CreateSignatureDef(
        builder,
        builder.CreateVector({tflite::CreateTensorMap(
            builder, builder.CreateString("tokens"), 0)}),
        builder.CreateVector({tflite::CreateTensorMap(
            builder, builder.CreateString("embeddings"), output_index)}),
        builder.CreateString(graphs[i].key), /*subgraph_index=*/i));
  }

  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, builder.CreateVector(subgraphs),
      builder.CreateString("batched_cast_embedder"),
      builder.CreateVector(buffers),
      /*metadata_buffer=*/0, /*metadata=*/0,
      builder.CreateVector(signature_defs));
  builder.Finish(model, "TFL3");
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}
// NOLINTEND(misc-include-cleaner)

}  // namespace litert::lm
