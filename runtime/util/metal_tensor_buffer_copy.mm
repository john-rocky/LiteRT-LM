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


#include "runtime/util/metal_tensor_buffer_copy.h"

#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <variant>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "litert/cc/litert_any.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_event.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/util/tensor_buffer_util.h"

namespace litert::lm {
namespace {

void* ExtractHandleFromVariant(const ::litert::LiteRtVariant& variant) {
  if (const auto* int_val = std::get_if<int64_t>(&variant)) {
    return reinterpret_cast<void*>(static_cast<intptr_t>(*int_val));
  }
  if (const auto* ptr_val = std::get_if<void*>(&variant)) {
    return *ptr_val;
  }
  if (const auto* const_ptr_val = std::get_if<const void*>(&variant)) {
    return const_cast<void*>(*const_ptr_val);
  }
  return nullptr;
}

absl::Status WaitTensorBufferEventIfPresent(const ::litert::TensorBuffer& buf) {
  if (!buf.HasEvent()) {
    return absl::OkStatus();
  }
  LITERT_ASSIGN_OR_RETURN(::litert::Event event, buf.GetEvent());
  LITERT_RETURN_IF_ERROR(event.Wait(-1));
  return absl::OkStatus();
}

struct MetalTensorBufferCopyRegistrar {
  MetalTensorBufferCopyRegistrar() {
    RegisterDeviceTensorBufferCopyFn(DeviceTensorBufferCopyBackend::kMetal,
                                     &CopyMetalTensorBuffer);
  }
};

const MetalTensorBufferCopyRegistrar kMetalTensorBufferCopyRegistrar{};

}  // namespace

absl::StatusOr<bool> CopyMetalTensorBuffer(const ::litert::Environment& env,
                                           ::litert::TensorBuffer& dst,
                                           const ::litert::TensorBuffer& src) {
  if (dst.Get() == src.Get()) {
    return true;
  }
  if (!dst.IsMetalMemory() || !src.IsMetalMemory()) {
    return false;
  }

  LITERT_ASSIGN_OR_RETURN(const ::litert::TensorBufferType dst_buffer_type,
                          dst.BufferType());
  LITERT_ASSIGN_OR_RETURN(const ::litert::TensorBufferType src_buffer_type,
                          src.BufferType());
  if (dst_buffer_type != src_buffer_type) {
    return false;
  }

  LITERT_ASSIGN_OR_RETURN(const ::litert::RankedTensorType dst_type,
                          dst.TensorType());
  LITERT_ASSIGN_OR_RETURN(const ::litert::RankedTensorType src_type,
                          src.TensorType());
  if (dst_type.ElementType() != src_type.ElementType() ||
      dst_type.Layout().Dimensions() != src_type.Layout().Dimensions()) {
    return absl::InvalidArgumentError(
        "Cannot copy Metal TensorBuffer contents between mismatched tensor "
        "types.");
  }

  LITERT_ASSIGN_OR_RETURN(const size_t dst_offset, dst.Offset());
  LITERT_ASSIGN_OR_RETURN(const size_t src_offset, src.Offset());
  if (dst_offset != 0 || src_offset != 0) {
    return false;
  }

  auto env_options = env.GetOptions();
  if (!env_options) {
    return false;
  }
  auto queue_opt = env_options->GetOption(
      ::litert::EnvironmentOptions::Tag::kMetalCommandQueue);
  if (!queue_opt) {
    return false;
  }
  void* raw_queue = ExtractHandleFromVariant(*queue_opt);
  if (raw_queue == nullptr) {
    return false;
  }

  auto dst_handle = dst.GetMetalBuffer();
  auto src_handle = src.GetMetalBuffer();
  if (!dst_handle || !src_handle || *dst_handle == nullptr ||
      *src_handle == nullptr) {
    return false;
  }

  @autoreleasepool {
    id dst_object = (__bridge id)(*dst_handle);
    id src_object = (__bridge id)(*src_handle);
    if (![dst_object conformsToProtocol:@protocol(MTLBuffer)] ||
        ![src_object conformsToProtocol:@protocol(MTLBuffer)]) {
      // Texture-backed Metal tensors fall back to locked host copy.
      return false;
    }
    id<MTLBuffer> dst_buffer = (id<MTLBuffer>)dst_object;
    id<MTLBuffer> src_buffer = (id<MTLBuffer>)src_object;
    if (dst_buffer == src_buffer || dst_buffer.length != src_buffer.length) {
      return false;
    }
    if (src_buffer.length == 0) {
      return true;
    }

    ABSL_RETURN_IF_ERROR(WaitTensorBufferEventIfPresent(src));
    ABSL_RETURN_IF_ERROR(WaitTensorBufferEventIfPresent(dst));

    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)raw_queue;
    id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
    if (command_buffer == nil) {
      return false;
    }
    id<MTLBlitCommandEncoder> blit_encoder =
        [command_buffer blitCommandEncoder];
    [blit_encoder copyFromBuffer:src_buffer
                    sourceOffset:0
                        toBuffer:dst_buffer
               destinationOffset:0
                            size:src_buffer.length];
    [blit_encoder endEncoding];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];
    if (command_buffer.status != MTLCommandBufferStatusCompleted) {
      return absl::InternalError("Metal TensorBuffer blit copy failed.");
    }
  }
  return true;
}

}  // namespace litert::lm
