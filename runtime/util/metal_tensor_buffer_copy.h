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


#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_METAL_TENSOR_BUFFER_COPY_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_METAL_TENSOR_BUFFER_COPY_H_

#include "absl/status/statusor.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert

namespace litert::lm {

// Copies the contents of a Metal-buffer-backed `TensorBuffer` `src` into `dst`
// on the GPU with one blit command on the Metal command queue stored in `env`,
// instead of locking both buffers through host memory.
//
// Linking `:metal_tensor_buffer_copy` automatically registers this function
// with
// `RegisterDeviceTensorBufferCopyFn(DeviceTensorBufferCopyBackend::kMetal,
// ...)` so `CopyTensorBuffer` and `CopyTensorBufferContents` use it for Metal
// buffers.
//
// The copy waits for its command buffer to complete before returning, as
// `LiteRtCopyKvCacheMetal` does.
//
// args:
//   env: LiteRT environment holding the `kMetalCommandQueue` option.
//   dst: destination Metal tensor buffer.
//   src: source Metal tensor buffer with the same buffer type, element type
//     and dimensions.
// returns: true once the copy has completed, false when the buffers cannot be
//   copied with one blit (for example texture-backed tensors, a missing command
//   queue, a nonzero buffer offset, different underlying buffer lengths, or the
//   same underlying `MTLBuffer`) so the caller can fall back to a host copy, or
//   an error status if the tensor types mismatch or the copy fails.
absl::StatusOr<bool> CopyMetalTensorBuffer(const litert::Environment& env,
                                           litert::TensorBuffer& dst,
                                           const litert::TensorBuffer& src);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_UTIL_METAL_TENSOR_BUFFER_COPY_H_
