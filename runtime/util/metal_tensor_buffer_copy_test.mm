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

#include <array>
#include <atomic>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/util/tensor_buffer_util.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAreArray;

struct ScopedMetalCopyFnOverride {
  DeviceTensorBufferCopyFn previous;

  explicit ScopedMetalCopyFnOverride(DeviceTensorBufferCopyFn replacement)
      : previous(RegisterDeviceTensorBufferCopyFn(
            DeviceTensorBufferCopyBackend::kMetal, replacement)) {}

  ~ScopedMetalCopyFnOverride() {
    RegisterDeviceTensorBufferCopyFn(DeviceTensorBufferCopyBackend::kMetal,
                                     previous);
  }
};

std::atomic<int> g_device_copy_call_count{0};
std::atomic<int> g_device_copy_done_count{0};

absl::StatusOr<bool> CountingMetalCopyWrapper(const Environment& env,
                                              TensorBuffer& dst,
                                              const TensorBuffer& src) {
  g_device_copy_call_count.fetch_add(1, std::memory_order_relaxed);
  absl::StatusOr<bool> copied = CopyMetalTensorBuffer(env, dst, src);
  if (copied.ok() && *copied) {
    g_device_copy_done_count.fetch_add(1, std::memory_order_relaxed);
  }
  return copied;
}

std::vector<float> Iota(size_t n, float start) {
  std::vector<float> values(n);
  for (size_t i = 0; i < n; ++i) values[i] = start + static_cast<float>(i);
  return values;
}

class MetalTensorBufferCopyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    device_ = MTLCreateSystemDefaultDevice();
    if (device_ == nil) {
      GTEST_SKIP() << "No Metal device.";
    }
    queue_ = [device_ newCommandQueue];
    const std::array<EnvironmentOptions::Option, 2> options = {
        EnvironmentOptions::Option(EnvironmentOptions::Tag::kMetalDevice,
                                   (__bridge const void*)device_),
        EnvironmentOptions::Option(EnvironmentOptions::Tag::kMetalCommandQueue,
                                   (__bridge const void*)queue_),
    };
    LITERT_ASSERT_OK_AND_ASSIGN(
        Environment env,
        Environment::Create(EnvironmentOptions(absl::MakeConstSpan(options))));
    env_.emplace(std::move(env));
  }

  absl::StatusOr<TensorBuffer> MakeBuffer(TensorBufferType type,
                                          const std::vector<float>& values) {
    const RankedTensorType tensor_type = MakeRankedTensorType<float>(
        {1, 2, 2, static_cast<int>(values.size() / 4)});
    LITERT_ASSIGN_OR_RETURN(
        TensorBuffer buffer,
        TensorBuffer::CreateManaged(*env_, type, tensor_type,
                                    values.size() * sizeof(float)));
    LITERT_RETURN_IF_ERROR(buffer.Write<float>(absl::MakeConstSpan(values)));
    return buffer;
  }

  static std::vector<float> ReadAll(TensorBuffer& buffer, size_t n) {
    std::vector<float> values(n);
    EXPECT_TRUE(buffer.Read<float>(absl::MakeSpan(values)));
    return values;
  }

  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  std::optional<Environment> env_;
};

TEST_F(MetalTensorBufferCopyTest, AutoRegisteredAndCopiesOnDevice) {
  const std::vector<float> src_values = Iota(32, 1.0f);
  ASSERT_OK_AND_ASSIGN(TensorBuffer src,
                       MakeBuffer(TensorBufferType::kMetalBuffer, src_values));
  ASSERT_OK_AND_ASSIGN(
      TensorBuffer dst,
      MakeBuffer(TensorBufferType::kMetalBuffer, Iota(32, -100.0f)));
  EXPECT_TRUE(HasDeviceTensorBufferCopyFn(src));

  // Static initialization registered `CopyMetalTensorBuffer`.
  ScopedMetalCopyFnOverride override_fn(&CountingMetalCopyWrapper);
  EXPECT_EQ(override_fn.previous, &CopyMetalTensorBuffer);
  g_device_copy_call_count.store(0);
  g_device_copy_done_count.store(0);

  const auto* original_dst_handle = dst.Get();
  ASSERT_OK(CopyTensorBufferContents(*env_, dst, src));
  EXPECT_EQ(dst.Get(), original_dst_handle);
  EXPECT_THAT(ReadAll(dst, src_values.size()), ElementsAreArray(src_values));

  ASSERT_OK_AND_ASSIGN(TensorBuffer cloned, CopyTensorBuffer(*env_, src));
  EXPECT_NE(cloned.Get(), src.Get());
  LITERT_ASSERT_OK_AND_ASSIGN(TensorBufferType cloned_type,
                              cloned.BufferType());
  EXPECT_EQ(cloned_type, TensorBufferType::kMetalBuffer);
  EXPECT_THAT(ReadAll(cloned, src_values.size()), ElementsAreArray(src_values));

  EXPECT_EQ(g_device_copy_call_count.load(), 2);
  EXPECT_EQ(g_device_copy_done_count.load(), 2);
}

TEST_F(MetalTensorBufferCopyTest, TextureFallsBackToHostCopyWithEqualBytes) {
  const std::vector<float> src_values = Iota(16, 3.0f);
  absl::StatusOr<TensorBuffer> src =
      MakeBuffer(TensorBufferType::kMetalTexture, src_values);
  if (!src.ok()) {
    GTEST_SKIP() << "Metal texture TensorBuffer unavailable: " << src.status();
  }
  ASSERT_OK_AND_ASSIGN(
      TensorBuffer dst,
      MakeBuffer(TensorBufferType::kMetalTexture, Iota(16, 0.0f)));

  EXPECT_THAT(CopyMetalTensorBuffer(*env_, dst, *src), IsOkAndHolds(false));

  ScopedMetalCopyFnOverride override_fn(&CountingMetalCopyWrapper);
  g_device_copy_call_count.store(0);
  g_device_copy_done_count.store(0);
  ASSERT_OK(CopyTensorBufferContents(*env_, dst, *src));
  EXPECT_THAT(ReadAll(dst, src_values.size()), ElementsAreArray(src_values));
  EXPECT_EQ(g_device_copy_done_count.load(), 0);
}

TEST_F(MetalTensorBufferCopyTest, MismatchedBufferTypesFallBackWithEqualBytes) {
  const std::vector<float> src_values = Iota(16, 7.0f);
  ASSERT_OK_AND_ASSIGN(TensorBuffer src,
                       MakeBuffer(TensorBufferType::kMetalBuffer, src_values));
  ASSERT_OK_AND_ASSIGN(
      TensorBuffer dst,
      MakeBuffer(TensorBufferType::kHostMemory, Iota(16, 0.0f)));
  EXPECT_FALSE(HasDeviceTensorBufferCopyFn(dst));

  EXPECT_THAT(CopyMetalTensorBuffer(*env_, dst, src), IsOkAndHolds(false));
  ASSERT_OK(CopyTensorBufferContents(*env_, dst, src));
  EXPECT_THAT(ReadAll(dst, src_values.size()), ElementsAreArray(src_values));
}

TEST_F(MetalTensorBufferCopyTest, MismatchedTensorTypesAreAnError) {
  ASSERT_OK_AND_ASSIGN(
      TensorBuffer src,
      MakeBuffer(TensorBufferType::kMetalBuffer, Iota(32, 1.0f)));
  ASSERT_OK_AND_ASSIGN(
      TensorBuffer dst,
      MakeBuffer(TensorBufferType::kMetalBuffer, Iota(16, 1.0f)));
  EXPECT_FALSE(CopyMetalTensorBuffer(*env_, dst, src).ok());
}

}  // namespace
}  // namespace litert::lm
