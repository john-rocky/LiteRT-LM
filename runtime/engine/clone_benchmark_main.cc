// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Measures what `Session::Clone()` costs in time and in process memory.
//
// The program creates one session, prefills the prompt from
// `--input_prompt_file` and decodes the first reply (greedy). It then clones
// that session `--num_clones` times and keeps every clone open. After the first
// reply and after each `Clone()` it prints the resident memory of the process,
// so the memory a clone adds is the difference between two lines. At the end it
// prefills a follow-up question in the last clone and decodes its reply, to
// show that a clone still answers.
//
// Build and run on Linux or Android (the memory lines read /proc/self/status;
// for Android, build with --config=android_arm64 and run it with adb shell):
//
//   bazel build //runtime/engine:clone_benchmark_main
//   bazel-bin/runtime/engine/clone_benchmark_main \
//     --model_path=/path/to/model.litertlm --backend=cpu \
//     --input_prompt_file=/path/to/prompt.txt \
//     --max_num_tokens=4096 --num_clones=3 --clone_pause_ms=3000
//
// For Android, build with the Android config used for the CLI and push the
// binary and the shared libraries next to it, as for `litert_lm_main`.
//
// Output, one line each:
//
//   M after_clone=<i> vmrss_kb=<n> rss_anon_kb=<n> rss_file_kb=<n>
//   C clone=<i> seconds=<time of that Clone() call>
//   C last_clone_reply=<start of the reply of the last clone>
//
// `M after_clone=0` is taken after the first reply, before any clone. The
// pause lets the memory settle before it is read.

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/engine/litert_lm_lib.h"

ABSL_FLAG(std::string, model_path, "", "Path of the model to load.");
ABSL_FLAG(std::string, backend, "cpu",
          "Executor backend of the LLM (cpu, gpu, ...).");
ABSL_FLAG(std::string, input_prompt_file, "",
          "File with the prompt that the first reply answers.");
ABSL_FLAG(int, max_num_tokens, 0,
          "Size of the KV cache in tokens. 0 uses the model's default.");
ABSL_FLAG(int, max_output_tokens, 64,
          "Limit of the tokens of every decode.");
ABSL_FLAG(int, num_clones, 3, "How many times to clone the first session.");
ABSL_FLAG(int, clone_pause_ms, 2000,
          "Pause before each memory reading, so that the memory settles.");

namespace {

using ::litert::lm::DecodeConfig;
using ::litert::lm::Engine;
using ::litert::lm::InputData;
using ::litert::lm::InputText;
using Session = ::litert::lm::Engine::Session;
using Clock = std::chrono::steady_clock;

constexpr char kFollowUp[] = "Answer in one short sentence: what is 2 + 2?";

absl::StatusOr<std::string> ReadFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return absl::NotFoundError(absl::StrCat("Cannot open ", path));
  }
  std::ostringstream contents;
  contents << file.rdbuf();
  return contents.str();
}

// Reads a line "<key> <value> kB" of /proc/self/status into `value`.
bool ParseKilobytes(const std::string& line, uint64_t& value) {
  std::istringstream fields(line);
  std::string key, unit;
  return (fields >> key >> value >> unit) && unit == "kB";
}

// Prints the resident memory of this process after `after_clone` clones.
absl::Status PrintMemory(int after_clone) {
  std::ifstream status("/proc/self/status");
  if (!status) {
    return absl::UnavailableError("Cannot open /proc/self/status.");
  }
  uint64_t vmrss = 0, rss_anon = 0, rss_file = 0;
  int found = 0;
  std::string line;
  while (std::getline(status, line)) {
    if (line.compare(0, 6, "VmRSS:") == 0) {
      found += ParseKilobytes(line, vmrss);
    } else if (line.compare(0, 8, "RssAnon:") == 0) {
      found += ParseKilobytes(line, rss_anon);
    } else if (line.compare(0, 8, "RssFile:") == 0) {
      found += ParseKilobytes(line, rss_file);
    }
  }
  if (found != 3) {
    return absl::DataLossError("Cannot read VmRSS, RssAnon and RssFile.");
  }
  std::cout << "M after_clone=" << after_clone << " vmrss_kb=" << vmrss
            << " rss_anon_kb=" << rss_anon << " rss_file_kb=" << rss_file
            << std::endl;
  return absl::OkStatus();
}

absl::Status Prefill(Session& session, const std::string& text) {
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText(text));
  return session.RunPrefill(inputs);
}

absl::Status Run() {
  litert::lm::LiteRtLmSettings settings;
  settings.model_path = absl::GetFlag(FLAGS_model_path);
  settings.backend = absl::GetFlag(FLAGS_backend);
  settings.max_num_tokens = absl::GetFlag(FLAGS_max_num_tokens);
  settings.max_output_tokens = absl::GetFlag(FLAGS_max_output_tokens);
  settings.sampler_top_k = 1;  // Greedy, so that every run decodes the same.
  const int num_clones = absl::GetFlag(FLAGS_num_clones);
  const absl::Duration pause =
      absl::Milliseconds(absl::GetFlag(FLAGS_clone_pause_ms));
  if (settings.model_path.empty() || num_clones < 1 ||
      absl::GetFlag(FLAGS_input_prompt_file).empty()) {
    return absl::InvalidArgumentError(
        "--model_path and --input_prompt_file are required, and --num_clones "
        "must be at least 1.");
  }
  ABSL_ASSIGN_OR_RETURN(std::string prompt,
                        ReadFile(absl::GetFlag(FLAGS_input_prompt_file)));
  if (prompt.empty()) {
    return absl::InvalidArgumentError("The prompt file is empty.");
  }

  ABSL_ASSIGN_OR_RETURN(auto engine_settings,
                        litert::lm::CreateEngineSettings(settings));
  ABSL_ASSIGN_OR_RETURN(auto engine,
                        litert::lm::CreateEngine(settings, engine_settings));
  DecodeConfig decode_config = DecodeConfig::CreateDefault();
  decode_config.SetMaxOutputTokens(settings.max_output_tokens);

  ABSL_ASSIGN_OR_RETURN(
      auto original,
      engine->CreateSession(litert::lm::CreateSessionConfig(settings)));
  ABSL_RETURN_IF_ERROR(Prefill(*original, prompt));
  ABSL_RETURN_IF_ERROR(original->RunDecode(decode_config).status());
  absl::SleepFor(pause);
  ABSL_RETURN_IF_ERROR(PrintMemory(0));

  // The original stays open, and so does every clone until the program ends.
  std::vector<std::unique_ptr<Session>> clones;
  clones.reserve(num_clones);
  for (int i = 1; i <= num_clones; ++i) {
    const auto start = Clock::now();
    ABSL_ASSIGN_OR_RETURN(auto clone, original->Clone());
    const std::chrono::duration<double> elapsed = Clock::now() - start;
    clones.push_back(std::move(clone));
    std::cout << "C clone=" << i << " seconds=" << std::fixed
              << std::setprecision(9) << elapsed.count() << std::endl;
    absl::SleepFor(pause);
    ABSL_RETURN_IF_ERROR(PrintMemory(i));
  }

  ABSL_RETURN_IF_ERROR(Prefill(*clones.back(), kFollowUp));
  ABSL_ASSIGN_OR_RETURN(auto response,
                        clones.back()->RunDecode(decode_config));
  const auto& texts = response.GetTexts();
  std::string reply = texts.empty() ? std::string() : texts.front();
  if (reply.size() > 80) reply.resize(80);
  for (char& c : reply) {
    if (c == '\n' || c == '\r') c = ' ';
  }
  std::cout << "C last_clone_reply=" << reply << std::endl;

  // Release the clones newest first.
  while (!clones.empty()) clones.pop_back();
  return absl::OkStatus();
}

}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  const absl::Status status = Run();
  if (!status.ok()) {
    std::cerr << "clone_benchmark_main failed: " << status << std::endl;
    return 1;
  }
  return 0;
}
