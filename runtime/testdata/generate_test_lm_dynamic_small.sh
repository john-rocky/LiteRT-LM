#!/usr/bin/env bash
# Copyright 2026 The ODML Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Requires Git, uv, Python 3.12 and network access to GitHub and PyPI.
# The only model input is the SentencePiece tokenizer from test_lm_dynamic.litertlm.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 WORK_DIR OUTPUT_DIR" >&2
  exit 2
fi
fixture_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
mkdir -p -- "$1" "$2"
work=$(cd -- "$1" && pwd -P)
output=$(cd -- "$2" && pwd -P)
for name in test_lm_dynamic_small.litertlm test_lm_dynamic_small_tflite_weights.litertlm; do
  if [[ -e "$output/$name" ]]; then
    echo "Output already exists: $output/$name" >&2
    exit 2
  fi
done

build=$(mktemp -d "$work/dynamic-small.XXXXXXXX")
export HOME="$build/home" CFFIXED_USER_HOME="$build/home"
export TMPDIR="$build/tmp" TMP="$build/tmp" TEMP="$build/tmp"
export XDG_CACHE_HOME="$work/xdg/cache" XDG_CONFIG_HOME="$build/xdg/config"
export XDG_DATA_HOME="$build/xdg/data" XDG_STATE_HOME="$build/xdg/state"
export UV_CACHE_DIR="$work/uv" UV_PYTHON_DOWNLOADS=never UV_CONCURRENT_DOWNLOADS=8
export HF_HOME="$build/hf" HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
mkdir -p -- "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" \
  "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$HF_HOME" "$build/pack"

# Use the exporter and package versions used to produce the original model.
litert_torch_revision=37a622b51ec186fefc24342046e35c8d7ac46489
litert_lm_version=0.20.0.dev20261118
torch_src="$build/litert-torch"
git init -q -- "$torch_src"
git -C "$torch_src" fetch --depth 1 \
  https://github.com/google-ai-edge/litert-torch.git "$litert_torch_revision"
git -C "$torch_src" checkout --detach "$litert_torch_revision"

python3.12 -m venv --without-pip "$build/venv"
python="$build/venv/bin/python"
uv --no-config pip install --python "$python" --index-url https://pypi.org/simple \
  'torch==2.14.0' 'torchvision==0.29.0' 'torchaudio==2.11.0' 'torchao==0.18.0' \
  'transformers==5.23.0' "litert-lm-nightly==$litert_lm_version" \
  "litert-lm-builder-nightly==$litert_lm_version" \
  'ai-edge-litert-nightly[model-utils]==2.4.0.dev20261118' \
  'litert-converter==0.6.0.dev20261118' 'litert-quantizer-nightly==0.12.0.dev20261117' \
  'jax==0.12.1' 'numpy==2.5.5' 'scipy==1.18.1' 'protobuf==7.37.0rc3' \
  'flatbuffers==25.12.19' 'safetensors==0.9.0rc1' 'tokenizers==0.23.3' \
  'sentencepiece==0.2.3' 'typer==0.28.0' \
  fire jaxtyping multipledispatch kagglehub tabulate rich pillow

helper="$fixture_dir/generate_test_lm_dynamic_small.py"
cd -- "$build"
"$python" "$helper" checkpoint "$build/ckpt"
PYTHONPATH="$torch_src" "$python" -m litert_torch.generative.export_hf \
  --model="$build/ckpt" --output_dir="$build/export" \
  --enable_dynamic_shape=True --apply_gpu_composites=False \
  --quantization_recipe=none --externalize_weights=False \
  --bundle_litert_lm=False --cache_length=64 --prefill_lengths=8

models=()
while IFS= read -r -d '' model; do
  models+=("$model")
done < <(find "$build/export" -type f -name '*.tflite' -print0)
if [[ ${#models[@]} -ne 1 ]]; then
  echo "Expected one exported .tflite file, found ${#models[@]}" >&2
  exit 1
fi
cp -- "${models[0]}" "$build/pack/model.tflite"
"$python" "$helper" tokenizer "$fixture_dir/test_lm_dynamic.litertlm" \
  "$build/pack/tokenizer.spiece"
"$python" "$helper" pack "$build/pack" "$output"
