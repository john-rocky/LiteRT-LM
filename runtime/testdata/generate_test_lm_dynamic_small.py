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

"""Checkpoint and packing steps for generate_test_lm_dynamic_small.sh."""

import argparse
import io
import json
import os
import pathlib
import subprocess
import sys

from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_builder import litertlm_peek

_METADATA = """\
start_token {
  token_str: "<s>"
}
stop_tokens {
  token_str: "</s>"
}
"""

# Keep the original file UUIDs and creation timestamps to make packing
# repeatable.
_FILES = (
    (
        "test_lm_dynamic_small.litertlm",
        "true",
        "98925178-8db9-4fb4-908e-12dc16f8f378",
        "2026-11-19T22:58:30.109200+00:00",
    ),
    (
        "test_lm_dynamic_small_tflite_weights.litertlm",
        "false",
        "ef2748c3-32f6-400c-8059-aba43b50360e",
        "2026-11-19T22:58:30.324839+00:00",
    ),
)


def make_checkpoint(directory: pathlib.Path) -> None:
  """Writes the seeded fp32 Llama checkpoint and the export-only tokenizer."""
  import torch  # pylint: disable=g-import-not-at-top
  import transformers  # pylint: disable=g-import-not-at-top

  directory.mkdir()
  config = transformers.LlamaConfig(
      vocab_size=4000,
      hidden_size=16,
      intermediate_size=32,
      num_hidden_layers=1,
      num_attention_heads=2,
      num_key_value_heads=1,
      head_dim=8,
      hidden_act="relu",
      max_position_embeddings=256,
      rms_norm_eps=1e-6,
      rope_theta=10000.0,
      tie_word_embeddings=False,
      bos_token_id=1,
      eos_token_id=2,
      pad_token_id=0,
  )
  torch.manual_seed(0)
  model = transformers.LlamaForCausalLM(config).to(torch.float32).eval()
  model.save_pretrained(directory, safe_serialization=True)

  vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
  vocab.update({f"tok_{i}": i for i in range(4, config.vocab_size)})
  tokenizer = {
      "version": "1.0",
      "truncation": None,
      "padding": None,
      "added_tokens": [],
      "normalizer": None,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": None,
      "decoder": None,
      "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
  }
  (directory / "tokenizer.json").write_text(json.dumps(tokenizer))
  (directory / "tokenizer_config.json").write_text(json.dumps({
      "tokenizer_class": "PreTrainedTokenizerFast",
      "pad_token": "<pad>",
      "bos_token": "<s>",
      "eos_token": "</s>",
      "unk_token": "<unk>",
  }))
  print(
      f"Transformers {transformers.__version__}, PyTorch {torch.__version__},"
      f" {sum(p.numel() for p in model.parameters())} parameters",
      flush=True,
  )


def pack_fixtures(directory: pathlib.Path, output: pathlib.Path) -> None:
  """Packs model.tflite and tokenizer.spiece in both weight layouts."""
  (directory / "LlmMetadataProto.pbtext").write_text(_METADATA)
  packer = pathlib.Path(sys.executable).with_name("litert-lm")
  config = directory / "model.toml"
  for name, weights_in_graph, uuid, timestamp in _FILES:
    config.write_text(f"""\
[system_metadata]
entries = [
  {{ key = "uuid", value_type = "String", value = "{uuid}" }},
  {{ key = "creation_timestamp", value_type = "String", value = "{timestamp}" }},
]

[[section]]
section_type = "LlmMetadata"
data_path = "LlmMetadataProto.pbtext"

[[section]]
model_type = "prefill_decode"
section_type = "TFLiteModel"
data_path = "model.tflite"

[[section]]
section_type = "SP_Tokenizer"
data_path = "tokenizer.spiece"
""")
    litertlm_file = output / name
    subprocess.run(
        [
            str(packer), "pack", str(config), "--output", str(litertlm_file),
            "--weights-in-model-graph", weights_in_graph,
        ],
        check=True,
        env={**os.environ, "SOURCE_DATE_EPOCH": "1795129110"},
    )
    if not litertlm_file.is_file() or litertlm_file.stat().st_size == 0:
      raise RuntimeError(f"litert-lm pack did not write {litertlm_file}")


def extract_tokenizer(
    litertlm_file: pathlib.Path, output: pathlib.Path
) -> None:
  """Copies the existing SentencePiece tokenizer out of the source fixture."""
  header = litertlm_peek.read_litertlm_header(litertlm_file, io.StringIO())
  sections = header.SectionMetadata()
  (tokenizer,) = [
      section
      for section in (
          sections.Objects(i) for i in range(sections.ObjectsLength())
      )
      if section.DataType() == schema.AnySectionDataType.SP_Tokenizer
  ]
  with litertlm_file.open("rb") as source:
    source.seek(tokenizer.BeginOffset())
    size = tokenizer.EndOffset() - tokenizer.BeginOffset()
    data = source.read(size)
  if len(data) != size:
    raise ValueError(f"Incomplete tokenizer section in {litertlm_file}")
  output.write_bytes(data)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  checkpoint = commands.add_parser("checkpoint")
  checkpoint.add_argument("directory", type=pathlib.Path)
  tokenizer = commands.add_parser("tokenizer")
  tokenizer.add_argument("litertlm_file", type=pathlib.Path)
  tokenizer.add_argument("output", type=pathlib.Path)
  pack = commands.add_parser("pack")
  pack.add_argument("directory", type=pathlib.Path)
  pack.add_argument("output", type=pathlib.Path)
  args = parser.parse_args()
  if args.command == "checkpoint":
    make_checkpoint(args.directory)
  elif args.command == "tokenizer":
    extract_tokenizer(args.litertlm_file, args.output)
  else:
    pack_fixtures(args.directory, args.output)


if __name__ == "__main__":
  main()
