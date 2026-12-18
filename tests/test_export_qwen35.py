import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file

import export


class TensorSerializationTest(unittest.TestCase):
    def test_preserves_checkpoint_tensor_bytes(self):
        output = io.BytesIO()
        export.serialize_fp32(output, torch.tensor(
            [[1.5, -2.25], [0.0, 65536.0]], dtype=torch.float64,
        ))
        self.assertEqual(output.getvalue(), struct.pack("4f", 1.5, -2.25, 0.0, 65536.0))

        output = io.BytesIO()
        export.serialize_int8(output, torch.tensor([[-128, -1], [0, 127]], dtype=torch.int8))
        self.assertEqual(output.getvalue(), struct.pack("4b", -128, -1, 0, 127))

    @unittest.skipUnless(os.path.exists("/proc/self/statm"), "requires Linux memory accounting")
    def test_large_int8_serialization_has_bounded_memory(self):
        subprocess.run([sys.executable, "-c", """
import io
import os
from pathlib import Path
import resource
import torch
import export

torch.set_num_threads(1)
tensor = torch.full((4_000_000,), -127, dtype=torch.int8)
virtual_bytes = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE")
_, hard_limit = resource.getrlimit(resource.RLIMIT_AS)
resource.setrlimit(resource.RLIMIT_AS, (virtual_bytes + 64 * 1024 * 1024, hard_limit))
output = io.BytesIO()
export.serialize_int8(output, tensor)
assert output.getvalue() == b"\\x81" * tensor.numel()
"""], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), check=True)


class _Backend:
    def to_str(self):
        return json.dumps({
            "model": {
                "vocab": {"a": 0, "<|endoftext|>": 1},
                "merges": [],
            },
        })


class _Tokenizer:
    backend_tokenizer = _Backend()
    eos_token_id = 1
    bos_token_id = 0
    chat_template = (
        "{% for message in messages %}{{ message['content'] }}{% endfor %}"
        "<|im_start|>assistant<|im_end|>"
    )

    def get_vocab(self):
        return {"a": 0, "<|endoftext|>": 1}


class Qwen35ExportTest(unittest.TestCase):
    def test_writes_version_two_layout_and_sidecars(self):
        config = {
            "model_type": "qwen3_5",
            "tie_word_embeddings": True,
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 64,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "vocab_size": 2,
                "max_position_embeddings": 128,
                "head_dim": 64,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_conv_kernel_dim": 4,
                "rope_parameters": {
                    "partial_rotary_factor": 0.5,
                    "rope_theta": 10000,
                },
            },
        }
        weights = self._weights()
        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as f:
                json.dump(config, f)
            save_file(weights, os.path.join(directory, "model.safetensors"))
            output = os.path.join(directory, "tiny.bin")

            with mock.patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=_Tokenizer(),
            ):
                export.model_export_qwen35(directory, output, group_size=64)

            with open(output, "rb") as f:
                magic, version = struct.unpack("<Ii", f.read(8))
                fields = struct.unpack("<20iII", f.read(88))
            self.assertEqual(magic, 0x616A6331)
            self.assertEqual(version, 2)
            self.assertEqual(fields[10:12], (1, 1))
            self.assertEqual(fields[20], 2)
            for suffix in (
                ".tokenizer",
                ".template",
                ".template.with-system",
                ".template.with-thinking",
                ".template.with-system-and-thinking",
            ):
                self.assertTrue(os.path.exists(output + suffix))

    @staticmethod
    def _weights():
        prefix = "model.language_model."
        weights = {
            prefix + "embed_tokens.weight": torch.randn(2, 64),
            prefix + "norm.weight": torch.randn(64),
        }
        for layer in range(2):
            layer_prefix = f"{prefix}layers.{layer}."
            weights[layer_prefix + "input_layernorm.weight"] = torch.randn(64)
            weights[layer_prefix + "post_attention_layernorm.weight"] = torch.randn(64)
            for name in ("gate_proj", "up_proj", "down_proj"):
                weights[f"{layer_prefix}mlp.{name}.weight"] = torch.randn(64, 64)

        linear = prefix + "layers.0.linear_attn."
        for name, shape in {
            "in_proj_qkv.weight": (48, 64),
            "in_proj_z.weight": (16, 64),
            "in_proj_b.weight": (2, 64),
            "in_proj_a.weight": (2, 64),
            "conv1d.weight": (48, 1, 4),
            "out_proj.weight": (64, 16),
            "A_log": (2,),
            "dt_bias": (2,),
            "norm.weight": (8,),
        }.items():
            weights[linear + name] = torch.randn(*shape)

        attention = prefix + "layers.1.self_attn."
        for name, shape in {
            "q_proj.weight": (128, 64),
            "k_proj.weight": (64, 64),
            "v_proj.weight": (64, 64),
            "o_proj.weight": (64, 64),
            "q_norm.weight": (64,),
            "k_norm.weight": (64,),
        }.items():
            weights[attention + name] = torch.randn(*shape)
        return weights


if __name__ == "__main__":
    unittest.main()
