"""
This script has functions and utilities for model export.

Input:
- HuggingFace weights for any unquantized Qwen3-architecture model

Output:
- Checkpoint file (quantized to Q8_0) compatible with qwen3.c
"""

import argparse
import json
import math
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn

from model import ModelArgs, Transformer

import json
from jinja2 import Template

# -----------------------------------------------------------------------------
# common utilities


NO_TOKEN = 0xFFFFFFFF  # tells the runtime that the model has no BOS token


def serialize_fp32(file, tensor):
    """writes one fp32 tensor to file that is open in wb mode"""
    d = tensor.detach().cpu().view(-1).to(torch.float32).numpy()
    b = d.tobytes()
    file.write(b)


def serialize_int8(file, tensor):
    """writes one int8 tensor to file that is open in wb mode"""
    d = tensor.detach().cpu().view(-1).numpy().astype(np.int8)
    b = d.tobytes()
    file.write(b)


def quantize_q80(w, group_size):
    """
    takes a tensor and returns the Q8_0 quantized version
    i.e. symmetric quantization into int8, range [-127,127]
    """
    assert w.numel() % group_size == 0
    ori_shape = w.shape
    w = w.float()  # convert to float32
    w = w.reshape(-1, group_size)
    # find the max in each group
    wmax = torch.abs(w).max(dim=1).values
    # calculate the scaling factor such that float = quant * scale
    scale = wmax / 127.0
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    # scale into range [-127, 127]
    quant = w / scale[:, None]
    # round to nearest integer
    int8val = torch.round(quant).to(torch.int8)
    # dequantize by rescaling
    fp32val = (int8val.float() * scale[:, None]).view(-1)
    fp32valr = fp32val.reshape(-1, group_size)
    # calculate the max error in each group
    err = torch.abs(fp32valr - w).max(dim=1).values
    # find the max error across all groups
    maxerr = err.max().item()
    return int8val, scale, maxerr


def model_export(model, filepath, group_size=64):
    """
    Export the model weights in Q8_0 into .bin file to be read from C.
    That is:
    - quantize all weights to symmetric int8, in range [-127, 127]
    - all other tensors (the rmsnorm params) are kept and exported in fp32
    - quantization is done in groups of group_size to reduce the effects of any outliers
    """
    version = 1

    # let's first do some validation for this export type
    while model.params.dim % group_size != 0:
        group_size //= 2
        print(f"BACKOFF: reducing group size to {group_size} to fit hidden_dim")
    weights = [
        model.tok_embeddings.weight,
        *[layer.attention.wq.weight for layer in model.layers],
        *[layer.attention.wk.weight for layer in model.layers],
        *[layer.attention.wv.weight for layer in model.layers],
        *[layer.attention.wo.weight for layer in model.layers],
        *[layer.feed_forward.w1.weight for layer in model.layers],
        *[layer.feed_forward.w2.weight for layer in model.layers],
        *[layer.feed_forward.w3.weight for layer in model.layers],
    ]
    shared_classifier = torch.equal(model.tok_embeddings.weight, model.output.weight)

    if not shared_classifier:
        weights.append(model.output.weight)
    for i, w in enumerate(weights):
        assert (
            w.numel() % group_size == 0
        ), f"weight {i} has numel {w.numel()}, not a multiple of group_size {group_size}"

    # write
    out_file = open(filepath, "wb")
    # first write out the header. the header will be 256 bytes
    # 1) write magic, which will be uint32 of "ajc1" in ASCII
    out_file.write(struct.pack("I", 0x616A6331))
    # 2) write version, which will be int
    out_file.write(struct.pack("i", version))
    # 3) write the params, which will be 7 ints
    p = model.params
    hidden_dim = model.layers[0].feed_forward.w1.weight.shape[0]
    n_kv_heads = p.n_heads if p.n_kv_heads is None else p.n_kv_heads
    header = struct.pack(
        "iiiiiiiiii",
        p.dim,
        hidden_dim,
        p.n_layers,
        p.n_heads,
        n_kv_heads,
        p.vocab_size,
        p.max_seq_len,
        p.head_dim,
        int(shared_classifier),
        group_size
    )
    out_file.write(header)

    pad = 256 - out_file.tell()  # pad rest with zeros; tell returns current pos
    assert pad >= 0
    out_file.write(b"\0" * pad)
    # now that the header is done, let's write out the model

    # first let's write out all the params that we are keeping in fp32: the norms
    for layer in model.layers:  # attention norms
        serialize_fp32(out_file, layer.attention_norm.weight)
    for layer in model.layers:  # MLP norms
        serialize_fp32(out_file, layer.ffn_norm.weight)
    serialize_fp32(out_file, model.norm.weight)  # final pre-classifier norm

    # write out the QK-RMSNorm weights (Qwen3)
    for layer in model.layers:
        serialize_fp32(out_file, layer.attention.lq.weight)
    for layer in model.layers:
        serialize_fp32(out_file, layer.attention.lk.weight)

    # now let's write out all the params that we are quantizing to Q8_0
    # note we skip classifier weights, which are shared with the embedding
    ew = []
    for i, w in enumerate(weights):
        # quantize this weight
        q, s, err = quantize_q80(w, group_size)
        # save the int8 weights to file
        serialize_int8(out_file, q)  # save the tensor in int8
        serialize_fp32(out_file, s)  # save scale factors
        # logging
        ew.append((err, w.shape))
        print(
            f"{i+1}/{len(weights)} quantized {tuple(w.shape)} to Q8_0 with max error {err:.8f}"
        )

    # print the highest error across all weights, should be very small, e.g. O(~0.001)
    ew.sort(reverse=True)
    print(f"max quantization group error across all weights: {ew[0][0]:.8f}")

    # write to binary file
    out_file.close()
    print(f"Written model checkpoint to {filepath}")


def _write_quantized_tensor(out_file, tensor, group_size):
    q, scale, error = quantize_q80(tensor, group_size)
    serialize_int8(out_file, q)
    serialize_fp32(out_file, scale)
    return error, tensor.shape


def model_export_qwen35(hf_path, filepath, group_size=64):
    """
    Export the text tower of a Qwen3.5 multimodal checkpoint.

    Version 2 checkpoints keep the version 1 prefix and use lazily-read
    safetensors so the vision tower never needs to be materialized.
    """
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer

    config_path = hf_path
    if os.path.isdir(hf_path):
        config_file = os.path.join(hf_path, "config.json")
        index_file = os.path.join(hf_path, "model.safetensors.index.json")
        single_file = os.path.join(hf_path, "model.safetensors")
    else:
        config_file = hf_hub_download(hf_path, "config.json")
        try:
            index_file = hf_hub_download(hf_path, "model.safetensors.index.json")
        except Exception:
            index_file = None
        single_file = None if index_file else hf_hub_download(hf_path, "model.safetensors")

    with open(config_file, "r", encoding="utf-8") as f:
        config_json = json.load(f)
    text_config = config_json.get("text_config", config_json)
    if config_json.get("model_type") != "qwen3_5" and text_config.get("model_type") != "qwen3_5_text":
        raise ValueError(f"{hf_path} is not a Qwen3.5 checkpoint")

    dim = text_config["hidden_size"]
    hidden_dim = text_config["intermediate_size"]
    n_layers = text_config["num_hidden_layers"]
    n_heads = text_config["num_attention_heads"]
    n_kv_heads = text_config["num_key_value_heads"]
    vocab_size = text_config["vocab_size"]
    max_seq_len = min(text_config["max_position_embeddings"], 32768)
    head_dim = text_config.get("head_dim", dim // n_heads)
    layer_types = text_config.get("layer_types")
    if layer_types is None:
        interval = text_config.get("full_attention_interval", 4)
        layer_types = [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(n_layers)
        ]

    linear_layers = [i for i, t in enumerate(layer_types) if t == "linear_attention"]
    full_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    if len(linear_layers) + len(full_layers) != n_layers:
        raise ValueError(f"unsupported Qwen3.5 layer types: {layer_types}")

    linear_n_heads = text_config["linear_num_key_heads"]
    linear_n_value_heads = text_config["linear_num_value_heads"]
    linear_key_dim = text_config["linear_key_head_dim"]
    linear_value_dim = text_config["linear_value_head_dim"]
    conv_kernel = text_config["linear_conv_kernel_dim"]
    rope = text_config.get("rope_parameters", {})
    rope_dim = int(head_dim * rope.get("partial_rotary_factor", 1.0))
    rope_theta = float(rope.get("rope_theta", 1000000.0))
    shared_classifier = bool(config_json.get("tie_word_embeddings", text_config.get("tie_word_embeddings", False)))

    if max(dim, hidden_dim, n_heads * head_dim * 2, 2 * linear_n_heads * linear_key_dim + linear_n_value_heads * linear_value_dim) % group_size:
        while any(value % group_size for value in (
            dim,
            hidden_dim,
            n_heads * head_dim * 2,
            2 * linear_n_heads * linear_key_dim + linear_n_value_heads * linear_value_dim,
        )):
            group_size //= 2
            if group_size == 0:
                raise ValueError("could not find a valid Q8 group size")
        print(f"BACKOFF: reducing group size to {group_size} for Qwen3.5 tensor shapes")

    if index_file and os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            weight_files = sorted(set(json.load(f)["weight_map"].values()))
        shard_paths = [
            os.path.join(hf_path, name) if os.path.isdir(hf_path) else hf_hub_download(hf_path, name)
            for name in weight_files
            if name.endswith(".safetensors")
        ]
    else:
        shard_paths = [single_file]

    handles = [safe_open(path, framework="pt", device="cpu") for path in shard_paths]
    tensor_files = {}
    for handle in handles:
        for key in handle.keys():
            if key.startswith("model.language_model.") or key.startswith("lm_head."):
                tensor_files[key] = handle

    def get(key):
        try:
            return tensor_files[key].get_tensor(key)
        except KeyError as exc:
            raise KeyError(f"required Qwen3.5 tensor is missing: {key}") from exc

    prefix = "model.language_model."
    expected = {
        "embedding": prefix + "embed_tokens.weight",
        "final_norm": prefix + "norm.weight",
    }
    if not shared_classifier:
        expected["classifier"] = "lm_head.weight"
    for value in expected.values():
        get(value)

    with open(filepath, "wb") as out_file:
        out_file.write(struct.pack("<I", 0x616A6331))
        out_file.write(struct.pack("<i", 2))
        out_file.write(struct.pack(
            "<20i",
            dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size,
            max_seq_len, head_dim, int(shared_classifier), group_size,
            len(full_layers), len(linear_layers),
            linear_n_heads, linear_n_value_heads, linear_key_dim,
            linear_value_dim, conv_kernel, rope_dim,
            int(rope_theta), 1,
        ))
        layer_mask = 0
        for layer in full_layers:
            layer_mask |= 1 << layer
        out_file.write(struct.pack("<I", layer_mask))
        out_file.write(struct.pack("<I", 0))
        out_file.write(b"\0" * (256 - out_file.tell()))

        for layer in range(n_layers):
            serialize_fp32(out_file, get(f"{prefix}layers.{layer}.input_layernorm.weight"))
        for layer in range(n_layers):
            serialize_fp32(out_file, get(f"{prefix}layers.{layer}.post_attention_layernorm.weight"))
        serialize_fp32(out_file, get(expected["final_norm"]))
        for layer in full_layers:
            serialize_fp32(out_file, get(f"{prefix}layers.{layer}.self_attn.q_norm.weight"))
        for layer in full_layers:
            serialize_fp32(out_file, get(f"{prefix}layers.{layer}.self_attn.k_norm.weight"))
        for name in ("A_log", "dt_bias", "norm.weight"):
            for layer in linear_layers:
                serialize_fp32(
                    out_file,
                    get(f"{prefix}layers.{layer}.linear_attn.{name}"),
                )

        errors = []
        quantized = [get(expected["embedding"])]
        quantized.extend(get(f"{prefix}layers.{layer}.self_attn.q_proj.weight") for layer in full_layers)
        quantized.extend(get(f"{prefix}layers.{layer}.self_attn.k_proj.weight") for layer in full_layers)
        quantized.extend(get(f"{prefix}layers.{layer}.self_attn.v_proj.weight") for layer in full_layers)
        quantized.extend(get(f"{prefix}layers.{layer}.self_attn.o_proj.weight") for layer in full_layers)
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "conv1d", "out_proj"):
            quantized.extend(
                get(f"{prefix}layers.{layer}.linear_attn.{name}.weight")
                for layer in linear_layers
            )
        quantized.extend(get(f"{prefix}layers.{layer}.mlp.gate_proj.weight") for layer in range(n_layers))
        quantized.extend(get(f"{prefix}layers.{layer}.mlp.down_proj.weight") for layer in range(n_layers))
        quantized.extend(get(f"{prefix}layers.{layer}.mlp.up_proj.weight") for layer in range(n_layers))
        if not shared_classifier:
            quantized.append(get(expected["classifier"]))

        for i, tensor in enumerate(quantized):
            error = _write_quantized_tensor(out_file, tensor, group_size)
            errors.append(error)
            print(f"{i + 1}/{len(quantized)} quantized {tuple(tensor.shape)} to Q8_0 (max error {error[0]:.8f})")
    print(f"max quantization group error across all weights: {max(x[0] for x in errors):.8f}")
    print(f"Written Qwen3.5 text checkpoint to {filepath}")

    tokenizer = AutoTokenizer.from_pretrained(hf_path)
    holder = type("TokenizerHolder", (), {
        "tokenizer": tokenizer,
        "bos_token_id": NO_TOKEN if tokenizer.bos_token_id is None else tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id or 0,
    })()
    build_tokenizer(holder, filepath)
    build_prompts(holder, filepath)

## Tokenizer functions

def bytes_to_unicode():
    """Reference GPT-2 byte→Unicode map."""
    bs = list(range(ord("!"), ord("~") + 1))
    bs += list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))

def internal_to_bytes(U2B, token_str: str) -> bytes:
    return b''.join(
        bytes([U2B[ch]]) if ch in U2B else ch.encode('utf-8')
        for ch in token_str
    )

def build_tokenizer(model, file):
    # Build the reverse table once
    B2U = bytes_to_unicode()
    U2B = {u: b for b, u in B2U.items()}

    # Load tokenizer (adjust as needed)
    tokenizer = model.tokenizer

    # Get ID → token mapping
    vocab = tokenizer.get_vocab()
    id_to_token = {v: k for k, v in vocab.items()}
    all_tokens = [id_to_token[i] for i in sorted(id_to_token)]

    tokenizer_data = json.loads(tokenizer.backend_tokenizer.to_str())

    # Extract vocab and merge rules
    vocab = tokenizer_data["model"]["vocab"]
    merges = tokenizer_data["model"]["merges"]

    # Build merge rank table
    merge_rank = {''.join(tuple(merge if isinstance(merge, list) else merge.split())): i for i, merge in enumerate(merges)}

    # Create pseudo-score dictionary
    # Tokens from initial vocab get score 0 (unmerged tokens)
    # Merged tokens get scores based on merge rank
    pseudo_scores = {}
    for token_id, token in enumerate(all_tokens):
        # If this token was the result of a merge, it will appear in merge_rank
        rank = merge_rank.get(token)

        if rank is not None:
            score = -math.log(rank + 1)
        else:
            score = -1e6  # Initial vocab tokens
        pseudo_scores[token] = score

    max_token_length = max(len(t) for t in all_tokens)

    # Write to binary
    with open(file + ".tokenizer", "wb") as out_f:
        # Header: max_token_length, bos_token_id, eos_token_id
        out_f.write(struct.pack("<I", max_token_length))
        out_f.write(struct.pack("<I", model.bos_token_id))
        out_f.write(struct.pack("<I", model.eos_token_id))

        for id, token in enumerate(all_tokens):
            token_bytes = internal_to_bytes(U2B, token)
            out_f.write(struct.pack("f", pseudo_scores[token])) # merge score
            out_f.write(struct.pack("<I", len(token_bytes))) # 4 bytes: token length
            out_f.write(token_bytes)                         # UTF-8 bytes

    print(f"Written tokenizer model to {file}.tokenizer")

def build_prompts(model, file):
    # Compile the template
    template = Template(model.tokenizer.chat_template)

    # Render the templates and write out the prompts

    messages = [
        {"role": "user", "content": "%s"}
    ]

    rendered_prompt = template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)
    with open(file + '.template', 'w', encoding='utf-8', newline='') as f:
        f.write(rendered_prompt)

    rendered_prompt = template.render(messages=messages, add_generation_prompt=True, enable_thinking=True)
    with open(file + '.template.with-thinking', 'w', encoding='utf-8', newline='') as f:
        f.write(rendered_prompt)

    messages = [
        {"role": "system", "content": "%s"},
        {"role": "user", "content": "%s"}
    ]

    rendered_prompt = template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)
    with open(file + '.template.with-system', 'w', encoding='utf-8', newline='') as f:
        f.write(rendered_prompt)

    rendered_prompt = template.render(messages=messages, add_generation_prompt=True, enable_thinking=True)
    with open(file + '.template.with-system-and-thinking', 'w', encoding='utf-8', newline='') as f:
        f.write(rendered_prompt)

    print(f"Written prompt templates to {file}.template.*")

# -----------------------------------------------------------------------------
# Load / import functions


def load_hf_model(model_path):

    try:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("Error: transformers package is required to load huggingface models")
        print("Please run `pip install transformers` to install it")
        return None

    from transformers import AutoConfig
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if model_config.model_type == "qwen3_5" or model_config.model_type == "qwen3_5_text":
        return None

    # load HF model
    hf_model = AutoModelForCausalLM.from_pretrained(model_path)
    hf_dict = hf_model.state_dict()

    # convert config to ModelArgs
    config = ModelArgs()

    config.dim = hf_model.config.hidden_size
    config.n_layers = hf_model.config.num_hidden_layers
    config.n_heads = hf_model.config.num_attention_heads
    config.n_kv_heads = hf_model.config.num_key_value_heads
    config.vocab_size = hf_model.config.vocab_size
    config.hidden_dim = hf_model.config.intermediate_size
    config.norm_eps = hf_model.config.rms_norm_eps
    config.max_seq_len = hf_model.config.max_position_embeddings
    config.head_dim = hf_model.config.head_dim if hasattr(hf_model.config, "head_dim") else config.dim // config.n_heads

    print(config)

    # create a new Transformer object and set weights
    model = Transformer(config)

    model.tok_embeddings.weight = nn.Parameter(hf_dict["model.embed_tokens.weight"])
    model.norm.weight = nn.Parameter(hf_dict["model.norm.weight"])

    model.tokenizer = AutoTokenizer.from_pretrained(model_path)
    model.bos_token_id = hf_model.config.bos_token_id if hasattr(hf_model.config, "bos_token_id") else 0
    model.eos_token_id = hf_model.config.eos_token_id if hasattr(hf_model.config, "eos_token_id") else 0

    for layer in model.layers:
        i = layer.layer_id
        layer.attention_norm.weight = nn.Parameter(
            hf_dict[f"model.layers.{i}.input_layernorm.weight"]
        )
        layer.attention.wq.weight = nn.Parameter(
            hf_dict[f"model.layers.{i}.self_attn.q_proj.weight"]
        )
        layer.attention.wk.weight = nn.Parameter(
            hf_dict[f'model.layers.{i}.self_attn.k_proj.weight']
        )
        layer.attention.wv.weight = nn.Parameter(
            hf_dict[f"model.layers.{i}.self_attn.v_proj.weight"]
        )
        layer.attention.wo.weight = nn.Parameter(
            hf_dict[f"model.layers.{i}.self_attn.o_proj.weight"]
        )
        layer.attention.lq.weight = nn.Parameter(
            hf_dict[f"model.layers.{i}.self_attn.q_norm.weight"]
        )
        layer.attention.lk.weight = nn.Parameter(
            hf_dict[f"model.layers.{i}.self_attn.k_norm.weight"]
        )
        layer.ffn_norm.weight = nn.Parameter(
            hf_dict[f"model.layers.{i}.post_attention_layernorm.weight"]
        )
        layer.feed_forward.w1.weight = nn.Parameter(
            hf_dict[f"model.layers.{i}.mlp.gate_proj.weight"]
        )
        layer.feed_forward.w2.weight = nn.Parameter(
            hf_dict[f"model.layers.{i}.mlp.down_proj.weight"]
        )
        layer.feed_forward.w3.weight = nn.Parameter(
            hf_dict[f"model.layers.{i}.mlp.up_proj.weight"]
        )

    # final classifier
    model.output.weight = nn.Parameter(hf_dict["lm_head.weight"])
    model.eval()
    return model


# -----------------------------------------------------------------------------
# CLI entrypoint

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("filepath", type=str, help="the output filepath")
    parser.add_argument("hfpath", type=str, help="huggingface model path")
    args = parser.parse_args()

    if os.path.isdir(args.hfpath):
        with open(os.path.join(args.hfpath, "config.json"), "r", encoding="utf-8") as config_file:
            hf_config = json.load(config_file)
    else:
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(args.hfpath, "config.json"), "r", encoding="utf-8") as config_file:
            hf_config = json.load(config_file)

    if hf_config["model_type"] == "qwen3_5":
        model_export_qwen35(args.hfpath, args.filepath)
        raise SystemExit(0)

    model = load_hf_model(args.hfpath)

    # export
    build_tokenizer(model, args.filepath)
    build_prompts(model, args.filepath)
    model_export(model, args.filepath)
