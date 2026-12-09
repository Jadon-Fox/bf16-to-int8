#!/usr/bin/env python3
"""Universal 4-architecture INT8 + Keystone (#8) pin converter & pure-C11 pin_verify suite.

Covers:
  - All 4 /opt/orch/current model families: llama, qwen2/qwen3, phi4, gemma4 (nested text_config + PLE + shared KV)
  - Single-shard model.safetensors and multi-shard model.safetensors.index.json (byte-identical determinism)
  - BF16 and F16 dense inputs
  - Side-file propagation: config.json, tokenizer.json, tokenizer_config.json, special_tokens_map.json
  - Deterministic pin_manifest.json with per-tensor scale/role/SHA-256 provenance
  - 0x07 OPEN preservation when tie_word_embeddings is undeclared in config.json
  - Strict fail-closed HARD_BLOCK on NF4 / bitsandbytes / 4-bit requantization attempts
  - Pure-C11 build/pin_verify (-std=c11 -O2 -march=x86-64-v3 -mno-avx512vnni -Wall -Wextra -Werror)
    with 0 vpdp* VNNI instructions, Mode-A inflate, ORCH_MAPPED_INT8_PIN env gate (#8), and corruption traps
  - Cross-verification against /opt/orch/current/bin/orch_inspect_bindings --product when installed
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dtype_io import pack_bf16, unpack_bf16
from keystone import inflate
from nf4 import NF4_CODEBOOK, pack_f32, quantize_nf4
from pin_convert import Policy, convert_pin
from pin_load import verify_pin
from safetensors_io import SafeTensorsFile, write_safetensors

ROOT = Path(__file__).resolve().parent
PIN_VERIFY_BIN = ROOT / "build" / "pin_verify"
ORCH_INSPECT_BINDINGS = Path("/opt/orch/current/bin/orch_inspect_bindings")
ORCH_INSPECT_ROLES = Path("/opt/orch/current/bin/orch_inspect_tensor_roles")


def _pack_f16(vals: List[float]) -> bytes:
    """IEEE 754 binary16 little-endian packer (stdlib only)."""
    return struct.pack("<" + "e" * len(vals), *[float(v) for v in vals])


def _det_weights(n: int, seed: int, dtype: str = "BF16") -> bytes:
    rng = random.Random(seed)
    vals = [rng.gauss(0.0, 0.04) for _ in range(n)]
    if n >= 64:
        vals[0] = 0.35
        vals[1] = -0.28
    if dtype == "F16":
        return _pack_f16(vals)
    return pack_bf16(vals)


def _assert_clean_dict(obj: Any, where: str = "root") -> None:
    """Enforce zero empty keys and zero S60 standing seal stamps."""
    banned = {"", "train_ok", "measured_omega"}
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in banned, f"forbidden key {k!r} at {where}"
            _assert_clean_dict(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_clean_dict(v, f"{where}[{idx}]")


def _write_side_files(src_dir: Path, cfg: Dict[str, Any]) -> None:
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (src_dir / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {"<s>": 0, "</s>": 1}}}) + "\n"
    )
    (src_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<s>", "eos_token": "</s>"}) + "\n"
    )
    (src_dir / "special_tokens_map.json").write_text(
        json.dumps({"bos_token": "<s>", "eos_token": "</s>"}) + "\n"
    )


def _build_arch_fixture(
    src_dir: Path,
    family: str,
    *,
    sharded: bool = False,
    dtype: str = "BF16",
    omit_tie_flag: bool = False,
) -> Dict[str, Any]:
    """Synthesize a complete, geometry-exact 2-layer checkpoint for one of the 4 orch families."""
    src_dir.mkdir(parents=True, exist_ok=True)
    tensors: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
    seed = 100

    def add_t(name: str, shape: Tuple[int, ...], dt: str = dtype) -> None:
        nonlocal seed
        seed += 1
        n = 1
        for d in shape:
            n *= d
        tensors.append((name, dt, shape, _det_weights(n, seed, dt)))

    if family == "llama":
        h, inter, qh, kvh, hd, vocab, n_layers = 64, 128, 4, 2, 16, 96, 2
        cfg: Dict[str, Any] = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": n_layers,
            "num_attention_heads": qh,
            "num_key_value_heads": kvh,
            "head_dim": hd,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "hidden_act": "silu",
        }
        if not omit_tie_flag:
            cfg["tie_word_embeddings"] = False
        add_t("model.embed_tokens.weight", (vocab, h))
        add_t("model.norm.weight", (h,))
        add_t("lm_head.weight", (vocab, h))
        for li in range(n_layers):
            lp = f"model.layers.{li}"
            add_t(f"{lp}.input_layernorm.weight", (h,))
            add_t(f"{lp}.post_attention_layernorm.weight", (h,))
            add_t(f"{lp}.self_attn.q_proj.weight", (qh * hd, h))
            add_t(f"{lp}.self_attn.k_proj.weight", (kvh * hd, h))
            add_t(f"{lp}.self_attn.v_proj.weight", (kvh * hd, h))
            add_t(f"{lp}.self_attn.o_proj.weight", (h, qh * hd))
            add_t(f"{lp}.mlp.gate_proj.weight", (inter, h))
            add_t(f"{lp}.mlp.up_proj.weight", (inter, h))
            add_t(f"{lp}.mlp.down_proj.weight", (h, inter))
        expected_linears = n_layers * 7

    elif family in ("qwen2", "qwen3"):
        h, inter, qh, kvh, hd, vocab, n_layers = 64, 128, 4, 2, 16, 96, 2
        cfg = {
            "architectures": ["Qwen3ForCausalLM" if family == "qwen3" else "Qwen2ForCausalLM"],
            "model_type": family,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": n_layers,
            "num_attention_heads": qh,
            "num_key_value_heads": kvh,
            "head_dim": hd,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": True,
            "hidden_act": "silu",
        }
        add_t("model.embed_tokens.weight", (vocab, h))
        add_t("model.norm.weight", (h,))
        for li in range(n_layers):
            lp = f"model.layers.{li}"
            add_t(f"{lp}.input_layernorm.weight", (h,))
            add_t(f"{lp}.post_attention_layernorm.weight", (h,))
            add_t(f"{lp}.self_attn.q_proj.weight", (qh * hd, h))
            add_t(f"{lp}.self_attn.k_proj.weight", (kvh * hd, h))
            add_t(f"{lp}.self_attn.v_proj.weight", (kvh * hd, h))
            add_t(f"{lp}.self_attn.o_proj.weight", (h, qh * hd))
            if family == "qwen2":
                add_t(f"{lp}.self_attn.q_proj.bias", (qh * hd,))
                add_t(f"{lp}.self_attn.k_proj.bias", (kvh * hd,))
                add_t(f"{lp}.self_attn.v_proj.bias", (kvh * hd,))
            else:
                add_t(f"{lp}.self_attn.q_norm.weight", (hd,))
                add_t(f"{lp}.self_attn.k_norm.weight", (hd,))
            add_t(f"{lp}.mlp.gate_proj.weight", (inter, h))
            add_t(f"{lp}.mlp.up_proj.weight", (inter, h))
            add_t(f"{lp}.mlp.down_proj.weight", (h, inter))
        expected_linears = n_layers * 7

    elif family == "phi4":
        h, inter, qh, kvh, hd, vocab, n_layers = 64, 128, 4, 2, 16, 96, 2
        cfg = {
            "architectures": ["Phi3ForCausalLM"],
            "model_type": "phi3",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": n_layers,
            "num_attention_heads": qh,
            "num_key_value_heads": kvh,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.75,
            "tie_word_embeddings": True,
            "hidden_act": "silu",
        }
        add_t("model.embed_tokens.weight", (vocab, h))
        add_t("model.norm.weight", (h,))
        for li in range(n_layers):
            lp = f"model.layers.{li}"
            add_t(f"{lp}.input_layernorm.weight", (h,))
            add_t(f"{lp}.post_attention_layernorm.weight", (h,))
            add_t(f"{lp}.self_attn.qkv_proj.weight", ((qh + 2 * kvh) * hd, h))
            add_t(f"{lp}.self_attn.o_proj.weight", (h, qh * hd))
            add_t(f"{lp}.mlp.gate_up_proj.weight", (2 * inter, h))
            add_t(f"{lp}.mlp.down_proj.weight", (h, inter))
        expected_linears = n_layers * 4

    elif family == "gemma4":
        h, inter, qh, kvh, hd, vocab, ple_dim, ple_vocab, n_layers = 64, 128, 4, 2, 16, 96, 16, 48, 2
        cfg = {
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "vision_config": {"hidden_size": 32},
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": n_layers,
                "num_attention_heads": qh,
                "num_key_value_heads": kvh,
                "num_global_key_value_heads": kvh,
                "head_dim": hd,
                "global_head_dim": hd,
                "vocab_size": vocab,
                "hidden_size_per_layer_input": ple_dim,
                "vocab_size_per_layer_input": ple_vocab,
                "num_kv_shared_layers": 1,
                "sliding_window": 512,
                "layer_types": ["sliding_attention", "sliding_attention"],
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": True,
                "hidden_act": "gelu_pytorch_tanh",
            },
        }
        add_t("model.language_model.embed_tokens.weight", (vocab, h))
        add_t("model.language_model.embed_tokens_per_layer.weight", (ple_vocab, n_layers * ple_dim))
        add_t("model.language_model.per_layer_model_projection.weight", (n_layers * ple_dim, h))
        add_t("model.language_model.per_layer_projection_norm.weight", (ple_dim,))
        add_t("model.language_model.norm.weight", (h,))
        # Out-of-subgraph multimodal vision tensor (must stay passthrough)
        add_t("model.vision_tower.patch_proj.weight", (32, 32))
        for li in range(n_layers):
            lp = f"model.language_model.layers.{li}"
            add_t(f"{lp}.input_layernorm.weight", (h,))
            add_t(f"{lp}.post_attention_layernorm.weight", (h,))
            add_t(f"{lp}.pre_feedforward_layernorm.weight", (h,))
            add_t(f"{lp}.post_feedforward_layernorm.weight", (h,))
            add_t(f"{lp}.post_per_layer_input_norm.weight", (h,))
            add_t(f"{lp}.self_attn.q_norm.weight", (hd,))
            add_t(f"{lp}.self_attn.q_proj.weight", (qh * hd, h))
            if li == 0:
                add_t(f"{lp}.self_attn.k_norm.weight", (hd,))
                add_t(f"{lp}.self_attn.k_proj.weight", (kvh * hd, h))
                add_t(f"{lp}.self_attn.v_proj.weight", (kvh * hd, h))
            add_t(f"{lp}.self_attn.o_proj.weight", (h, qh * hd))
            add_t(f"{lp}.mlp.gate_proj.weight", (inter, h))
            add_t(f"{lp}.mlp.up_proj.weight", (inter, h))
            add_t(f"{lp}.mlp.down_proj.weight", (h, inter))
            add_t(f"{lp}.per_layer_input_gate.weight", (ple_dim, h))
            add_t(f"{lp}.per_layer_projection.weight", (h, ple_dim))
            add_t(f"{lp}.layer_scalar", (1,))
        # global per_layer_model_projection (1) + layer 0 (9 linears) + layer 1 shared-KV (7 linears) = 17
        expected_linears = 17
    else:
        raise ValueError(f"unknown family {family}")

    _write_side_files(src_dir, cfg)
    if not sharded:
        write_safetensors(str(src_dir / "model.safetensors"), tensors, metadata={"format": "pt"})
    else:
        mid = len(tensors) // 2
        s1 = "model-00001-of-00002.safetensors"
        s2 = "model-00002-of-00002.safetensors"
        # Intentionally reverse order inside shards to test shard-order invariance!
        write_safetensors(str(src_dir / s1), list(reversed(tensors[:mid])), metadata={"format": "pt"})
        write_safetensors(str(src_dir / s2), list(reversed(tensors[mid:])), metadata={"format": "pt"})
        wmap = {}
        for name, _, _, _ in tensors[:mid]:
            wmap[name] = s1
        for name, _, _, _ in tensors[mid:]:
            wmap[name] = s2
        (src_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 0}, "weight_map": wmap}, indent=2) + "\n"
        )
    return {"expected_linears": expected_linears, "n_tensors": len(tensors)}


def ensure_c11_verifier_built() -> Path:
    if not PIN_VERIFY_BIN.is_file():
        subprocess.run(
            ["bash", str(ROOT / "scripts" / "build_pin_verify.sh")],
            check=True,
            cwd=str(ROOT),
        )
    return PIN_VERIFY_BIN


def run_c_verify(pin_dir: Path, *extra_args: str, env: Dict[str, str] | None = None) -> Tuple[int, Dict[str, Any], str]:
    bin_p = ensure_c11_verifier_built()
    cmd = [str(bin_p), "--pin", str(pin_dir), *extra_args]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    out = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {}
    return proc.returncode, out, proc.stderr


def test_c11_binary_has_zero_vnni_ops() -> None:
    bin_p = ensure_c11_verifier_built()
    dis = subprocess.run(["objdump", "-d", str(bin_p)], check=True, capture_output=True, text=True)
    for line in dis.stdout.splitlines():
        low = line.lower()
        assert "vpdp" not in low, f"forbidden AVX-512 VNNI op in C11 verifier: {line}"


def test_four_architectures_single_and_multishard_int8_and_keystone() -> None:
    families = ("llama", "qwen2", "qwen3", "phi4", "gemma4")
    with tempfile.TemporaryDirectory() as td_raw:
        td = Path(td_raw)
        for fam in families:
            dt = "F16" if fam == "qwen2" else "BF16"
            src_single = td / f"{fam}_single"
            src_sharded = td / f"{fam}_sharded"
            info_s = _build_arch_fixture(src_single, fam, sharded=False, dtype=dt)
            info_m = _build_arch_fixture(src_sharded, fam, sharded=True, dtype=dt)
            assert info_s["expected_linears"] == info_m["expected_linears"]

            pin_single = td / f"{fam}_pin_single"
            pin_sharded = td / f"{fam}_pin_sharded"
            convert_pin(src_single, pin_single, policy=Policy(dest="int8"))
            convert_pin(src_sharded, pin_sharded, policy=Policy(dest="int8"))

            # Determinism: single-shard vs multi-shard with reversed tensor order must emit bit-exact safetensors & manifest
            sha_st_s = hashlib.sha256((pin_single / "model.safetensors").read_bytes()).hexdigest()
            sha_st_m = hashlib.sha256((pin_sharded / "model.safetensors").read_bytes()).hexdigest()
            assert sha_st_s == sha_st_m, f"{fam}: single vs sharded model.safetensors SHA-256 diverged"

            pm_s = json.loads((pin_single / "pin_manifest.json").read_text())
            pm_m = json.loads((pin_sharded / "pin_manifest.json").read_text())
            assert pm_s["output_shards"] == pm_m["output_shards"]
            assert pm_s["tensors"] == pm_m["tensors"]
            assert pm_s["side_files"] == pm_m["side_files"]

            # Side-file propagation check
            for sf in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                assert (pin_single / sf).is_file(), f"{fam}: missing propagated {sf}"
            side_names = {e["file"] for e in pm_s["side_files"]}
            assert {"config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"} <= side_names

            # Clean dict guard (0 empty keys, 0 standing seal keys)
            for jf in ("pin.json", "config.json", "CONVERT_REPORT.json", "pin_manifest.json"):
                _assert_clean_dict(json.loads((pin_single / jf).read_text()), f"{fam}/{jf}")

            # Python & C11 verification
            py_rep = verify_pin(pin_single, expand=True)
            assert py_rep["ok"], f"{fam} python verify failed: {py_rep['errors']}"
            assert py_rep["n_linears"] == info_s["expected_linears"]

            rc, c_rep, c_err = run_c_verify(pin_single, "--expand", "--require-manifest")
            assert rc == 0 and c_rep["ok"], f"{fam} C11 verify failed: {c_rep} {c_err}"
            assert c_rep["manifest_sha256_verified"] is True
            assert c_rep["architecture"] == fam
            assert c_rep["n_linears"] == info_s["expected_linears"]
            assert c_rep["expanded"]["n_elem"] == py_rep["expanded"]["n_elem"]
            assert math.isclose(c_rep["expanded"]["max_abs"], py_rep["expanded"]["max_abs"], rel_tol=1e-6)

            # Live /opt/orch/current binary ABI check when installed on host
            if ORCH_INSPECT_BINDINGS.is_file():
                orch_p = subprocess.run(
                    [str(ORCH_INSPECT_BINDINGS), str(pin_single), "--product"],
                    capture_output=True,
                    text=True,
                )
                assert orch_p.returncode == 0, (
                    f"{fam}: /opt/orch/current/bin/orch_inspect_bindings rejected pin:\n"
                    f"stdout={orch_p.stdout}\nstderr={orch_p.stderr}"
                )

            # Keystone mapped-int8 (#8) verification across both nested and bitplane plugs
            for plug_mode in ("nested", "bitplane"):
                k_dir = td / f"{fam}_keystone_{plug_mode}"
                profile = {
                    "llama": "llama-8b",
                    "qwen2": "qwen-7b",
                    "qwen3": "qwen-7b",
                    "phi4": "phi4-mini",
                    "gemma4": "gemma4-e2b",
                }[fam]
                convert_pin(
                    src_sharded,
                    k_dir,
                    policy=Policy(dest="mapped-int8", plug=plug_mode, profile=profile),
                )
                assert (k_dir / "vram_map.json").is_file()
                assert (k_dir / "pin_manifest.json").is_file()
                for jf in ("pin.json", "config.json", "vram_map.json", "pin_manifest.json"):
                    _assert_clean_dict(json.loads((k_dir / jf).read_text()), f"{fam}_keystone_{plug_mode}/{jf}")

                py_k = verify_pin(k_dir, expand=True)
                assert py_k["ok"], f"{fam} keystone/{plug_mode} py verify: {py_k['errors']}"
                rc_k, c_k, cerr_k = run_c_verify(
                    k_dir,
                    "--expand",
                    "--require-manifest",
                    "--expect-schema",
                    "keystone_int8_pin_v1",
                )
                assert rc_k == 0 and c_k["ok"], f"{fam} keystone/{plug_mode} C11 verify: {c_k} {cerr_k}"
                assert c_k["schema"] == "keystone_int8_pin_v1"
                assert c_k["n_linears"] == info_s["expected_linears"]
                assert c_k["expanded"]["n_elem"] == py_k["expanded"]["n_elem"]


def test_open_0x07_preserved_when_tie_word_embeddings_undeclared() -> None:
    with tempfile.TemporaryDirectory() as td_raw:
        td = Path(td_raw)
        src = td / "llama_open_tie"
        _build_arch_fixture(src, "llama", omit_tie_flag=True)
        out = td / "pin"
        convert_pin(src, out, policy=Policy(dest="int8"))
        pm = json.loads((out / "pin_manifest.json").read_text())
        assert pm["tie_word_embeddings"] == "OPEN"
        rc, c_rep, _ = run_c_verify(out, "--require-manifest")
        assert rc == 0 and c_rep["ok"], c_rep
        assert c_rep["tie_word_embeddings"] == "OPEN"


def test_issue8_orch_mapped_int8_pin_env_gate() -> None:
    bin_p = ensure_c11_verifier_built()
    with tempfile.TemporaryDirectory() as td_raw:
        td = Path(td_raw)
        src = td / "src"
        _build_arch_fixture(src, "phi4")
        k_pin = td / "k_pin"
        i8_pin = td / "i8_pin"
        convert_pin(src, k_pin, policy=Policy(dest="mapped-int8", plug="bitplane"))
        convert_pin(src, i8_pin, policy=Policy(dest="int8"))

        # 1. Unset -> default unchanged, exit 0
        base_env = {k: v for k, v in os.environ.items() if k != "ORCH_MAPPED_INT8_PIN"}
        p_unset = subprocess.run([str(bin_p), "--check-env", "--expand"], capture_output=True, text=True, env=base_env)
        assert p_unset.returncode == 0
        j_unset = json.loads(p_unset.stdout)
        assert j_unset["ok"] is True and j_unset["active"] is False and j_unset["mode"] == "default_unchanged"

        # 2. Set to keystone_int8_pin_v1 -> active, Mode-A expanded, exit 0
        env_k = {**base_env, "ORCH_MAPPED_INT8_PIN": str(k_pin)}
        p_set = subprocess.run([str(bin_p), "--check-env", "--expand"], capture_output=True, text=True, env=env_k)
        assert p_set.returncode == 0, p_set.stdout
        j_set = json.loads(p_set.stdout)
        assert j_set["ok"] is True and j_set["active"] is True and j_set["schema"] == "keystone_int8_pin_v1"
        assert j_set["expanded"]["n_elem"] > 0

        # Python CLI --check-env parity
        py_set = subprocess.run(
            [sys.executable, str(ROOT / "bf16_to_int8.py"), "verify", "--check-env", "--expand"],
            capture_output=True,
            text=True,
            env=env_k,
        )
        assert py_set.returncode == 0 and json.loads(py_set.stdout)["ok"] is True

        # 3. Set to bf16_to_int8_pin_v1 (wrong schema) -> HARD_BLOCK, exit 3
        env_wrong = {**base_env, "ORCH_MAPPED_INT8_PIN": str(i8_pin)}
        p_wrong = subprocess.run([str(bin_p), "--check-env"], capture_output=True, text=True, env=env_wrong)
        assert p_wrong.returncode == 3
        j_wrong = json.loads(p_wrong.stdout)
        assert j_wrong["ok"] is False
        assert any("HARD_BLOCK" in e for e in j_wrong["errors"])


def test_strict_nf4_and_prequant_hard_block() -> None:
    with tempfile.TemporaryDirectory() as td_raw:
        td = Path(td_raw)
        # Case A: bitsandbytes 4-bit quantization_config in config.json (even with BF16 tensors)
        src_bnb = td / "src_bnb"
        _build_arch_fixture(src_bnb, "llama")
        cfg = json.loads((src_bnb / "config.json").read_text())
        cfg["quantization_config"] = {
            "quant_method": "bitsandbytes",
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
        }
        (src_bnb / "config.json").write_text(json.dumps(cfg) + "\n")

        for dest in ("int8", "mapped-int8"):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "bf16_to_int8.py"),
                    "pin",
                    "--src",
                    str(src_bnb),
                    "--out",
                    str(td / f"out_{dest}"),
                    "--to",
                    dest,
                ],
                capture_output=True,
                text=True,
            )
            assert proc.returncode != 0
            assert "HARD_BLOCK" in proc.stderr

        # Even with --allow-requant, config claiming 4-bit without NF4 state tensors or mapped-int8 must HARD_BLOCK
        for dest in ("int8", "mapped-int8"):
            try:
                convert_pin(src_bnb, td / f"out_rq_{dest}", policy=Policy(dest=dest, allow_requant=True))
                raise AssertionError(f"expected HARD_BLOCK for {dest} on bnb config")
            except ValueError as e:
                assert "HARD_BLOCK" in str(e)

        # Case B: NF4 tensor source -> HARD_BLOCK on CLI (int8 default and mapped-int8 with --allow-requant)
        src_nf4 = td / "src_nf4"
        src_nf4.mkdir()
        qw, am = quantize_nf4([0.1] * 128, blocksize=64)
        st_json = json.dumps({"quant_type": "nf4", "blocksize": 64, "shape": [2, 64]}).encode()
        write_safetensors(
            str(src_nf4 / "model.safetensors"),
            [
                ("lin.weight", "U8", (len(qw), 1), bytes(qw)),
                ("lin.weight.absmax", "F32", (len(am),), pack_f32(am)),
                ("lin.weight.quant_map", "F32", (16,), pack_f32(list(NF4_CODEBOOK))),
                ("lin.weight.quant_state.bitsandbytes__nf4", "U8", (len(st_json),), st_json),
            ],
        )
        p_nf4_cli = subprocess.run(
            [sys.executable, str(ROOT / "bf16_to_int8.py"), "pin", "--src", str(src_nf4), "--out", str(td / "p1")],
            capture_output=True,
            text=True,
        )
        assert p_nf4_cli.returncode != 0 and "HARD_BLOCK" in p_nf4_cli.stderr

        p_nf4_map = subprocess.run(
            [
                sys.executable,
                str(ROOT / "bf16_to_int8.py"),
                "pin",
                "--src",
                str(src_nf4),
                "--out",
                str(td / "p2"),
                "--to",
                "mapped-int8",
                "--allow-requant",
            ],
            capture_output=True,
            text=True,
        )
        assert p_nf4_map.returncode != 0 and "HARD_BLOCK" in p_nf4_map.stderr

        # Case C: C11 pin_verify refuses legacy allow_requant=true NF4->INT8 pin by default
        legacy_pin = td / "legacy_nf4_i8"
        convert_pin(src_nf4, legacy_pin, policy=Policy(dest="int8", allow_requant=True))
        rc_strict, rep_strict, _ = run_c_verify(legacy_pin)
        assert rc_strict == 3 and not rep_strict["ok"]
        assert any("HARD_BLOCK" in e for e in rep_strict["errors"])

        # Only explicit --allow-legacy-requant accepts the legacy fixture
        rc_leg, rep_leg, _ = run_c_verify(legacy_pin, "--allow-legacy-requant")
        assert rc_leg == 0 and rep_leg["ok"]


def test_c11_verifier_catches_sha256_qmin_and_plug_tampering() -> None:
    with tempfile.TemporaryDirectory() as td_raw:
        td = Path(td_raw)
        src = td / "src"
        _build_arch_fixture(src, "phi4")
        base_pin = td / "base_int8"
        convert_pin(src, base_pin, policy=Policy(dest="int8"))

        # 1. Tamper 1 byte of tokenizer.json -> side_files SHA-256 mismatch
        t_tok = td / "tamper_tok"
        shutil.copytree(base_pin, t_tok)
        (t_tok / "tokenizer.json").write_text((t_tok / "tokenizer.json").read_text() + " ")
        rc, rep, _ = run_c_verify(t_tok, "--require-manifest")
        assert rc == 3 and any("tokenizer.json" in e and "mismatch" in e for e in rep["errors"]), rep

        # 2. Flip 1 bit inside an I8 weight tensor (avoiding 0x80) -> tensor & shard SHA-256 mismatch
        t_bit = td / "tamper_bit"
        shutil.copytree(base_pin, t_bit)
        with SafeTensorsFile(str(t_bit / "model.safetensors")) as st:
            w_info = st.tensors["model.layers.0.mlp.down_proj.weight"]
            off = st.data_start + w_info.data_offsets[0]
        raw = bytearray((t_bit / "model.safetensors").read_bytes())
        raw[off] = 0x01 if raw[off] != 0x01 else 0x02
        (t_bit / "model.safetensors").write_bytes(bytes(raw))
        rc, rep, _ = run_c_verify(t_bit, "--require-manifest")
        assert rc == 3 and any("SHA-256 mismatch" in e for e in rep["errors"]), rep

        # 3. Inject 0x80 (-128) byte -> qmin=-127 HARD_BLOCK
        t_qmin = td / "tamper_qmin"
        shutil.copytree(base_pin, t_qmin)
        (t_qmin / "pin_manifest.json").unlink()
        raw_q = bytearray((t_qmin / "model.safetensors").read_bytes())
        raw_q[off] = 0x80
        (t_qmin / "model.safetensors").write_bytes(bytes(raw_q))
        rc, rep, _ = run_c_verify(t_qmin)
        assert rc == 3 and any("qmin=-127" in e for e in rep["errors"]), rep

        # 4. Keystone bitplane plug Exactness & upper-4-bit tamper check
        k_bp = td / "keystone_bp"
        convert_pin(src, k_bp, policy=Policy(dest="mapped-int8", plug="bitplane"))
        with SafeTensorsFile(str(src / "model.safetensors")) as st_src, SafeTensorsFile(
            str(k_bp / "model.safetensors")
        ) as st_k:
            orig_bf16 = st_src.read_bytes("model.layers.0.self_attn.o_proj.weight")
            hole = st_k.read_bytes("model.layers.0.self_attn.o_proj.weight")
            plug = st_k.read_bytes("model.layers.0.self_attn.o_proj.weight.plug")
            p_info = st_k.tensors["model.layers.0.self_attn.o_proj.weight.plug"]
            p_off = st_k.data_start + p_info.data_offsets[0]
        rec_vals = inflate(hole, plug, len(orig_bf16) // 2)
        assert pack_bf16(rec_vals) == orig_bf16
        assert unpack_bf16(pack_bf16(rec_vals)) == unpack_bf16(orig_bf16)

        (k_bp / "pin_manifest.json").unlink()
        raw_k = bytearray((k_bp / "model.safetensors").read_bytes())
        raw_k[p_off + 1] |= 0x10  # dirty upper 4 bits of U16 plug
        (k_bp / "model.safetensors").write_bytes(bytes(raw_k))
        rc, rep, _ = run_c_verify(k_bp)
        assert rc == 3 and any("upper 4 bits" in e for e in rep["errors"]), rep


def test_multishard_pin_directory_verified_by_c11_and_python() -> None:
    """Verify both C11 pin_verify and Python pin_load open a multi-shard pin (model.safetensors.index.json)."""
    with tempfile.TemporaryDirectory() as td_raw:
        td = Path(td_raw)
        src = td / "src"
        _build_arch_fixture(src, "llama")
        single_pin = td / "single_pin"
        convert_pin(src, single_pin, policy=Policy(dest="int8"))

        sharded_pin = td / "sharded_pin"
        sharded_pin.mkdir()
        for fn in ("pin.json", "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            shutil.copy2(single_pin / fn, sharded_pin / fn)

        with SafeTensorsFile(str(single_pin / "model.safetensors")) as st:
            all_items = [(n, info.dtype, info.shape, st.read_bytes(n)) for n, info in st.tensors.items()]
        # Keep layer 0 in shard 1, rest in shard 2
        s1_items = [it for it in all_items if ".layers.0." in it[0]]
        s2_items = [it for it in all_items if ".layers.0." not in it[0]]
        s1_name = "model-00001-of-00002.safetensors"
        s2_name = "model-00002-of-00002.safetensors"
        write_safetensors(str(sharded_pin / s1_name), s1_items)
        write_safetensors(str(sharded_pin / s2_name), s2_items)
        wmap = {it[0]: s1_name for it in s1_items}
        wmap.update({it[0]: s2_name for it in s2_items})
        (sharded_pin / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": wmap}, indent=2) + "\n"
        )

        py_rep = verify_pin(sharded_pin, expand=True)
        assert py_rep["ok"], py_rep["errors"]
        rc, c_rep, c_err = run_c_verify(sharded_pin, "--expand")
        assert rc == 0 and c_rep["ok"], f"{c_rep} {c_err}"
        assert c_rep["n_shards"] == 2
        assert c_rep["n_linears"] == 14


def test_cli_vram_map_all_four_family_profiles() -> None:
    for prof in ("phi4-mini", "llama-8b", "qwen-7b", "gemma4-e2b"):
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "bf16_to_int8.py"),
                "map",
                "--profile",
                prof,
                "--plug",
                "nested",
                "--vram-gib",
                "12",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        m = json.loads(proc.stdout)
        _assert_clean_dict(m, f"map/{prof}")
        assert m["schema"] == "vram_map_v1"
        assert m["budget"]["fits"] is True


if __name__ == "__main__":
    test_c11_binary_has_zero_vnni_ops()
    test_four_architectures_single_and_multishard_int8_and_keystone()
    test_open_0x07_preserved_when_tie_word_embeddings_undeclared()
    test_issue8_orch_mapped_int8_pin_env_gate()
    test_strict_nf4_and_prequant_hard_block()
    test_c11_verifier_catches_sha256_qmin_and_plug_tampering()
    test_multishard_pin_directory_verified_by_c11_and_python()
    test_cli_vram_map_all_four_family_profiles()
    print(
        "TEST_UNIVERSAL_KEYSTONE_PIN_GREEN "
        "archs=llama,qwen2,qwen3,phi4,gemma4 "
        "schemas=bf16_to_int8_pin_v1,keystone_int8_pin_v1 "
        "c11_pin_verify=ok vnni_ops=0"
    )
