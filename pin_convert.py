"""Offline model -> INT8 / Keystone mapped-INT8 / NF4 / Nested-NF8 pin.
Default hop: dense BF16/F16/F32 -> INT8 (schema bf16_to_int8_pin_v1).
Opt-in Keystone mapper (#8): dense BF16/F16/F32 -> mapped-int8 (schema keystone_int8_pin_v1).
NF4/FP4/bitsandbytes sources are a lossy second hop (HARD_BLOCK unless --allow-requant;
always HARD_BLOCK for mapped-int8 and nested-nf8).
One-time offline conversion. Not dest-pack. Not orch hot path.
"""
from __future__ import annotations
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import sys

_GPU_QUANT_LOGGED = False

from arch_roles import (
    ArchConfigInfo,
    detect_arch_config,
    is_out_of_text_subgraph,
    resolve_tensor_role,
)
from dtype_io import numel_of, pack_bf16, unpack_dense
from keystone import inflate, split_bf16_raw
from nested_nf import NF8_CELLS, cells_flat, decode_nested, encode_nested
from nf4 import (
    NF4_CODEBOOK,
    NIBBLE_LO_THEN_HI,
    decode_absmax,
    dequant_int8,
    dequant_nf4,
    max_abs_err,
    pack_f32,
    pack_indices,
    quantize_int8_symmetric,
    quantize_nf4,
    rmse,
    unpack_f32,
)
from safetensors_io import SafeTensorsFile, SafeTensorsSet, write_safetensors
from vram_map import map_from_modules, map_profile
import fast

COPY_SIDE_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "added_tokens.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "merges.txt",
    "vocab.json",
)
NF4_SUFFIXES = (
    ".weight.absmax",
    ".weight.nested_absmax",
    ".weight.quant_map",
    ".weight.nested_quant_map",
    ".weight.quant_state.bitsandbytes__nf4",
    ".weight.quant_state.bitsandbytes__fp4",
    ".weight.quant_state",
)
ALREADY_PINNED_SUFFIXES = (
    ".weight.int8_scale",
    ".weight.int8_state",
    ".weight.keystone_state",
    ".weight.nested_state",
    ".weight.nf8_plug",
    ".weight.plug",
)
REFUSE_SUFFIXES = (".qweight", ".qzeros", ".g_idx", ".qzeros_zeros")
REFUSE_METHODS = {"gptq", "awq", "gguf", "squeezellm", "hqq", "spqr", "aqlm", "eetq"}
FOURBIT_CONFIG_METHODS = {
    "bitsandbytes",
    "nf4",
    "fp4",
    "bnb",
    "bf16_to_nf4_pin",
    "nf4_pin",
}
ALREADY_PINNED_METHODS = {
    "bf16_to_int8_pin",
    "nf4_to_int8_pin",
    "keystone_int8_pin",
    "nested_nf8_pin",
}
KEEP_SUBSTR = (
    "bias",
    "layernorm",
    "layer_norm",
    "rms_norm",
    "rmsnorm",
    "ln_f",
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    "post_per_layer_input_norm",
    "per_layer_projection_norm",
    "norm.weight",
    "norm.bias",
    "_norm.",
    "layer_scalar",
    "inv_freq",
    "rotary",
    "cos_cached",
    "sin_cached",
)
EMBED_SUBSTR = (
    "embed_tokens",
    "wte",
    "wpe",
    "tok_embeddings",
    "word_embeddings",
    "token_embd",
    "embed_in",
    "model.embed",
)
DENSE_DTYPES = ("BF16", "F16", "F32")


@dataclass
class Policy:
    dest: str = "int8"  # int8 | nf4 | nested-nf8 | mapped-int8
    allow_requant: bool = False  # NF4/bnb-4bit already quantized -> refuse unless set
    dense: str = "quantize"  # quantize | copy (16-bit linears)
    embed: str = "copy"  # copy | quantize
    plug: str = "nested"  # nested | bitplane (mapped-int8)
    vram_gib: float = 12.0
    ctx: int = 4096
    batch: int = 1
    profile: str = "phi4-mini"
    # norms always copy


INT8_PIN_SCHEMA = "bf16_to_int8_pin_v1"
INT8_PIN_SCHEMA_LEGACY = "nf4_to_int8_pin_v1"
KEYSTONE_PIN_SCHEMA = "keystone_int8_pin_v1"
INT8_PIN_QUANT_METHOD = "bf16_to_int8_pin"
KEYSTONE_PIN_QUANT_METHOD = "keystone_int8_pin"


def _sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            chunk = fp.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _dest_schema(dest: str) -> str:
    if dest == "nf4":
        return "bf16_to_nf4_pin_v1"
    if dest == "nested-nf8":
        return "nested_nf8_pin_v1"
    if dest == "mapped-int8":
        return KEYSTONE_PIN_SCHEMA
    return INT8_PIN_SCHEMA  # orch INT8 loader ABI (legacy nf4_to_int8_pin_v1 still loads)


def _quant_config(dest: str, blocksize: int, src_kinds: List[str], plug: str = "nested") -> dict:
    """config.json quantization_config. Says what the pin really holds."""
    if dest == "nf4":
        return {
            "quant_method": "bf16_to_nf4_pin",
            "schema": _dest_schema(dest),
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "nf4_blocksize": blocksize,
            "converted_from": src_kinds,
        }
    if dest == "nested-nf8":
        return {
            "quant_method": "nested_nf8_pin",
            "schema": _dest_schema(dest),
            "nf4_blocksize": blocksize,
            "plug": "4bit_subquantile_in_nf4_cell",
            "converted_from": src_kinds,
        }
    if dest == "mapped-int8":
        return {
            "quant_method": KEYSTONE_PIN_QUANT_METHOD,
            "schema": KEYSTONE_PIN_SCHEMA,
            "load_in_8bit": True,
            "int8_scheme": "symmetric_per_block_zp0",
            "int8_blocksize": blocksize,
            "qmin": -127,
            "qmax": 127,
            "plug": plug,
            "compute": "inflate_then_int8",
            "converted_from": src_kinds,
        }
    return {
        "quant_method": INT8_PIN_QUANT_METHOD,
        "quant_method_legacy": "nf4_to_int8_pin",
        "schema": INT8_PIN_SCHEMA,
        "load_in_8bit": True,
        "int8_scheme": "symmetric_per_block_zp0",
        "int8_blocksize": blocksize,
        "qmin": -127,
        "qmax": 127,
        "converted_from": src_kinds,
    }


def find_weight_files(src: Path) -> List[Path]:
    """Single file, or HF snapshot shards via model.safetensors.index.json."""
    if src.is_file() and src.suffix == ".safetensors":
        return [src]
    if src.is_file() and src.suffix == ".gguf":
        raise ValueError("HARD_BLOCK: GGUF is not v1 — convert to safetensors first")
    if not src.is_dir():
        raise FileNotFoundError(f"src not found: {src}")
    gguf = list(src.glob("*.gguf"))
    st_files = list(src.glob("*.safetensors"))
    if gguf and not st_files:
        raise ValueError("HARD_BLOCK: GGUF is not v1 — convert to safetensors first")
    idx = src / "model.safetensors.index.json"
    if idx.is_file():
        data = json.loads(idx.read_text())
        wmap = data.get("weight_map")
        if not isinstance(wmap, dict) or not wmap:
            raise ValueError("HARD_BLOCK: empty weight_map in model.safetensors.index.json")
        names = sorted(set(str(v) for v in wmap.values()))
        paths = []
        for n in names:
            if not n or "/" in n or "\\" in n or ".." in n:
                raise ValueError(f"HARD_BLOCK: index shard path must be a bare filename: {n!r}")
            p = src / n
            if not p.is_file():
                raise FileNotFoundError(f"shard missing: {p}")
            paths.append(p)
        return paths
    for name in ("model.safetensors", "model-00001-of-00001.safetensors"):
        p = src / name
        if p.is_file():
            return [p]
    shards = sorted(src.glob("*.safetensors"))
    if shards:
        return shards
    raise FileNotFoundError(f"no .safetensors in {src}")


def find_weight_file(src: Path) -> Path:
    """Back-compat: first weight file (single-file callers)."""
    return find_weight_files(src)[0]


def _stem_of_nf4_aux(name: str) -> Optional[str]:
    for suf in NF4_SUFFIXES:
        if name.endswith(suf):
            return name[: -len(suf)]
    return None


def group_modules(names: List[str]) -> Tuple[List[str], List[str], List[str]]:
    aux: Dict[str, List[str]] = {}
    for n in names:
        stem = _stem_of_nf4_aux(n)
        if stem is not None:
            aux.setdefault(stem, []).append(n)
    nf4 = []
    consumed = []
    for stem, extras in aux.items():
        w = stem + ".weight"
        if w in names:
            nf4.append(stem)
            consumed.extend(extras)
            consumed.append(w)
    consumed_set = set(consumed)
    passthrough = [n for n in names if n not in consumed_set]
    return sorted(nf4), passthrough, consumed


def _parse_quant_state(raw: bytes) -> dict:
    text = raw.decode("utf-8", errors="strict").strip().rstrip("\x00")
    return json.loads(text)


def _is_keep(name: str) -> bool:
    n = name.lower()
    return any(s in n for s in KEEP_SUBSTR)


def _is_embed(name: str) -> bool:
    n = name.lower()
    if n.endswith("lm_head.weight") or n.endswith("output.weight"):
        return True
    return any(s in n for s in EMBED_SUBSTR)


def _is_linear_weight(name: str, shape: Tuple[int, ...], dtype: str) -> bool:
    if dtype not in DENSE_DTYPES:
        return False
    if not name.endswith(".weight"):
        return False
    if len(shape) != 2:
        return False
    if _is_keep(name) or _is_embed(name) or is_out_of_text_subgraph(name):
        return False
    return True


def _extract_quant_configs(cfg: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    found: List[Tuple[str, Dict[str, Any]]] = []
    q_root = cfg.get("quantization_config")
    if isinstance(q_root, dict) and q_root:
        found.append(("config.json", q_root))
    t_cfg = cfg.get("text_config")
    if isinstance(t_cfg, dict):
        q_text = t_cfg.get("quantization_config")
        if isinstance(q_text, dict) and q_text:
            found.append(("config.json:text_config", q_text))
    return found


def _load_src_config(src_dir: Path) -> Optional[Dict[str, Any]]:
    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        obj = json.loads(cfg_path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"HARD_BLOCK: invalid JSON in {cfg_path}: {e}") from e
    if not isinstance(obj, dict):
        raise ValueError(f"HARD_BLOCK: {cfg_path} root must be a JSON object")
    return obj


def refuse_reasons(
    st: SafeTensorsSet | SafeTensorsFile,
    src_dir: Path,
    cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], List[str]]:
    """Return (unconditional_refuses, prequant_4bit_config_hits)."""
    hits: List[str] = []
    fourbit_cfg_hits: List[str] = []
    for n in st.names():
        ln = n.lower()
        if any(ln.endswith(s) or s[1:] in ln for s in REFUSE_SUFFIXES if s.startswith(".")):
            if any(x in ln for x in ("qweight", "qzeros", "g_idx")):
                hits.append(f"GPTQ/AWQ-like tensor {n}")
                break
        if any(n.endswith(s) for s in ALREADY_PINNED_SUFFIXES):
            hits.append(f"source is already a converted pin ({n})")
            break

    if cfg is None:
        cfg = _load_src_config(src_dir)
    if cfg is not None:
        for where, q in _extract_quant_configs(cfg):
            method = str(q.get("quant_method") or q.get("quant_type") or "").strip().lower()
            bnb_type = str(q.get("bnb_4bit_quant_type") or "").strip().lower()
            in_4bit = bool(q.get("load_in_4bit"))
            in_8bit = bool(q.get("load_in_8bit"))
            if method in REFUSE_METHODS:
                hits.append(f"{where} quant_method={method} not v1")
            elif method in ALREADY_PINNED_METHODS:
                hits.append(f"{where} quant_method={method} is already a converted pin")
            elif method in FOURBIT_CONFIG_METHODS or in_4bit or bnb_type or in_8bit:
                tag = method or bnb_type or ("load_in_4bit" if in_4bit else "load_in_8bit")
                fourbit_cfg_hits.append(f"{where} quantization_config ({tag})")
    return hits, fourbit_cfg_hits


def convert_nf4_module(
    st: SafeTensorsSet | SafeTensorsFile,
    stem: str,
    int8_blocksize: int,
    nibble_order: int = NIBBLE_LO_THEN_HI,
) -> Tuple[bytes, List[float], dict]:
    w_name = stem + ".weight"
    info = st.tensors[w_name]
    qweight = st.read_bytes(w_name)
    state: dict = {}
    for tag in (
        stem + ".weight.quant_state.bitsandbytes__nf4",
        stem + ".weight.quant_state.bitsandbytes__fp4",
    ):
        if tag in st.tensors:
            state = _parse_quant_state(st.read_bytes(tag))
            break
    shape = tuple(state.get("shape") or [])
    if len(shape) != 2:
        packed = 1
        for d in info.shape:
            packed *= int(d)
        n_elem = packed * 2
        shape = (n_elem, 1)
    else:
        n_elem = int(shape[0]) * int(shape[1])
    blocksize = int(state.get("blocksize") or 64)
    absmax_name = stem + ".weight.absmax"
    if absmax_name not in st.tensors:
        raise ValueError(f"HARD_BLOCK: {stem}: missing .weight.absmax")
    abs_info = st.tensors[absmax_name]
    abs_raw = st.read_bytes(absmax_name)
    if abs_info.dtype in ("U8", "I8"):
        nq_name = stem + ".weight.nested_quant_map"
        na_name = stem + ".weight.nested_absmax"
        if nq_name not in st.tensors or na_name not in st.tensors:
            raise ValueError(f"HARD_BLOCK: {stem}: U8 absmax without nested maps")
        nested_map = unpack_f32(st.read_bytes(nq_name))
        nested_am = unpack_f32(st.read_bytes(na_name))
        nested_bs = int(state.get("nested_blocksize") or 256)
        nested_off = float(state.get("nested_offset") or 0.0)
        absmax = decode_absmax(
            abs_raw,
            absmax_is_u8=True,
            nested_quant_map=nested_map,
            nested_absmax=nested_am,
            nested_offset=nested_off,
            nested_blocksize=nested_bs,
        )
        dq = "double"
    elif abs_info.dtype == "F32":
        absmax = unpack_f32(abs_raw)
        dq = "single"
    else:
        raise ValueError(f"HARD_BLOCK: {stem}: absmax dtype {abs_info.dtype} not supported")
    qmap_name = stem + ".weight.quant_map"
    codebook: Optional[List[float]] = None
    src_q = str(state.get("quant_type") or "nf4")
    if qmap_name in st.tensors:
        codebook = unpack_f32(st.read_bytes(qmap_name))
    i8_bs = int8_blocksize if int8_blocksize > 0 else blocksize
    if fast.available():
        x = fast.dequant_nf4(qweight, absmax, n_elem, blocksize, nibble_order, codebook)
        q_np, sc_np = fast.quantize_int8(x, blocksize=i8_bs)
        rmse_v, maxe = fast.err_stats(x, fast.dequant_int8(q_np, sc_np, blocksize=i8_bs))
        q8, scales = q_np.tobytes(), sc_np.tolist()
    else:
        f32 = dequant_nf4(qweight, absmax, n_elem, blocksize, nibble_order, codebook)
        q8, scales = quantize_int8_symmetric(f32, blocksize=i8_bs)
        recon = dequant_int8(q8, scales, blocksize=i8_bs)
        rmse_v, maxe = rmse(f32, recon), max_abs_err(f32, recon)
    meta = {
        "src": stem,
        "src_sha256": _sha256_bytes(qweight),
        "src_quant": src_q,
        "double_quant": dq,
        "shape": [int(shape[0]), int(shape[1])],
        "n_elem": n_elem,
        "nf4_blocksize": blocksize,
        "int8_blocksize": i8_bs,
        "int8_scheme": "symmetric_per_block_zp0",
        "n_scales": len(scales),
        "rmse_vs_src_dequant": rmse_v,
        "rmse_vs_nf4_dequant": rmse_v,
        "max_abs_err_vs_src_dequant": maxe,
        "max_abs_err_vs_nf4_dequant": maxe,
    }
    return bytes(q8), scales, meta


def convert_dense_module(
    st: SafeTensorsSet | SafeTensorsFile,
    name: str,
    int8_blocksize: int,
) -> Tuple[bytes, List[float], dict]:
    info = st.tensors[name]
    raw = st.read_bytes(name)
    n_elem = numel_of(info.shape)
    i8_bs = int8_blocksize if int8_blocksize > 0 else 64
    used_gpu = False
    f32: Optional[List[float]] = None
    allow_gpu = not bool(os.environ.get("BF16_TO_INT8_NO_GPU"))
    if allow_gpu and info.dtype == "BF16" and i8_bs == 64 and n_elem * 2 == len(raw):
        try:
            from gpu_quant import quant_bf16_i8
            got = quant_bf16_i8(raw, blocksize=64)
        except Exception:
            got = None
        if got is not None:
            q8, scales = got
            used_gpu = True
            global _GPU_QUANT_LOGGED
            if not _GPU_QUANT_LOGGED:
                print("INT8_QUANT device=cuda block=64", file=sys.stderr)
                _GPU_QUANT_LOGGED = True
    rmse_v = 0.0
    maxe = 0.0
    width = {"BF16": 2, "F16": 2, "F32": 4}.get(info.dtype, 0)
    if width and len(raw) < n_elem * width:
        raise ValueError(f"{name}: dense short {len(raw) // width} < {n_elem}")
    if fast.available():
        x = fast.unpack_dense(info.dtype, raw, n_elem)
        if used_gpu:
            q_np = fast.np.frombuffer(q8, dtype=fast.np.int8)
            sc_np = fast.np.asarray(scales, dtype=fast.np.float64)
        else:
            q_np, sc_np = fast.quantize_int8(x, blocksize=i8_bs)
            q8, scales = q_np.tobytes(), sc_np.tolist()
        rmse_v, maxe = fast.err_stats(x, fast.dequant_int8(q_np, sc_np, blocksize=i8_bs))
    elif not used_gpu:
        f32 = unpack_dense(info.dtype, raw, info.shape)
        if len(f32) < n_elem:
            raise ValueError(f"{name}: dense short {len(f32)} < {n_elem}")
        f32 = f32[:n_elem]
        q8, scales = quantize_int8_symmetric(f32, blocksize=i8_bs)
        q8 = bytes(q8)
        if n_elem <= 65536:
            recon = dequant_int8(q8, scales, blocksize=i8_bs)
            rmse_v = rmse(f32, recon)
            maxe = max_abs_err(f32, recon)
    stem = name[: -len(".weight")] if name.endswith(".weight") else name
    shape = tuple(int(x) for x in info.shape)
    meta = {
        "src": stem,
        "src_sha256": _sha256_bytes(raw),
        "src_quant": info.dtype.lower(),
        "double_quant": "none",
        "shape": [int(shape[0]), int(shape[1])] if len(shape) == 2 else list(shape),
        "n_elem": n_elem,
        "nf4_blocksize": 0,
        "int8_blocksize": i8_bs,
        "int8_scheme": "symmetric_per_block_zp0",
        "n_scales": len(scales),
        "device": "cuda" if used_gpu else ("cpu_numpy" if fast.available() else "cpu"),
        "err_stats": "full" if (fast.available() or n_elem <= 65536) else "skipped",
        "rmse_vs_src_dequant": rmse_v,
        "rmse_vs_nf4_dequant": rmse_v,
        "max_abs_err_vs_src_dequant": maxe,
        "max_abs_err_vs_nf4_dequant": maxe,
    }
    return bytes(q8), scales, meta


def _append_int8(
    out_tensors: list,
    stem: str,
    shape: Tuple[int, ...],
    q8: bytes,
    scales: List[float],
    meta: dict,
) -> None:
    out_tensors.append((stem + ".weight", "I8", shape, q8))
    out_tensors.append((stem + ".weight.int8_scale", "F32", (len(scales),), pack_f32(scales)))
    state = {
        "quant_type": "int8_symmetric",
        "blocksize": meta["int8_blocksize"],
        "shape": list(shape),
        "src_quant": meta["src_quant"],
        "double_quant": meta["double_quant"],
    }
    raw_state = json.dumps(state, separators=(",", ":")).encode("utf-8")
    out_tensors.append((stem + ".weight.int8_state", "U8", (len(raw_state),), raw_state))


def convert_dense_to_nf4(
    st: SafeTensorsSet | SafeTensorsFile,
    name: str,
    blocksize: int,
) -> Tuple[bytes, List[float], dict]:
    info = st.tensors[name]
    raw = st.read_bytes(name)
    n_elem = numel_of(info.shape)
    if fast.available():
        x = fast.unpack_dense(info.dtype, raw, n_elem)
        packed, am_np = fast.quantize_nf4(x, blocksize=blocksize)
        rmse_v, maxe = fast.err_stats(x, fast.dequant_nf4(packed, am_np, n_elem, blocksize))
        absmax = am_np.tolist()
    else:
        f32 = unpack_dense(info.dtype, raw, info.shape)[:n_elem]
        packed, absmax = quantize_nf4(f32, blocksize=blocksize)
        recon = dequant_nf4(packed, absmax, n_elem, blocksize)
        rmse_v, maxe = rmse(f32, recon), max_abs_err(f32, recon)
    stem = name[: -len(".weight")] if name.endswith(".weight") else name
    shape = tuple(int(x) for x in info.shape)
    meta = {
        "src": stem,
        "src_sha256": _sha256_bytes(raw),
        "src_quant": info.dtype.lower(),
        "dst_quant": "nf4",
        "double_quant": "none",
        "shape": [int(shape[0]), int(shape[1])] if len(shape) == 2 else list(shape),
        "n_elem": n_elem,
        "nf4_blocksize": blocksize,
        "int8_blocksize": 0,
        "n_scales": len(absmax),
        "rmse_vs_src_dequant": rmse_v,
        "max_abs_err_vs_src_dequant": maxe,
    }
    return bytes(packed), absmax, meta


def _append_nf4(
    out_tensors: list,
    stem: str,
    shape: Tuple[int, ...],
    packed: bytes,
    absmax: List[float],
    meta: dict,
) -> None:
    out_tensors.append((stem + ".weight", "U8", (len(packed), 1), packed))
    out_tensors.append((stem + ".weight.absmax", "F32", (len(absmax),), pack_f32(absmax)))
    out_tensors.append((stem + ".weight.quant_map", "F32", (16,), pack_f32(list(NF4_CODEBOOK))))
    state = {
        "quant_type": "nf4",
        "blocksize": meta["nf4_blocksize"],
        "dtype": "bfloat16",
        "shape": list(shape),
        "nested_blocksize": 256,
        "nested_dtype": "float32",
        "nested_offset": 0.0,
        "src_quant": meta["src_quant"],
    }
    raw_state = json.dumps(state, separators=(",", ":")).encode("utf-8")
    out_tensors.append(
        (stem + ".weight.quant_state.bitsandbytes__nf4", "U8", (len(raw_state),), raw_state)
    )


def convert_dense_to_nested(
    st: SafeTensorsSet | SafeTensorsFile,
    name: str,
    blocksize: int,
) -> Tuple[bytes, bytes, List[float], dict]:
    info = st.tensors[name]
    raw = st.read_bytes(name)
    n_elem = numel_of(info.shape)
    if fast.available():
        x = fast.unpack_dense(info.dtype, raw, n_elem)
        nf4_np, plug_np, am_np = fast.encode_nested(x, NF8_CELLS, blocksize=blocksize)
        hole = fast.pack_nibbles(nf4_np)
        plug_b = fast.pack_nibbles(plug_np)
        recon_np = fast.decode_nested(nf4_np, plug_np, am_np, NF8_CELLS, blocksize)
        rmse_v, maxe = fast.err_stats(x, recon_np)
        absmax = am_np.tolist()
    else:
        f32 = unpack_dense(info.dtype, raw, info.shape)[:n_elem]
        nf4_idx, plug, absmax = encode_nested(f32, blocksize=blocksize)
        hole = bytes(pack_indices(nf4_idx))
        plug_b = bytes(pack_indices(plug))
        recon = decode_nested(nf4_idx, plug, absmax, blocksize)
        rmse_v, maxe = rmse(f32, recon), max_abs_err(f32, recon)
    stem = name[: -len(".weight")] if name.endswith(".weight") else name
    shape = tuple(int(x) for x in info.shape)
    meta = {
        "src": stem,
        "src_sha256": _sha256_bytes(raw),
        "src_quant": info.dtype.lower(),
        "dst_quant": "nested_nf8",
        "shape": [int(shape[0]), int(shape[1])] if len(shape) == 2 else list(shape),
        "n_elem": n_elem,
        "nf4_blocksize": blocksize,
        "n_scales": len(absmax),
        "rmse_vs_src_dequant": rmse_v,
        "max_abs_err_vs_src_dequant": maxe,
    }
    return hole, plug_b, absmax, meta


def _append_nested(
    out_tensors: list,
    stem: str,
    shape: Tuple[int, ...],
    hole: bytes,
    plug: bytes,
    absmax: List[float],
    meta: dict,
) -> None:
    out_tensors.append((stem + ".weight", "U8", (len(hole), 1), hole))
    out_tensors.append((stem + ".weight.absmax", "F32", (len(absmax),), pack_f32(absmax)))
    out_tensors.append((stem + ".weight.quant_map", "F32", (16,), pack_f32(list(NF4_CODEBOOK))))
    out_tensors.append((stem + ".weight.nf8_plug", "U8", (len(plug), 1), plug))
    state = {
        "quant_type": "nested_nf8",
        "blocksize": meta["nf4_blocksize"],
        "shape": list(shape),
        "src_quant": meta["src_quant"],
        "plug": "4bit_subquantile_in_nf4_cell",
    }
    raw_state = json.dumps(state, separators=(",", ":")).encode("utf-8")
    out_tensors.append((stem + ".weight.nested_state", "U8", (len(raw_state),), raw_state))


def convert_dense_to_mapped(
    st: SafeTensorsSet | SafeTensorsFile,
    name: str,
    blocksize: int,
    plug: str,
) -> Tuple[bytes, bytes, List[float], List[float], dict]:
    """Keystone mapped-int8 (#8): VRAM 4-bit hole + host plug + symmetric INT8 scales."""
    info = st.tensors[name]
    raw = st.read_bytes(name)
    n_elem = numel_of(info.shape)
    i8_bs = blocksize if blocksize > 0 else 64
    stem = name[: -len(".weight")] if name.endswith(".weight") else name
    shape = tuple(int(x) for x in info.shape)

    if fast.available():
        x = fast.unpack_dense(info.dtype, raw, n_elem)
        if plug == "bitplane":
            bf16_raw = raw[: n_elem * 2] if info.dtype == "BF16" else fast.pack_bf16(x)
            hole, plug_b = fast.split_bf16_raw(bf16_raw, n_elem)
            rec_np = fast.inflate_bf16(hole, plug_b, n_elem)
            q_np, sc_np = fast.quantize_int8(rec_np, blocksize=i8_bs)
            absmax: List[float] = []
            dst = "keystone_bitplane"
        else:
            nf4_np, plug_np, am_np = fast.encode_nested(x, NF8_CELLS, blocksize=i8_bs)
            hole = fast.pack_nibbles(nf4_np)
            plug_b = fast.pack_nibbles(plug_np)
            rec_np = fast.decode_nested(nf4_np, plug_np, am_np, NF8_CELLS, blocksize=i8_bs)
            q_np, sc_np = fast.quantize_int8(rec_np, blocksize=i8_bs)
            absmax = am_np.tolist()
            dst = "nested_nf8"
        scales = sc_np.tolist()
        rmse_v, maxe = fast.err_stats(x, rec_np)
        rmse_i8, _ = fast.err_stats(x, fast.dequant_int8(q_np, sc_np, blocksize=i8_bs))
    else:
        f32 = unpack_dense(info.dtype, raw, info.shape)[:n_elem]
        if plug == "bitplane":
            bf16_raw = raw[: n_elem * 2] if info.dtype == "BF16" else pack_bf16(f32)
            hole, plug_b = split_bf16_raw(bf16_raw)
            rec = inflate(hole, plug_b, n_elem)
            q8, scales = quantize_int8_symmetric(rec, blocksize=i8_bs)
            absmax = []
            dst = "keystone_bitplane"
        else:
            nf4_idx, plug_i, absmax = encode_nested(f32, blocksize=i8_bs)
            hole = bytes(pack_indices(nf4_idx))
            plug_b = bytes(pack_indices(plug_i))
            rec = decode_nested(nf4_idx, plug_i, absmax, i8_bs)
            q8, scales = quantize_int8_symmetric(rec, blocksize=i8_bs)
            dst = "nested_nf8"
        i8_recon = dequant_int8(q8, scales, i8_bs)
        rmse_v, maxe = rmse(f32, rec), max_abs_err(f32, rec)
        rmse_i8 = rmse(f32, i8_recon)

    meta = {
        "src": stem,
        "src_sha256": _sha256_bytes(raw),
        "src_quant": info.dtype.lower(),
        "dst_quant": "mapped_int8",
        "plug": plug,
        "shape": [int(shape[0]), int(shape[1])] if len(shape) == 2 else list(shape),
        "n_elem": n_elem,
        "nf4_blocksize": i8_bs,
        "int8_blocksize": i8_bs,
        "int8_scheme": "symmetric_per_block_zp0",
        "n_scales": len(scales),
        "rmse_vs_src_dequant": rmse_v,
        "rmse_vs_int8_of_inflate": rmse_i8,
        "max_abs_err_vs_src_dequant": maxe,
        "hole_bytes": len(hole),
        "plug_bytes": len(plug_b),
        "compute": "inflate_then_int8",
        "pack": dst,
    }
    return hole, plug_b, absmax, scales, meta


def _append_mapped(
    out_tensors: list,
    stem: str,
    shape: Tuple[int, ...],
    hole: bytes,
    plug_b: bytes,
    absmax: List[float],
    scales: List[float],
    meta: dict,
) -> None:
    plug = meta["plug"]
    out_tensors.append((stem + ".weight", "U8", (len(hole), 1), hole))
    if plug == "bitplane":
        out_tensors.append((stem + ".weight.plug", "U16", (len(plug_b) // 2,), plug_b))
    else:
        out_tensors.append((stem + ".weight.plug", "U8", (len(plug_b), 1), plug_b))
        out_tensors.append((stem + ".weight.absmax", "F32", (len(absmax),), pack_f32(absmax)))
        out_tensors.append((stem + ".weight.quant_map", "F32", (16,), pack_f32(list(NF4_CODEBOOK))))
    out_tensors.append((stem + ".weight.int8_scale", "F32", (len(scales),), pack_f32(scales)))
    state = {
        "quant_type": "mapped_int8",
        "plug": plug,
        "blocksize": meta["int8_blocksize"],
        "shape": list(shape),
        "src_quant": meta["src_quant"],
        "compute": "inflate_then_int8",
        "vram": "hole",
        "host": "plug",
    }
    raw_state = json.dumps(state, separators=(",", ":")).encode("utf-8")
    out_tensors.append((stem + ".weight.keystone_state", "U8", (len(raw_state),), raw_state))


def _build_pin_manifest(
    *,
    out_dir: Path,
    dest: str,
    pin_schema: str,
    arch_info: ArchConfigInfo,
    n_source_shards: int,
    blocksize: int,
    plug_mode: str,
    converted_stems: Dict[str, dict],
    src_sha_by_name: Dict[str, str],
    disposition_by_name: Dict[str, str],
    propagated_side_files: List[str],
) -> Dict[str, Any]:
    mf_path = out_dir / "model.safetensors"
    mf_sha = _sha256_file(mf_path)
    mf_size = mf_path.stat().st_size

    side_entries: List[Dict[str, Any]] = []
    for fname in sorted(set(propagated_side_files)):
        fp = out_dir / fname
        if fp.is_file():
            side_entries.append(
                {
                    "file": fname,
                    "nbytes": fp.stat().st_size,
                    "sha256": _sha256_file(fp),
                }
            )

    tensor_entries: List[Dict[str, Any]] = []
    n_companions = 0
    with SafeTensorsFile(str(mf_path)) as out_st:
        data_start = out_st.data_start
        all_names = sorted(out_st.names())
        has_pre_ffn_norm = any("pre_feedforward_layernorm" in n for n in all_names)

        # Precompute companion hashes so converted linear entries can cite exact scale/plug SHA-256
        blob_sha: Dict[str, str] = {}
        for tname in all_names:
            blob_sha[tname] = _sha256_bytes(out_st.read_bytes(tname))

        for tname in all_names:
            tinfo = out_st.tensors[tname]
            role, layer_idx, _hint = resolve_tensor_role(
                tname, tinfo.shape, arch_info, all_names_has_pre_ffn_norm=has_pre_ffn_norm
            )
            disp = disposition_by_name.get(
                tname,
                "quant_companion" if role == "QUANT_COMPANION" else "passthrough_other",
            )
            if disp == "quant_companion":
                n_companions += 1

            scale_obj: Optional[Dict[str, Any]] = None
            stem = tname[: -len(".weight")] if tname.endswith(".weight") else ""
            if disp == "quantized_weight" and stem in converted_stems:
                cmeta = converted_stems[stem]
                if dest in ("int8", "mapped-int8"):
                    sc_name = stem + ".weight.int8_scale"
                else:
                    sc_name = stem + ".weight.absmax"
                if sc_name in out_st.tensors:
                    sc_vals = unpack_f32(out_st.read_bytes(sc_name))
                    scale_obj = {
                        "tensor": sc_name,
                        "dtype": out_st.tensors[sc_name].dtype,
                        "blocksize": int(cmeta.get("int8_blocksize") or cmeta.get("nf4_blocksize") or blocksize),
                        "n_blocks": len(sc_vals),
                        "min": min(sc_vals) if sc_vals else 0.0,
                        "max": max(sc_vals) if sc_vals else 0.0,
                        "sha256": blob_sha[sc_name],
                    }
                    if dest == "mapped-int8":
                        plug_name = stem + ".weight.plug"
                        scale_obj["plug_mode"] = plug_mode
                        scale_obj["plug_tensor"] = plug_name
                        scale_obj["plug_sha256"] = blob_sha[plug_name]
                        if plug_mode == "nested" and (stem + ".weight.absmax") in blob_sha:
                            scale_obj["absmax_tensor"] = stem + ".weight.absmax"
                            scale_obj["absmax_sha256"] = blob_sha[stem + ".weight.absmax"]

            entry: Dict[str, Any] = {
                "name": tname,
                "role": role,
                "layer": layer_idx,
                "disposition": disp,
                "dtype": tinfo.dtype,
                "shape": list(tinfo.shape),
                "shard": "model.safetensors",
                "data_offsets": [int(tinfo.data_offsets[0]), int(tinfo.data_offsets[1])],
                "nbytes": int(tinfo.nbytes),
                "sha256": blob_sha[tname],
                "src_sha256": src_sha_by_name.get(tname),
                "scale": scale_obj,
            }
            tensor_entries.append(entry)

    quant_meta: Dict[str, Any] = {
        "dest": dest,
        "blocksize": blocksize,
    }
    if dest in ("int8", "mapped-int8"):
        quant_meta["int8_scheme"] = "symmetric_per_block_zp0"
        quant_meta["qmin"] = -127
        quant_meta["qmax"] = 127
    if dest == "mapped-int8":
        quant_meta["plug"] = plug_mode
        quant_meta["compute"] = "inflate_then_int8"

    return {
        "schema": "pin_manifest_v1",
        "pin_schema": pin_schema,
        "architecture": arch_info.architecture,
        "orch_adapter": arch_info.orch_adapter,
        "model_type": arch_info.model_type,
        "text_model_type": arch_info.text_model_type,
        "tie_word_embeddings": arch_info.tie_word_embeddings,
        "source_shards": n_source_shards,
        "output_shards": [
            {
                "file": "model.safetensors",
                "nbytes": mf_size,
                "data_offset": data_start,
                "sha256": mf_sha,
            }
        ],
        "side_files": side_entries,
        "quantization": quant_meta,
        "counts": {
            "n_tensors_total": len(tensor_entries),
            "n_converted_linears": len(converted_stems),
            "n_passthrough": len(tensor_entries) - len(converted_stems) - n_companions,
            "n_companions": n_companions,
        },
        "tensors": tensor_entries,
    }


def convert_pin(
    src: Path,
    out_dir: Path,
    *,
    int8_blocksize: int = 64,
    dry_run: bool = False,
    policy: Optional[Policy] = None,
) -> dict:
    policy = policy or Policy()
    src = src.expanduser().resolve()
    weight_paths = find_weight_files(src)
    weight_path = weight_paths[0]
    src_dir = src if src.is_dir() else src.parent
    out_dir = out_dir.expanduser().resolve()

    src_cfg = _load_src_config(src_dir)
    arch_info = detect_arch_config(src_cfg)

    opened = [SafeTensorsFile(str(p)) for p in weight_paths]
    with SafeTensorsSet(opened) as st:
        idx_file = src_dir / "model.safetensors.index.json"
        if src.is_dir() and idx_file.is_file():
            wmap = json.loads(idx_file.read_text()).get("weight_map") or {}
            for mapped_tensor in wmap.keys():
                if mapped_tensor not in st.tensors:
                    raise ValueError(
                        f"HARD_BLOCK: weight_map tensor missing from shards: {mapped_tensor}"
                    )

        dest = policy.dest
        if dest not in ("int8", "nf4", "nested-nf8", "mapped-int8"):
            raise ValueError(f"dest must be int8, nf4, nested-nf8, or mapped-int8, got {dest}")

        refused, fourbit_cfg_hits = refuse_reasons(st, src_dir, src_cfg)
        if refused:
            raise ValueError("HARD_BLOCK: " + "; ".join(refused))

        nf4_stems, rest, _consumed = group_modules(st.names())

        if (nf4_stems or fourbit_cfg_hits) and dest in ("nested-nf8", "mapped-int8"):
            raise ValueError(
                "HARD_BLOCK: nested-nf8 / mapped-int8 need BF16/F16/F32. "
                "NF4/bitsandbytes has no within-cell bits to recover."
            )
        if (nf4_stems or fourbit_cfg_hits) and not policy.allow_requant:
            raise ValueError(
                "HARD_BLOCK: source is already NF4/FP4/bitsandbytes (pre-quantized 4-bit). "
                "Download BF16/F16 and convert once. "
                "Requant (NF4->INT8) needs --allow-requant. That cannot restore lost bits."
            )
        if fourbit_cfg_hits and not nf4_stems:
            raise ValueError(
                "HARD_BLOCK: config.json declares pre-quantized quantization_config without "
                "decodable NF4 companion tensors: " + "; ".join(fourbit_cfg_hits)
            )

        plug_mode = policy.plug if dest == "mapped-int8" else "nested"
        if dest == "mapped-int8" and plug_mode not in ("nested", "bitplane"):
            raise ValueError("mapped-int8 --plug must be nested or bitplane")

        has_pre_ffn_norm = any("pre_feedforward_layernorm" in n for n in rest)
        dense_linears: List[str] = []
        embeds: List[str] = []
        keep: List[str] = []
        other: List[str] = []
        for name in sorted(rest):
            info = st.tensors[name]
            _role, _layer, hint = resolve_tensor_role(
                name, info.shape, arch_info, all_names_has_pre_ffn_norm=has_pre_ffn_norm
            )
            if hint == "out_of_subgraph":
                other.append(name)
            elif _is_keep(name) or hint == "keep":
                keep.append(name)
            elif (_is_embed(name) or hint == "embed") and info.dtype in DENSE_DTYPES:
                embeds.append(name)
            elif _is_linear_weight(name, info.shape, info.dtype):
                dense_linears.append(name)
            else:
                other.append(name)

        dense_q = policy.dense in ("int8", "nf4", "quantize")
        embed_q = policy.embed in ("int8", "nf4", "quantize")

        policy_dict: Dict[str, Any] = {
            "dest": dest,
            "allow_requant": policy.allow_requant,
            "dense": "quantize" if dense_q else "copy",
            "embed": "quantize" if embed_q else "copy",
            "norm": "copy",
        }
        if dest == "mapped-int8":
            policy_dict["plug"] = plug_mode
            policy_dict["vram_gib"] = policy.vram_gib

        plan = {
            "schema": _dest_schema(dest),
            "architecture": arch_info.architecture,
            "model_type": arch_info.model_type,
            "tie_word_embeddings": arch_info.tie_word_embeddings,
            "src": str(weight_path),
            "n_shards": len(weight_paths),
            "n_tensors_in": len(st.tensors),
            "n_nf4_modules": len(nf4_stems),
            "n_dense_linears": len(dense_linears),
            "n_embed": len(embeds),
            "n_keep": len(keep),
            "policy": policy_dict,
            "blocksize": int8_blocksize,
            "note": "one hop from BF16/F16/F32. not dest-pack. not orch hot path.",
        }
        if dry_run:
            plan["nf4_modules"] = nf4_stems
            plan["dense_linears"] = dense_linears
            plan["embeds"] = embeds
            plan["keep"] = keep
            plan["other"] = other
            return plan

        out_dir.mkdir(parents=True, exist_ok=True)
        out_tensors: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
        reports: List[dict] = []
        converted_stems: Dict[str, dict] = {}
        src_sha_by_name: Dict[str, str] = {}
        disposition_by_name: Dict[str, str] = {}
        n_copied = 0
        src_kinds = set()

        def emit_quant(name_or_stem: str, is_dense_tensor: bool) -> None:
            nonlocal n_copied
            if is_dense_tensor:
                name = name_or_stem
                stem = name[: -len(".weight")] if name.endswith(".weight") else name
                shape = tuple(int(x) for x in st.tensors[name].shape)
                if dest == "int8":
                    q8, scales, meta = convert_dense_module(st, name, int8_blocksize)
                    _append_int8(out_tensors, stem, shape, q8, scales, meta)
                elif dest == "nested-nf8":
                    hole, plug, absmax, meta = convert_dense_to_nested(
                        st, name, int8_blocksize or 64
                    )
                    _append_nested(out_tensors, stem, shape, hole, plug, absmax, meta)
                elif dest == "mapped-int8":
                    hole, plug_b, absmax, scales, meta = convert_dense_to_mapped(
                        st, name, int8_blocksize or 64, plug_mode
                    )
                    _append_mapped(out_tensors, stem, shape, hole, plug_b, absmax, scales, meta)
                else:
                    packed, absmax, meta = convert_dense_to_nf4(st, name, int8_blocksize or 64)
                    _append_nf4(out_tensors, stem, shape, packed, absmax, meta)
                reports.append(meta)
                converted_stems[stem] = meta
                src_sha_by_name[stem + ".weight"] = meta["src_sha256"]
                disposition_by_name[stem + ".weight"] = "quantized_weight"
                src_kinds.add(meta["src_quant"])
            else:
                stem = name_or_stem
                if dest == "int8":
                    q8, scales, meta = convert_nf4_module(st, stem, int8_blocksize)
                    _append_int8(out_tensors, stem, tuple(meta["shape"]), q8, scales, meta)
                    reports.append(meta)
                    converted_stems[stem] = meta
                    src_sha_by_name[stem + ".weight"] = meta["src_sha256"]
                    disposition_by_name[stem + ".weight"] = "quantized_weight"
                    src_kinds.add(meta["src_quant"])
                else:
                    # already NF4, dest NF4: copy, don't requant
                    w = stem + ".weight"
                    info = st.tensors[w]
                    raw_w = st.read_bytes(w)
                    out_tensors.append((w, info.dtype, info.shape, raw_w))
                    src_sha_by_name[w] = _sha256_bytes(raw_w)
                    disposition_by_name[w] = "quantized_weight"
                    for suf in NF4_SUFFIXES:
                        aux = stem + suf
                        if aux in st.tensors:
                            a = st.tensors[aux]
                            raw_a = st.read_bytes(aux)
                            out_tensors.append((aux, a.dtype, a.shape, raw_a))
                            src_sha_by_name[aux] = _sha256_bytes(raw_a)
                            disposition_by_name[aux] = "quant_companion"
                    n_copied += 1
                    src_kinds.add("nf4_copy")

        for stem in nf4_stems:
            emit_quant(stem, False)

        if dense_q:
            for name in dense_linears:
                emit_quant(name, True)
        else:
            for name in dense_linears:
                info = st.tensors[name]
                raw_b = st.read_bytes(name)
                out_tensors.append((name, info.dtype, info.shape, raw_b))
                src_sha_by_name[name] = _sha256_bytes(raw_b)
                disposition_by_name[name] = "passthrough_other"
                n_copied += 1
                src_kinds.add(info.dtype.lower() + "_copy")

        if embed_q:
            for name in embeds:
                emit_quant(name, True)
        else:
            for name in embeds:
                info = st.tensors[name]
                raw_b = st.read_bytes(name)
                out_tensors.append((name, info.dtype, info.shape, raw_b))
                src_sha_by_name[name] = _sha256_bytes(raw_b)
                disposition_by_name[name] = "passthrough_embed"
                n_copied += 1

        for name in keep:
            info = st.tensors[name]
            raw_b = st.read_bytes(name)
            out_tensors.append((name, info.dtype, info.shape, raw_b))
            src_sha_by_name[name] = _sha256_bytes(raw_b)
            disposition_by_name[name] = "passthrough_norm_or_keep"
            n_copied += 1

        for name in other:
            info = st.tensors[name]
            raw_b = st.read_bytes(name)
            out_tensors.append((name, info.dtype, info.shape, raw_b))
            src_sha_by_name[name] = _sha256_bytes(raw_b)
            disposition_by_name[name] = "passthrough_other"
            n_copied += 1

        if dest == "nested-nf8" or (dest == "mapped-int8" and plug_mode == "nested"):
            cells_b = pack_f32(cells_flat())
            out_tensors.append(("_nf8_cells", "F32", (16, 16), cells_b))
            disposition_by_name["_nf8_cells"] = "quant_companion"

    if dest == "nf4":
        qtag = "nf4_owned_single_quant"
    elif dest == "nested-nf8":
        qtag = "nested_nf8_gaussian_cell_split"
    elif dest == "mapped-int8":
        qtag = "mapped_int8_hole_plug"
    else:
        qtag = "int8_symmetric_per_block_zp0"

    write_safetensors(
        str(out_dir / "model.safetensors"),
        out_tensors,
        metadata={
            "format": "pt",
            "quantization": qtag,
            "converted_from": ",".join(sorted(src_kinds)) or "bf16",
        },
    )

    rmses = [m.get("rmse_vs_src_dequant", m.get("rmse_vs_nf4_dequant", 0.0)) for m in reports]
    maxes = [
        m.get("max_abs_err_vs_src_dequant", m.get("max_abs_err_vs_nf4_dequant", 0.0))
        for m in reports
    ]
    pin_schema = _dest_schema(dest)
    pin: Dict[str, Any] = {
        "schema": pin_schema,
        "architecture": arch_info.architecture,
        "model_type": arch_info.model_type,
        "src": str(src_dir) if len(weight_paths) > 1 else str(weight_path),
        "n_shards": len(weight_paths),
        "dst": str(out_dir / "model.safetensors"),
        "dest": dest,
        "n_nf4_modules": len(nf4_stems),
        "n_dense_modules": len(dense_linears) if dense_q else 0,
        "n_converted": len(reports),
        "n_passthrough": n_copied,
        "src_kinds": sorted(src_kinds),
        "policy": plan["policy"],
        "int8_blocksize": int8_blocksize if dest in ("int8", "mapped-int8") else 0,
        "nf4_blocksize": int8_blocksize if dest in ("nf4", "nested-nf8", "mapped-int8") else 0,
        "int8_scheme": "symmetric_per_block_zp0" if dest in ("int8", "mapped-int8") else None,
        "qmin": -127 if dest in ("int8", "mapped-int8") else None,
        "qmax": 127 if dest in ("int8", "mapped-int8") else None,
        "rmse_mean": (sum(rmses) / len(rmses)) if rmses else 0.0,
        "max_abs_err_max": max(maxes) if maxes else 0.0,
        "pin_manifest": "pin_manifest.json",
        "note": "one hop from dense BF16/F16/F32. Ampere train still GEMMs in f16/f32.",
    }
    if dest == "mapped-int8":
        pin["plug"] = plug_mode
        pin["compute"] = "inflate_then_int8"
        pin["vram_map"] = "vram_map.json"

    propagated_side_files: List[str] = []
    if dest == "mapped-int8":
        vmap = map_from_modules(
            reports,
            plug=plug_mode,
            vram_gib=policy.vram_gib,
            profile_id=policy.profile,
            ctx=policy.ctx,
            batch=policy.batch,
            blocksize=int8_blocksize or 64,
        )
        try:
            vmap["profile_plan"] = map_profile(
                policy.profile,
                plug=plug_mode,
                vram_gib=policy.vram_gib,
                ctx=policy.ctx,
                batch=policy.batch,
                blocksize=int8_blocksize or 64,
            )
        except ValueError:
            pass
        (out_dir / "vram_map.json").write_text(json.dumps(vmap, indent=2) + "\n")
        propagated_side_files.append("vram_map.json")

    if src_cfg is not None:
        cfg_out = json.loads(json.dumps(src_cfg))
        if isinstance(cfg_out.get("text_config"), dict):
            cfg_out["text_config"].pop("quantization_config", None)
        cfg_out["quantization_config"] = _quant_config(
            dest, int8_blocksize, sorted(src_kinds), plug=plug_mode
        )
        (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2) + "\n")
        propagated_side_files.append("config.json")

    for name in COPY_SIDE_FILES:
        if name == "config.json":
            continue
        src_f = src_dir / name
        if src_f.is_file():
            shutil.copy2(src_f, out_dir / name)
            propagated_side_files.append(name)

    manifest = _build_pin_manifest(
        out_dir=out_dir,
        dest=dest,
        pin_schema=pin_schema,
        arch_info=arch_info,
        n_source_shards=len(weight_paths),
        blocksize=int8_blocksize or 64,
        plug_mode=plug_mode,
        converted_stems=converted_stems,
        src_sha_by_name=src_sha_by_name,
        disposition_by_name=disposition_by_name,
        propagated_side_files=propagated_side_files,
    )
    (out_dir / "pin_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out_dir / "pin.json").write_text(json.dumps(pin, indent=2) + "\n")
    (out_dir / "CONVERT_REPORT.json").write_text(
        json.dumps({"pin": pin, "modules": reports}, indent=2) + "\n"
    )
    return {"pin": pin, "modules": reports, "manifest": manifest}


def write_tiny_fixture(out_dir: Path) -> dict:
    """8x64 single-quant NF4 -> INT8 pin. Legacy requant CI fixture. Not Phi-4."""
    from nf4_to_int8 import demo_weights
    out_dir = out_dir.expanduser().resolve()
    out_f, in_f = 8, 64
    w = demo_weights(out_f * in_f)
    qw, am = quantize_nf4(w, blocksize=64)
    state = json.dumps(
        {
            "quant_type": "nf4",
            "blocksize": 64,
            "dtype": "bfloat16",
            "shape": [out_f, in_f],
            "nested_blocksize": 256,
            "nested_dtype": "float32",
            "nested_offset": 0.0,
        },
        separators=(",", ":"),
    ).encode()
    src = out_dir / "_src"
    src.mkdir(parents=True, exist_ok=True)
    write_safetensors(
        str(src / "model.safetensors"),
        [
            ("model.layers.0.mlp.down_proj.weight", "U8", (len(qw), 1), bytes(qw)),
            ("model.layers.0.mlp.down_proj.weight.absmax", "F32", (len(am),), pack_f32(am)),
            ("model.layers.0.mlp.down_proj.weight.quant_map", "F32", (16,), pack_f32(list(NF4_CODEBOOK))),
            (
                "model.layers.0.mlp.down_proj.weight.quant_state.bitsandbytes__nf4",
                "U8",
                (len(state),),
                state,
            ),
            ("model.norm.weight", "BF16", (8,), b"\x00\x3c" * 8),
        ],
        metadata={"format": "pt"},
    )
    (src / "config.json").write_text(json.dumps({"model_type": "phi3", "hidden_size": 8}) + "\n")
    return convert_pin(
        src,
        out_dir / "int8_pin",
        int8_blocksize=64,
        policy=Policy(dest="int8", allow_requant=True, dense="quantize"),
    )


def cmd_pin(args: Any) -> int:
    src = Path(args.src)
    out = Path(args.out)
    dense = getattr(args, "dense", "quantize")
    if dense == "int8":
        dense = "quantize"
    embed = getattr(args, "embed", "copy")
    if embed == "int8":
        embed = "quantize"
    policy = Policy(
        dest=getattr(args, "to", "int8"),
        allow_requant=bool(getattr(args, "allow_requant", False)),
        dense=dense,
        embed=embed,
        plug=getattr(args, "plug", "nested"),
        vram_gib=float(getattr(args, "vram_gib", 12.0)),
        ctx=int(getattr(args, "ctx", 4096)),
        batch=int(getattr(args, "batch", 1)),
        profile=getattr(args, "profile", "phi4-mini"),
    )
    try:
        got = convert_pin(
            src,
            out,
            int8_blocksize=args.int8_blocksize,
            dry_run=args.dry_run,
            policy=policy,
        )
    except (ValueError, FileNotFoundError) as e:
        print(str(e), file=sys.stderr)
        return 2
    print(json.dumps(got if args.dry_run else got["pin"], indent=2))
    return 0
