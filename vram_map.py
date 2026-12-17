"""VRAM mapper for keystone_int8_pin_v1 (mapped-int8: 4-bit VRAM hole + host RAM plug).

Profiles cover all 4 /opt/orch/current model families:
  - phi4-mini  (Phi-4-mini-instruct, 3.8B)
  - llama-8b   (Llama-3.1-8B, 8.0B)
  - qwen-7b    (Qwen2.5-7B / Qwen3-8B class)
  - gemma4-e2b (Gemma-4 text + PLE subgraph)

Zero standing seal stamps (operator S60).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

GIB = 1024 ** 3


@dataclass(frozen=True)
class TensorSite:
    name: str
    n_elem: int
    kind: str  # "linear" | "embed" | "norm"
    layer: Optional[int] = None

    @property
    def hole_bytes(self) -> int:
        return (self.n_elem + 1) // 2

    def plug_bytes(self, plug: str) -> int:
        if plug == "bitplane":
            return self.n_elem * 2
        return (self.n_elem + 1) // 2

    def absmax_bytes(self, blocksize: int = 64) -> int:
        return ((self.n_elem + blocksize - 1) // blocksize) * 4


PROFILES: Dict[str, Dict[str, Any]] = {
    "phi4-mini": {
        "name": "Phi-4-mini (3.8B, fused QKV + gate_up)",
        "num_layers": 32,
        "hidden_size": 3072,
        "intermediate_size": 8192,
        "q_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
        "vocab_size": 200064,
        "tie_word_embeddings": True,
        "ple_dim": 0,
        "ple_vocab": 0,
        "fused_qkv": True,
        "fused_gate_up": True,
    },
    "llama-8b": {
        "name": "Llama-3.1-8B (split Q/K/V + gate/up)",
        "num_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "q_heads": 32,
        "kv_heads": 8,
        "head_dim": 128,
        "vocab_size": 128256,
        "tie_word_embeddings": False,
        "ple_dim": 0,
        "ple_vocab": 0,
        "fused_qkv": False,
        "fused_gate_up": False,
    },
    "qwen-7b": {
        "name": "Qwen2.5-7B / Qwen3 class (split Q/K/V + gate/up)",
        "num_layers": 28,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "q_heads": 28,
        "kv_heads": 4,
        "head_dim": 128,
        "vocab_size": 152064,
        "tie_word_embeddings": False,
        "ple_dim": 0,
        "ple_vocab": 0,
        "fused_qkv": False,
        "fused_gate_up": False,
    },
    "gemma4-e2b": {
        "name": "Gemma-4 E2B (4-norm + PLE residual injection)",
        "num_layers": 35,
        "hidden_size": 1536,
        "intermediate_size": 6144,
        "q_heads": 8,
        "kv_heads": 2,
        "head_dim": 256,
        "vocab_size": 262144,
        "tie_word_embeddings": True,
        "ple_dim": 256,
        "ple_vocab": 262144,
        "fused_qkv": False,
        "fused_gate_up": False,
    },
}


def _build_profile_sites(p: Dict[str, Any]) -> List[TensorSite]:
    sites: List[TensorSite] = []
    h = int(p["hidden_size"])
    inter = int(p["intermediate_size"])
    qh = int(p["q_heads"])
    kvh = int(p["kv_heads"])
    hd = int(p["head_dim"])
    vocab = int(p["vocab_size"])
    n_layers = int(p["num_layers"])
    ple_dim = int(p.get("ple_dim") or 0)
    ple_vocab = int(p.get("ple_vocab") or 0)
    prefix = "model.language_model" if ple_dim > 0 else "model"

    sites.append(TensorSite(f"{prefix}.embed_tokens.weight", vocab * h, "embed"))
    if ple_dim > 0:
        sites.append(TensorSite(f"{prefix}.embed_tokens_per_layer.weight", ple_vocab * n_layers * ple_dim, "embed"))
        sites.append(TensorSite(f"{prefix}.per_layer_model_projection.weight", (n_layers * ple_dim) * h, "linear"))
        sites.append(TensorSite(f"{prefix}.per_layer_projection_norm.weight", ple_dim, "norm"))
    if not p.get("tie_word_embeddings", True):
        sites.append(TensorSite("lm_head.weight", vocab * h, "embed"))

    q_out = qh * hd
    kv_out = kvh * hd
    for li in range(n_layers):
        lp = f"{prefix}.layers.{li}"
        if p.get("fused_qkv"):
            sites.append(TensorSite(f"{lp}.self_attn.qkv_proj.weight", (q_out + 2 * kv_out) * h, "linear", li))
        else:
            sites.append(TensorSite(f"{lp}.self_attn.q_proj.weight", q_out * h, "linear", li))
            sites.append(TensorSite(f"{lp}.self_attn.k_proj.weight", kv_out * h, "linear", li))
            sites.append(TensorSite(f"{lp}.self_attn.v_proj.weight", kv_out * h, "linear", li))
        sites.append(TensorSite(f"{lp}.self_attn.o_proj.weight", h * q_out, "linear", li))
        if p.get("fused_gate_up"):
            sites.append(TensorSite(f"{lp}.mlp.gate_up_proj.weight", (2 * inter) * h, "linear", li))
        else:
            sites.append(TensorSite(f"{lp}.mlp.gate_proj.weight", inter * h, "linear", li))
            sites.append(TensorSite(f"{lp}.mlp.up_proj.weight", inter * h, "linear", li))
        sites.append(TensorSite(f"{lp}.mlp.down_proj.weight", h * inter, "linear", li))
        if ple_dim > 0:
            sites.append(TensorSite(f"{lp}.per_layer_input_gate.weight", ple_dim * h, "linear", li))
            sites.append(TensorSite(f"{lp}.per_layer_projection.weight", h * ple_dim, "linear", li))
            sites.append(TensorSite(f"{lp}.norms", h * 5 + hd * 3 + 1, "norm", li))
        else:
            sites.append(TensorSite(f"{lp}.norms", h * 2, "norm", li))
    sites.append(TensorSite(f"{prefix}.norm.weight", h, "norm"))
    return sites


def map_profile(
    profile_id: str,
    *,
    plug: str = "nested",
    vram_gib: float = 12.0,
    ctx: int = 4096,
    batch: int = 1,
    ring_layers: int = 1,
    embed_in_vram: bool = True,
    blocksize: int = 64,
    compute: str = "inflate_then_int8",
) -> Dict[str, Any]:
    if profile_id not in PROFILES:
        raise ValueError(f"unknown profile {profile_id!r}, expected one of {sorted(PROFILES)}")
    if plug not in ("nested", "bitplane"):
        raise ValueError(f"plug must be nested or bitplane, got {plug!r}")
    p = PROFILES[profile_id]
    sites = _build_profile_sites(p)
    linears = [s for s in sites if s.kind == "linear"]
    embeds = [s for s in sites if s.kind == "embed"]
    norms = [s for s in sites if s.kind == "norm"]

    hole = sum(s.hole_bytes for s in linears)
    plug_all = sum(s.plug_bytes(plug) for s in linears)
    absmax = 0 if plug == "bitplane" else sum(s.absmax_bytes(blocksize) for s in linears)
    int8_scale = sum(s.absmax_bytes(blocksize) for s in linears)
    embed_b = sum(s.n_elem * 2 for s in embeds)
    norm_b = sum(s.n_elem * 2 for s in norms)

    n_layers = int(p["num_layers"])
    kv = batch * ctx * n_layers * 2 * int(p["kv_heads"]) * int(p["head_dim"]) * 2
    acts = batch * 64 * int(p["hidden_size"]) * 4
    prefill = batch * ctx * int(p["hidden_size"]) * 4

    layer_plugs = [
        sum(s.plug_bytes(plug) for s in linears if s.layer == li)
        for li in range(n_layers)
    ]
    max_layer_plug = max(layer_plugs) if layer_plugs else 0
    ring = max_layer_plug * ring_layers

    resident = (
        hole
        + absmax
        + int8_scale
        + ring
        + (embed_b if embed_in_vram else 0)
        + norm_b
        + kv
        + acts
    )
    budget = int(vram_gib * GIB)
    headroom = budget - resident

    layers = []
    for li in range(n_layers):
        ls = [s for s in linears if s.layer == li]
        layers.append(
            {
                "index": li,
                "n_elem": sum(s.n_elem for s in ls),
                "hole_bytes": sum(s.hole_bytes for s in ls),
                "plug_bytes": sum(s.plug_bytes(plug) for s in ls),
                "sites": [s.name.split(".")[-2] + "." + s.name.split(".")[-1] for s in ls],
            }
        )

    full_int8 = sum(s.n_elem for s in linears) + int8_scale
    full_int8 += (embed_b if embed_in_vram else 0) + norm_b + kv + acts
    nf4_only = hole + absmax + (embed_b if embed_in_vram else 0) + norm_b + kv + acts

    return {
        "schema": "vram_map_v1",
        "profile": profile_id,
        "profile_name": p["name"],
        "plug": plug,
        "plug_bits": 12 if plug == "bitplane" else 4,
        "hole_bits": 4,
        "compute": compute,
        "gpu": {"name": "budget", "vram_gib": vram_gib},
        "ctx": ctx,
        "batch": batch,
        "ring_layers": ring_layers,
        "embed_in_vram": embed_in_vram,
        "blocksize": blocksize,
        "n_linears": len(linears),
        "n_elem_linears": sum(s.n_elem for s in linears),
        "n_elem_embed": sum(s.n_elem for s in embeds),
        "budget": {
            "hole_bytes": hole,
            "plug_host_bytes": max(0, plug_all - ring),
            "plug_ring_bytes": ring,
            "plug_all_bytes": plug_all,
            "absmax_bytes": absmax,
            "int8_scale_bytes": int8_scale,
            "embed_bytes": embed_b if embed_in_vram else 0,
            "embed_host_bytes": 0 if embed_in_vram else embed_b,
            "norm_bytes": norm_b,
            "kv_bytes": kv,
            "act_decode_bytes": acts,
            "act_prefill_bytes": prefill,
            "resident_vram_bytes": resident,
            "budget_bytes": budget,
            "headroom_bytes": headroom,
            "fits": headroom >= 0,
            "fits_prefill": (budget - (resident - acts + prefill)) >= 0,
        },
        "compare": {
            "full_int8_resident_bytes": full_int8,
            "nf4_hole_only_resident_bytes": nf4_only,
            "mapped_saves_vs_int8_bytes": full_int8 - resident,
        },
        "ring": {
            "layers_ahead": ring_layers,
            "stream": "cudaMemcpyAsync pinned host -> VRAM ring",
            "inner_loop_pcie": False,
        },
        "layers": layers,
        "note": (
            "VRAM keeps the 4-bit hole + one-layer plug ring. "
            "Host holds the rest of the plug. Inflate then INT8 GEMM. "
            "nested ~ INT8 RMSE; bitplane = bit-exact BF16 then INT8."
        ),
    }


def _layer_of(name: str) -> Optional[int]:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p in ("layers", "h") and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def map_from_modules(
    modules: Sequence[Dict[str, Any]],
    *,
    plug: str,
    vram_gib: float = 12.0,
    profile_id: str = "from-pin",
    ctx: int = 4096,
    batch: int = 1,
    ring_layers: int = 1,
    blocksize: int = 64,
) -> Dict[str, Any]:
    """Build deterministic VRAM map from converter module reports (actual n_elem)."""
    sites = [
        TensorSite(
            str(m.get("src") or m.get("name") or f"m{i}"),
            int(m["n_elem"]),
            "linear",
            _layer_of(str(m.get("src") or m.get("name") or "")),
        )
        for i, m in enumerate(modules)
        if int(m.get("n_elem") or 0) > 0
    ]
    hole = sum(s.hole_bytes for s in sites)
    plug_all = sum(s.plug_bytes(plug) for s in sites)
    absmax = 0 if plug == "bitplane" else sum(s.absmax_bytes(blocksize) for s in sites)
    int8_scale = sum(s.absmax_bytes(blocksize) for s in sites)
    layer_ids = sorted({s.layer for s in sites if s.layer is not None})
    if layer_ids:
        max_layer_plug = max(
            sum(s.plug_bytes(plug) for s in sites if s.layer == li)
            for li in layer_ids
        )
        ring = max_layer_plug * ring_layers
    else:
        ring = plug_all
    resident = hole + absmax + int8_scale + ring
    budget = int(vram_gib * GIB)
    return {
        "schema": "vram_map_v1",
        "profile": profile_id,
        "plug": plug,
        "plug_bits": 12 if plug == "bitplane" else 4,
        "hole_bits": 4,
        "compute": "inflate_then_int8",
        "ctx": ctx,
        "batch": batch,
        "ring_layers": ring_layers,
        "blocksize": blocksize,
        "n_converted": len(sites),
        "n_elem_linears": sum(s.n_elem for s in sites),
        "budget": {
            "hole_bytes": hole,
            "plug_host_bytes": max(0, plug_all - ring),
            "plug_ring_bytes": ring,
            "plug_all_bytes": plug_all,
            "absmax_bytes": absmax,
            "int8_scale_bytes": int8_scale,
            "resident_weights_bytes": resident,
            "budget_bytes": budget,
            "headroom_bytes": budget - resident,
            "fits_weights": (budget - resident) >= 0,
        },
    }


def gib(n: int) -> float:
    return n / GIB
