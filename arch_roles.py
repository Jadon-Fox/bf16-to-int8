"""Architecture & semantic tensor-role resolver aligned with /opt/orch/current.

Data-driven naming rules only (zero ad-hoc English suffix hacks).
Supported /opt/orch/current adapter families:
  - llama  (llama, llama3, mistral, smollm2, smollm)
  - qwen2  (qwen2, qwen3 — returned distinctly as qwen2 / qwen3 for provenance)
  - phi4   (phi3, phi4, phi-4)
  - gemma4 (gemma4 nested text_config or gemma4_text / gemma3_text / gemma2)

Preserves 0x07 OPEN as "OPEN" when tie_word_embeddings is undeclared (never coerced to False).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

COMPANION_SUFFIXES: Tuple[str, ...] = (
    ".weight.quant_state.bitsandbytes__nf4",
    ".weight.quant_state.bitsandbytes__fp4",
    ".weight.quant_state",
    ".weight.nested_quant_map",
    ".weight.nested_absmax",
    ".weight.int8_scale",
    ".weight.int8_state",
    ".weight.keystone_state",
    ".weight.nested_state",
    ".weight.nf8_plug",
    ".weight.plug",
    ".weight.quant_map",
    ".weight.absmax",
)

OUT_OF_SUBGRAPH_PREFIXES: Tuple[str, ...] = (
    "vision_tower.",
    "model.vision_tower.",
    "audio_tower.",
    "model.audio_tower.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "embed_vision.",
    "model.embed_vision.",
    "embed_audio.",
    "model.embed_audio.",
    "visual.",
    "model.visual.",
)

# Global module path -> (role_name, disposition_hint)
GLOBAL_ROLE_RULES: Tuple[Tuple[str, str, str], ...] = (
    ("model.language_model.embed_tokens_per_layer", "LAYER_EMBED", "embed"),
    ("model.embed_tokens_per_layer", "LAYER_EMBED", "embed"),
    ("model.language_model.per_layer_model_projection", "LAYER_EMBED_PROJ", "linear"),
    ("model.per_layer_model_projection", "LAYER_EMBED_PROJ", "linear"),
    ("model.language_model.per_layer_projection_norm", "LAYER_EMBED_NORM", "keep"),
    ("model.per_layer_projection_norm", "LAYER_EMBED_NORM", "keep"),
    ("model.language_model.embed_tokens", "TOKEN_EMBED", "embed"),
    ("model.embed_tokens", "TOKEN_EMBED", "embed"),
    ("model.tok_embeddings", "TOKEN_EMBED", "embed"),
    ("tok_embeddings", "TOKEN_EMBED", "embed"),
    ("transformer.wte", "TOKEN_EMBED", "embed"),
    ("model.wte", "TOKEN_EMBED", "embed"),
    ("wte", "TOKEN_EMBED", "embed"),
    ("transformer.wpe", "TOKEN_EMBED", "embed"),
    ("wpe", "TOKEN_EMBED", "embed"),
    ("model.language_model.norm", "FINAL_NORM", "keep"),
    ("model.norm", "FINAL_NORM", "keep"),
    ("transformer.ln_f", "FINAL_NORM", "keep"),
    ("ln_f", "FINAL_NORM", "keep"),
    ("final_layernorm", "FINAL_NORM", "keep"),
    ("model.final_layernorm", "FINAL_NORM", "keep"),
    ("model.language_model.lm_head", "LM_HEAD", "embed"),
    ("lm_head", "LM_HEAD", "embed"),
    ("output", "LM_HEAD", "embed"),
)

LAYER_PREFIXES: Tuple[str, ...] = (
    "model.language_model.layers.",
    "language_model.model.layers.",
    "model.layers.",
    "transformer.h.",
    "layers.",
)

# Layer-relative module -> (role_name, disposition_hint)
LAYER_ROLE_RULES: Tuple[Tuple[str, str, str], ...] = (
    ("self_attn.qkv_proj", "ATTN_QKV", "linear"),
    ("self_attn.q_proj", "ATTN_Q", "linear"),
    ("self_attn.k_proj", "ATTN_K", "linear"),
    ("self_attn.v_proj", "ATTN_V", "linear"),
    ("self_attn.o_proj", "ATTN_O", "linear"),
    ("self_attn.q_norm", "ATTN_Q_NORM", "keep"),
    ("self_attn.k_norm", "ATTN_K_NORM", "keep"),
    ("self_attn.v_norm", "ATTN_V_NORM", "keep"),
    ("mlp.gate_up_proj", "MLP_GATE_UP", "linear"),
    ("mlp.gate_proj", "MLP_GATE", "linear"),
    ("mlp.up_proj", "MLP_UP", "linear"),
    ("mlp.down_proj", "MLP_DOWN", "linear"),
    ("input_layernorm", "PRE_ATTN_NORM", "keep"),
    ("attention_norm", "PRE_ATTN_NORM", "keep"),
    ("pre_feedforward_layernorm", "PRE_MLP_NORM", "keep"),
    ("ffn_norm", "PRE_MLP_NORM", "keep"),
    ("post_feedforward_layernorm", "POST_MLP_NORM", "keep"),
    ("per_layer_input_gate", "LAYER_INJECT_GATE", "linear"),
    ("per_layer_projection", "LAYER_INJECT_PROJ", "linear"),
    ("post_per_layer_input_norm", "LAYER_INJECT_NORM", "keep"),
    ("layer_scalar", "LAYER_SCALAR", "keep"),
)


@dataclass(frozen=True)
class ArchConfigInfo:
    architecture: str       # "llama" | "qwen2" | "qwen3" | "phi4" | "gemma4" | "generic"
    orch_adapter: str       # "llama" | "qwen2" | "phi4" | "gemma4" | "generic"
    model_type: str
    text_model_type: str
    tie_word_embeddings: Any  # True | False | "OPEN"
    num_layers: int
    hidden_size: int
    vocab_size: int
    ple_dim: int
    has_four_norm_block: bool


def detect_arch_config(cfg: Optional[Dict[str, Any]]) -> ArchConfigInfo:
    if not isinstance(cfg, dict) or not cfg:
        return ArchConfigInfo(
            architecture="generic",
            orch_adapter="generic",
            model_type="unknown",
            text_model_type="unknown",
            tie_word_embeddings="OPEN",
            num_layers=0,
            hidden_size=0,
            vocab_size=0,
            ple_dim=0,
            has_four_norm_block=False,
        )
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else None
    eff = text_cfg if text_cfg is not None else cfg
    root_mt = str(cfg.get("model_type") or "").strip()
    text_mt = str((text_cfg or {}).get("model_type") or root_mt or "").strip()
    archs = cfg.get("architectures")
    arch_list = [str(a) for a in archs] if isinstance(archs, list) else []
    mt_low = text_mt.lower()
    root_low = root_mt.lower()
    arch_join = " ".join(arch_list).lower()

    if (
        root_low in ("gemma4", "gemma4_text", "gemma3", "gemma3_text", "gemma2")
        or mt_low in ("gemma4", "gemma4_text", "gemma3", "gemma3_text", "gemma2")
        or "gemma4" in arch_join
        or "gemma3" in arch_join
        or "gemma2" in arch_join
    ):
        arch, adapter, four_norm = "gemma4", "gemma4", True
    elif mt_low == "qwen3" or root_low == "qwen3" or "qwen3" in arch_join:
        arch, adapter, four_norm = "qwen3", "qwen2", False
    elif mt_low == "qwen2" or root_low == "qwen2" or "qwen2" in arch_join:
        arch, adapter, four_norm = "qwen2", "qwen2", False
    elif (
        mt_low in ("phi3", "phi4", "phi-4")
        or root_low in ("phi3", "phi4", "phi-4")
        or "phi3" in arch_join
        or "phi4" in arch_join
    ):
        arch, adapter, four_norm = "phi4", "phi4", False
    elif (
        mt_low in ("llama", "llama3", "mistral", "smollm2", "smollm")
        or root_low in ("llama", "llama3", "mistral", "smollm2", "smollm")
        or "llama" in arch_join
        or "mistral" in arch_join
        or "smollm" in arch_join
    ):
        arch, adapter, four_norm = "llama", "llama", False
    else:
        arch, adapter, four_norm = "generic", "generic", False

    tie: Any = "OPEN"
    if text_cfg is not None and isinstance(text_cfg.get("tie_word_embeddings"), bool):
        tie = text_cfg["tie_word_embeddings"]
    elif isinstance(cfg.get("tie_word_embeddings"), bool):
        tie = cfg["tie_word_embeddings"]

    num_layers = int(eff.get("num_hidden_layers") or cfg.get("num_hidden_layers") or 0)
    hidden_size = int(eff.get("hidden_size") or cfg.get("hidden_size") or 0)
    vocab_size = int(eff.get("vocab_size") or cfg.get("vocab_size") or 0)
    ple_dim = int(eff.get("hidden_size_per_layer_input") or cfg.get("hidden_size_per_layer_input") or 0)

    return ArchConfigInfo(
        architecture=arch,
        orch_adapter=adapter,
        model_type=root_mt or text_mt or "unknown",
        text_model_type=text_mt or root_mt or "unknown",
        tie_word_embeddings=tie,
        num_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        ple_dim=ple_dim,
        has_four_norm_block=four_norm,
    )


def companion_stem(name: str) -> Optional[str]:
    if name == "_nf8_cells":
        return ""
    for suf in COMPANION_SUFFIXES:
        if name.endswith(suf):
            return name[: -len(suf)]
    return None


def is_out_of_text_subgraph(name: str) -> bool:
    return name.startswith(OUT_OF_SUBGRAPH_PREFIXES)


def _strip_param_suffix(module_and_param: str) -> Tuple[str, str]:
    if module_and_param.endswith(".weight"):
        return module_and_param[: -len(".weight")], "weight"
    if module_and_param.endswith(".bias"):
        return module_and_param[: -len(".bias")], "bias"
    return module_and_param, ""


def resolve_tensor_role(
    name: str,
    shape: Sequence[int],
    arch_info: ArchConfigInfo,
    all_names_has_pre_ffn_norm: bool = False,
) -> Tuple[str, int, str]:
    """Return (role_name, layer_index, disposition_hint).

    layer_index is -1 for global or companion tensors.
    disposition_hint in {"linear", "embed", "keep", "companion", "out_of_subgraph", "other"}.
    """
    c_stem = companion_stem(name)
    if c_stem is not None:
        return "QUANT_COMPANION", -1, "companion"

    if is_out_of_text_subgraph(name):
        return "OUT_OF_SUBGRAPH", -1, "out_of_subgraph"

    mod_global, param = _strip_param_suffix(name)
    for g_mod, role, hint in GLOBAL_ROLE_RULES:
        if mod_global == g_mod:
            if param == "bias":
                return role, -1, "keep"
            return role, -1, hint

    for lp in LAYER_PREFIXES:
        if name.startswith(lp):
            rest = name[len(lp):]
            dot = rest.find(".")
            if dot > 0 and rest[:dot].isdigit():
                layer_idx = int(rest[:dot])
                sub_raw = rest[dot + 1:]
                sub_mod, sub_param = _strip_param_suffix(sub_raw)
                if sub_mod == "post_attention_layernorm":
                    is_four = arch_info.has_four_norm_block or all_names_has_pre_ffn_norm
                    return ("POST_ATTN_NORM" if is_four else "PRE_MLP_NORM"), layer_idx, "keep"
                for rule_mod, role, hint in LAYER_ROLE_RULES:
                    if sub_mod == rule_mod:
                        if sub_param == "bias":
                            return role, layer_idx, "keep"
                        return role, layer_idx, hint
                if sub_param == "bias":
                    return "UNCLASSIFIED", layer_idx, "keep"
                if len(shape) == 2 and sub_param == "weight":
                    return "LINEAR_GENERIC", layer_idx, "linear"
                return "UNCLASSIFIED", layer_idx, "other"

    if param == "bias":
        return "UNCLASSIFIED", -1, "keep"
    if len(shape) == 2 and param == "weight":
        return "LINEAR_GENERIC", -1, "linear"
    return "UNCLASSIFIED", -1, "other"
