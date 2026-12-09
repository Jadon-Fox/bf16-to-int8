# INT8 & Keystone Pin ABI v1

Default source is **dense BF16/F16/F32** (single-shard `model.safetensors` or multi-shard `model.safetensors.index.json`).

| `--to` | schema | orch / loader role |
|---|---|---|
| `int8` (default) | `bf16_to_int8_pin_v1` (legacy `nf4_to_int8_pin_v1`) | Product INT8 pin loader L0 (`ORCH_INT8_PIN`) |
| `mapped-int8` | `keystone_int8_pin_v1` | Opt-in VRAM mapper (`ORCH_MAPPED_INT8_PIN`, Issue #8): 4-bit VRAM hole + host plug -> Mode-A inflate -> symmetric INT8 |
| `nf4` | `bf16_to_nf4_pin_v1` | Owned single-quant NF4 fit destination |
| `nested-nf8` | `nested_nf8_pin_v1` | Hole = NF4 nibble, plug = 4-bit sub-cell (`w = NF8_CELLS[h][p] * absmax`) |

NF4 / bitsandbytes / 4-bit sources are **fail-closed `HARD_BLOCK`** (non-zero exit). `mapped-int8` and `nested-nf8` **never** accept NF4 sources even with `--allow-requant` (no within-cell bits exist to recover).

## Supported `/opt/orch/current` Model Families

All 4 `/opt/orch/current` adapter families convert deterministically from single-shard or multi-shard HF snapshots:
- **`llama`** (`llama`, `llama3`, `mistral`, `smollm2`): split `q_proj`/`k_proj`/`v_proj`/`o_proj`, `gate_proj`/`up_proj`/`down_proj`.
- **`qwen2` / `qwen3`**: split Q/K/V/O + attention biases (`qwen2`) or per-head `q_norm`/`k_norm` (`qwen3`).
- **`phi4`** (`phi3`, `phi4`, `phi-4`): fused `qkv_proj` and fused `gate_up_proj`.
- **`gemma4`** (`gemma4` nested `text_config` or `gemma4_text`): `model.language_model.*` text subgraph, 4-norm block (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`), `q_norm`/`k_norm`/`v_norm`, `layer_scalar`, shared-KV layers (`num_kv_shared_layers`), and PLE residual injection (`embed_tokens_per_layer` row-gather table kept in BF16/F16, `per_layer_model_projection`, `per_layer_input_gate`, and `per_layer_projection` quantized, `per_layer_projection_norm` and `post_per_layer_input_norm` kept). Out-of-subgraph multimodal towers (`model.vision_tower.*`, `model.audio_tower.*`) pass through untouched.

## Directory Layout

```text
<pin>/
  model.safetensors          # contiguous data_offsets, wide dtypes first (4/2-byte aligned)
  pin.json                   # pin schema + summary counts
  pin_manifest.json          # deterministic pin_manifest_v1: per-tensor role, scale, SHA-256
  CONVERT_REPORT.json        # per-module conversion error report
  vram_map.json              # vram_map_v1 placement budget (mapped-int8 only)
  config.json                # propagated with updated quantization_config
  tokenizer.json             # propagated if present in source
  tokenizer_config.json      # propagated if present in source
  special_tokens_map.json    # propagated if present in source
```

`model.safetensors` is spec-conformant: `data_offsets` start at `0`, tile the data section with zero gaps or overlaps, keep every tensor aligned to its element width, and end at the file's exact last byte.

## `bf16_to_int8_pin_v1` (Default `--to int8`)

Per converted 2D linear:
| Tensor | dtype | shape | contract |
|--------|-------|-------|----------|
| `{stem}.weight` | **I8** | `[out, in]` | signed two's complement row-major, `qmin = -127`, `qmax = 127`, `zp = 0` (`0x80` / `-128` forbidden) |
| `{stem}.weight.int8_scale` | **F32** LE | `[ceil(out*in / B)]` | 4-byte aligned, finite `> 0.0`, `scale = amax / 127` (`1.0` on all-zero block) |
| `{stem}.weight.int8_state` | **U8** | `[nbytes]` | UTF-8 JSON (`quant_type = "int8_symmetric"`, `blocksize`, `shape`, `src_quant`) |

Always copied (never quantized): RMSNorm, LayerNorm, head norms, biases, `layer_scalar`, rotary caches, and token embeddings / `lm_head` (unless `--embed quantize` is explicitly requested).

## `keystone_int8_pin_v1` (Opt-in `--to mapped-int8`, Issue #8)

Opt-in runtime env: `ORCH_MAPPED_INT8_PIN=/abs/path/to/pin`. When unset, the runtime default path is untouched. Do not invent `ORCH_BASE_PACK`.

Per converted 2D linear:
- `{stem}.weight`: **U8** `[(numel + 1) // 2, 1]` packed 4-bit VRAM hole (`lo_then_hi`).
- `{stem}.weight.plug`:
  - `--plug nested` (default): **U8** `[(numel + 1) // 2, 1]` 4-bit NF8 sub-quantile plug, paired with `{stem}.weight.absmax` (**F32** `[n_blocks]`), `{stem}.weight.quant_map` (**F32** `[16]`), and global `_nf8_cells` (**F32** `[16, 16]`, matching `include/nf8_cells.h`).
  - `--plug bitplane`: **U16** `[numel]` 12-bit IEEE BF16 LSBs (`(u16 & 0xF000) == 0`); `(hole << 12) | plug` reconstructs bit-exact BF16.
- `{stem}.weight.int8_scale`: **F32** `[ceil(numel / B)]` symmetric INT8 scale of the inflated weights (`amax / 127`).
- `{stem}.weight.keystone_state`: **U8** UTF-8 JSON (`quant_type = "mapped_int8"`, `plug`, `blocksize`, `shape`, `src_quant`, `compute = "inflate_then_int8"`).

## `pin_manifest.json` (`pin_manifest_v1`)

Deterministic manifest (zero timestamps, zero host-directory paths, sorted side files and tensor table):
- `architecture`, `orch_adapter`, `model_type`, `text_model_type`
- `tie_word_embeddings`: `true`, `false`, or `"OPEN"` when undeclared in `config.json` (`0x07 OPEN` is never coerced to `false`)
- `output_shards` and `side_files` with byte counts and FIPS 180-4 SHA-256 digests
- `tensors`: per-tensor `name`, `role` (`OrchTensorRole`), `layer`, `disposition`, `dtype`, `shape`, `data_offsets`, `nbytes`, `sha256`, `src_sha256`, and `scale` provenance (`tensor`, `blocksize`, `n_blocks`, `min`, `max`, `sha256`, plus `plug_mode` / `plug_tensor` / `plug_sha256` on `keystone_int8_pin_v1`).

## Standalone Pure-C11 Verifier (`src/pin_verify.c`)

Compiled with `-std=c11 -O2 -march=x86-64-v3 -mno-avx512vnni -Wall -Wextra -Werror` (zero Python, zero `vpdp*` VNNI ops):

```bash
make all check-vnni
./build/pin_verify --pin /path/to/pin --expand --require-manifest
ORCH_MAPPED_INT8_PIN=/path/to/mapped-pin ./build/pin_verify --check-env --expand
```
