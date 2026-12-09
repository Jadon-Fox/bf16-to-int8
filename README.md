# convert pin — Universal BF16/F16 -> INT8 & Keystone Pin Factory

**Download dense BF16 (or F16). Convert once.** Pre-quantized NF4 / bitsandbytes / GPTQ / AWQ / GGUF sources are **fail-closed `HARD_BLOCK`**.

Supports all `/opt/orch/current` model architectures (`llama`, `qwen2`/`qwen3`, `phi4`, `gemma4`), single-shard `model.safetensors`, and multi-shard `model.safetensors.index.json`, propagating `config.json`, `tokenizer.json`, `tokenizer_config.json`, and `special_tokens_map.json` and emitting a deterministic SHA-256 `pin_manifest.json`.

```bash
# Default: dense BF16/F16 safetensors -> INT8 pin (bf16_to_int8_pin_v1, /opt/orch/current ABI)
python3 bf16_to_int8.py pin --src /path/to/model-bf16 --out /path/to/int8-pin --to int8

# Opt-in Keystone VRAM mapper (#8): 4-bit VRAM hole + host plug -> keystone_int8_pin_v1
python3 bf16_to_int8.py pin --src /path/to/model-bf16 --out /path/to/mapped-pin \
  --to mapped-int8 --plug nested --vram-gib 12 --profile phi4-mini

# Fit destination: dense BF16/F16 -> NF4 pin or Nested-NF8 pin
python3 bf16_to_int8.py pin --src /path/to/model-bf16 --out /path/to/nf4-pin --to nf4
python3 bf16_to_int8.py pin --src /path/to/model-bf16 --out /path/to/nested-nf8 --to nested-nf8

# VRAM budget planner without weight conversion
python3 bf16_to_int8.py map --profile llama-8b --plug nested --vram-gib 12
```

## Pure-C11 Standalone Verifier & Python Reference Verifier

Build and run the zero-Python C11 verifier (`-std=c11 -O2 -march=x86-64-v3 -mno-avx512vnni -Wall -Wextra -Werror`, `0` `vpdp*` VNNI instructions):

```bash
make all check-vnni
./build/pin_verify --pin /path/to/int8-pin --expand --require-manifest
ORCH_MAPPED_INT8_PIN=/path/to/mapped-pin ./build/pin_verify --check-env --expand

# Python reference verifier & source comparator
python3 bf16_to_int8.py verify --pin /path/to/int8-pin --expand
python3 compare_pin_vs_src.py --pin /path/to/int8-pin
```

Stdlib-only by default. When `numpy` is installed, `fast.py` runs vectorized f64 arithmetic writing **byte-identical** outputs (`BF16_TO_INT8_NO_NUMPY=1` forces the stdlib loops).

| Flag | Default | Meaning |
|------|---------|---------|
| `--to` | `int8` | `int8` (`bf16_to_int8_pin_v1`), `mapped-int8` (`keystone_int8_pin_v1`), `nf4`, or `nested-nf8` |
| `--plug` | `nested` | `mapped-int8` plug encoding: `nested` (4-bit NF8 sub-cell) or `bitplane` (12-bit exact BF16 LSBs) |
| `--dense` | `quantize` | 16/32-bit 2D linears -> dest (`copy` leaves dense) |
| `--embed` | `copy` | Token embeddings, PLE lookup tables, and `lm_head` stay BF16/F16 |
| (norms) | always copy | RMSNorm / LayerNorm / head norms / biases / `layer_scalar` / rotary never quantized |
| `--allow-requant` | off | Legacy lossy NF4->INT8 escape hatch only (never permitted for `mapped-int8` or `nested-nf8`) |
