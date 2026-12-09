# Keystone Mapped-INT8 (`keystone_int8_pin_v1`, Issue #8)

INT8 compute fidelity with 4-bit resident VRAM footprint. One hop from dense **BF16 / F16 / F32** across all `/opt/orch/current` model families (`llama`, `qwen2`/`qwen3`, `phi4`, `gemma4`).

## Mechanism

```text
VRAM:  4-bit packed hole + F32 scales + embeddings/norms + KV cache + 1-layer plug ring
Host:  remaining layer plugs (pinned host DRAM)
Mode A (L0 expand-at-load): inflate(hole, plug) -> BF16/F32 -> symmetric INT8 (B=64, zp=0, qmin=-127)
```

- `--plug nested` (default): NF4 parent cell geometry + 4-bit Gaussian sub-quantile plug (`include/nf8_cells.h`). INT8-class RMSE at 4+4 bits.
- `--plug bitplane`: 4 BF16 MSBs in VRAM hole + 12 BF16 LSBs in host `U16` plug. `inflate(hole, plug)` is **bit-exact BF16**, then quantized to symmetric INT8.

## Fail-Closed Source Contract

| Destination | From NF4 / bitsandbytes / 4-bit | From Dense BF16 / F16 / F32 |
|---|---|---|
| `mapped-int8` (`keystone_int8_pin_v1`) | **`HARD_BLOCK` always** (even with `--allow-requant`) | Supported |
| `nested-nf8` (`nested_nf8_pin_v1`) | **`HARD_BLOCK` always** | Supported |
| `int8` (`bf16_to_int8_pin_v1`, default) | **`HARD_BLOCK`** (lossy `--allow-requant` legacy opt-in; refused by product C11 verifier) | Supported |
| `nf4` (`bf16_to_nf4_pin_v1`) | Copy only | Supported |

## Opt-In Loader L0 Gate (`ORCH_MAPPED_INT8_PIN`)

- **Unset (`ORCH_MAPPED_INT8_PIN` empty/absent):** default path unchanged (`active: false`, `mode: "default_unchanged"`, exit `0`).
- **Set (`ORCH_MAPPED_INT8_PIN=/abs/path/to/pin`):** fail-closed verification of `schema == "keystone_int8_pin_v1"`, `vram_map.json` (`vram_map_v1`), `pin_manifest.json` SHA-256 digests, NF4 rejection, and Mode-A inflate -> symmetric INT8.

## CLI Usage

```bash
# Convert BF16/F16 model snapshot (single-shard or multi-shard) to keystone_int8_pin_v1
python3 bf16_to_int8.py pin --src /path/to/bf16 --out ./mapped-pin \
  --to mapped-int8 --plug nested --vram-gib 12 --ctx 4096 --profile phi4-mini

# Standalone VRAM budget planner (phi4-mini | llama-8b | qwen-7b | gemma4-e2b)
python3 bf16_to_int8.py map --profile gemma4-e2b --plug nested --vram-gib 12

# Verify with pure-C11 VNNI-free inspector
make all check-vnni
./build/pin_verify --pin ./mapped-pin --expand --require-manifest
ORCH_MAPPED_INT8_PIN=./mapped-pin ./build/pin_verify --check-env --expand
```
