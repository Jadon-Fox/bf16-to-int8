/* keystone_pin.h — C11 ABI & Mode-A L0 expand primitives for bf16_to_int8_pin_v1
 * and keystone_int8_pin_v1 (Closing Jadon-Fox/bf16-to-int8#8).
 *
 * Compatible with /opt/orch/current/share/orch/include/orch_universal_ir.h and
 * orch_loader.h (qmin = -127, symmetric_per_block_zp0, zero Python on runtime path).
 */
#ifndef ORCH_KEYSTONE_PIN_H_
#define ORCH_KEYSTONE_PIN_H_

#include "nf8_cells.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PIN_SCHEMA_BF16_INT8        "bf16_to_int8_pin_v1"
#define PIN_SCHEMA_LEGACY_NF4_INT8  "nf4_to_int8_pin_v1"
#define PIN_SCHEMA_KEYSTONE_INT8    "keystone_int8_pin_v1"
#define PIN_MANIFEST_SCHEMA_V1      "pin_manifest_v1"
#define VRAM_MAP_SCHEMA_V1          "vram_map_v1"

#define DTYPE_INT8_PIN          6
#define DTYPE_KEYSTONE_INT8_PIN 8

typedef enum {
    KEYSTONE_PLUG_NESTED   = 0,
    KEYSTONE_PLUG_BITPLANE = 1
} KeystonePlugKind;

/* Semantic tensor roles aligned with OrchTensorRole in orch_universal_ir.h */
typedef enum {
    PIN_ORCH_ROLE_TOKEN_EMBED       = 0,
    PIN_ORCH_ROLE_ATTN_Q            = 10,
    PIN_ORCH_ROLE_ATTN_K            = 11,
    PIN_ORCH_ROLE_ATTN_V            = 12,
    PIN_ORCH_ROLE_ATTN_QKV          = 13,
    PIN_ORCH_ROLE_ATTN_O            = 14,
    PIN_ORCH_ROLE_ATTN_Q_NORM       = 20,
    PIN_ORCH_ROLE_ATTN_K_NORM       = 21,
    PIN_ORCH_ROLE_ATTN_V_NORM       = 22,
    PIN_ORCH_ROLE_MLP_GATE          = 30,
    PIN_ORCH_ROLE_MLP_UP            = 31,
    PIN_ORCH_ROLE_MLP_GATE_UP       = 32,
    PIN_ORCH_ROLE_MLP_DOWN          = 33,
    PIN_ORCH_ROLE_PRE_ATTN_NORM     = 40,
    PIN_ORCH_ROLE_POST_ATTN_NORM    = 41,
    PIN_ORCH_ROLE_PRE_MLP_NORM      = 42,
    PIN_ORCH_ROLE_POST_MLP_NORM     = 43,
    PIN_ORCH_ROLE_LAYER_EMBED       = 50,
    PIN_ORCH_ROLE_LAYER_INJECT_GATE = 51,
    PIN_ORCH_ROLE_LAYER_INJECT_PROJ = 52,
    PIN_ORCH_ROLE_LAYER_INJECT_NORM = 53,
    PIN_ORCH_ROLE_LAYER_EMBED_PROJ  = 54,
    PIN_ORCH_ROLE_LAYER_EMBED_NORM  = 55,
    PIN_ORCH_ROLE_LAYER_SCALAR      = 56,
    PIN_ORCH_ROLE_FINAL_NORM        = 60,
    PIN_ORCH_ROLE_LM_HEAD           = 61,
    PIN_ROLE_QUANT_COMPANION        = 100,
    PIN_ROLE_OUT_OF_SUBGRAPH        = 101,
    PIN_ROLE_LINEAR_GENERIC         = 102,
    PIN_ROLE_UNCLASSIFIED           = 103
} PinSemanticRole;

typedef struct {
    int32_t          blocksize;     /* default 64 */
    int32_t          plug_kind;     /* KeystonePlugKind */
    int32_t          out_features;
    int32_t          in_features;
    int32_t          zp;            /* 0 */
    const uint8_t   *hole;          /* packed 4-bit VRAM hole, (numel + 1) / 2 bytes */
    const void      *plug;          /* host plug: uint8_t* (nested) or uint16_t* LE (bitplane) */
    const float     *absmax;        /* nested only: F32[ceil(numel / blocksize)], NULL for bitplane */
    const float     *int8_scale;    /* F32[ceil(numel / blocksize)], > 0 and finite */
} KeystonePinLinearMeta;

/* Canonical 16-level NF4 codebook (matches nf4.py / orch nf4_codebook.h). */
static const float PIN_NF4_CODEBOOK[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f
};

static inline float keystone_bf16_bits_to_f32(uint16_t u16) {
    uint32_t u32 = ((uint32_t)u16) << 16;
    float f = 0.0f;
    memcpy(&f, &u32, sizeof(float));
    return f;
}

static inline uint8_t keystone_unpack_nibble_lo_hi(const uint8_t *packed, size_t idx) {
    uint8_t b = packed[idx >> 1];
    return (idx & 1u) == 0u ? (uint8_t)(b & 0x0Fu) : (uint8_t)((b >> 4) & 0x0Fu);
}

static inline float keystone_inflate_bitplane_elem(
    const uint8_t *hole,
    const uint8_t *plug_u16_le,
    size_t idx
) {
    uint16_t hi4 = (uint16_t)keystone_unpack_nibble_lo_hi(hole, idx);
    uint16_t lo12 = (uint16_t)((uint16_t)plug_u16_le[idx * 2u] |
                               ((uint16_t)plug_u16_le[idx * 2u + 1u] << 8));
    uint16_t bf16 = (uint16_t)((hi4 << 12) | (lo12 & 0x0FFFu));
    return keystone_bf16_bits_to_f32(bf16);
}

static inline float keystone_inflate_nested_elem(
    const uint8_t *hole,
    const uint8_t *plug,
    const float *absmax_le,
    size_t idx,
    uint32_t blocksize
) {
    uint8_t h = keystone_unpack_nibble_lo_hi(hole, idx);
    uint8_t p = keystone_unpack_nibble_lo_hi(plug, idx);
    float am = absmax_le[idx / (size_t)blocksize];
    return (float)((double)NF8_CELLS[h][p] * (double)am);
}

/* Mode-A quantize one block to symmetric INT8 [-127, 127] (zp=0, round-half-to-even). */
static inline void keystone_quantize_block_i8(
    const double *vals,
    size_t count,
    int8_t *out_q8,
    float *out_scale
) {
    double amax = 0.0;
    for (size_t i = 0; i < count; ++i) {
        double a = fabs(vals[i]);
        if (a > amax) {
            amax = a;
        }
    }
    double scale_d = (amax > 0.0) ? (amax / 127.0) : 1.0;
    *out_scale = (float)scale_d;
    for (size_t i = 0; i < count; ++i) {
        double r = rint(vals[i] / scale_d);
        if (r > 127.0) {
            r = 127.0;
        } else if (r < -127.0) {
            r = -127.0;
        }
        out_q8[i] = (int8_t)r;
    }
}

#ifdef __cplusplus
}
#endif

#endif /* ORCH_KEYSTONE_PIN_H_ */
