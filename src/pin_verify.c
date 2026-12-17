/* pin_verify.c — Standalone pure-C11 pin verifier, SHA-256 auditor & ABI inspector
 * for bf16_to_int8_pin_v1 and keystone_int8_pin_v1 (Closing Jadon-Fox/bf16-to-int8#8).
 *
 * Build:
 *   gcc -std=c11 -O2 -march=x86-64-v3 -mno-avx512vnni -Wall -Wextra -Werror \
 *       -Iinclude -o build/pin_verify src/pin_verify.c -lm
 *
 * Zero Python. Validates:
 *   - Safetensors headers, contiguous data_offsets tiling, and element alignment
 *     (single-shard model.safetensors and multi-shard model.safetensors.index.json)
 *   - bf16_to_int8_pin_v1 invariants (I8 shape, qmin=-127 / 0x80 ban, F32 scale alignment & >0)
 *   - keystone_int8_pin_v1 invariants (vram_map.json, nested/bitplane plug, _nf8_cells, Mode-A inflate)
 *   - Fail-closed HARD_BLOCK on NF4 / bitsandbytes / 4-bit requantization attempts
 *   - Semantic tensor-role & completeness checks across llama, qwen2/qwen3, phi4, gemma4
 *   - Preserves 0x07 OPEN as "OPEN" when tie_word_embeddings is undeclared in config.json
 *   - FIPS 180-4 SHA-256 verification of shards, side files, and per-tensor slices via pin_manifest.json
 */
#define _POSIX_C_SOURCE 200809L

#include "keystone_pin.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* ============================================================================
 * FIPS 180-4 SHA-256 (Pure C11, zero external crypto dependencies)
 * ============================================================================ */

typedef struct {
    uint32_t state[8];
    uint64_t bitcount;
    uint8_t  buffer[64];
    size_t   buflen;
} Sha256Ctx;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t sha_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(Sha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha_rotr(w[i - 15], 7u) ^ sha_rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        uint32_t s1 = sha_rotr(w[i - 2], 17u) ^ sha_rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->state[0];
    uint32_t b = ctx->state[1];
    uint32_t c = ctx->state[2];
    uint32_t d = ctx->state[3];
    uint32_t e = ctx->state[4];
    uint32_t f = ctx->state[5];
    uint32_t g = ctx->state[6];
    uint32_t h = ctx->state[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = sha_rotr(e, 6u) ^ sha_rotr(e, 11u) ^ sha_rotr(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = sha_rotr(a, 2u) ^ sha_rotr(a, 13u) ^ sha_rotr(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
    ctx->bitcount = 0;
    ctx->buflen = 0;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    ctx->bitcount += (uint64_t)len * 8u;
    size_t idx = 0;
    if (ctx->buflen > 0) {
        size_t take = 64u - ctx->buflen;
        if (take > len) {
            take = len;
        }
        memcpy(ctx->buffer + ctx->buflen, data, take);
        ctx->buflen += take;
        idx += take;
        if (ctx->buflen == 64u) {
            sha256_transform(ctx, ctx->buffer);
            ctx->buflen = 0;
        }
    }
    while (idx + 64u <= len) {
        sha256_transform(ctx, data + idx);
        idx += 64u;
    }
    if (idx < len) {
        ctx->buflen = len - idx;
        memcpy(ctx->buffer, data + idx, ctx->buflen);
    }
}

static void sha256_final_hex(Sha256Ctx *ctx, char out_hex[65]) {
    ctx->buffer[ctx->buflen++] = 0x80u;
    if (ctx->buflen > 56u) {
        while (ctx->buflen < 64u) {
            ctx->buffer[ctx->buflen++] = 0u;
        }
        sha256_transform(ctx, ctx->buffer);
        ctx->buflen = 0;
    }
    while (ctx->buflen < 56u) {
        ctx->buffer[ctx->buflen++] = 0u;
    }
    for (int i = 0; i < 8; ++i) {
        ctx->buffer[56 + i] = (uint8_t)(ctx->bitcount >> ((7 - i) * 8));
    }
    sha256_transform(ctx, ctx->buffer);

    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < 8; ++i) {
        uint32_t v = ctx->state[i];
        out_hex[i * 8 + 0] = HEX[(v >> 28) & 0xFu];
        out_hex[i * 8 + 1] = HEX[(v >> 24) & 0xFu];
        out_hex[i * 8 + 2] = HEX[(v >> 20) & 0xFu];
        out_hex[i * 8 + 3] = HEX[(v >> 16) & 0xFu];
        out_hex[i * 8 + 4] = HEX[(v >> 12) & 0xFu];
        out_hex[i * 8 + 5] = HEX[(v >> 8) & 0xFu];
        out_hex[i * 8 + 6] = HEX[(v >> 4) & 0xFu];
        out_hex[i * 8 + 7] = HEX[v & 0xFu];
    }
    out_hex[64] = '\0';
}

static int sha256_file_range(
    const char *path,
    uint64_t offset,
    uint64_t nbytes,
    char out_hex[65]
) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        return -1;
    }
    if (fseek(fp, (long)offset, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    Sha256Ctx ctx;
    sha256_init(&ctx);
    uint8_t buf[65536];
    uint64_t rem = nbytes;
    while (rem > 0) {
        size_t want = (rem > sizeof(buf)) ? sizeof(buf) : (size_t)rem;
        size_t got = fread(buf, 1u, want, fp);
        if (got != want) {
            fclose(fp);
            return -1;
        }
        sha256_update(&ctx, buf, got);
        rem -= (uint64_t)got;
    }
    fclose(fp);
    sha256_final_hex(&ctx, out_hex);
    return 0;
}

static int sha256_whole_file(const char *path, uint64_t *out_size, char out_hex[65]) {
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        return -1;
    }
    uint64_t sz = (uint64_t)st.st_size;
    if (out_size) {
        *out_size = sz;
    }
    return sha256_file_range(path, 0u, sz, out_hex);
}

/* ============================================================================
 * Error Accumulator & String Utilities
 * ============================================================================ */

typedef struct {
    char   **items;
    size_t   count;
    size_t   cap;
} ErrList;

static void pv_copy_str(char *dst, size_t cap, const char *src) {
    if (cap == 0) {
        return;
    }
    size_t n = strlen(src);
    if (n >= cap) {
        n = cap - 1u;
    }
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static char *pv_strdup(const char *s) {
    size_t n = strlen(s);
    char *p = (char *)malloc(n + 1u);
    if (p) {
        memcpy(p, s, n + 1u);
    }
    return p;
}

static void err_add(ErrList *e, const char *msg) {
    if (e->count == e->cap) {
        size_t ncap = e->cap ? e->cap * 2u : 16u;
        char **ni = (char **)realloc(e->items, ncap * sizeof(char *));
        if (!ni) {
            return;
        }
        e->items = ni;
        e->cap = ncap;
    }
    e->items[e->count++] = pv_strdup(msg);
}

static void err_free(ErrList *e) {
    for (size_t i = 0; i < e->count; ++i) {
        free(e->items[i]);
    }
    free(e->items);
    e->items = NULL;
    e->count = 0;
    e->cap = 0;
}

static bool str_ends_with(const char *s, const char *suf) {
    size_t ls = strlen(s);
    size_t lf = strlen(suf);
    return ls >= lf && memcmp(s + (ls - lf), suf, lf) == 0;
}

static bool str_starts_with(const char *s, const char *pre) {
    size_t lp = strlen(pre);
    return strncmp(s, pre, lp) == 0;
}

static void str_to_lower_buf(char *dst, size_t cap, const char *src) {
    if (cap == 0) {
        return;
    }
    size_t i = 0;
    for (; src[i] != '\0' && i + 1u < cap; ++i) {
        dst[i] = (char)tolower((unsigned char)src[i]);
    }
    dst[i] = '\0';
}

static void json_print_escaped(FILE *out, const char *s) {
    fputc('"', out);
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        switch (*p) {
            case '"':  fputs("\\\"", out); break;
            case '\\': fputs("\\\\", out); break;
            case '\b': fputs("\\b", out); break;
            case '\f': fputs("\\f", out); break;
            case '\n': fputs("\\n", out); break;
            case '\r': fputs("\\r", out); break;
            case '\t': fputs("\\t", out); break;
            default:
                if (*p < 0x20u) {
                    fprintf(out, "\\u%04x", (unsigned)*p);
                } else {
                    fputc((int)*p, out);
                }
                break;
        }
    }
    fputc('"', out);
}

/* ============================================================================
 * Minimal Recursive-Descent JSON Parser (Pure C11, arbitrary object size)
 * ============================================================================ */

typedef enum {
    J_NULL   = 0,
    J_BOOL   = 1,
    J_INT    = 2,
    J_FLOAT  = 3,
    J_STRING = 4,
    J_ARRAY  = 5,
    J_OBJECT = 6
} JType;

typedef struct JNode JNode;
struct JNode {
    JType   type;
    char   *key;
    int     bval;
    int64_t ival;
    double  fval;
    char   *sval;
    JNode **items;
    size_t  n_items;
    size_t  cap_items;
};

typedef struct {
    const char *src;
    size_t      len;
    size_t      pos;
    int         depth;
    bool        has_empty_key;
    char        err[256];
} JParser;

static JNode *jnode_new(JType t) {
    JNode *n = (JNode *)calloc(1u, sizeof(JNode));
    if (n) {
        n->type = t;
    }
    return n;
}

static void jnode_free(JNode *n) {
    if (!n) {
        return;
    }
    free(n->key);
    free(n->sval);
    for (size_t i = 0; i < n->n_items; ++i) {
        jnode_free(n->items[i]);
    }
    free(n->items);
    free(n);
}

static bool jnode_push(JNode *parent, JNode *child) {
    if (parent->n_items == parent->cap_items) {
        size_t ncap = parent->cap_items ? parent->cap_items * 2u : 8u;
        JNode **ni = (JNode **)realloc(parent->items, ncap * sizeof(JNode *));
        if (!ni) {
            return false;
        }
        parent->items = ni;
        parent->cap_items = ncap;
    }
    parent->items[parent->n_items++] = child;
    return true;
}

static void jp_skip_ws(JParser *p) {
    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->src[p->pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            p->pos++;
        } else {
            break;
        }
    }
}

static int jp_hex4(const char *s, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned char c = (unsigned char)s[i];
        v <<= 4u;
        if (c >= '0' && c <= '9') {
            v |= (uint32_t)(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            v |= (uint32_t)(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            v |= (uint32_t)(c - 'A' + 10);
        } else {
            return -1;
        }
    }
    *out = v;
    return 0;
}

static char *jp_parse_string(JParser *p) {
    if (p->pos >= p->len || p->src[p->pos] != '"') {
        snprintf(p->err, sizeof(p->err), "expected '\"' at byte %zu", p->pos);
        return NULL;
    }
    p->pos++;
    size_t cap = 32u;
    size_t len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) {
        return NULL;
    }
    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->src[p->pos++];
        if (c == '"') {
            buf[len] = '\0';
            return buf;
        }
        if (c < 0x20u) {
            snprintf(p->err, sizeof(p->err), "control char in JSON string at byte %zu", p->pos);
            free(buf);
            return NULL;
        }
        if (len + 8u >= cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) {
                free(buf);
                return NULL;
            }
            buf = nb;
        }
        if (c != '\\') {
            buf[len++] = (char)c;
            continue;
        }
        if (p->pos >= p->len) {
            snprintf(p->err, sizeof(p->err), "unterminated escape at byte %zu", p->pos);
            free(buf);
            return NULL;
        }
        unsigned char esc = (unsigned char)p->src[p->pos++];
        switch (esc) {
            case '"':  buf[len++] = '"'; break;
            case '\\': buf[len++] = '\\'; break;
            case '/':  buf[len++] = '/'; break;
            case 'b':  buf[len++] = '\b'; break;
            case 'f':  buf[len++] = '\f'; break;
            case 'n':  buf[len++] = '\n'; break;
            case 'r':  buf[len++] = '\r'; break;
            case 't':  buf[len++] = '\t'; break;
            case 'u': {
                if (p->pos + 4u > p->len) {
                    snprintf(p->err, sizeof(p->err), "short \\u escape at byte %zu", p->pos);
                    free(buf);
                    return NULL;
                }
                uint32_t cp = 0;
                if (jp_hex4(p->src + p->pos, &cp) != 0) {
                    snprintf(p->err, sizeof(p->err), "invalid \\u hex at byte %zu", p->pos);
                    free(buf);
                    return NULL;
                }
                p->pos += 4u;
                if (cp >= 0xD800u && cp <= 0xDBFFu && p->pos + 6u <= p->len &&
                    p->src[p->pos] == '\\' && p->src[p->pos + 1u] == 'u') {
                    uint32_t lo = 0;
                    if (jp_hex4(p->src + p->pos + 2u, &lo) == 0 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        p->pos += 6u;
                        cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
                    }
                }
                if (cp <= 0x7Fu) {
                    buf[len++] = (char)cp;
                } else if (cp <= 0x7FFu) {
                    buf[len++] = (char)(0xC0u | (cp >> 6u));
                    buf[len++] = (char)(0x80u | (cp & 0x3Fu));
                } else if (cp <= 0xFFFFu) {
                    buf[len++] = (char)(0xE0u | (cp >> 12u));
                    buf[len++] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
                    buf[len++] = (char)(0x80u | (cp & 0x3Fu));
                } else {
                    buf[len++] = (char)(0xF0u | (cp >> 18u));
                    buf[len++] = (char)(0x80u | ((cp >> 12u) & 0x3Fu));
                    buf[len++] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
                    buf[len++] = (char)(0x80u | (cp & 0x3Fu));
                }
                break;
            }
            default:
                snprintf(p->err, sizeof(p->err), "invalid escape \\%c at byte %zu", esc, p->pos);
                free(buf);
                return NULL;
        }
    }
    snprintf(p->err, sizeof(p->err), "unterminated string");
    free(buf);
    return NULL;
}

static JNode *jp_parse_value(JParser *p);

static JNode *jp_parse_number(JParser *p) {
    size_t start = p->pos;
    if (p->pos < p->len && p->src[p->pos] == '-') {
        p->pos++;
    }
    if (p->pos >= p->len || !isdigit((unsigned char)p->src[p->pos])) {
        snprintf(p->err, sizeof(p->err), "invalid number at byte %zu", start);
        return NULL;
    }
    if (p->src[p->pos] == '0') {
        p->pos++;
    } else {
        while (p->pos < p->len && isdigit((unsigned char)p->src[p->pos])) {
            p->pos++;
        }
    }
    bool is_float = false;
    if (p->pos < p->len && p->src[p->pos] == '.') {
        is_float = true;
        p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->src[p->pos])) {
            snprintf(p->err, sizeof(p->err), "invalid fraction at byte %zu", start);
            return NULL;
        }
        while (p->pos < p->len && isdigit((unsigned char)p->src[p->pos])) {
            p->pos++;
        }
    }
    if (p->pos < p->len && (p->src[p->pos] == 'e' || p->src[p->pos] == 'E')) {
        is_float = true;
        p->pos++;
        if (p->pos < p->len && (p->src[p->pos] == '+' || p->src[p->pos] == '-')) {
            p->pos++;
        }
        if (p->pos >= p->len || !isdigit((unsigned char)p->src[p->pos])) {
            snprintf(p->err, sizeof(p->err), "invalid exponent at byte %zu", start);
            return NULL;
        }
        while (p->pos < p->len && isdigit((unsigned char)p->src[p->pos])) {
            p->pos++;
        }
    }
    size_t nlen = p->pos - start;
    char tmp[128];
    if (nlen >= sizeof(tmp)) {
        snprintf(p->err, sizeof(p->err), "number literal too long at byte %zu", start);
        return NULL;
    }
    memcpy(tmp, p->src + start, nlen);
    tmp[nlen] = '\0';

    if (!is_float) {
        errno = 0;
        char *endp = NULL;
        long long iv = strtoll(tmp, &endp, 10);
        if (errno == 0 && endp && *endp == '\0') {
            JNode *n = jnode_new(J_INT);
            if (!n) {
                return NULL;
            }
            n->ival = (int64_t)iv;
            n->fval = (double)iv;
            return n;
        }
    }
    errno = 0;
    char *endp = NULL;
    double fv = strtod(tmp, &endp);
    if (errno != 0 || !endp || *endp != '\0' || !isfinite(fv)) {
        snprintf(p->err, sizeof(p->err), "non-finite or invalid float at byte %zu", start);
        return NULL;
    }
    JNode *n = jnode_new(J_FLOAT);
    if (!n) {
        return NULL;
    }
    n->fval = fv;
    return n;
}

static JNode *jp_parse_array(JParser *p) {
    p->pos++; /* '[' */
    JNode *arr = jnode_new(J_ARRAY);
    if (!arr) {
        return NULL;
    }
    jp_skip_ws(p);
    if (p->pos < p->len && p->src[p->pos] == ']') {
        p->pos++;
        return arr;
    }
    while (p->pos < p->len) {
        JNode *item = jp_parse_value(p);
        if (!item || !jnode_push(arr, item)) {
            jnode_free(item);
            jnode_free(arr);
            return NULL;
        }
        jp_skip_ws(p);
        if (p->pos < p->len && p->src[p->pos] == ',') {
            p->pos++;
            jp_skip_ws(p);
            continue;
        }
        if (p->pos < p->len && p->src[p->pos] == ']') {
            p->pos++;
            return arr;
        }
        snprintf(p->err, sizeof(p->err), "expected ',' or ']' at byte %zu", p->pos);
        jnode_free(arr);
        return NULL;
    }
    snprintf(p->err, sizeof(p->err), "unterminated array");
    jnode_free(arr);
    return NULL;
}

static JNode *jp_parse_object(JParser *p) {
    p->pos++; /* '{' */
    JNode *obj = jnode_new(J_OBJECT);
    if (!obj) {
        return NULL;
    }
    jp_skip_ws(p);
    if (p->pos < p->len && p->src[p->pos] == '}') {
        p->pos++;
        return obj;
    }
    while (p->pos < p->len) {
        jp_skip_ws(p);
        char *key = jp_parse_string(p);
        if (!key) {
            jnode_free(obj);
            return NULL;
        }
        if (key[0] == '\0') {
            p->has_empty_key = true;
        }
        jp_skip_ws(p);
        if (p->pos >= p->len || p->src[p->pos] != ':') {
            snprintf(p->err, sizeof(p->err), "expected ':' at byte %zu", p->pos);
            free(key);
            jnode_free(obj);
            return NULL;
        }
        p->pos++;
        JNode *val = jp_parse_value(p);
        if (!val) {
            free(key);
            jnode_free(obj);
            return NULL;
        }
        val->key = key;
        if (!jnode_push(obj, val)) {
            jnode_free(val);
            jnode_free(obj);
            return NULL;
        }
        jp_skip_ws(p);
        if (p->pos < p->len && p->src[p->pos] == ',') {
            p->pos++;
            continue;
        }
        if (p->pos < p->len && p->src[p->pos] == '}') {
            p->pos++;
            return obj;
        }
        snprintf(p->err, sizeof(p->err), "expected ',' or '}' at byte %zu", p->pos);
        jnode_free(obj);
        return NULL;
    }
    snprintf(p->err, sizeof(p->err), "unterminated object");
    jnode_free(obj);
    return NULL;
}

static JNode *jp_parse_value(JParser *p) {
    if (p->depth > 64) {
        snprintf(p->err, sizeof(p->err), "JSON nesting exceeds max depth 64");
        return NULL;
    }
    jp_skip_ws(p);
    if (p->pos >= p->len) {
        snprintf(p->err, sizeof(p->err), "unexpected end of JSON");
        return NULL;
    }
    char c = p->src[p->pos];
    p->depth++;
    JNode *res = NULL;
    if (c == '{') {
        res = jp_parse_object(p);
    } else if (c == '[') {
        res = jp_parse_array(p);
    } else if (c == '"') {
        char *s = jp_parse_string(p);
        if (s) {
            res = jnode_new(J_STRING);
            if (res) {
                res->sval = s;
            } else {
                free(s);
            }
        }
    } else if (c == 't' && p->pos + 4u <= p->len && memcmp(p->src + p->pos, "true", 4u) == 0) {
        p->pos += 4u;
        res = jnode_new(J_BOOL);
        if (res) {
            res->bval = 1;
        }
    } else if (c == 'f' && p->pos + 5u <= p->len && memcmp(p->src + p->pos, "false", 5u) == 0) {
        p->pos += 5u;
        res = jnode_new(J_BOOL);
        if (res) {
            res->bval = 0;
        }
    } else if (c == 'n' && p->pos + 4u <= p->len && memcmp(p->src + p->pos, "null", 4u) == 0) {
        p->pos += 4u;
        res = jnode_new(J_NULL);
    } else if (c == '-' || isdigit((unsigned char)c)) {
        res = jp_parse_number(p);
    } else {
        snprintf(p->err, sizeof(p->err), "unexpected token '%c' at byte %zu", c, p->pos);
    }
    p->depth--;
    return res;
}

static JNode *json_parse_buf(
    const char *buf,
    size_t len,
    bool *out_has_empty_key,
    char *errbuf,
    size_t errcap
) {
    JParser p;
    memset(&p, 0, sizeof(p));
    p.src = buf;
    p.len = len;
    JNode *root = jp_parse_value(&p);
    if (!root) {
        pv_copy_str(errbuf, errcap, p.err[0] ? p.err : "JSON parse failed");
        return NULL;
    }
    jp_skip_ws(&p);
    if (p.pos != p.len) {
        snprintf(errbuf, errcap, "trailing data at byte %zu", p.pos);
        jnode_free(root);
        return NULL;
    }
    if (out_has_empty_key) {
        *out_has_empty_key = p.has_empty_key;
    }
    return root;
}

static JNode *json_parse_file(
    const char *path,
    bool *out_has_empty_key,
    char *errbuf,
    size_t errcap
) {
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 || st.st_size > 64 * 1024 * 1024) {
        snprintf(errbuf, errcap, "cannot read regular JSON file %s", path);
        return NULL;
    }
    size_t len = (size_t)st.st_size;
    char *buf = (char *)malloc(len + 1u);
    if (!buf) {
        pv_copy_str(errbuf, errcap, "out of memory reading JSON");
        return NULL;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        free(buf);
        snprintf(errbuf, errcap, "fopen failed on %s", path);
        return NULL;
    }
    size_t got = fread(buf, 1u, len, fp);
    fclose(fp);
    if (got != len) {
        free(buf);
        snprintf(errbuf, errcap, "short read on %s", path);
        return NULL;
    }
    buf[len] = '\0';
    JNode *root = json_parse_buf(buf, len, out_has_empty_key, errbuf, errcap);
    free(buf);
    return root;
}

static const JNode *jobj_get(const JNode *obj, const char *key) {
    if (!obj || obj->type != J_OBJECT) {
        return NULL;
    }
    for (size_t i = 0; i < obj->n_items; ++i) {
        const JNode *ch = obj->items[i];
        if (ch->key && strcmp(ch->key, key) == 0) {
            return ch;
        }
    }
    return NULL;
}

static const char *jstr(const JNode *n, const char *dflt) {
    return (n && n->type == J_STRING && n->sval) ? n->sval : dflt;
}

static int64_t jint(const JNode *n, int64_t dflt) {
    return (n && n->type == J_INT) ? n->ival : dflt;
}

static int jbool(const JNode *n, int dflt) {
    return (n && n->type == J_BOOL) ? n->bval : dflt;
}

/* ============================================================================
 * Safetensors Catalog & Header Layout Verification
 * ============================================================================ */

#define PV_MAX_NDIM   8
#define PV_MAX_SHARDS 256
#define PV_MAX_PATH   2048

typedef struct {
    char     name[256];
    char     dtype[16];
    uint32_t elem_width;
    uint32_t ndim;
    uint64_t shape[PV_MAX_NDIM];
    uint64_t numel;
    uint64_t begin;
    uint64_t end;
    uint32_t shard_idx;
} TensorEntry;

typedef struct {
    char     file[256];
    char     full_path[PV_MAX_PATH];
    uint64_t file_bytes;
    uint64_t header_len;
    uint64_t data_start;
} ShardEntry;

typedef struct {
    ShardEntry  shards[PV_MAX_SHARDS];
    uint32_t    n_shards;
    TensorEntry *tensors;
    size_t      n_tensors;
    size_t      cap_tensors;
} PinCatalog;

static uint32_t dtype_elem_width(const char *dt) {
    if (strcmp(dt, "BOOL") == 0 || strcmp(dt, "U8") == 0 || strcmp(dt, "I8") == 0 ||
        strcmp(dt, "F8_E5M2") == 0 || strcmp(dt, "F8_E4M3") == 0) {
        return 1u;
    }
    if (strcmp(dt, "I16") == 0 || strcmp(dt, "U16") == 0 ||
        strcmp(dt, "F16") == 0 || strcmp(dt, "BF16") == 0) {
        return 2u;
    }
    if (strcmp(dt, "I32") == 0 || strcmp(dt, "U32") == 0 || strcmp(dt, "F32") == 0) {
        return 4u;
    }
    if (strcmp(dt, "F64") == 0 || strcmp(dt, "I64") == 0 || strcmp(dt, "U64") == 0) {
        return 8u;
    }
    return 0u;
}

static void catalog_free(PinCatalog *cat) {
    free(cat->tensors);
    cat->tensors = NULL;
    cat->n_tensors = 0;
    cat->cap_tensors = 0;
}

static const TensorEntry *catalog_find(const PinCatalog *cat, const char *name) {
    for (size_t i = 0; i < cat->n_tensors; ++i) {
        if (strcmp(cat->tensors[i].name, name) == 0) {
            return &cat->tensors[i];
        }
    }
    return NULL;
}

static uint8_t *catalog_read_tensor(const PinCatalog *cat, const TensorEntry *t) {
    uint64_t nb = t->end - t->begin;
    uint8_t *buf = (uint8_t *)malloc((size_t)(nb ? nb : 1u));
    if (!buf) {
        return NULL;
    }
    if (nb == 0u) {
        return buf;
    }
    const ShardEntry *sh = &cat->shards[t->shard_idx];
    FILE *fp = fopen(sh->full_path, "rb");
    if (!fp) {
        free(buf);
        return NULL;
    }
    if (fseek(fp, (long)(sh->data_start + t->begin), SEEK_SET) != 0) {
        fclose(fp);
        free(buf);
        return NULL;
    }
    size_t got = fread(buf, 1u, (size_t)nb, fp);
    fclose(fp);
    if (got != (size_t)nb) {
        free(buf);
        return NULL;
    }
    return buf;
}

typedef struct {
    uint64_t    begin;
    uint64_t    end;
    const char *name;
    uint32_t    width;
} SpanRef;

static int cmp_span(const void *a, const void *b) {
    const SpanRef *sa = (const SpanRef *)a;
    const SpanRef *sb = (const SpanRef *)b;
    if (sa->begin < sb->begin) {
        return -1;
    }
    if (sa->begin > sb->begin) {
        return 1;
    }
    if (sa->end < sb->end) {
        return -1;
    }
    if (sa->end > sb->end) {
        return 1;
    }
    return 0;
}

static bool load_shard_safetensors(
    PinCatalog *cat,
    uint32_t shard_idx,
    ErrList *errs
) {
    ShardEntry *sh = &cat->shards[shard_idx];
    struct stat st;
    char msg[512];
    if (stat(sh->full_path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8) {
        snprintf(msg, sizeof(msg), "%s: unreadable or short safetensors header", sh->file);
        err_add(errs, msg);
        return false;
    }
    sh->file_bytes = (uint64_t)st.st_size;
    FILE *fp = fopen(sh->full_path, "rb");
    if (!fp) {
        snprintf(msg, sizeof(msg), "%s: fopen failed", sh->file);
        err_add(errs, msg);
        return false;
    }
    uint8_t hlen_le[8];
    if (fread(hlen_le, 1u, 8u, fp) != 8u) {
        fclose(fp);
        snprintf(msg, sizeof(msg), "%s: short 8-byte header prefix", sh->file);
        err_add(errs, msg);
        return false;
    }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; ++i) {
        hlen |= ((uint64_t)hlen_le[i]) << (i * 8);
    }
    if (hlen == 0u || hlen > 100000000ULL || 8ULL + hlen > sh->file_bytes) {
        fclose(fp);
        snprintf(msg, sizeof(msg), "%s: unreadable safetensors header (header_len=%" PRIu64 ")", sh->file, hlen);
        err_add(errs, msg);
        return false;
    }
    sh->header_len = hlen;
    sh->data_start = 8ULL + hlen;

    char *hbuf = (char *)malloc((size_t)hlen + 1u);
    if (!hbuf) {
        fclose(fp);
        err_add(errs, "out of memory reading safetensors header");
        return false;
    }
    if (fread(hbuf, 1u, (size_t)hlen, fp) != (size_t)hlen) {
        free(hbuf);
        fclose(fp);
        snprintf(msg, sizeof(msg), "%s: short header read", sh->file);
        err_add(errs, msg);
        return false;
    }
    fclose(fp);
    hbuf[hlen] = '\0';

    bool empty_key = false;
    char jerr[256] = {0};
    JNode *hroot = json_parse_buf(hbuf, (size_t)hlen, &empty_key, jerr, sizeof(jerr));
    free(hbuf);
    if (!hroot || hroot->type != J_OBJECT) {
        jnode_free(hroot);
        snprintf(msg, sizeof(msg), "%s: unreadable safetensors header (%s)", sh->file, jerr[0] ? jerr : "not object");
        err_add(errs, msg);
        return false;
    }
    if (empty_key) {
        jnode_free(hroot);
        snprintf(msg, sizeof(msg), "%s: header contains forbidden empty key \"\"", sh->file);
        err_add(errs, msg);
        return false;
    }

    size_t shard_tensor_start = cat->n_tensors;
    for (size_t i = 0; i < hroot->n_items; ++i) {
        const JNode *entry = hroot->items[i];
        if (!entry->key || strcmp(entry->key, "__metadata__") == 0) {
            continue;
        }
        if (strlen(entry->key) >= 256u) {
            snprintf(msg, sizeof(msg), "%s: tensor name exceeds 255 bytes", sh->file);
            err_add(errs, msg);
            jnode_free(hroot);
            return false;
        }
        if (catalog_find(cat, entry->key) != NULL) {
            snprintf(msg, sizeof(msg), "duplicate tensor name across shards: %s", entry->key);
            err_add(errs, msg);
            jnode_free(hroot);
            return false;
        }
        const JNode *ndt = jobj_get(entry, "dtype");
        const JNode *nsh = jobj_get(entry, "shape");
        const JNode *noff = jobj_get(entry, "data_offsets");
        if (!ndt || ndt->type != J_STRING || !nsh || nsh->type != J_ARRAY ||
            !noff || noff->type != J_ARRAY || noff->n_items != 2u) {
            snprintf(msg, sizeof(msg), "%s: malformed tensor descriptor for %s", sh->file, entry->key);
            err_add(errs, msg);
            jnode_free(hroot);
            return false;
        }
        if (nsh->n_items > PV_MAX_NDIM) {
            snprintf(msg, sizeof(msg), "%s: ndim %zu > %d", entry->key, nsh->n_items, PV_MAX_NDIM);
            err_add(errs, msg);
            jnode_free(hroot);
            return false;
        }
        int64_t b0 = jint(noff->items[0], -1);
        int64_t b1 = jint(noff->items[1], -1);
        if (b0 < 0 || b1 < b0) {
            snprintf(msg, sizeof(msg), "%s: invalid data_offsets [%" PRId64 ", %" PRId64 "]", entry->key, b0, b1);
            err_add(errs, msg);
            jnode_free(hroot);
            return false;
        }

        TensorEntry te;
        memset(&te, 0, sizeof(te));
        pv_copy_str(te.name, sizeof(te.name), entry->key);
        pv_copy_str(te.dtype, sizeof(te.dtype), ndt->sval);
        te.elem_width = dtype_elem_width(te.dtype);
        te.ndim = (uint32_t)nsh->n_items;
        te.numel = 1u;
        for (size_t d = 0; d < nsh->n_items; ++d) {
            int64_t dv = jint(nsh->items[d], -1);
            if (dv < 0) {
                snprintf(msg, sizeof(msg), "%s: negative dimension", entry->key);
                err_add(errs, msg);
                jnode_free(hroot);
                return false;
            }
            uint64_t ud = (uint64_t)dv;
            te.shape[d] = ud;
            if (ud > 0u && te.numel > UINT64_MAX / ud) {
                snprintf(msg, sizeof(msg), "%s: shape numel overflow", entry->key);
                err_add(errs, msg);
                jnode_free(hroot);
                return false;
            }
            te.numel *= ud;
        }
        te.begin = (uint64_t)b0;
        te.end = (uint64_t)b1;
        te.shard_idx = shard_idx;

        if (te.elem_width == 0u) {
            snprintf(msg, sizeof(msg), "%s: unknown dtype %s", te.name, te.dtype);
            err_add(errs, msg);
        } else {
            if (te.numel > UINT64_MAX / (uint64_t)te.elem_width ||
                te.numel * (uint64_t)te.elem_width != (te.end - te.begin)) {
                snprintf(
                    msg,
                    sizeof(msg),
                    "%s: %" PRIu64 "B does not match %s shape numel=%" PRIu64,
                    te.name,
                    te.end - te.begin,
                    te.dtype,
                    te.numel
                );
                err_add(errs, msg);
            }
        }

        if (cat->n_tensors == cat->cap_tensors) {
            size_t ncap = cat->cap_tensors ? cat->cap_tensors * 2u : 64u;
            TensorEntry *nt = (TensorEntry *)realloc(cat->tensors, ncap * sizeof(TensorEntry));
            if (!nt) {
                jnode_free(hroot);
                err_add(errs, "out of memory growing tensor catalog");
                return false;
            }
            cat->tensors = nt;
            cat->cap_tensors = ncap;
        }
        cat->tensors[cat->n_tensors++] = te;
    }
    jnode_free(hroot);

    /* Contiguous layout & alignment verification across this shard */
    size_t shard_n = cat->n_tensors - shard_tensor_start;
    uint64_t data_len = sh->file_bytes - sh->data_start;
    SpanRef *spans = (SpanRef *)calloc(shard_n ? shard_n : 1u, sizeof(SpanRef));
    if (!spans) {
        err_add(errs, "out of memory checking shard layout");
        return false;
    }
    for (size_t i = 0; i < shard_n; ++i) {
        const TensorEntry *te = &cat->tensors[shard_tensor_start + i];
        spans[i].begin = te->begin;
        spans[i].end = te->end;
        spans[i].name = te->name;
        spans[i].width = te->elem_width;
    }
    qsort(spans, shard_n, sizeof(SpanRef), cmp_span);

    uint64_t pos = 0u;
    for (size_t i = 0; i < shard_n; ++i) {
        if (spans[i].begin != pos) {
            snprintf(
                msg,
                sizeof(msg),
                "%s: data_offsets [%" PRIu64 ", %" PRIu64 "] do not follow previous end %" PRIu64,
                spans[i].name,
                spans[i].begin,
                spans[i].end,
                pos
            );
            err_add(errs, msg);
            free(spans);
            return false;
        }
        if (spans[i].width > 1u && ((sh->data_start + spans[i].begin) % (uint64_t)spans[i].width) != 0u) {
            snprintf(
                msg,
                sizeof(msg),
                "%s: file offset %" PRIu64 " is not %u-byte aligned",
                spans[i].name,
                sh->data_start + spans[i].begin,
                spans[i].width
            );
            err_add(errs, msg);
        }
        pos = spans[i].end;
    }
    free(spans);

    if (pos != data_len) {
        snprintf(
            msg,
            sizeof(msg),
            "%s: data section is %" PRIu64 "B but offsets end at %" PRIu64 "B%s",
            sh->file,
            data_len,
            pos,
            (data_len < pos) ? " (truncated?)" : ""
        );
        err_add(errs, msg);
        return false;
    }
    return true;
}

static bool load_pin_catalog(const char *pin_dir, PinCatalog *cat, ErrList *errs) {
    char idx_path[PV_MAX_PATH];
    char mf_path[PV_MAX_PATH];
    snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", pin_dir);
    snprintf(mf_path, sizeof(mf_path), "%s/model.safetensors", pin_dir);

    struct stat st;
    if (stat(idx_path, &st) == 0 && S_ISREG(st.st_mode)) {
        bool empty_key = false;
        char jerr[256] = {0};
        JNode *idx = json_parse_file(idx_path, &empty_key, jerr, sizeof(jerr));
        if (!idx || idx->type != J_OBJECT) {
            jnode_free(idx);
            char msg[512];
            snprintf(msg, sizeof(msg), "model.safetensors.index.json: %s", jerr[0] ? jerr : "not object");
            err_add(errs, msg);
            return false;
        }
        if (empty_key) {
            jnode_free(idx);
            err_add(errs, "model.safetensors.index.json: contains forbidden empty key \"\"");
            return false;
        }
        const JNode *wmap = jobj_get(idx, "weight_map");
        if (!wmap || wmap->type != J_OBJECT || wmap->n_items == 0u) {
            jnode_free(idx);
            err_add(errs, "model.safetensors.index.json: empty or invalid weight_map");
            return false;
        }
        for (size_t i = 0; i < wmap->n_items; ++i) {
            const char *sfile = jstr(wmap->items[i], "");
            if (!sfile[0] || strchr(sfile, '/') || strchr(sfile, '\\') || strstr(sfile, "..")) {
                char msg[512];
                snprintf(msg, sizeof(msg), "HARD_BLOCK: index shard path must be bare filename: %s", sfile);
                err_add(errs, msg);
                jnode_free(idx);
                return false;
            }
            bool seen = false;
            for (uint32_t k = 0; k < cat->n_shards; ++k) {
                if (strcmp(cat->shards[k].file, sfile) == 0) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                if (cat->n_shards >= PV_MAX_SHARDS) {
                    err_add(errs, "exceeded max shards (256)");
                    jnode_free(idx);
                    return false;
                }
                ShardEntry *se = &cat->shards[cat->n_shards++];
                pv_copy_str(se->file, sizeof(se->file), sfile);
                snprintf(se->full_path, sizeof(se->full_path), "%s/%s", pin_dir, sfile);
            }
        }
        for (uint32_t k = 0; k < cat->n_shards; ++k) {
            if (!load_shard_safetensors(cat, k, errs)) {
                jnode_free(idx);
                return false;
            }
        }
        for (size_t i = 0; i < wmap->n_items; ++i) {
            const char *tname = wmap->items[i]->key;
            const char *sfile = jstr(wmap->items[i], "");
            const TensorEntry *te = catalog_find(cat, tname);
            if (!te) {
                char msg[512];
                snprintf(msg, sizeof(msg), "weight_map tensor missing from shards: %s", tname);
                err_add(errs, msg);
            } else if (strcmp(cat->shards[te->shard_idx].file, sfile) != 0) {
                char msg[512];
                snprintf(msg, sizeof(msg), "weight_map shard mismatch for %s", tname);
                err_add(errs, msg);
            }
        }
        jnode_free(idx);
        return errs->count == 0u;
    }

    if (stat(mf_path, &st) != 0 || !S_ISREG(st.st_mode)) {
        char msg[PV_MAX_PATH + 64];
        snprintf(msg, sizeof(msg), "missing %s", mf_path);
        err_add(errs, msg);
        return false;
    }
    cat->n_shards = 1u;
    pv_copy_str(cat->shards[0].file, sizeof(cat->shards[0].file), "model.safetensors");
    pv_copy_str(cat->shards[0].full_path, sizeof(cat->shards[0].full_path), mf_path);
    return load_shard_safetensors(cat, 0u, errs);
}

/* ============================================================================
 * Architecture & Semantic Role Resolution (llama, qwen2/qwen3, phi4, gemma4)
 * ============================================================================ */

typedef struct {
    char     architecture[32];
    char     orch_adapter[32];
    char     model_type[64];
    char     text_model_type[64];
    int      tie_state;        /* 1 = true, 0 = false, -1 = 0x07 OPEN */
    int64_t  num_layers;
    int64_t  hidden_size;
    int64_t  vocab_size;
    int64_t  ple_dim;
    int64_t  num_kv_shared_layers;
    bool     has_four_norm;
    bool     has_config;
} ArchInfo;

static const char *tie_state_json_literal(int tie_state) {
    if (tie_state == 1) {
        return "true";
    }
    if (tie_state == 0) {
        return "false";
    }
    return "\"OPEN\"";
}

static bool is_forbidden_4bit_method(const char *m) {
    static const char *BAD[] = {
        "bitsandbytes", "nf4", "fp4", "bnb", "bf16_to_nf4_pin", "nf4_pin",
        "gptq", "awq", "gguf", "squeezellm", "hqq", "spqr", "aqlm", "eetq"
    };
    for (size_t i = 0; i < sizeof(BAD) / sizeof(BAD[0]); ++i) {
        if (strcmp(m, BAD[i]) == 0) {
            return true;
        }
    }
    return false;
}

static void check_quant_config_node(
    const JNode *qnode,
    const char *where,
    const char *pin_schema,
    ErrList *errs
) {
    if (!qnode || qnode->type != J_OBJECT) {
        return;
    }
    char mlow[64];
    const char *qm = jstr(jobj_get(qnode, "quant_method"), "");
    if (!qm[0]) {
        qm = jstr(jobj_get(qnode, "quant_type"), "");
    }
    str_to_lower_buf(mlow, sizeof(mlow), qm);
    if (mlow[0] && is_forbidden_4bit_method(mlow)) {
        char msg[512];
        snprintf(
            msg,
            sizeof(msg),
            "HARD_BLOCK: %s quant_method='%s' (NF4/4-bit/pre-quantized) forbidden",
            where,
            mlow
        );
        err_add(errs, msg);
    }
    if (jbool(jobj_get(qnode, "load_in_4bit"), 0) == 1) {
        char msg[512];
        snprintf(msg, sizeof(msg), "HARD_BLOCK: %s load_in_4bit=true forbidden in INT8 pin", where);
        err_add(errs, msg);
    }
    const char *bnb4 = jstr(jobj_get(qnode, "bnb_4bit_quant_type"), "");
    if (bnb4[0] != '\0') {
        char msg[512];
        snprintf(msg, sizeof(msg), "HARD_BLOCK: %s bnb_4bit_quant_type='%s' forbidden", where, bnb4);
        err_add(errs, msg);
    }
    const char *qschema = jstr(jobj_get(qnode, "schema"), "");
    if (qschema[0] != '\0' && pin_schema[0] != '\0' && strcmp(qschema, pin_schema) != 0) {
        char msg[512];
        snprintf(
            msg,
            sizeof(msg),
            "%s schema='%s' disagrees with pin.json schema='%s'",
            where,
            qschema,
            pin_schema
        );
        err_add(errs, msg);
    }
}

static void inspect_config_json(
    const char *pin_dir,
    const char *pin_schema,
    ArchInfo *arch,
    ErrList *errs
) {
    memset(arch, 0, sizeof(*arch));
    pv_copy_str(arch->architecture, sizeof(arch->architecture), "generic");
    pv_copy_str(arch->orch_adapter, sizeof(arch->orch_adapter), "generic");
    pv_copy_str(arch->model_type, sizeof(arch->model_type), "unknown");
    pv_copy_str(arch->text_model_type, sizeof(arch->text_model_type), "unknown");
    arch->tie_state = -1; /* 0x07 OPEN until explicitly declared */

    char cfg_path[PV_MAX_PATH];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", pin_dir);
    struct stat st;
    if (stat(cfg_path, &st) != 0 || !S_ISREG(st.st_mode)) {
        return;
    }
    bool empty_key = false;
    char jerr[256] = {0};
    JNode *cfg = json_parse_file(cfg_path, &empty_key, jerr, sizeof(jerr));
    if (!cfg || cfg->type != J_OBJECT) {
        jnode_free(cfg);
        char msg[512];
        snprintf(msg, sizeof(msg), "config.json: invalid JSON (%s)", jerr[0] ? jerr : "not object");
        err_add(errs, msg);
        return;
    }
    if (empty_key) {
        err_add(errs, "config.json: contains forbidden empty key \"\"");
    }
    arch->has_config = true;

    check_quant_config_node(jobj_get(cfg, "quantization_config"), "config.json", pin_schema, errs);
    const JNode *tcfg = jobj_get(cfg, "text_config");
    if (tcfg && tcfg->type != J_OBJECT) {
        tcfg = NULL;
    }
    if (tcfg) {
        check_quant_config_node(
            jobj_get(tcfg, "quantization_config"),
            "config.json:text_config",
            pin_schema,
            errs
        );
    }

    const JNode *eff = tcfg ? tcfg : cfg;
    const char *rmt = jstr(jobj_get(cfg, "model_type"), "");
    const char *tmt = tcfg ? jstr(jobj_get(tcfg, "model_type"), rmt) : rmt;
    if (rmt[0]) {
        pv_copy_str(arch->model_type, sizeof(arch->model_type), rmt);
    } else if (tmt[0]) {
        pv_copy_str(arch->model_type, sizeof(arch->model_type), tmt);
    }
    if (tmt[0]) {
        pv_copy_str(arch->text_model_type, sizeof(arch->text_model_type), tmt);
    } else {
        pv_copy_str(arch->text_model_type, sizeof(arch->text_model_type), arch->model_type);
    }

    char rlow[64];
    char tlow[64];
    str_to_lower_buf(rlow, sizeof(rlow), rmt);
    str_to_lower_buf(tlow, sizeof(tlow), tmt);

    char arch_blob[256] = {0};
    const JNode *archs = jobj_get(cfg, "architectures");
    if (archs && archs->type == J_ARRAY && archs->n_items > 0u) {
        str_to_lower_buf(arch_blob, sizeof(arch_blob), jstr(archs->items[0], ""));
    }

    if (strcmp(rlow, "gemma4") == 0 || strcmp(rlow, "gemma4_text") == 0 ||
        strcmp(rlow, "gemma3") == 0 || strcmp(rlow, "gemma3_text") == 0 ||
        strcmp(rlow, "gemma2") == 0 || strcmp(tlow, "gemma4_text") == 0 ||
        strcmp(tlow, "gemma3_text") == 0 || strcmp(tlow, "gemma2") == 0 ||
        strstr(arch_blob, "gemma4") || strstr(arch_blob, "gemma3") || strstr(arch_blob, "gemma2")) {
        pv_copy_str(arch->architecture, sizeof(arch->architecture), "gemma4");
        pv_copy_str(arch->orch_adapter, sizeof(arch->orch_adapter), "gemma4");
        arch->has_four_norm = true;
    } else if (strcmp(tlow, "qwen3") == 0 || strcmp(rlow, "qwen3") == 0 || strstr(arch_blob, "qwen3")) {
        pv_copy_str(arch->architecture, sizeof(arch->architecture), "qwen3");
        pv_copy_str(arch->orch_adapter, sizeof(arch->orch_adapter), "qwen2");
    } else if (strcmp(tlow, "qwen2") == 0 || strcmp(rlow, "qwen2") == 0 || strstr(arch_blob, "qwen2")) {
        pv_copy_str(arch->architecture, sizeof(arch->architecture), "qwen2");
        pv_copy_str(arch->orch_adapter, sizeof(arch->orch_adapter), "qwen2");
    } else if (strcmp(tlow, "phi3") == 0 || strcmp(tlow, "phi4") == 0 || strcmp(tlow, "phi-4") == 0 ||
               strcmp(rlow, "phi3") == 0 || strcmp(rlow, "phi4") == 0 || strcmp(rlow, "phi-4") == 0 ||
               strstr(arch_blob, "phi3") || strstr(arch_blob, "phi4")) {
        pv_copy_str(arch->architecture, sizeof(arch->architecture), "phi4");
        pv_copy_str(arch->orch_adapter, sizeof(arch->orch_adapter), "phi4");
    } else if (strcmp(tlow, "llama") == 0 || strcmp(tlow, "llama3") == 0 ||
               strcmp(tlow, "mistral") == 0 || strcmp(tlow, "smollm2") == 0 || strcmp(tlow, "smollm") == 0 ||
               strcmp(rlow, "llama") == 0 || strcmp(rlow, "mistral") == 0 ||
               strstr(arch_blob, "llama") || strstr(arch_blob, "mistral") || strstr(arch_blob, "smollm")) {
        pv_copy_str(arch->architecture, sizeof(arch->architecture), "llama");
        pv_copy_str(arch->orch_adapter, sizeof(arch->orch_adapter), "llama");
    }

    const JNode *ntie = tcfg ? jobj_get(tcfg, "tie_word_embeddings") : NULL;
    if (ntie && ntie->type == J_BOOL) {
        arch->tie_state = ntie->bval ? 1 : 0;
    } else {
        ntie = jobj_get(cfg, "tie_word_embeddings");
        if (ntie && ntie->type == J_BOOL) {
            arch->tie_state = ntie->bval ? 1 : 0;
        }
    }

    arch->num_layers = jint(jobj_get(eff, "num_hidden_layers"), jint(jobj_get(cfg, "num_hidden_layers"), 0));
    arch->hidden_size = jint(jobj_get(eff, "hidden_size"), jint(jobj_get(cfg, "hidden_size"), 0));
    arch->vocab_size = jint(jobj_get(eff, "vocab_size"), jint(jobj_get(cfg, "vocab_size"), 0));
    arch->ple_dim = jint(
        jobj_get(eff, "hidden_size_per_layer_input"),
        jint(jobj_get(cfg, "hidden_size_per_layer_input"), 0)
    );
    arch->num_kv_shared_layers = jint(
        jobj_get(eff, "num_kv_shared_layers"),
        jint(jobj_get(cfg, "num_kv_shared_layers"), 0)
    );

    jnode_free(cfg);
}

static const char *COMPANION_SUFS[] = {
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
    ".weight.absmax"
};

static bool is_companion_tensor_name(const char *name) {
    if (strcmp(name, "_nf8_cells") == 0) {
        return true;
    }
    for (size_t i = 0; i < sizeof(COMPANION_SUFS) / sizeof(COMPANION_SUFS[0]); ++i) {
        if (str_ends_with(name, COMPANION_SUFS[i])) {
            return true;
        }
    }
    return false;
}

static bool is_out_of_subgraph_name(const char *name) {
    static const char *PRE[] = {
        "vision_tower.", "model.vision_tower.",
        "audio_tower.", "model.audio_tower.",
        "multi_modal_projector.", "model.multi_modal_projector.",
        "embed_vision.", "model.embed_vision.",
        "embed_audio.", "model.embed_audio.",
        "visual.", "model.visual."
    };
    for (size_t i = 0; i < sizeof(PRE) / sizeof(PRE[0]); ++i) {
        if (str_starts_with(name, PRE[i])) {
            return true;
        }
    }
    return false;
}

static const char *role_id_name(PinSemanticRole r) {
    switch (r) {
        case PIN_ORCH_ROLE_TOKEN_EMBED:       return "TOKEN_EMBED";
        case PIN_ORCH_ROLE_ATTN_Q:            return "ATTN_Q";
        case PIN_ORCH_ROLE_ATTN_K:            return "ATTN_K";
        case PIN_ORCH_ROLE_ATTN_V:            return "ATTN_V";
        case PIN_ORCH_ROLE_ATTN_QKV:          return "ATTN_QKV";
        case PIN_ORCH_ROLE_ATTN_O:            return "ATTN_O";
        case PIN_ORCH_ROLE_ATTN_Q_NORM:       return "ATTN_Q_NORM";
        case PIN_ORCH_ROLE_ATTN_K_NORM:       return "ATTN_K_NORM";
        case PIN_ORCH_ROLE_ATTN_V_NORM:       return "ATTN_V_NORM";
        case PIN_ORCH_ROLE_MLP_GATE:          return "MLP_GATE";
        case PIN_ORCH_ROLE_MLP_UP:            return "MLP_UP";
        case PIN_ORCH_ROLE_MLP_GATE_UP:       return "MLP_GATE_UP";
        case PIN_ORCH_ROLE_MLP_DOWN:          return "MLP_DOWN";
        case PIN_ORCH_ROLE_PRE_ATTN_NORM:     return "PRE_ATTN_NORM";
        case PIN_ORCH_ROLE_POST_ATTN_NORM:    return "POST_ATTN_NORM";
        case PIN_ORCH_ROLE_PRE_MLP_NORM:      return "PRE_MLP_NORM";
        case PIN_ORCH_ROLE_POST_MLP_NORM:     return "POST_MLP_NORM";
        case PIN_ORCH_ROLE_LAYER_EMBED:       return "LAYER_EMBED";
        case PIN_ORCH_ROLE_LAYER_INJECT_GATE: return "LAYER_INJECT_GATE";
        case PIN_ORCH_ROLE_LAYER_INJECT_PROJ: return "LAYER_INJECT_PROJ";
        case PIN_ORCH_ROLE_LAYER_INJECT_NORM: return "LAYER_INJECT_NORM";
        case PIN_ORCH_ROLE_LAYER_EMBED_PROJ:  return "LAYER_EMBED_PROJ";
        case PIN_ORCH_ROLE_LAYER_EMBED_NORM:  return "LAYER_EMBED_NORM";
        case PIN_ORCH_ROLE_LAYER_SCALAR:      return "LAYER_SCALAR";
        case PIN_ORCH_ROLE_FINAL_NORM:        return "FINAL_NORM";
        case PIN_ORCH_ROLE_LM_HEAD:           return "LM_HEAD";
        case PIN_ROLE_QUANT_COMPANION:        return "QUANT_COMPANION";
        case PIN_ROLE_OUT_OF_SUBGRAPH:        return "OUT_OF_SUBGRAPH";
        case PIN_ROLE_LINEAR_GENERIC:         return "LINEAR_GENERIC";
        case PIN_ROLE_UNCLASSIFIED:           return "UNCLASSIFIED";
    }
    return "UNCLASSIFIED";
}

static void strip_param_suf(const char *in, char *mod_out, size_t cap, bool *is_weight) {
    *is_weight = false;
    if (str_ends_with(in, ".weight")) {
        size_t n = strlen(in) - 7u;
        if (n >= cap) {
            n = cap - 1u;
        }
        memcpy(mod_out, in, n);
        mod_out[n] = '\0';
        *is_weight = true;
        return;
    }
    if (str_ends_with(in, ".bias")) {
        size_t n = strlen(in) - 5u;
        if (n >= cap) {
            n = cap - 1u;
        }
        memcpy(mod_out, in, n);
        mod_out[n] = '\0';
        return;
    }
    pv_copy_str(mod_out, cap, in);
}

static PinSemanticRole classify_tensor_role(
    const TensorEntry *te,
    const ArchInfo *arch,
    bool has_pre_ffn_norm,
    int32_t *out_layer
) {
    *out_layer = -1;
    if (is_companion_tensor_name(te->name)) {
        return PIN_ROLE_QUANT_COMPANION;
    }
    if (is_out_of_subgraph_name(te->name)) {
        return PIN_ROLE_OUT_OF_SUBGRAPH;
    }

    char gmod[256];
    bool is_w = false;
    strip_param_suf(te->name, gmod, sizeof(gmod), &is_w);

    if (strcmp(gmod, "model.language_model.embed_tokens_per_layer") == 0 ||
        strcmp(gmod, "model.embed_tokens_per_layer") == 0) {
        return PIN_ORCH_ROLE_LAYER_EMBED;
    }
    if (strcmp(gmod, "model.language_model.per_layer_model_projection") == 0 ||
        strcmp(gmod, "model.per_layer_model_projection") == 0) {
        return PIN_ORCH_ROLE_LAYER_EMBED_PROJ;
    }
    if (strcmp(gmod, "model.language_model.per_layer_projection_norm") == 0 ||
        strcmp(gmod, "model.per_layer_projection_norm") == 0) {
        return PIN_ORCH_ROLE_LAYER_EMBED_NORM;
    }
    if (strcmp(gmod, "model.language_model.embed_tokens") == 0 ||
        strcmp(gmod, "model.embed_tokens") == 0 ||
        strcmp(gmod, "model.tok_embeddings") == 0 ||
        strcmp(gmod, "tok_embeddings") == 0 ||
        strcmp(gmod, "transformer.wte") == 0 ||
        strcmp(gmod, "model.wte") == 0 ||
        strcmp(gmod, "wte") == 0 ||
        strcmp(gmod, "transformer.wpe") == 0 ||
        strcmp(gmod, "wpe") == 0) {
        return PIN_ORCH_ROLE_TOKEN_EMBED;
    }
    if (strcmp(gmod, "model.language_model.norm") == 0 ||
        strcmp(gmod, "model.norm") == 0 ||
        strcmp(gmod, "transformer.ln_f") == 0 ||
        strcmp(gmod, "ln_f") == 0 ||
        strcmp(gmod, "final_layernorm") == 0 ||
        strcmp(gmod, "model.final_layernorm") == 0) {
        return PIN_ORCH_ROLE_FINAL_NORM;
    }
    if (strcmp(gmod, "model.language_model.lm_head") == 0 ||
        strcmp(gmod, "lm_head") == 0 ||
        strcmp(gmod, "output") == 0) {
        return PIN_ORCH_ROLE_LM_HEAD;
    }

    static const char *LPRE[] = {
        "model.language_model.layers.",
        "language_model.model.layers.",
        "model.layers.",
        "transformer.h.",
        "layers."
    };
    for (size_t i = 0; i < sizeof(LPRE) / sizeof(LPRE[0]); ++i) {
        if (str_starts_with(te->name, LPRE[i])) {
            const char *rest = te->name + strlen(LPRE[i]);
            const char *dot = strchr(rest, '.');
            if (dot && dot > rest) {
                bool digits = true;
                for (const char *c = rest; c < dot; ++c) {
                    if (!isdigit((unsigned char)*c)) {
                        digits = false;
                        break;
                    }
                }
                if (digits) {
                    *out_layer = (int32_t)atoi(rest);
                    char smod[256];
                    bool sw = false;
                    strip_param_suf(dot + 1, smod, sizeof(smod), &sw);
                    if (strcmp(smod, "self_attn.qkv_proj") == 0)        return PIN_ORCH_ROLE_ATTN_QKV;
                    if (strcmp(smod, "self_attn.q_proj") == 0)          return PIN_ORCH_ROLE_ATTN_Q;
                    if (strcmp(smod, "self_attn.k_proj") == 0)          return PIN_ORCH_ROLE_ATTN_K;
                    if (strcmp(smod, "self_attn.v_proj") == 0)          return PIN_ORCH_ROLE_ATTN_V;
                    if (strcmp(smod, "self_attn.o_proj") == 0)          return PIN_ORCH_ROLE_ATTN_O;
                    if (strcmp(smod, "self_attn.q_norm") == 0)          return PIN_ORCH_ROLE_ATTN_Q_NORM;
                    if (strcmp(smod, "self_attn.k_norm") == 0)          return PIN_ORCH_ROLE_ATTN_K_NORM;
                    if (strcmp(smod, "self_attn.v_norm") == 0)          return PIN_ORCH_ROLE_ATTN_V_NORM;
                    if (strcmp(smod, "mlp.gate_up_proj") == 0)          return PIN_ORCH_ROLE_MLP_GATE_UP;
                    if (strcmp(smod, "mlp.gate_proj") == 0)             return PIN_ORCH_ROLE_MLP_GATE;
                    if (strcmp(smod, "mlp.up_proj") == 0)               return PIN_ORCH_ROLE_MLP_UP;
                    if (strcmp(smod, "mlp.down_proj") == 0)             return PIN_ORCH_ROLE_MLP_DOWN;
                    if (strcmp(smod, "input_layernorm") == 0 ||
                        strcmp(smod, "attention_norm") == 0)            return PIN_ORCH_ROLE_PRE_ATTN_NORM;
                    if (strcmp(smod, "post_attention_layernorm") == 0) {
                        return (arch->has_four_norm || has_pre_ffn_norm)
                                   ? PIN_ORCH_ROLE_POST_ATTN_NORM
                                   : PIN_ORCH_ROLE_PRE_MLP_NORM;
                    }
                    if (strcmp(smod, "pre_feedforward_layernorm") == 0 ||
                        strcmp(smod, "ffn_norm") == 0)                  return PIN_ORCH_ROLE_PRE_MLP_NORM;
                    if (strcmp(smod, "post_feedforward_layernorm") == 0) return PIN_ORCH_ROLE_POST_MLP_NORM;
                    if (strcmp(smod, "per_layer_input_gate") == 0)      return PIN_ORCH_ROLE_LAYER_INJECT_GATE;
                    if (strcmp(smod, "per_layer_projection") == 0)      return PIN_ORCH_ROLE_LAYER_INJECT_PROJ;
                    if (strcmp(smod, "post_per_layer_input_norm") == 0) return PIN_ORCH_ROLE_LAYER_INJECT_NORM;
                    if (strcmp(smod, "layer_scalar") == 0)              return PIN_ORCH_ROLE_LAYER_SCALAR;
                    if (sw && te->ndim == 2u)                           return PIN_ROLE_LINEAR_GENERIC;
                    return PIN_ROLE_UNCLASSIFIED;
                }
            }
        }
    }

    if (is_w && te->ndim == 2u) {
        return PIN_ROLE_LINEAR_GENERIC;
    }
    return PIN_ROLE_UNCLASSIFIED;
}

static void verify_arch_completeness(
    const PinCatalog *cat,
    const ArchInfo *arch,
    bool has_pre_ffn_norm,
    ErrList *errs
) {
    if (!arch->has_config || arch->num_layers <= 0 || strcmp(arch->orch_adapter, "generic") == 0) {
        return;
    }
    if (arch->num_layers > 256) {
        err_add(errs, "config.json num_hidden_layers exceeds ORCH_MAX_LAYERS (256)");
        return;
    }
    int nL = (int)arch->num_layers;
    bool has_tok_embed = false;
    bool has_final_norm = false;
    bool has_lm_head = false;
    bool has_ple_embed = false;
    bool has_ple_proj = false;
    bool has_ple_norm = false;

    uint32_t layer_mask[256];
    memset(layer_mask, 0, sizeof(layer_mask));
    enum {
        M_Q       = 1u << 0,
        M_K       = 1u << 1,
        M_V       = 1u << 2,
        M_QKV     = 1u << 3,
        M_O       = 1u << 4,
        M_GATE    = 1u << 5,
        M_UP      = 1u << 6,
        M_GATE_UP = 1u << 7,
        M_DOWN    = 1u << 8,
        M_PRE_A   = 1u << 9,
        M_PRE_M   = 1u << 10,
        M_INJ_G   = 1u << 11,
        M_INJ_P   = 1u << 12,
        M_INJ_N   = 1u << 13
    };

    for (size_t i = 0; i < cat->n_tensors; ++i) {
        const TensorEntry *te = &cat->tensors[i];
        if (str_ends_with(te->name, ".bias")) {
            continue;
        }
        int32_t layer = -1;
        PinSemanticRole r = classify_tensor_role(te, arch, has_pre_ffn_norm, &layer);
        if (layer < 0) {
            if (r == PIN_ORCH_ROLE_TOKEN_EMBED)      has_tok_embed = true;
            if (r == PIN_ORCH_ROLE_FINAL_NORM)       has_final_norm = true;
            if (r == PIN_ORCH_ROLE_LM_HEAD)          has_lm_head = true;
            if (r == PIN_ORCH_ROLE_LAYER_EMBED)      has_ple_embed = true;
            if (r == PIN_ORCH_ROLE_LAYER_EMBED_PROJ) has_ple_proj = true;
            if (r == PIN_ORCH_ROLE_LAYER_EMBED_NORM) has_ple_norm = true;
        } else if (layer < nL) {
            switch (r) {
                case PIN_ORCH_ROLE_ATTN_Q:            layer_mask[layer] |= M_Q; break;
                case PIN_ORCH_ROLE_ATTN_K:            layer_mask[layer] |= M_K; break;
                case PIN_ORCH_ROLE_ATTN_V:            layer_mask[layer] |= M_V; break;
                case PIN_ORCH_ROLE_ATTN_QKV:          layer_mask[layer] |= M_QKV; break;
                case PIN_ORCH_ROLE_ATTN_O:            layer_mask[layer] |= M_O; break;
                case PIN_ORCH_ROLE_MLP_GATE:          layer_mask[layer] |= M_GATE; break;
                case PIN_ORCH_ROLE_MLP_UP:            layer_mask[layer] |= M_UP; break;
                case PIN_ORCH_ROLE_MLP_GATE_UP:       layer_mask[layer] |= M_GATE_UP; break;
                case PIN_ORCH_ROLE_MLP_DOWN:          layer_mask[layer] |= M_DOWN; break;
                case PIN_ORCH_ROLE_PRE_ATTN_NORM:     layer_mask[layer] |= M_PRE_A; break;
                case PIN_ORCH_ROLE_PRE_MLP_NORM:      layer_mask[layer] |= M_PRE_M; break;
                case PIN_ORCH_ROLE_LAYER_INJECT_GATE: layer_mask[layer] |= M_INJ_G; break;
                case PIN_ORCH_ROLE_LAYER_INJECT_PROJ: layer_mask[layer] |= M_INJ_P; break;
                case PIN_ORCH_ROLE_LAYER_INJECT_NORM: layer_mask[layer] |= M_INJ_N; break;
                default: break;
            }
        }
    }

    if (!has_tok_embed) {
        err_add(errs, "architecture check: missing required global TOKEN_EMBED");
    }
    if (!has_final_norm) {
        err_add(errs, "architecture check: missing required global FINAL_NORM");
    }
    if (!has_lm_head && arch->tie_state == 0) {
        err_add(errs, "architecture check: missing LM_HEAD with tie_word_embeddings=false");
    }
    if (!has_lm_head && arch->tie_state == -1) {
        err_add(errs, "architecture check: missing LM_HEAD with tie_word_embeddings=OPEN");
    }
    if (arch->ple_dim > 0) {
        if (!has_ple_embed || !has_ple_proj || !has_ple_norm) {
            err_add(errs, "architecture check: missing required Gemma-4 global PLE tensor(s)");
        }
    }

    int shared_kv_start = nL - (int)arch->num_kv_shared_layers;
    if (shared_kv_start < 1) {
        shared_kv_start = nL;
    }

    for (int l = 0; l < nL; ++l) {
        uint32_t m = layer_mask[l];
        char msg[256];
        bool qkv_ok = (m & M_QKV) != 0u ||
                      ((m & M_Q) != 0u && (l >= shared_kv_start || ((m & (M_K | M_V)) == (M_K | M_V))));
        bool mlp_ok = ((m & M_GATE_UP) != 0u || ((m & (M_GATE | M_UP)) == (M_GATE | M_UP))) &&
                      ((m & M_DOWN) != 0u);
        bool norm_ok = ((m & M_PRE_A) != 0u) && ((m & M_PRE_M) != 0u);
        if (!qkv_ok || (m & M_O) == 0u) {
            snprintf(msg, sizeof(msg), "architecture check: layer %d missing required attention projection(s)", l);
            err_add(errs, msg);
        }
        if (!mlp_ok) {
            snprintf(msg, sizeof(msg), "architecture check: layer %d missing required FFN projection(s)", l);
            err_add(errs, msg);
        }
        if (!norm_ok) {
            snprintf(msg, sizeof(msg), "architecture check: layer %d missing required pre-attn/pre-mlp norm(s)", l);
            err_add(errs, msg);
        }
        if (arch->ple_dim > 0 && ((m & (M_INJ_G | M_INJ_P | M_INJ_N)) != (M_INJ_G | M_INJ_P | M_INJ_N))) {
            snprintf(msg, sizeof(msg), "architecture check: layer %d missing required PLE injection tensor(s)", l);
            err_add(errs, msg);
        }
    }
}

/* ============================================================================
 * Pin Invariants, Scale Alignment, NF4 Rejection & SHA-256 Manifest Verification
 * ============================================================================ */

static float read_f32_le(const uint8_t *p) {
    uint32_t u = (uint32_t)p[0] |
                 ((uint32_t)p[1] << 8u) |
                 ((uint32_t)p[2] << 16u) |
                 ((uint32_t)p[3] << 24u);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static bool check_f32_scales(
    const PinCatalog *cat,
    const TensorEntry *sc,
    uint64_t want_blocks,
    bool allow_zero,
    ErrList *errs
) {
    char msg[512];
    const ShardEntry *sh = &cat->shards[sc->shard_idx];
    if (((sh->data_start + sc->begin) % 4ULL) != 0ULL) {
        snprintf(msg, sizeof(msg), "%s: scale tensor is not 4-byte aligned", sc->name);
        err_add(errs, msg);
        return false;
    }
    if (strcmp(sc->dtype, "F32") != 0 || sc->ndim != 1u || sc->shape[0] != want_blocks) {
        snprintf(
            msg,
            sizeof(msg),
            "%s: %s[%" PRIu64 "] want F32[%" PRIu64 "]",
            sc->name,
            sc->dtype,
            sc->ndim ? sc->shape[0] : (uint64_t)0,
            want_blocks
        );
        err_add(errs, msg);
        return false;
    }
    uint8_t *raw = catalog_read_tensor(cat, sc);
    if (!raw) {
        snprintf(msg, sizeof(msg), "%s: failed to read scale bytes", sc->name);
        err_add(errs, msg);
        return false;
    }
    size_t bad = 0u;
    for (uint64_t i = 0; i < want_blocks; ++i) {
        float v = read_f32_le(raw + i * 4ULL);
        bool ok = isfinite(v) && (allow_zero ? (v >= 0.0f) : (v > 0.0f));
        if (!ok) {
            bad++;
        }
    }
    free(raw);
    if (bad > 0u) {
        snprintf(msg, sizeof(msg), "%s: %zu non-positive/non-finite scales", sc->name, bad);
        err_add(errs, msg);
        return false;
    }
    return true;
}

static void verify_pin_manifest_sha256(
    const char *pin_dir,
    const char *pin_schema,
    const PinCatalog *cat,
    const ArchInfo *arch,
    bool has_pre_ffn_norm,
    bool require_manifest,
    bool *out_manifest_checked,
    ErrList *errs
) {
    *out_manifest_checked = false;
    char pm_path[PV_MAX_PATH];
    snprintf(pm_path, sizeof(pm_path), "%s/pin_manifest.json", pin_dir);
    struct stat st;
    if (stat(pm_path, &st) != 0 || !S_ISREG(st.st_mode)) {
        if (require_manifest) {
            err_add(errs, "missing required pin_manifest.json");
        }
        return;
    }

    bool empty_key = false;
    char jerr[256] = {0};
    JNode *pm = json_parse_file(pm_path, &empty_key, jerr, sizeof(jerr));
    if (!pm || pm->type != J_OBJECT) {
        jnode_free(pm);
        char msg[512];
        snprintf(msg, sizeof(msg), "pin_manifest.json: invalid JSON (%s)", jerr[0] ? jerr : "not object");
        err_add(errs, msg);
        return;
    }
    if (empty_key) {
        err_add(errs, "pin_manifest.json: contains forbidden empty key \"\"");
    }
    *out_manifest_checked = true;

    if (strcmp(jstr(jobj_get(pm, "schema"), ""), PIN_MANIFEST_SCHEMA_V1) != 0) {
        err_add(errs, "pin_manifest.json: schema != 'pin_manifest_v1'");
    }
    if (strcmp(jstr(jobj_get(pm, "pin_schema"), ""), pin_schema) != 0) {
        err_add(errs, "pin_manifest.json: pin_schema does not match pin.json schema");
    }

    const JNode *mtie = jobj_get(pm, "tie_word_embeddings");
    if (arch->tie_state == -1) {
        if (!mtie || mtie->type != J_STRING || strcmp(mtie->sval, "OPEN") != 0) {
            err_add(errs, "pin_manifest.json: undeclared tie_word_embeddings must be preserved as \"OPEN\"");
        }
    } else if (!mtie || mtie->type != J_BOOL || mtie->bval != arch->tie_state) {
        err_add(errs, "pin_manifest.json: tie_word_embeddings disagrees with config.json");
    }

    const JNode *oshards = jobj_get(pm, "output_shards");
    if (!oshards || oshards->type != J_ARRAY || oshards->n_items == 0u) {
        err_add(errs, "pin_manifest.json: missing output_shards array");
    } else {
        for (size_t i = 0; i < oshards->n_items; ++i) {
            const JNode *sh = oshards->items[i];
            const char *fname = jstr(jobj_get(sh, "file"), "");
            const char *want_sha = jstr(jobj_get(sh, "sha256"), "");
            int64_t want_bytes = jint(jobj_get(sh, "nbytes"), -1);
            if (!fname[0] || strchr(fname, '/') || strstr(fname, "..")) {
                err_add(errs, "pin_manifest.json: invalid shard filename");
                continue;
            }
            char fpath[PV_MAX_PATH];
            snprintf(fpath, sizeof(fpath), "%s/%s", pin_dir, fname);
            uint64_t got_sz = 0;
            char got_sha[65];
            if (sha256_whole_file(fpath, &got_sz, got_sha) != 0) {
                char msg[512];
                snprintf(msg, sizeof(msg), "pin_manifest.json: cannot hash shard %s", fname);
                err_add(errs, msg);
            } else {
                if (want_bytes >= 0 && (uint64_t)want_bytes != got_sz) {
                    char msg[512];
                    snprintf(msg, sizeof(msg), "pin_manifest.json: shard %s size mismatch", fname);
                    err_add(errs, msg);
                }
                if (strcmp(got_sha, want_sha) != 0) {
                    char msg[512];
                    snprintf(msg, sizeof(msg), "pin_manifest.json: shard %s SHA-256 mismatch", fname);
                    err_add(errs, msg);
                }
            }
        }
    }

    const JNode *sfiles = jobj_get(pm, "side_files");
    if (sfiles && sfiles->type == J_ARRAY) {
        for (size_t i = 0; i < sfiles->n_items; ++i) {
            const JNode *sf = sfiles->items[i];
            const char *fname = jstr(jobj_get(sf, "file"), "");
            const char *want_sha = jstr(jobj_get(sf, "sha256"), "");
            int64_t want_bytes = jint(jobj_get(sf, "nbytes"), -1);
            if (!fname[0] || strchr(fname, '/') || strstr(fname, "..")) {
                err_add(errs, "pin_manifest.json: invalid side_files filename");
                continue;
            }
            char fpath[PV_MAX_PATH];
            snprintf(fpath, sizeof(fpath), "%s/%s", pin_dir, fname);
            uint64_t got_sz = 0;
            char got_sha[65];
            if (sha256_whole_file(fpath, &got_sz, got_sha) != 0) {
                char msg[512];
                snprintf(msg, sizeof(msg), "pin_manifest.json: missing side file %s", fname);
                err_add(errs, msg);
            } else {
                if (want_bytes >= 0 && (uint64_t)want_bytes != got_sz) {
                    char msg[512];
                    snprintf(msg, sizeof(msg), "pin_manifest.json: side file %s size mismatch", fname);
                    err_add(errs, msg);
                }
                if (strcmp(got_sha, want_sha) != 0) {
                    char msg[512];
                    snprintf(msg, sizeof(msg), "pin_manifest.json: side file %s SHA-256 mismatch", fname);
                    err_add(errs, msg);
                }
            }
        }
    }

    const JNode *mtensors = jobj_get(pm, "tensors");
    if (!mtensors || mtensors->type != J_ARRAY || mtensors->n_items != cat->n_tensors) {
        err_add(errs, "pin_manifest.json: tensors count does not match safetensors catalog");
    } else {
        for (size_t i = 0; i < mtensors->n_items; ++i) {
            const JNode *mt = mtensors->items[i];
            const char *tname = jstr(jobj_get(mt, "name"), "");
            const char *want_sha = jstr(jobj_get(mt, "sha256"), "");
            const char *want_role = jstr(jobj_get(mt, "role"), "");
            const TensorEntry *te = catalog_find(cat, tname);
            char msg[512];
            if (!te) {
                snprintf(msg, sizeof(msg), "pin_manifest.json: tensor %s missing in safetensors", tname);
                err_add(errs, msg);
                continue;
            }
            int32_t layer = -1;
            PinSemanticRole role = classify_tensor_role(te, arch, has_pre_ffn_norm, &layer);
            if (strcmp(role_id_name(role), want_role) != 0) {
                snprintf(
                    msg,
                    sizeof(msg),
                    "pin_manifest.json: tensor %s role='%s' != '%s'",
                    tname,
                    want_role,
                    role_id_name(role)
                );
                err_add(errs, msg);
            }
            const ShardEntry *sh = &cat->shards[te->shard_idx];
            char got_sha[65];
            if (sha256_file_range(sh->full_path, sh->data_start + te->begin, te->end - te->begin, got_sha) != 0 ||
                strcmp(got_sha, want_sha) != 0) {
                snprintf(msg, sizeof(msg), "pin_manifest.json: tensor %s SHA-256 mismatch", tname);
                err_add(errs, msg);
            }
            const JNode *sc_obj = jobj_get(mt, "scale");
            if (sc_obj && sc_obj->type == J_OBJECT) {
                const char *sc_name = jstr(jobj_get(sc_obj, "tensor"), "");
                const char *sc_want_sha = jstr(jobj_get(sc_obj, "sha256"), "");
                const TensorEntry *sc_te = catalog_find(cat, sc_name);
                if (!sc_te) {
                    snprintf(msg, sizeof(msg), "pin_manifest.json: scale tensor %s missing", sc_name);
                    err_add(errs, msg);
                } else {
                    const ShardEntry *sc_sh = &cat->shards[sc_te->shard_idx];
                    char sc_got_sha[65];
                    if (sha256_file_range(
                            sc_sh->full_path,
                            sc_sh->data_start + sc_te->begin,
                            sc_te->end - sc_te->begin,
                            sc_got_sha
                        ) != 0 ||
                        strcmp(sc_got_sha, sc_want_sha) != 0) {
                        snprintf(msg, sizeof(msg), "pin_manifest.json: scale tensor %s SHA-256 mismatch", sc_name);
                        err_add(errs, msg);
                    }
                }
            }
        }
    }

    jnode_free(pm);
}

static int run_verify_dir(
    const char *pin_dir,
    bool do_expand,
    bool require_manifest,
    bool allow_legacy_requant,
    const char *expect_schema,
    const char *env_label
) {
    ErrList errs;
    memset(&errs, 0, sizeof(errs));
    PinCatalog cat;
    memset(&cat, 0, sizeof(cat));

    char pj_path[PV_MAX_PATH];
    snprintf(pj_path, sizeof(pj_path), "%s/pin.json", pin_dir);
    struct stat st;
    if (stat(pj_path, &st) != 0 || !S_ISREG(st.st_mode)) {
        char msg[PV_MAX_PATH + 64];
        snprintf(msg, sizeof(msg), "missing %s", pj_path);
        err_add(&errs, msg);
    }

    JNode *pj = NULL;
    char schema[64] = {0};
    if (errs.count == 0u) {
        bool empty_key = false;
        char jerr[256] = {0};
        pj = json_parse_file(pj_path, &empty_key, jerr, sizeof(jerr));
        if (!pj || pj->type != J_OBJECT) {
            char msg[512];
            snprintf(msg, sizeof(msg), "pin.json: invalid JSON (%s)", jerr[0] ? jerr : "not object");
            err_add(&errs, msg);
        } else {
            if (empty_key) {
                err_add(&errs, "pin.json: contains forbidden empty key \"\"");
            }
            pv_copy_str(schema, sizeof(schema), jstr(jobj_get(pj, "schema"), ""));
            bool is_int8 = (strcmp(schema, PIN_SCHEMA_BF16_INT8) == 0);
            bool is_legacy = (strcmp(schema, PIN_SCHEMA_LEGACY_NF4_INT8) == 0);
            bool is_keystone = (strcmp(schema, PIN_SCHEMA_KEYSTONE_INT8) == 0);
            if (!is_int8 && !is_keystone && !(is_legacy && allow_legacy_requant)) {
                char msg[256];
                snprintf(msg, sizeof(msg), "HARD_BLOCK: invalid or disallowed pin.json schema '%s'", schema);
                err_add(&errs, msg);
            }
            if (expect_schema && expect_schema[0] && strcmp(schema, expect_schema) != 0) {
                char msg[256];
                snprintf(msg, sizeof(msg), "HARD_BLOCK: pin.json schema='%s' want '%s'", schema, expect_schema);
                err_add(&errs, msg);
            }
            const JNode *nqmin = jobj_get(pj, "qmin");
            if (nqmin && nqmin->type == J_INT && nqmin->ival < -127) {
                err_add(&errs, "HARD_BLOCK: pin.json qmin < -127 refused");
            }
            const JNode *pol = jobj_get(pj, "policy");
            if (pol && pol->type == J_OBJECT && jbool(jobj_get(pol, "allow_requant"), 0) == 1) {
                if (is_keystone || !allow_legacy_requant) {
                    err_add(&errs, "HARD_BLOCK: pin.json allow_requant=true (NF4 requantization) refused");
                }
            }
            const JNode *sk = jobj_get(pj, "src_kinds");
            if (sk && sk->type == J_ARRAY) {
                for (size_t i = 0; i < sk->n_items; ++i) {
                    char kl[32];
                    str_to_lower_buf(kl, sizeof(kl), jstr(sk->items[i], ""));
                    if (strcmp(kl, "nf4") == 0 || strcmp(kl, "fp4") == 0 || strcmp(kl, "nf4_copy") == 0) {
                        if (is_keystone || !allow_legacy_requant) {
                            err_add(&errs, "HARD_BLOCK: NF4/FP4 source in pin.json src_kinds refused");
                            break;
                        }
                    }
                }
            }
        }
    }

    ArchInfo arch;
    inspect_config_json(pin_dir, schema, &arch, &errs);

    bool is_keystone_pin = (strcmp(schema, PIN_SCHEMA_KEYSTONE_INT8) == 0);
    if (is_keystone_pin) {
        char vm_path[PV_MAX_PATH];
        snprintf(vm_path, sizeof(vm_path), "%s/vram_map.json", pin_dir);
        bool vm_empty = false;
        char vm_err[256] = {0};
        JNode *vm = json_parse_file(vm_path, &vm_empty, vm_err, sizeof(vm_err));
        if (!vm || vm->type != J_OBJECT) {
            err_add(&errs, "vram_map.json missing or invalid JSON for keystone_int8_pin_v1");
        } else {
            if (vm_empty) {
                err_add(&errs, "vram_map.json: contains forbidden empty key \"\"");
            }
            if (strcmp(jstr(jobj_get(vm, "schema"), ""), VRAM_MAP_SCHEMA_V1) != 0) {
                err_add(&errs, "vram_map.json: schema != 'vram_map_v1'");
            }
        }
        jnode_free(vm);
    }

    bool cat_ok = false;
    if (pj != NULL) {
        cat_ok = load_pin_catalog(pin_dir, &cat, &errs);
    }

    bool has_pre_ffn_norm = false;
    for (size_t i = 0; i < cat.n_tensors; ++i) {
        if (strstr(cat.tensors[i].name, "pre_feedforward_layernorm") != NULL) {
            has_pre_ffn_norm = true;
            break;
        }
    }

    size_t n_linears = 0u;
    size_t n_owned = 0u;
    uint64_t expanded_elems = 0u;
    double expanded_max_abs = 0.0;
    bool need_nf8_cells = false;

    if (cat_ok && errs.count == 0u) {
        /* Global scan for forbidden NF4 / GPTQ / foreign pin companion tensors */
        for (size_t i = 0; i < cat.n_tensors; ++i) {
            const char *tn = cat.tensors[i].name;
            if (str_ends_with(tn, ".quant_state.bitsandbytes__nf4") ||
                str_ends_with(tn, ".quant_state.bitsandbytes__fp4") ||
                str_ends_with(tn, ".quant_state") ||
                str_ends_with(tn, ".nested_absmax") ||
                str_ends_with(tn, ".nested_quant_map") ||
                str_ends_with(tn, ".qweight") ||
                str_ends_with(tn, ".qzeros") ||
                str_ends_with(tn, ".g_idx")) {
                char msg[512];
                snprintf(msg, sizeof(msg), "HARD_BLOCK: forbidden NF4/GPTQ tensor in pin: %s", tn);
                err_add(&errs, msg);
            }
            if (!is_keystone_pin &&
                (str_ends_with(tn, ".weight.absmax") ||
                 str_ends_with(tn, ".weight.quant_map") ||
                 str_ends_with(tn, ".weight.plug") ||
                 str_ends_with(tn, ".weight.keystone_state") ||
                 str_ends_with(tn, ".weight.nf8_plug") ||
                 str_ends_with(tn, ".weight.nested_state"))) {
                char msg[512];
                snprintf(msg, sizeof(msg), "HARD_BLOCK: foreign/NF4 companion tensor in INT8 pin: %s", tn);
                err_add(&errs, msg);
            }
            if (is_keystone_pin &&
                (str_ends_with(tn, ".weight.int8_state") ||
                 str_ends_with(tn, ".weight.nf8_plug") ||
                 str_ends_with(tn, ".weight.nested_state"))) {
                char msg[512];
                snprintf(msg, sizeof(msg), "HARD_BLOCK: foreign companion tensor in Keystone pin: %s", tn);
                err_add(&errs, msg);
            }
        }

        bool *owned_flags = (bool *)calloc(cat.n_tensors ? cat.n_tensors : 1u, sizeof(bool));
        const char *state_suf = is_keystone_pin ? ".weight.keystone_state" : ".weight.int8_state";
        size_t suf_len = strlen(state_suf);
        int64_t pin_bs = jint(jobj_get(pj, "int8_blocksize"), 64);

        for (size_t i = 0; i < cat.n_tensors; ++i) {
            const TensorEntry *st_te = &cat.tensors[i];
            if (!str_ends_with(st_te->name, state_suf)) {
                continue;
            }
            n_linears++;
            owned_flags[i] = true;

            char stem[256];
            size_t stem_len = strlen(st_te->name) - suf_len;
            memcpy(stem, st_te->name, stem_len);
            stem[stem_len] = '\0';

            uint8_t *st_raw = catalog_read_tensor(&cat, st_te);
            if (!st_raw) {
                err_add(&errs, "failed to read state tensor bytes");
                continue;
            }
            bool st_empty = false;
            char st_err[256] = {0};
            JNode *st_json = json_parse_buf((const char *)st_raw, (size_t)(st_te->end - st_te->begin), &st_empty, st_err, sizeof(st_err));
            free(st_raw);
            if (!st_json || st_json->type != J_OBJECT) {
                jnode_free(st_json);
                char msg[512];
                snprintf(msg, sizeof(msg), "%s: not UTF-8 JSON object (%s)", st_te->name, st_err);
                err_add(&errs, msg);
                continue;
            }
            if (st_empty) {
                err_add(&errs, "state JSON contains forbidden empty key \"\"");
            }

            const JNode *jshape = jobj_get(st_json, "shape");
            int64_t bs = jint(jobj_get(st_json, "blocksize"), -1);
            const char *qtype = jstr(jobj_get(st_json, "quant_type"), "");
            char src_q[32];
            str_to_lower_buf(src_q, sizeof(src_q), jstr(jobj_get(st_json, "src_quant"), ""));

            if (!jshape || jshape->type != J_ARRAY || jshape->n_items != 2u ||
                jint(jshape->items[0], 0) <= 0 || jint(jshape->items[1], 0) <= 0 || bs <= 0) {
                char msg[512];
                snprintf(msg, sizeof(msg), "%s: invalid shape or blocksize in state JSON", stem);
                err_add(&errs, msg);
                jnode_free(st_json);
                continue;
            }
            if (pin_bs > 0 && bs != pin_bs) {
                char msg[512];
                snprintf(msg, sizeof(msg), "%s: state blocksize=%" PRId64 " != pin.json %" PRId64, stem, bs, pin_bs);
                err_add(&errs, msg);
            }
            if ((strcmp(src_q, "nf4") == 0 || strcmp(src_q, "fp4") == 0 || strcmp(src_q, "bitsandbytes") == 0) &&
                (is_keystone_pin || !allow_legacy_requant)) {
                char msg[512];
                snprintf(msg, sizeof(msg), "HARD_BLOCK: %s state src_quant='%s' refused", stem, src_q);
                err_add(&errs, msg);
            }

            uint64_t d0 = (uint64_t)jint(jshape->items[0], 0);
            uint64_t d1 = (uint64_t)jint(jshape->items[1], 0);
            uint64_t numel = d0 * d1;
            uint64_t nblk = (numel + (uint64_t)bs - 1ULL) / (uint64_t)bs;

            char wname[300];
            char scname[300];
            snprintf(wname, sizeof(wname), "%s.weight", stem);
            snprintf(scname, sizeof(scname), "%s.weight.int8_scale", stem);
            const TensorEntry *w_te = catalog_find(&cat, wname);
            const TensorEntry *sc_te = catalog_find(&cat, scname);
            if (!w_te || !sc_te) {
                char msg[768];
                snprintf(msg, sizeof(msg), "%s: missing %s", stem, !w_te ? wname : scname);
                err_add(&errs, msg);
                jnode_free(st_json);
                continue;
            }
            owned_flags[w_te - cat.tensors] = true;
            owned_flags[sc_te - cat.tensors] = true;
            bool sc_ok = check_f32_scales(&cat, sc_te, nblk, false, &errs);

            if (!is_keystone_pin) {
                if (strcmp(qtype, "int8_symmetric") != 0) {
                    char msg[512];
                    snprintf(msg, sizeof(msg), "%s: quant_type='%s' want 'int8_symmetric'", stem, qtype);
                    err_add(&errs, msg);
                }
                if (strcmp(w_te->dtype, "I8") != 0 || w_te->ndim != 2u ||
                    w_te->shape[0] != d0 || w_te->shape[1] != d1) {
                    char msg[512];
                    snprintf(msg, sizeof(msg), "%s: weight dtype/shape mismatch, want I8[%" PRIu64 ",%" PRIu64 "]", wname, d0, d1);
                    err_add(&errs, msg);
                } else {
                    uint8_t *qraw = catalog_read_tensor(&cat, w_te);
                    if (!qraw) {
                        err_add(&errs, "failed to read I8 weight tensor");
                    } else {
                        if (memchr(qraw, 0x80, (size_t)numel) != NULL) {
                            char msg[512];
                            snprintf(msg, sizeof(msg), "HARD_BLOCK: qmin=-127 violated (-128) in %s", wname);
                            err_add(&errs, msg);
                        } else if (do_expand && sc_ok) {
                            uint8_t *sraw = catalog_read_tensor(&cat, sc_te);
                            if (sraw) {
                                for (uint64_t idx = 0; idx < numel; ++idx) {
                                    int8_t qi = (int8_t)qraw[idx];
                                    float sv = read_f32_le(sraw + (idx / (uint64_t)bs) * 4ULL);
                                    double dv = fabs((double)qi * (double)sv);
                                    if (dv > expanded_max_abs) {
                                        expanded_max_abs = dv;
                                    }
                                }
                                expanded_elems += numel;
                                free(sraw);
                            }
                        }
                        free(qraw);
                    }
                }
            } else {
                if (strcmp(qtype, "mapped_int8") != 0) {
                    char msg[512];
                    snprintf(msg, sizeof(msg), "%s: quant_type='%s' want 'mapped_int8'", stem, qtype);
                    err_add(&errs, msg);
                }
                const char *plug_mode = jstr(jobj_get(st_json, "plug"), "");
                uint64_t half = (numel + 1ULL) / 2ULL;
                if (strcmp(w_te->dtype, "U8") != 0 || (w_te->end - w_te->begin) != half) {
                    char msg[512];
                    snprintf(msg, sizeof(msg), "%s: hole want U8 %" PRIu64 "B", wname, half);
                    err_add(&errs, msg);
                }
                char plname[300];
                snprintf(plname, sizeof(plname), "%s.weight.plug", stem);
                const TensorEntry *pl_te = catalog_find(&cat, plname);
                if (!pl_te) {
                    char msg[768];
                    snprintf(msg, sizeof(msg), "%s: missing %s", stem, plname);
                    err_add(&errs, msg);
                    jnode_free(st_json);
                    continue;
                }
                owned_flags[pl_te - cat.tensors] = true;

                if (strcmp(plug_mode, "bitplane") == 0) {
                    if (strcmp(pl_te->dtype, "U16") != 0 || (pl_te->end - pl_te->begin) != numel * (uint64_t)2) {
                        char msg[768];
                        snprintf(msg, sizeof(msg), "%s: bitplane plug want U16 %" PRIu64 "B", plname, numel * (uint64_t)2);
                        err_add(&errs, msg);
                    } else {
                        uint8_t *praw = catalog_read_tensor(&cat, pl_te);
                        uint8_t *hraw = catalog_read_tensor(&cat, w_te);
                        uint8_t *sraw = sc_ok ? catalog_read_tensor(&cat, sc_te) : NULL;
                        if (praw && hraw) {
                            bool hi_dirty = false;
                            for (uint64_t idx = 0; idx < numel; ++idx) {
                                uint16_t u16 = (uint16_t)((uint16_t)praw[idx * 2ULL] |
                                                          ((uint16_t)praw[idx * 2ULL + 1ULL] << 8u));
                                if ((u16 & 0xF000u) != 0u) {
                                    hi_dirty = true;
                                    break;
                                }
                            }
                            if (hi_dirty) {
                                char msg[512];
                                snprintf(msg, sizeof(msg), "%s: bitplane plug has non-zero upper 4 bits", plname);
                                err_add(&errs, msg);
                            } else if (do_expand && sraw) {
                                double *blk = (double *)malloc((size_t)bs * sizeof(double));
                                int8_t *qblk = (int8_t *)malloc((size_t)bs);
                                if (blk && qblk) {
                                    for (uint64_t b = 0; b < nblk; ++b) {
                                        uint64_t base = b * (uint64_t)bs;
                                        size_t cnt = (base + (uint64_t)bs <= numel)
                                                         ? (size_t)bs
                                                         : (size_t)(numel - base);
                                        for (size_t k = 0; k < cnt; ++k) {
                                            blk[k] = (double)keystone_inflate_bitplane_elem(hraw, praw, (size_t)(base + k));
                                        }
                                        float calc_sc = 1.0f;
                                        keystone_quantize_block_i8(blk, cnt, qblk, &calc_sc);
                                        float stored_sc = read_f32_le(sraw + b * 4ULL);
                                        float rel = fabsf(calc_sc - stored_sc) / (stored_sc > 1e-12f ? stored_sc : 1.0f);
                                        if (rel > 1e-5f) {
                                            char msg[512];
                                            snprintf(msg, sizeof(msg), "%s: bitplane Mode-A scale mismatch at block %" PRIu64, stem, b);
                                            err_add(&errs, msg);
                                            break;
                                        }
                                        for (size_t k = 0; k < cnt; ++k) {
                                            double dv = fabs((double)qblk[k] * (double)stored_sc);
                                            if (dv > expanded_max_abs) {
                                                expanded_max_abs = dv;
                                            }
                                        }
                                    }
                                    expanded_elems += numel;
                                }
                                free(blk);
                                free(qblk);
                            }
                        }
                        free(praw);
                        free(hraw);
                        free(sraw);
                    }
                } else if (strcmp(plug_mode, "nested") == 0) {
                    need_nf8_cells = true;
                    if (strcmp(pl_te->dtype, "U8") != 0 || (pl_te->end - pl_te->begin) != half) {
                        char msg[512];
                        snprintf(msg, sizeof(msg), "%s: nested plug want U8 %" PRIu64 "B", plname, half);
                        err_add(&errs, msg);
                    }
                    char amname[300];
                    char qmname[300];
                    snprintf(amname, sizeof(amname), "%s.weight.absmax", stem);
                    snprintf(qmname, sizeof(qmname), "%s.weight.quant_map", stem);
                    const TensorEntry *am_te = catalog_find(&cat, amname);
                    const TensorEntry *qm_te = catalog_find(&cat, qmname);
                    if (!am_te || !qm_te) {
                        char msg[768];
                        snprintf(msg, sizeof(msg), "%s: missing %s", stem, !am_te ? amname : qmname);
                        err_add(&errs, msg);
                    } else {
                        owned_flags[am_te - cat.tensors] = true;
                        owned_flags[qm_te - cat.tensors] = true;
                        bool am_ok = check_f32_scales(&cat, am_te, nblk, true, &errs);
                        if (strcmp(qm_te->dtype, "F32") != 0 || qm_te->ndim != 1u || qm_te->shape[0] != 16ULL) {
                            char msg[512];
                            snprintf(msg, sizeof(msg), "%s: want F32[16]", qmname);
                            err_add(&errs, msg);
                        } else {
                            uint8_t *qm_raw = catalog_read_tensor(&cat, qm_te);
                            if (qm_raw) {
                                for (int k = 0; k < 16; ++k) {
                                    if (read_f32_le(qm_raw + k * 4) != PIN_NF4_CODEBOOK[k]) {
                                        char msg[512];
                                        snprintf(msg, sizeof(msg), "%s: differs from canonical NF4_CODEBOOK", qmname);
                                        err_add(&errs, msg);
                                        break;
                                    }
                                }
                                free(qm_raw);
                            }
                        }
                        if (do_expand && sc_ok && am_ok) {
                            uint8_t *hraw = catalog_read_tensor(&cat, w_te);
                            uint8_t *praw = catalog_read_tensor(&cat, pl_te);
                            uint8_t *araw = catalog_read_tensor(&cat, am_te);
                            uint8_t *sraw = catalog_read_tensor(&cat, sc_te);
                            double *blk = (double *)malloc((size_t)bs * sizeof(double));
                            int8_t *qblk = (int8_t *)malloc((size_t)bs);
                            if (hraw && praw && araw && sraw && blk && qblk) {
                                for (uint64_t b = 0; b < nblk; ++b) {
                                    uint64_t base = b * (uint64_t)bs;
                                    size_t cnt = (base + (uint64_t)bs <= numel)
                                                     ? (size_t)bs
                                                     : (size_t)(numel - base);
                                    float am_val = read_f32_le(araw + b * 4ULL);
                                    for (size_t k = 0; k < cnt; ++k) {
                                        uint8_t hn = keystone_unpack_nibble_lo_hi(hraw, (size_t)(base + k));
                                        uint8_t pn = keystone_unpack_nibble_lo_hi(praw, (size_t)(base + k));
                                        blk[k] = (double)NF8_CELLS[hn][pn] * (double)am_val;
                                    }
                                    float calc_sc = 1.0f;
                                    keystone_quantize_block_i8(blk, cnt, qblk, &calc_sc);
                                    float stored_sc = read_f32_le(sraw + b * 4ULL);
                                    float rel = fabsf(calc_sc - stored_sc) / (stored_sc > 1e-12f ? stored_sc : 1.0f);
                                    if (rel > 1e-5f) {
                                        char msg[512];
                                        snprintf(msg, sizeof(msg), "%s: nested Mode-A scale mismatch at block %" PRIu64, stem, b);
                                        err_add(&errs, msg);
                                        break;
                                    }
                                    for (size_t k = 0; k < cnt; ++k) {
                                        double dv = fabs((double)qblk[k] * (double)stored_sc);
                                        if (dv > expanded_max_abs) {
                                            expanded_max_abs = dv;
                                        }
                                    }
                                }
                                expanded_elems += numel;
                            }
                            free(hraw);
                            free(praw);
                            free(araw);
                            free(sraw);
                            free(blk);
                            free(qblk);
                        }
                    }
                } else {
                    char msg[512];
                    snprintf(msg, sizeof(msg), "%s: invalid plug='%s' (want nested or bitplane)", stem, plug_mode);
                    err_add(&errs, msg);
                }
            }
            jnode_free(st_json);
        }

        if (n_linears == 0u) {
            err_add(&errs, "no quantized linears found for declared pin schema");
        }
        const JNode *n_conv_node = jobj_get(pj, "n_converted");
        if (n_conv_node && n_conv_node->type == J_INT && (size_t)n_conv_node->ival != n_linears) {
            char msg[256];
            snprintf(msg, sizeof(msg), "pin.json n_converted=%" PRId64 " != %zu linears", n_conv_node->ival, n_linears);
            err_add(&errs, msg);
        }

        if (need_nf8_cells) {
            const TensorEntry *ct = catalog_find(&cat, "_nf8_cells");
            if (!ct) {
                err_add(&errs, "_nf8_cells missing for nested keystone pin");
            } else {
                owned_flags[ct - cat.tensors] = true;
                if (strcmp(ct->dtype, "F32") != 0 || ct->ndim != 2u ||
                    ct->shape[0] != 16ULL || ct->shape[1] != 16ULL) {
                    err_add(&errs, "_nf8_cells: want F32[16,16]");
                } else {
                    uint8_t *craw = catalog_read_tensor(&cat, ct);
                    if (craw) {
                        bool mismatch = false;
                        for (int r = 0; r < 16 && !mismatch; ++r) {
                            for (int c = 0; c < 16; ++c) {
                                if (read_f32_le(craw + (r * 16 + c) * 4) != NF8_CELLS[r][c]) {
                                    mismatch = true;
                                    break;
                                }
                            }
                        }
                        if (mismatch) {
                            err_add(&errs, "_nf8_cells differs from canonical NF8_CELLS");
                        }
                        free(craw);
                    }
                }
            }
        }

        for (size_t i = 0; i < cat.n_tensors; ++i) {
            if (owned_flags[i]) {
                n_owned++;
                continue;
            }
            if (is_companion_tensor_name(cat.tensors[i].name)) {
                char msg[512];
                snprintf(msg, sizeof(msg), "%s: orphan companion tensor (no matching linear)", cat.tensors[i].name);
                err_add(&errs, msg);
            }
        }
        free(owned_flags);

        verify_arch_completeness(&cat, &arch, has_pre_ffn_norm, &errs);
    }

    bool manifest_checked = false;
    if (cat_ok) {
        verify_pin_manifest_sha256(
            pin_dir,
            schema,
            &cat,
            &arch,
            has_pre_ffn_norm,
            require_manifest,
            &manifest_checked,
            &errs
        );
    }

    bool ok = (errs.count == 0u);
    size_t n_passthrough = (cat.n_tensors >= n_owned) ? (cat.n_tensors - n_owned) : 0u;

    fputs("{\n", stdout);
    fprintf(stdout, "  \"ok\": %s,\n", ok ? "true" : "false");
    if (env_label) {
        fprintf(stdout, "  \"env\": ");
        json_print_escaped(stdout, env_label);
        fputs(",\n  \"active\": true,\n", stdout);
    }
    fputs("  \"pin\": ", stdout);
    json_print_escaped(stdout, pin_dir);
    fputs(",\n  \"schema\": ", stdout);
    json_print_escaped(stdout, schema);
    fputs(",\n  \"architecture\": ", stdout);
    json_print_escaped(stdout, arch.architecture);
    fputs(",\n  \"orch_adapter\": ", stdout);
    json_print_escaped(stdout, arch.orch_adapter);
    fputs(",\n  \"model_type\": ", stdout);
    json_print_escaped(stdout, arch.model_type);
    fprintf(stdout, ",\n  \"tie_word_embeddings\": %s,\n", tie_state_json_literal(arch.tie_state));
    fprintf(stdout, "  \"n_shards\": %u,\n", cat.n_shards);
    fprintf(stdout, "  \"n_tensors\": %zu,\n", cat.n_tensors);
    fprintf(stdout, "  \"n_linears\": %zu,\n", n_linears);
    fprintf(stdout, "  \"n_passthrough\": %zu,\n", n_passthrough);
    fprintf(stdout, "  \"manifest_sha256_verified\": %s", manifest_checked ? "true" : "false");
    if (do_expand && ok) {
        fprintf(
            stdout,
            ",\n  \"expanded\": {\"n_elem\": %" PRIu64 ", \"max_abs\": %.9g}",
            expanded_elems,
            expanded_max_abs
        );
    }
    fputs(",\n  \"errors\": [", stdout);
    for (size_t i = 0; i < errs.count; ++i) {
        if (i > 0u) {
            fputs(", ", stdout);
        }
        json_print_escaped(stdout, errs.items[i]);
    }
    fputs("]\n}\n", stdout);

    jnode_free(pj);
    catalog_free(&cat);
    err_free(&errs);
    return ok ? 0 : 3;
}

int main(int argc, char **argv) {
    const char *pin_dir = NULL;
    const char *expect_schema = NULL;
    bool do_expand = false;
    bool require_manifest = false;
    bool allow_legacy_requant = false;
    bool check_env = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--pin") == 0 && i + 1 < argc) {
            pin_dir = argv[++i];
        } else if (strcmp(argv[i], "--expect-schema") == 0 && i + 1 < argc) {
            expect_schema = argv[++i];
        } else if (strcmp(argv[i], "--expand") == 0) {
            do_expand = true;
        } else if (strcmp(argv[i], "--require-manifest") == 0) {
            require_manifest = true;
        } else if (strcmp(argv[i], "--allow-legacy-requant") == 0) {
            allow_legacy_requant = true;
        } else if (strcmp(argv[i], "--check-env") == 0) {
            check_env = true;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            fprintf(
                stdout,
                "usage: %s [--pin <dir> | <dir> | --check-env] [--expand] [--require-manifest] "
                "[--expect-schema <schema>] [--allow-legacy-requant]\n",
                argv[0]
            );
            return 0;
        } else if (argv[i][0] != '-' && !pin_dir) {
            pin_dir = argv[i];
        } else {
            fprintf(stderr, "HARD_BLOCK: unknown flag or argument '%s'\n", argv[i]);
            return 2;
        }
    }

    if (check_env) {
        const char *env_dir = getenv("ORCH_MAPPED_INT8_PIN");
        if (!env_dir || env_dir[0] == '\0') {
            fputs(
                "{\n"
                "  \"ok\": true,\n"
                "  \"env\": \"ORCH_MAPPED_INT8_PIN\",\n"
                "  \"active\": false,\n"
                "  \"mode\": \"default_unchanged\"\n"
                "}\n",
                stdout
            );
            return 0;
        }
        return run_verify_dir(
            env_dir,
            do_expand,
            require_manifest,
            false,
            PIN_SCHEMA_KEYSTONE_INT8,
            "ORCH_MAPPED_INT8_PIN"
        );
    }

    if (!pin_dir || pin_dir[0] == '\0') {
        fprintf(stderr, "HARD_BLOCK: pin_verify requires --pin <dir> or --check-env\n");
        return 2;
    }
    return run_verify_dir(
        pin_dir,
        do_expand,
        require_manifest,
        allow_legacy_requant,
        expect_schema,
        NULL
    );
}
