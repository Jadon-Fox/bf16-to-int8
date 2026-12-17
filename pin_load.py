"""Reference pin reader. Fail-closed ABI check + host dequant / Keystone Mode-A inflate.
What the orch loader (C) must accept and refuse, written down as code.
See PIN_ABI.md. Not orch hot path. Not train.
"""
from __future__ import annotations
import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import fast
from keystone import inflate
from nested_nf import NF8_CELLS, cells_flat, decode_nested
from nf4 import (
    NF4_CODEBOOK,
    decode_absmax,
    dequant_int8,
    dequant_nf4,
    pack_f32,
    quantize_int8_symmetric,
    unpack_f32,
    unpack_indices,
)
from safetensors_io import DTYPE_WIDTH, SafeTensorsFile, SafeTensorsSet

INT8_SCHEMAS = ("bf16_to_int8_pin_v1", "nf4_to_int8_pin_v1")
KEYSTONE_SCHEMA = "keystone_int8_pin_v1"
NF4_SCHEMA = "bf16_to_nf4_pin_v1"
NESTED_SCHEMA = "nested_nf8_pin_v1"
KNOWN_SCHEMAS = INT8_SCHEMAS + (KEYSTONE_SCHEMA, NF4_SCHEMA, NESTED_SCHEMA)

INT8_AUX = (".weight.int8_scale", ".weight.int8_state")
NF4_AUX = (".weight.absmax", ".weight.quant_map", ".weight.quant_state.bitsandbytes__nf4")
NF4_DQ_AUX = (".weight.nested_absmax", ".weight.nested_quant_map")
NESTED_AUX = (".weight.absmax", ".weight.quant_map", ".weight.nf8_plug", ".weight.nested_state")
KEYSTONE_BASE_AUX = (".weight.plug", ".weight.int8_scale", ".weight.keystone_state")
KEYSTONE_NESTED_EXTRA_AUX = (".weight.absmax", ".weight.quant_map")

ALL_AUX_SUFFIXES = (
    INT8_AUX
    + NESTED_AUX
    + NF4_AUX
    + NF4_DQ_AUX
    + KEYSTONE_BASE_AUX
    + (".weight.quant_state.bitsandbytes__fp4", ".weight.quant_state")
)


class PinError(ValueError):
    pass


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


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


def _json_tensor(st: SafeTensorsSet, name: str) -> dict:
    raw = st.read_bytes(name)
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise PinError(f"{name}: not UTF-8 JSON ({e})") from e
    if not isinstance(obj, dict):
        raise PinError(f"{name}: JSON is not an object")
    return obj


def _resolve_pin_shards(pin_dir: Path) -> List[Path]:
    mf = pin_dir / "model.safetensors"
    idx = pin_dir / "model.safetensors.index.json"
    if idx.is_file():
        try:
            idx_obj = json.loads(idx.read_text())
        except json.JSONDecodeError as e:
            raise PinError(f"{idx}: invalid JSON ({e})") from e
        wmap = idx_obj.get("weight_map")
        if not isinstance(wmap, dict) or not wmap:
            raise PinError(f"{idx}: empty or invalid weight_map")
        names = sorted(set(str(v) for v in wmap.values()))
        paths: List[Path] = []
        for n in names:
            if not n or "/" in n or "\\" in n or ".." in n:
                raise PinError(f"{idx}: shard path must be bare filename ({n!r})")
            p = pin_dir / n
            if not p.is_file():
                raise PinError(f"missing shard {p}")
            paths.append(p)
        return paths
    if not mf.is_file():
        raise PinError(f"missing {mf}")
    return [mf]


class Pin:
    """Open pin directory. `stems` are the quantized linears (without `.weight`)."""

    def __init__(self, pin_dir: Path):
        self.dir = Path(pin_dir)
        pj = self.dir / "pin.json"
        if not pj.is_file():
            raise PinError(f"missing {pj}")
        try:
            self.meta = json.loads(pj.read_text())
        except json.JSONDecodeError as e:
            raise PinError(f"pin.json is not JSON ({e})") from e
        if not isinstance(self.meta, dict):
            raise PinError("pin.json is not a JSON object")
        self.schema = str(self.meta.get("schema") or "")
        if self.schema not in KNOWN_SCHEMAS:
            raise PinError(f"pin.json schema={self.schema!r} not one of {list(KNOWN_SCHEMAS)}")

        self.shard_paths = _resolve_pin_shards(self.dir)
        opened: List[SafeTensorsFile] = []
        try:
            for sp in self.shard_paths:
                opened.append(SafeTensorsFile(str(sp)))
            self.st = SafeTensorsSet(opened)
        except (OSError, ValueError, KeyError, TypeError, IndexError, struct.error) as e:
            for f in opened:
                f.close()
            raise PinError(
                f"{self.shard_paths[0]}: unreadable safetensors header ({type(e).__name__}: {e})"
            ) from e

        if self.schema in INT8_SCHEMAS:
            self.kind, aux, tag = "int8", INT8_AUX, ".weight.int8_state"
        elif self.schema == KEYSTONE_SCHEMA:
            self.kind, aux, tag = "mapped-int8", KEYSTONE_BASE_AUX, ".weight.keystone_state"
        elif self.schema == NF4_SCHEMA:
            self.kind, aux, tag = "nf4", NF4_AUX, ".weight.quant_state.bitsandbytes__nf4"
        else:
            self.kind, aux, tag = "nested-nf8", NESTED_AUX, ".weight.nested_state"
        self._aux = aux
        self._tag = tag
        self.stems = sorted(n[: -len(tag)] for n in self.st.names() if n.endswith(tag))

    def close(self) -> None:
        self.st.close()

    def __enter__(self) -> "Pin":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def owned(self) -> set:
        out = set()
        for s in self.stems:
            out.add(s + ".weight")
            extras = self._aux + (KEYSTONE_NESTED_EXTRA_AUX if self.kind == "mapped-int8" else NF4_DQ_AUX)
            out.update(s + a for a in extras if s + a in self.st.tensors)
        if self.kind == "nested-nf8" or (self.kind == "mapped-int8" and "_nf8_cells" in self.st.tensors):
            out.add("_nf8_cells")
        return out

    def passthrough(self) -> List[str]:
        own = self.owned()
        return sorted(n for n in self.st.names() if n not in own)

    def state(self, stem: str) -> dict:
        return _json_tensor(self.st, stem + self._tag)

    def check_stem(self, stem: str) -> List[str]:
        """ABI errors for one linear. Empty list = loads."""
        errs: List[str] = []
        t = self.st.tensors
        for a in ("",) + self._aux:
            if stem + (a or ".weight") not in t:
                errs.append(f"{stem}: missing {stem}{a or '.weight'}")
        if errs:
            return errs
        try:
            state = self.state(stem)
        except PinError as e:
            return [str(e)]
        shape = state.get("shape")
        bs = state.get("blocksize")
        if not (isinstance(shape, list) and len(shape) == 2 and all(isinstance(d, int) and d > 0 for d in shape)):
            return [f"{stem}: state.shape={shape!r} is not [out, in]"]
        if not (isinstance(bs, int) and bs > 0):
            return [f"{stem}: state.blocksize={bs!r} is not a positive int"]
        n = shape[0] * shape[1]
        nblk = (n + bs - 1) // bs
        w = t[stem + ".weight"]

        if self.kind == "int8":
            if state.get("quant_type") != "int8_symmetric":
                errs.append(f"{stem}: quant_type={state.get('quant_type')!r} want int8_symmetric")
            if w.dtype != "I8" or tuple(w.shape) != tuple(shape):
                errs.append(f"{stem}.weight: {w.dtype}{list(w.shape)} want I8{shape}")
            else:
                q_bytes = self.st.read_bytes(stem + ".weight")
                if b"\x80" in q_bytes:
                    errs.append(f"{stem}.weight: qmin=-127 violated (-128 / 0x80 byte present)")
            sc = t[stem + ".weight.int8_scale"]
            if sc.dtype != "F32" or tuple(sc.shape) != (nblk,):
                errs.append(f"{stem}.weight.int8_scale: {sc.dtype}{list(sc.shape)} want F32[{nblk}]")
            else:
                bad = [
                    v
                    for v in unpack_f32(self.st.read_bytes(stem + ".weight.int8_scale"))
                    if not (v > 0.0 and v < float("inf"))
                ]
                if bad:
                    errs.append(f"{stem}.weight.int8_scale: {len(bad)} non-positive/non-finite scales")
        elif self.kind == "mapped-int8":
            if state.get("quant_type") != "mapped_int8":
                errs.append(f"{stem}: quant_type={state.get('quant_type')!r} want mapped_int8")
            src_q = str(state.get("src_quant") or "").lower()
            if src_q in ("nf4", "fp4", "bitsandbytes"):
                errs.append(f"HARD_BLOCK: {stem}: NF4/4-bit source {src_q!r} forbidden in keystone_int8_pin_v1")
            plug_mode = str(state.get("plug") or "")
            if plug_mode not in ("nested", "bitplane"):
                errs.append(f"{stem}: plug={plug_mode!r} want nested or bitplane")
            half = (n + 1) // 2
            if w.dtype != "U8" or w.nbytes != half:
                errs.append(f"{stem}.weight: {w.dtype} {w.nbytes}B want U8 {half}B packed hole")
            sc = t[stem + ".weight.int8_scale"]
            if sc.dtype != "F32" or tuple(sc.shape) != (nblk,):
                errs.append(f"{stem}.weight.int8_scale: {sc.dtype}{list(sc.shape)} want F32[{nblk}]")
            else:
                bad = [
                    v
                    for v in unpack_f32(self.st.read_bytes(stem + ".weight.int8_scale"))
                    if not (v > 0.0 and v < float("inf"))
                ]
                if bad:
                    errs.append(f"{stem}.weight.int8_scale: {len(bad)} non-positive/non-finite scales")
            pl = t[stem + ".weight.plug"]
            if plug_mode == "bitplane":
                if pl.dtype != "U16" or pl.nbytes != n * 2:
                    errs.append(f"{stem}.weight.plug: {pl.dtype} {pl.nbytes}B want U16 {n * 2}B")
                for extra in KEYSTONE_NESTED_EXTRA_AUX:
                    if stem + extra in t:
                        errs.append(f"{stem}{extra}: unexpected nested aux on bitplane pin")
            elif plug_mode == "nested":
                if pl.dtype != "U8" or pl.nbytes != half:
                    errs.append(f"{stem}.weight.plug: {pl.dtype} {pl.nbytes}B want U8 {half}B")
                for extra in KEYSTONE_NESTED_EXTRA_AUX:
                    if stem + extra not in t:
                        errs.append(f"{stem}: missing {stem}{extra}")
                if stem + ".weight.absmax" in t:
                    am = t[stem + ".weight.absmax"]
                    if am.dtype != "F32" or tuple(am.shape) != (nblk,):
                        errs.append(f"{stem}.weight.absmax: {am.dtype}{list(am.shape)} want F32[{nblk}]")
                if stem + ".weight.quant_map" in t:
                    qm = t[stem + ".weight.quant_map"]
                    if qm.dtype != "F32" or tuple(qm.shape) != (16,):
                        errs.append(f"{stem}.weight.quant_map: {qm.dtype}{list(qm.shape)} want F32[16]")
        else:
            want_q = "nf4" if self.kind == "nf4" else "nested_nf8"
            if state.get("quant_type") != want_q:
                errs.append(f"{stem}: quant_type={state.get('quant_type')!r} want {want_q}")
            half = (n + 1) // 2
            if w.dtype != "U8" or w.nbytes != half:
                errs.append(f"{stem}.weight: {w.dtype} {w.nbytes}B want U8 {half}B packed nibbles")
            am = t[stem + ".weight.absmax"]
            dq = am.dtype == "U8" and all(stem + a in t for a in NF4_DQ_AUX)
            if dq:
                if am.nbytes != nblk:
                    errs.append(f"{stem}.weight.absmax: U8 {am.nbytes}B want {nblk}B (double quant)")
            elif am.dtype != "F32" or tuple(am.shape) != (nblk,):
                errs.append(f"{stem}.weight.absmax: {am.dtype}{list(am.shape)} want F32[{nblk}]")
            qm = t[stem + ".weight.quant_map"]
            if qm.dtype != "F32" or tuple(qm.shape) != (16,):
                errs.append(f"{stem}.weight.quant_map: {qm.dtype}{list(qm.shape)} want F32[16]")
            if self.kind == "nested-nf8":
                pl = t[stem + ".weight.nf8_plug"]
                if pl.dtype != "U8" or pl.nbytes != half:
                    errs.append(f"{stem}.weight.nf8_plug: {pl.dtype} {pl.nbytes}B want U8 {half}B")
        return errs

    def check_layout(self) -> List[str]:
        """Data offsets must tile each shard's data section exactly: start at 0,
        no gaps or overlaps, end at the file's last byte."""
        for f in self.st.files:
            data_len = os.path.getsize(f.path) - f.data_start
            pos = 0
            for info in sorted(f.tensors.values(), key=lambda i: i.data_offsets):
                a, b = info.data_offsets
                if a != pos or b < a:
                    return [f"{info.name}: data_offsets [{a}, {b}] do not follow previous end {pos}"]
                pos = b
            if pos != data_len:
                bname = os.path.basename(f.path)
                return [
                    f"{bname}: data section is {data_len}B but offsets end at {pos}B"
                    + (" (truncated?)" if data_len < pos else "")
                ]
        return []

    def _check_config_and_manifest(self) -> List[str]:
        errs: List[str] = []
        cfg_p = self.dir / "config.json"
        if cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text())
            except json.JSONDecodeError as e:
                errs.append(f"config.json: invalid JSON ({e})")
                cfg = None
            if isinstance(cfg, dict):
                q = cfg.get("quantization_config")
                if isinstance(q, dict):
                    q_method = str(q.get("quant_method") or "").lower()
                    if self.kind in ("int8", "mapped-int8") and (
                        q_method in ("bitsandbytes", "nf4", "fp4", "bnb", "bf16_to_nf4_pin")
                        or bool(q.get("load_in_4bit"))
                        or bool(q.get("bnb_4bit_quant_type"))
                    ):
                        errs.append(
                            f"HARD_BLOCK: config.json quantization_config={q_method!r} (4-bit/NF4) "
                            f"pretending to be {self.schema}"
                        )
                    q_schema = q.get("schema")
                    if q_schema and q_schema != self.schema:
                        errs.append(
                            f"config.json quantization_config.schema={q_schema!r} != pin.json {self.schema!r}"
                        )

        if self.kind == "mapped-int8":
            if bool((self.meta.get("policy") or {}).get("allow_requant")):
                errs.append("HARD_BLOCK: keystone_int8_pin_v1 forbids allow_requant=true")
            src_kinds = [str(k).lower() for k in (self.meta.get("src_kinds") or [])]
            if any(k in ("nf4", "fp4", "nf4_copy") for k in src_kinds):
                errs.append(f"HARD_BLOCK: keystone_int8_pin_v1 forbids NF4 src_kinds={src_kinds}")
            vm_p = self.dir / "vram_map.json"
            if not vm_p.is_file():
                errs.append("vram_map.json missing for keystone_int8_pin_v1")
            else:
                try:
                    vm = json.loads(vm_p.read_text())
                    if not isinstance(vm, dict) or vm.get("schema") != "vram_map_v1":
                        errs.append("vram_map.json: schema must be 'vram_map_v1'")
                except json.JSONDecodeError as e:
                    errs.append(f"vram_map.json: invalid JSON ({e})")

        pm_p = self.dir / "pin_manifest.json"
        if pm_p.is_file():
            try:
                pm = json.loads(pm_p.read_text())
            except json.JSONDecodeError as e:
                errs.append(f"pin_manifest.json: invalid JSON ({e})")
                pm = None
            if isinstance(pm, dict):
                if pm.get("schema") != "pin_manifest_v1":
                    errs.append(f"pin_manifest.json: schema={pm.get('schema')!r} want 'pin_manifest_v1'")
                if pm.get("pin_schema") != self.schema:
                    errs.append(
                        f"pin_manifest.json: pin_schema={pm.get('pin_schema')!r} != {self.schema!r}"
                    )
                for sh in pm.get("output_shards") or []:
                    sf = self.dir / str(sh.get("file") or "")
                    if not sf.is_file():
                        errs.append(f"pin_manifest.json: missing shard {sf.name}")
                    elif _sha256_file(sf) != sh.get("sha256"):
                        errs.append(f"pin_manifest.json: shard {sf.name} SHA-256 mismatch")
                for sf_entry in pm.get("side_files") or []:
                    sf = self.dir / str(sf_entry.get("file") or "")
                    if not sf.is_file():
                        errs.append(f"pin_manifest.json: missing side file {sf.name}")
                    elif _sha256_file(sf) != sf_entry.get("sha256"):
                        errs.append(f"pin_manifest.json: side file {sf.name} SHA-256 mismatch")
                for ten in pm.get("tensors") or []:
                    tname = str(ten.get("name") or "")
                    if tname not in self.st.tensors:
                        errs.append(f"pin_manifest.json: tensor {tname} missing in safetensors")
                        continue
                    got_sha = _sha256_bytes(self.st.read_bytes(tname))
                    if got_sha != ten.get("sha256"):
                        errs.append(f"pin_manifest.json: tensor {tname} SHA-256 mismatch")
        return errs

    def check(self) -> List[str]:
        errs: List[str] = self.check_layout()
        if errs:
            return errs
        for name, info in self.st.tensors.items():
            if info.dtype not in DTYPE_WIDTH:
                errs.append(f"{name}: unknown dtype {info.dtype}")
            elif info.nbytes != _numel(info.shape) * DTYPE_WIDTH[info.dtype]:
                errs.append(f"{name}: {info.nbytes}B does not match {info.dtype}{list(info.shape)}")
        if not self.stems:
            errs.append(f"no quantized linears for schema {self.schema}")
        need_nf8_cells = self.kind == "nested-nf8"
        for s in self.stems:
            errs.extend(self.check_stem(s))
            if self.kind == "mapped-int8":
                try:
                    if self.state(s).get("plug") == "nested":
                        need_nf8_cells = True
                except PinError:
                    pass
        if need_nf8_cells:
            c = self.st.tensors.get("_nf8_cells")
            if c is None:
                errs.append("_nf8_cells missing")
            elif c.dtype != "F32" or tuple(c.shape) != (16, 16):
                errs.append(f"_nf8_cells: {c.dtype}{list(c.shape)} want F32[16,16]")
            else:
                got = unpack_f32(self.st.read_bytes("_nf8_cells"))
                want = unpack_f32(pack_f32(cells_flat()))
                if got != want:
                    errs.append("_nf8_cells differs from nested_nf.NF8_CELLS (do not hand-edit)")
        own = self.owned()
        for n in self.st.names():
            if n in own:
                continue
            if n.endswith(ALL_AUX_SUFFIXES):
                errs.append(f"{n}: orphan aux tensor (no matching linear)")
        n_conv = self.meta.get("n_converted")
        if isinstance(n_conv, int) and self.meta.get("dest") != "nf4" and n_conv != len(self.stems):
            errs.append(f"pin.json n_converted={n_conv} but model has {len(self.stems)} linears")
        errs.extend(self._check_config_and_manifest())
        return errs

    def inflate_mapped_int8(self, stem: str) -> Tuple[bytes, List[float]]:
        """Mode-A L0 expand-at-load for keystone_int8_pin_v1: inflate hole+plug -> (q8_bytes, f32_scales)."""
        if self.kind != "mapped-int8":
            raise PinError(f"inflate_mapped_int8 requires mapped-int8 pin, got {self.kind}")
        state = self.state(stem)
        shape, bs = state["shape"], int(state["blocksize"])
        n = int(shape[0]) * int(shape[1])
        plug_mode = str(state["plug"])
        hole = self.st.read_bytes(stem + ".weight")
        plug = self.st.read_bytes(stem + ".weight.plug")
        stored_scales = unpack_f32(self.st.read_bytes(stem + ".weight.int8_scale"))
        if fast.available():
            if plug_mode == "bitplane":
                rec = fast.inflate_bf16(hole, plug, n)
            else:
                absmax = unpack_f32(self.st.read_bytes(stem + ".weight.absmax"))
                rec = fast.decode_nested(
                    fast.unpack_nibbles(hole, n),
                    fast.unpack_nibbles(plug, n),
                    absmax,
                    NF8_CELLS,
                    bs,
                )
            q_np, _ = fast.quantize_int8(rec, blocksize=bs)
            return q_np.tobytes(), stored_scales
        if plug_mode == "bitplane":
            rec_list = inflate(hole, plug, n)
        else:
            absmax = unpack_f32(self.st.read_bytes(stem + ".weight.absmax"))
            rec_list = decode_nested(unpack_indices(hole, n), unpack_indices(plug, n), absmax, bs)
        q8, _ = quantize_int8_symmetric(rec_list, blocksize=bs)
        return bytes(q8), stored_scales

    def dequant(self, stem: str):
        """f32 values of one linear, row-major (numpy f64 array if available, else list)."""
        state = self.state(stem)
        shape, bs = state["shape"], int(state["blocksize"])
        n = int(shape[0]) * int(shape[1])
        raw = self.st.read_bytes(stem + ".weight")
        if self.kind == "int8":
            scales = unpack_f32(self.st.read_bytes(stem + ".weight.int8_scale"))
            if fast.available():
                return fast.dequant_int8(fast.np.frombuffer(raw, dtype=fast.np.int8), scales, bs)
            return dequant_int8(raw, scales, bs)
        if self.kind == "mapped-int8":
            q8, scales = self.inflate_mapped_int8(stem)
            if fast.available():
                return fast.dequant_int8(fast.np.frombuffer(q8, dtype=fast.np.int8), scales, bs)
            return dequant_int8(q8, scales, bs)
        if self.st.tensors[stem + ".weight.absmax"].dtype == "U8":
            absmax = decode_absmax(
                self.st.read_bytes(stem + ".weight.absmax"),
                absmax_is_u8=True,
                nested_quant_map=unpack_f32(self.st.read_bytes(stem + ".weight.nested_quant_map")),
                nested_absmax=unpack_f32(self.st.read_bytes(stem + ".weight.nested_absmax")),
                nested_offset=float(state.get("nested_offset") or 0.0),
                nested_blocksize=int(state.get("nested_blocksize") or 256),
            )
        else:
            absmax = unpack_f32(self.st.read_bytes(stem + ".weight.absmax"))
        if self.kind == "nf4":
            cb = unpack_f32(self.st.read_bytes(stem + ".weight.quant_map"))
            if fast.available():
                return fast.dequant_nf4(raw, absmax, n, bs, codebook=cb)
            return dequant_nf4(raw, absmax, n, bs, codebook=cb)
        plug = self.st.read_bytes(stem + ".weight.nf8_plug")
        if fast.available():
            return fast.decode_nested(
                fast.unpack_nibbles(raw, n),
                fast.unpack_nibbles(plug, n),
                absmax,
                NF8_CELLS,
                bs,
            )
        return decode_nested(unpack_indices(raw, n), unpack_indices(plug, n), absmax, bs)


def verify_pin(
    pin_dir: Path,
    *,
    expand: bool = False,
    expect_schema: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed ABI report. ok=False lists every error found."""
    try:
        pin = Pin(pin_dir)
    except PinError as e:
        return {"ok": False, "pin": str(pin_dir), "errors": [str(e)]}
    with pin:
        errs = pin.check()
        if expect_schema and pin.schema != expect_schema:
            errs.insert(
                0,
                f"HARD_BLOCK: pin.json schema={pin.schema!r} want {expect_schema!r}",
            )
        report: Dict[str, Any] = {
            "ok": not errs,
            "pin": str(pin_dir),
            "schema": pin.schema,
            "kind": pin.kind,
            "n_linears": len(pin.stems),
            "n_passthrough": len(pin.passthrough()),
            "errors": errs,
        }
        if expand and not errs:
            n_elem = 0
            amax = 0.0
            for s in pin.stems:
                v = pin.dequant(s)
                n_elem += len(v)
                if len(v):
                    m = float(abs(v).max()) if fast.available() else max(abs(x) for x in v)
                    amax = max(amax, m)
            report["expanded"] = {"n_elem": n_elem, "max_abs": amax}
    return report


def verify_mapped_int8_env(*, expand: bool = True) -> Dict[str, Any]:
    """Issue #8 opt-in ORCH_MAPPED_INT8_PIN loader L0 check.
    Unset = default path bit-identical (active=False, ok=True).
    Set = fail-closed keystone_int8_pin_v1 check + optional Mode-A expand.
    """
    env_val = os.environ.get("ORCH_MAPPED_INT8_PIN", "").strip()
    if not env_val:
        return {
            "ok": True,
            "env": "ORCH_MAPPED_INT8_PIN",
            "active": False,
            "mode": "default_unchanged",
        }
    rep = verify_pin(Path(env_val), expand=expand, expect_schema=KEYSTONE_SCHEMA)
    rep["env"] = "ORCH_MAPPED_INT8_PIN"
    rep["active"] = True
    rep["mode"] = "keystone_mode_a_expand" if expand else "keystone_header_gate"
    return rep
