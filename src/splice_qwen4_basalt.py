#!/usr/bin/env python3
"""
Lossless GDN-SAPO Surgical Splicer for Published `--one-copy` Qwen4 `.basalt` Packs.

Solves all three blockers of stock `jesdga95/basalt` `tools/convert/convert.py --dense-i8 only --splice`
when starting from a published `--one-copy` `Qwen4-35B-A3B-NVFP4.basalt` pack:
  1. Accepts an existing `--one-copy` `.basalt` pack that already contains `dense_i8` (and no longer
     keeps duplicate Q6_K/Q8_0 dense matrices in `gguf`).
  2. Updates BOTH:
     - All `3 * N_gdn` (`90` on Qwen4-35B-A3B) GDN matrix projections inside `dense_i8`:
       `blk.<L>.attn_qkv.weight` (`in_proj_qkv`, `vrows`),
       `blk.<L>.attn_gate.weight` (`in_proj_z`, `zrows`),
       `blk.<L>.ssm_out.weight` (`out_proj`, `vcols`),
       preserving the EXACT key set of `base_meta["dense_i8"]["tensors"]` (zero `--one-copy` bloat!).
     - All `2 * N_gdn` (`60` on Qwen4-35B-A3B) GDN decay/update gate projections inside `dense`:
       `blk.<L>.ssm_alpha.weight` (`in_proj_a`, `heads` BF16),
       `blk.<L>.ssm_beta.weight` (`in_proj_b`, `heads` BF16),
       spliced in-place inside the `dense` float pool with exact `"heads"` value-head permutation
       and ZERO `dense.index` offset shift!
  3. Streams 100% untouched sections (`experts`, `experts.layout`, `gguf`, `head_i8`, `hc_fp8`,
     `dflash2`, `mtp/*`, `vision/*`, `dense.index`, etc.) byte-for-byte with SHA-256 verification,
     then runs a full post-write cryptographic self-verifier (`verify_basalt_splice`) proving:
     - Every `.basalt` v2 section passes on-disk SHA-256 verification (optionally cross-checked with
       `jesdga95/basalt`'s `tools/model_file.py` when `--basalt-repo` is supplied).
     - Every untouched section and every untouched tensor inside `dense_i8` and `dense` is 100.00%
       SHA-256 bit-identical to the donor `.basalt` pack.
     - All `5 * N_gdn` (`150/150` on Qwen4-35B-A3B) spliced GDN tensors match the merged HF BF16
       checkpoint byte-for-byte after exact GGUF/Basalt value-head permutation and INT8/BF16 encoding.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ==============================================================================
# 1. Exact `.basalt` v2 Wire Format (matches jesdga95/basalt tools/model_file.py)
# ==============================================================================
MAGIC = b"BASALTMF"
VERSION = 2
SECTION_ALIGN = 2 << 20        # 2 MiB section alignment
HEADER_BYTES = 64 << 10        # 64 KiB header table
TENSOR_ALIGN = 4096
I8_ALIGN = 256
F16_MIN_NORMAL = 2.0 ** -14
HEADER = struct.Struct("<8sIIQ40s")       # 64 bytes
ENTRY = struct.Struct("<64sQQ32s16s")    # 128 bytes
MAX_SECTIONS = (HEADER_BYTES - HEADER.size) // ENTRY.size
COPY_CHUNK = 32 << 20          # 32 MiB streaming I/O buffer

I8_SCALE_TYPES: Dict[str, Any] = {"fp32": np.float32, "fp16": np.float16}

# Exact HF <-> Basalt mapping for all 5 GDN-SAPO linear projections per GDN layer
GDN_DENSE_I8_SPECS: Dict[str, Tuple[str, str]] = {
    "attn_qkv.weight":  ("linear_attn.in_proj_qkv.weight", "vrows"),
    "attn_gate.weight": ("linear_attn.in_proj_z.weight",   "zrows"),
    "ssm_out.weight":   ("linear_attn.out_proj.weight",    "vcols"),
}

GDN_DENSE_BF16_SPECS: Dict[str, Tuple[str, str]] = {
    "ssm_alpha.weight": ("linear_attn.in_proj_a.weight", "heads"),
    "ssm_beta.weight":  ("linear_attn.in_proj_b.weight", "heads"),
}

_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def _align(n: int, align: int = SECTION_ALIGN) -> int:
    return (n + align - 1) // align * align


class BasaltFile:
    """Read-only `.basalt` v2 container reader (wire-identical to basalt tools/model_file.py)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            head = f.read(HEADER_BYTES)
        if len(head) < HEADER.size:
            raise ValueError(f"{self.path}: truncated header")
        magic, version, n, file_bytes, _ = HEADER.unpack_from(head, 0)
        if magic != MAGIC:
            raise ValueError(f"{self.path}: not a .basalt file (bad magic {magic!r})")
        if version != VERSION:
            raise ValueError(f"{self.path}: unsupported .basalt version {version} (expected {VERSION})")
        actual_size = os.path.getsize(self.path)
        if actual_size < file_bytes:
            raise ValueError(f"{self.path}: truncated ({actual_size} < {file_bytes} bytes)")
        self.version = version
        self.file_bytes = file_bytes
        self.sections: Dict[str, Tuple[int, int, bytes]] = {}
        for i in range(n):
            raw_name, off, size, digest, _ = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
            self.sections[raw_name.rstrip(b"\0").decode("utf-8")] = (off, size, digest)

    def names(self) -> List[str]:
        return list(self.sections.keys())

    def section(self, name: str) -> Tuple[int, int]:
        off, size, _ = self.sections[name]
        return off, size

    def digest(self, name: str) -> bytes:
        return self.sections[name][2]

    def read(self, name: str) -> bytes:
        off, size = self.section(name)
        with open(self.path, "rb") as f:
            f.seek(off)
            data = f.read(size)
        if len(data) != size:
            raise IOError(f"{self.path}: short read on section {name}")
        return data

    def read_slice(self, name: str, rel_off: int, size: int) -> bytes:
        sec_off, sec_size = self.section(name)
        if rel_off < 0 or rel_off + size > sec_size:
            raise ValueError(f"{self.path}: slice [{rel_off}, {rel_off + size}) out of bounds for {name} ({sec_size})")
        with open(self.path, "rb") as f:
            f.seek(sec_off + rel_off)
            data = f.read(size)
        if len(data) != size:
            raise IOError(f"{self.path}: short slice read on {name}")
        return data

    def verify(self, name: str) -> bool:
        off, size, expected = self.sections[name]
        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            f.seek(off)
            left = size
            while left > 0:
                chunk = f.read(min(COPY_CHUNK, left))
                if not chunk:
                    return False
                h.update(chunk)
                left -= len(chunk)
        return h.digest() == expected


class BasaltWriter:
    """Streaming `.basalt` v2 container writer (wire-identical to basalt tools/model_file.py)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.f = open(self.path, "wb")
        try:
            self.f.write(b"\0" * HEADER_BYTES)
        except BaseException:
            self.f.close()
            raise
        self.entries: List[Tuple[str, int, int, bytes]] = []

    def _start(self, name: str) -> int:
        if len(name.encode("utf-8")) >= 64:
            raise ValueError(f"section name too long: {name}")
        if any(e[0] == name for e in self.entries):
            raise ValueError(f"duplicate section: {name}")
        if len(self.entries) >= MAX_SECTIONS:
            raise ValueError("too many sections")
        off = _align(self.f.tell(), SECTION_ALIGN)
        pad = off - self.f.tell()
        if pad:
            self.f.write(b"\0" * pad)
        return off

    def add_bytes(self, name: str, data: bytes) -> bytes:
        off = self._start(name)
        self.f.write(data)
        dig = hashlib.sha256(data).digest()
        self.entries.append((name, off, len(data), dig))
        return dig

    def add_file(self, name: str, src: str | Path, offset: int = 0, size: Optional[int] = None) -> bytes:
        off = self._start(name)
        h = hashlib.sha256()
        left = (os.path.getsize(src) - offset) if size is None else size
        written = 0
        with open(src, "rb") as s:
            s.seek(offset)
            while left > 0:
                chunk = s.read(min(COPY_CHUNK, left))
                if not chunk:
                    raise IOError(f"{src}: short read")
                h.update(chunk)
                self.f.write(chunk)
                left -= len(chunk)
                written += len(chunk)
        dig = h.digest()
        self.entries.append((name, off, written, dig))
        return dig

    def add_chunks(self, name: str, chunks: Iterable[bytes]) -> Tuple[int, bytes]:
        off = self._start(name)
        h = hashlib.sha256()
        written = 0
        for chunk in chunks:
            if not chunk:
                continue
            h.update(chunk)
            self.f.write(chunk)
            written += len(chunk)
        dig = h.digest()
        self.entries.append((name, off, written, dig))
        return written, dig

    def close(self) -> None:
        end = self.f.tell()
        self.f.seek(0)
        self.f.write(HEADER.pack(MAGIC, VERSION, len(self.entries), end, b"\0" * 40))
        for name, off, size, digest in self.entries:
            self.f.write(ENTRY.pack(name.encode("utf-8"), off, size, digest, b"\0" * 16))
        self.f.flush()
        self.f.close()


# ==============================================================================
# 2. Zero-RAM Safetensors Reader & Exact GDN Permutation / INT8 Math
# ==============================================================================
class HFSafetensorsCheckpoint:
    """Zero-RAM header-indexed reader for single or sharded HF BF16 safetensors checkpoints."""

    def __init__(self, ckpt_dir: str | Path):
        self.dir = Path(ckpt_dir)
        cfg_path = self.dir / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing config.json in {self.dir}")
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.text_config: Dict[str, Any] = self.config.get("text_config", self.config)

        self.k_heads = int(self.text_config["linear_num_key_heads"])
        self.v_heads = int(self.text_config["linear_num_value_heads"])
        self.head_dim = int(self.text_config["linear_key_head_dim"])
        v_head_dim = int(self.text_config.get("linear_value_head_dim", self.head_dim))
        if v_head_dim != self.head_dim or (self.v_heads % self.k_heads) != 0:
            raise ValueError(
                f"Incompatible GDN head geometry: k_heads={self.k_heads}, v_heads={self.v_heads}, "
                f"k_dim={self.head_dim}, v_dim={v_head_dim}"
            )
        self.gdn_first = 2 * self.k_heads * self.head_dim

        # Index all safetensors files in the checkpoint directory
        self.tensors: Dict[str, Tuple[Path, int, str, List[int], int]] = {}
        idx_path = self.dir / "model.safetensors.index.json"
        if idx_path.is_file():
            wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            shard_paths = sorted({self.dir / rel for rel in wmap.values()})
        else:
            shard_paths = sorted(self.dir.glob("*.safetensors"))
        if not shard_paths:
            raise FileNotFoundError(f"No .safetensors files found in {self.dir}")

        for sp in shard_paths:
            with open(sp, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            data_base = 8 + hlen
            for name, info in hdr.items():
                if name == "__metadata__":
                    continue
                s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                self.tensors[name] = (sp, data_base + s0, str(info["dtype"]), [int(d) for d in info["shape"]], s1 - s0)

    def resolve_key(self, layer_idx: int, hf_suffix: str) -> str:
        """Resolve both Qwen4 VL (`model.language_model.layers.L.*`) and text-only (`model.layers.L.*`) keys."""
        candidates = (
            f"model.language_model.layers.{layer_idx}.{hf_suffix}",
            f"model.layers.{layer_idx}.{hf_suffix}",
        )
        for key in candidates:
            if key in self.tensors:
                return key
        raise KeyError(f"Missing HF GDN tensor for layer {layer_idx} ({hf_suffix}); tried {candidates}")

    def read_bf16_u16(self, key: str) -> np.ndarray:
        """Read exact raw BF16 `<u2` matrix `[out, in]` (converting F32 only if exact BF16 bits)."""
        sp, off, dtype, shape, nbytes = self.tensors[key]
        if len(shape) != 2:
            raise ValueError(f"{key}: expected 2D tensor, got shape {shape}")
        with open(sp, "rb") as f:
            f.seek(off)
            raw = f.read(nbytes)
        if len(raw) != nbytes:
            raise IOError(f"{sp}: short read for {key}")
        if dtype == "BF16":
            arr = np.frombuffer(raw, dtype="<u2").reshape(shape).copy()
            # Validate finite in float32 view
            f32 = (arr.astype(np.uint32) << 16).view(np.float32)
            if not np.isfinite(f32).all():
                raise ValueError(f"{key}: contains non-finite BF16 values")
            return arr
        if dtype == "F32":
            arr_f32 = np.frombuffer(raw, dtype="<f4").reshape(shape)
            if not np.isfinite(arr_f32).all():
                raise ValueError(f"{key}: contains non-finite F32 values")
            return f32_to_bf16_u16_rne(arr_f32)
        raise ValueError(f"{key}: unsupported dtype {dtype} (expected BF16 or F32)")

    def read_f32(self, key: str) -> np.ndarray:
        """Read exact float32 matrix `[out, in]` from BF16 or F32 safetensor."""
        sp, off, dtype, shape, nbytes = self.tensors[key]
        if len(shape) != 2:
            raise ValueError(f"{key}: expected 2D tensor, got shape {shape}")
        with open(sp, "rb") as f:
            f.seek(off)
            raw = f.read(nbytes)
        if len(raw) != nbytes:
            raise IOError(f"{sp}: short read for {key}")
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F32":
            arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        else:
            raise ValueError(f"{key}: unsupported dtype {dtype} (expected BF16 or F32)")
        if not np.isfinite(arr).all():
            raise ValueError(f"{key}: contains non-finite values")
        return np.ascontiguousarray(arr, dtype=np.float32)


def f32_to_bf16_u16_rne(x: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even float32 -> BF16 uint16."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u_rounded = u + np.uint32(0x7FFF) + lsb
    return (u_rounded >> 16).astype("<u2")


def gdn_block_source(v_heads: int, k_heads: int) -> np.ndarray:
    """Exact Basalt/GGUF head-block permutation (matches model_sections.py:870-872)."""
    j = np.arange(v_heads, dtype=np.int64)
    return (j % k_heads) * (v_heads // k_heads) + (j // k_heads)


def gdn_index(n: int, first: int, v_heads: int, k_heads: int, head_dim: int) -> np.ndarray:
    """Exact Basalt/GGUF channel permutation (matches model_sections.py:875-880)."""
    idx = np.arange(n, dtype=np.int64)
    blocks = (n - first) // head_dim
    if blocks * head_dim != (n - first):
        raise ValueError(f"GDN dimension mismatch: (n={n} - first={first}) not divisible by head_dim={head_dim}")
    perm = gdn_block_source(v_heads, k_heads)
    if blocks > len(perm):
        raise ValueError(f"GDN blocks={blocks} exceeds v_heads={v_heads}")
    idx[first:] = first + (perm[:blocks, None] * head_dim + np.arange(head_dim, dtype=np.int64)).reshape(-1)
    return idx


def i8_quantize_rows(x: np.ndarray, scale: str = "fp32") -> Tuple[np.ndarray, np.ndarray]:
    """Exact Basalt INT8 row quantization (matches checkpoint.py:819-826 verbatim)."""
    if scale not in I8_SCALE_TYPES:
        raise ValueError(f"Unsupported dense_i8 scale type: {scale!r}")
    x_f32 = np.ascontiguousarray(x, dtype=np.float32)
    sq = (np.abs(x_f32).max(axis=1) / np.float32(127.0)).astype(I8_SCALE_TYPES[scale])
    s = sq.astype(np.float32)
    q = np.clip(np.rint(x_f32 / np.where(s > 0, s, 1.0)[:, None]), -127.0, 127.0) * (s > 0)[:, None]
    return q.astype(np.int8), sq


def encode_gdn_dense_i8(
    ck: HFSafetensorsCheckpoint,
    layer_idx: int,
    tail: str,
    expected_in: int,
    expected_out: int,
    scale_kind: str = "fp32",
) -> Tuple[bytes, bytes, int, Optional[int]]:
    """Load HF GDN projection, apply exact Basalt vrows/zrows/vcols permutation, and INT8-row quantize."""
    hf_suffix, transform = GDN_DENSE_I8_SPECS[tail]
    hf_key = ck.resolve_key(layer_idx, hf_suffix)
    x = ck.read_f32(hf_key)  # [out, in]
    if x.shape != (expected_out, expected_in):
        raise ValueError(
            f"blk.{layer_idx}.{tail}: HF {hf_key} shape {list(x.shape)} != expected [{expected_out}, {expected_in}]"
        )

    if transform == "vrows":
        x = x[gdn_index(expected_out, ck.gdn_first, ck.v_heads, ck.k_heads, ck.head_dim), :]
    elif transform == "zrows":
        x = x[gdn_index(expected_out, 0, ck.v_heads, ck.k_heads, ck.head_dim), :]
    elif transform == "vcols":
        x = x[:, gdn_index(expected_in, 0, ck.v_heads, ck.k_heads, ck.head_dim)]
    else:
        raise ValueError(f"Unknown dense_i8 transform {transform!r}")

    q_i8, sq = i8_quantize_rows(x, scale=scale_kind)
    scales_zero = int((sq == 0).sum())
    scales_subnormal = int(((sq > 0) & (sq < F16_MIN_NORMAL)).sum()) if scale_kind == "fp16" else None
    sc_bytes = np.ascontiguousarray(sq, dtype=sq.dtype.newbyteorder("<")).tobytes()
    return q_i8.tobytes(), sc_bytes, scales_zero, scales_subnormal


def encode_gdn_dense_bf16(
    ck: HFSafetensorsCheckpoint,
    layer_idx: int,
    tail: str,
    expected_ne0: int,
    expected_ne1: int,
) -> bytes:
    """Load HF GDN in_proj_{a,b} BF16 weights and apply exact Basalt `"heads"` permutation."""
    hf_suffix, transform = GDN_DENSE_BF16_SPECS[tail]
    assert transform == "heads"
    hf_key = ck.resolve_key(layer_idx, hf_suffix)
    u16 = ck.read_bf16_u16(hf_key)  # [out=v_heads, in=H]
    if u16.shape != (expected_ne1, expected_ne0):
        raise ValueError(
            f"blk.{layer_idx}.{tail}: HF {hf_key} shape {list(u16.shape)} != expected [{expected_ne1}, {expected_ne0}]"
        )
    perm = gdn_block_source(ck.v_heads, ck.k_heads)
    if len(perm) != expected_ne1:
        raise ValueError(f"blk.{layer_idx}.{tail}: v_heads={len(perm)} != ne1={expected_ne1}")
    reordered = np.ascontiguousarray(u16[perm, :], dtype="<u2")
    return reordered.tobytes()


# ==============================================================================
# 3. Parse `dense.index` v3 & Stream Splice
# ==============================================================================
def parse_dense_index(index_bytes: bytes) -> List[Dict[str, Any]]:
    """Parse Basalt `dense.index` v3 rows into structured dicts."""
    rows: List[Dict[str, Any]] = []
    for line in index_bytes.decode("utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 9:
            raise ValueError(f"Malformed dense.index row: {line!r}")
        rows.append({
            "name": parts[0],
            "kind": parts[2],
            "file_off": int(parts[3]),
            "file_bytes": int(parts[4]),
            "pool_off": int(parts[5]),
            "dst_bytes": int(parts[6]),
            "ne0": int(parts[7]),
            "ne1": int(parts[8]),
        })
    return rows


def _stream_file_range(path: str | Path, start: int, length: int) -> Iterable[bytes]:
    if length <= 0:
        return
    with open(path, "rb") as f:
        f.seek(start)
        left = length
        while left > 0:
            chunk = f.read(min(COPY_CHUNK, left))
            if not chunk:
                raise IOError(f"{path}: short read in range [{start}, {start + length})")
            yield chunk
            left -= len(chunk)


def _sha256_file_range(path: str | Path, start: int, length: int) -> str:
    h = hashlib.sha256()
    for chunk in _stream_file_range(path, start, length):
        h.update(chunk)
    return h.hexdigest()


def _load_upstream_model_file_cls(basalt_repo: Optional[Path]) -> Optional[Any]:
    """Optionally load upstream `jesdga95/basalt` `tools/model_file.py::ModelFile` for cross-check."""
    if basalt_repo is None:
        return None
    mf_path = Path(basalt_repo) / "tools" / "model_file.py"
    if not mf_path.is_file():
        raise FileNotFoundError(f"--basalt-repo given, but missing {mf_path}")
    spec = importlib.util.spec_from_file_location("_upstream_basalt_model_file", str(mf_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load spec for {mf_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, "ModelFile")


def splice_qwen4_basalt(
    base_pack: str | Path,
    checkpoint_dir: str | Path,
    out_pack: str | Path,
    *,
    basalt_repo: Optional[str | Path] = None,
    model_name: Optional[str] = None,
    force: bool = False,
    verify: bool = True,
    report_json: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Surgically splice all 150 GDN-SAPO weights (`90` in `dense_i8` + `60` BF16 in `dense`) from a
    merged HF BF16 checkpoint into a published `--one-copy` `Qwen4-35B-A3B-NVFP4.basalt` pack.
    """
    t0 = time.perf_counter()
    base_path = Path(base_pack)
    ckpt_path = Path(checkpoint_dir)
    out_path = Path(out_pack)

    if not base_path.is_file():
        raise FileNotFoundError(f"Missing base .basalt pack: {base_path}")
    if out_path.exists() and not force:
        raise FileExistsError(f"Output pack already exists: {out_path} (pass --force to overwrite)")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base = BasaltFile(base_path)
    meta = json.loads(base.read("meta").decode("utf-8"))
    arch = (meta.get("gguf_kv") or {}).get("general.architecture")
    if arch != "qwen4exp":
        raise ValueError(f"{base_path}: expected general.architecture='qwen4exp', got {arch!r}")
    if "dense_i8" not in base.sections or not meta.get("dense_i8"):
        raise ValueError(f"{base_path}: missing dense_i8 section (expected published --one-copy pack)")
    if "dense" not in base.sections or "dense.index" not in base.sections:
        raise ValueError(f"{base_path}: missing dense / dense.index float-pool sections")

    ck = HFSafetensorsCheckpoint(ckpt_path)

    # ---- Plan 1: Identify exact GDN tensors inside existing `dense_i8` (zero key-set bloat!) ----
    di8_meta = meta["dense_i8"]
    di8_align = int(di8_meta.get("align", I8_ALIGN))
    di8_scale_kind = str(di8_meta.get("scale", "fp32"))
    di8_scale_bytes = 4 if di8_scale_kind == "fp32" else 2
    di8_tensors: Dict[str, Dict[str, Any]] = di8_meta["tensors"]
    di8_ordered = sorted(di8_tensors.keys(), key=lambda n: int(di8_tensors[n]["offset"]))
    di8_sec_off, di8_sec_size = base.section("dense_i8")

    gdn_i8_targets: Dict[str, Tuple[int, str]] = {}
    for name in di8_ordered:
        m = _BLK_RE.match(name)
        if m and m.group(2) in GDN_DENSE_I8_SPECS:
            gdn_i8_targets[name] = (int(m.group(1)), m.group(2))
    if not gdn_i8_targets:
        raise RuntimeError(f"{base_path}: matched 0 GDN tensors in dense_i8!")

    # ---- Plan 2: Identify exact GDN BF16 `ssm_alpha`/`ssm_beta` slices inside `dense` ----
    dense_index_bytes = base.read("dense.index")
    dense_rows = parse_dense_index(dense_index_bytes)
    dense_sec_off, dense_sec_size = base.section("dense")

    gdn_bf16_patches: List[Tuple[int, int, str, bytes]] = []  # (file_off, file_bytes, name, new_bytes)
    for row in dense_rows:
        if row["file_bytes"] <= 0:
            continue
        m = _BLK_RE.match(row["name"])
        if not m or m.group(2) not in GDN_DENSE_BF16_SPECS:
            continue
        if row["kind"] != "4":
            raise ValueError(f"{row['name']}: expected BF16 kind='4' in dense.index, got kind={row['kind']!r}")
        layer_idx, tail = int(m.group(1)), m.group(2)
        new_bytes = encode_gdn_dense_bf16(ck, layer_idx, tail, row["ne0"], row["ne1"])
        if len(new_bytes) != row["file_bytes"]:
            raise ValueError(
                f"{row['name']}: encoded BF16 byte length {len(new_bytes)} != dense.index file_bytes {row['file_bytes']}"
            )
        if row["file_off"] + row["file_bytes"] > dense_sec_size:
            raise ValueError(f"{row['name']}: slice runs past dense section end ({dense_sec_size})")
        gdn_bf16_patches.append((row["file_off"], row["file_bytes"], row["name"], new_bytes))

    if not gdn_bf16_patches:
        raise RuntimeError(f"{base_path}: matched 0 GDN ssm_alpha/ssm_beta BF16 tensors in dense.index!")
    gdn_bf16_patches.sort(key=lambda x: x[0])
    # Sanity: ensure zero overlapping slices
    for i in range(1, len(gdn_bf16_patches)):
        prev_end = gdn_bf16_patches[i - 1][0] + gdn_bf16_patches[i - 1][1]
        if prev_end > gdn_bf16_patches[i][0]:
            raise ValueError(f"Overlapping dense.index slices at {gdn_bf16_patches[i][2]}")

    # ---- Stream output `.basalt` atomically ----
    partial_path = out_path.with_suffix(out_path.suffix + ".partial")
    if partial_path.exists():
        partial_path.unlink()

    new_di8_tensors: Dict[str, Dict[str, Any]] = {}
    untouched_sections: List[str] = []

    def _dense_i8_chunks() -> Iterable[bytes]:
        pos = 0
        for name in di8_ordered:
            rec = di8_tensors[name]
            k_in, n_out = int(rec["in"]), int(rec["out"])
            code_bytes_len = k_in * n_out
            scale_bytes_len = n_out * di8_scale_bytes

            # Align tensor start to di8_align
            start_pad = (-pos) % di8_align
            if start_pad:
                yield b"\0" * start_pad
                pos += start_pad
            t_off = pos

            if name in gdn_i8_targets:
                layer_idx, tail = gdn_i8_targets[name]
                q_bytes, sc_bytes, sc_zero, sc_sub = encode_gdn_dense_i8(
                    ck, layer_idx, tail, k_in, n_out, scale_kind=di8_scale_kind
                )
                assert len(q_bytes) == code_bytes_len and len(sc_bytes) == scale_bytes_len
                yield q_bytes
                pos += code_bytes_len
                mid_pad = (-pos) % di8_align
                if mid_pad:
                    yield b"\0" * mid_pad
                    pos += mid_pad
                sc_off = pos
                yield sc_bytes
                pos += scale_bytes_len
                new_rec: Dict[str, Any] = {
                    "offset": t_off,
                    "in": k_in,
                    "out": n_out,
                    "scales_offset": sc_off,
                    "scales_zero": sc_zero,
                }
                if sc_sub is not None:
                    new_rec["scales_subnormal"] = sc_sub
            else:
                # Copy untouched non-GDN INT8 tensor codes & scales byte-for-byte from donor
                yield from _stream_file_range(base_path, di8_sec_off + int(rec["offset"]), code_bytes_len)
                pos += code_bytes_len
                mid_pad = (-pos) % di8_align
                if mid_pad:
                    yield b"\0" * mid_pad
                    pos += mid_pad
                sc_off = pos
                yield from _stream_file_range(base_path, di8_sec_off + int(rec["scales_offset"]), scale_bytes_len)
                pos += scale_bytes_len
                new_rec = {**rec, "offset": t_off, "scales_offset": sc_off}

            tail_pad = (-pos) % di8_align
            if tail_pad:
                yield b"\0" * tail_pad
                pos += tail_pad
            new_di8_tensors[name] = new_rec

    def _dense_float_chunks() -> Iterable[bytes]:
        cursor = 0
        for p_off, p_len, _pname, p_bytes in gdn_bf16_patches:
            if p_off > cursor:
                yield from _stream_file_range(base_path, dense_sec_off + cursor, p_off - cursor)
            yield p_bytes
            cursor = p_off + p_len
        if cursor < dense_sec_size:
            yield from _stream_file_range(base_path, dense_sec_off + cursor, dense_sec_size - cursor)

    w = BasaltWriter(partial_path)
    ok = False
    try:
        for sec_name in base.names():
            if sec_name == "meta":
                continue
            if sec_name == "dense_i8":
                new_di8_bytes, _ = w.add_chunks("dense_i8", _dense_i8_chunks())
                di8_meta["tensors"] = new_di8_tensors
                di8_meta["bytes"] = new_di8_bytes
            elif sec_name == "dense":
                new_dense_bytes, _ = w.add_chunks("dense", _dense_float_chunks())
                if new_dense_bytes != dense_sec_size:
                    raise RuntimeError(
                        f"dense section byte size drifted ({new_dense_bytes} != {dense_sec_size}); "
                        "expected exact in-place zero-shift splice!"
                    )
            else:
                off, size = base.section(sec_name)
                copied_digest = w.add_file(sec_name, base_path, off, size)
                if copied_digest != base.digest(sec_name):
                    raise RuntimeError(f"Untouched section {sec_name!r} SHA-256 mismatch during stream copy!")
                untouched_sections.append(sec_name)

        if model_name:
            meta.setdefault("gguf_kv", {})["general.name"] = model_name
        meta["gdn_splice"] = {
            "tool": "splice_qwen4_basalt.py",
            "donor_pack": base_path.name,
            "source_checkpoint": ckpt_path.name,
            "dense_i8_gdn_updated": len(gdn_i8_targets),
            "dense_bf16_gdn_updated": len(gdn_bf16_patches),
            "total_gdn_tensors_updated": len(gdn_i8_targets) + len(gdn_bf16_patches),
            "dense_i8_key_count_preserved": len(new_di8_tensors),
            "dense_index_zero_shift": True,
        }
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            if partial_path.exists():
                partial_path.unlink()

    os.replace(partial_path, out_path)
    wall_sec = round(time.perf_counter() - t0, 3)

    summary: Dict[str, Any] = {
        "status": "ok",
        "base_pack": str(base_path),
        "checkpoint_dir": str(ckpt_path),
        "out_pack": str(out_path),
        "out_bytes": out_path.stat().st_size,
        "wall_sec": wall_sec,
        "untouched_sections_copied": untouched_sections,
        "dense_i8_total_keys": len(new_di8_tensors),
        "dense_i8_gdn_updated": len(gdn_i8_targets),
        "dense_bf16_gdn_updated": len(gdn_bf16_patches),
        "total_gdn_updated": len(gdn_i8_targets) + len(gdn_bf16_patches),
    }

    if verify:
        summary["verify"] = verify_basalt_splice(
            base_path, out_path, ckpt_path, basalt_repo=Path(basalt_repo) if basalt_repo else None
        )
        if not summary["verify"]["passed"]:
            raise RuntimeError(f"Post-write Basalt splice verification FAILED: {summary['verify']}")

    if report_json is not None:
        rp = Path(report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


# ==============================================================================
# 4. Full Post-Write Cryptographic Self-Verification
# ==============================================================================
def verify_basalt_splice(
    base_pack: str | Path,
    out_pack: str | Path,
    checkpoint_dir: str | Path,
    *,
    basalt_repo: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Independently verify every section SHA-256, every untouched tensor's bit-identity,
    and every spliced GDN tensor (`dense_i8` + `dense` BF16) against the HF BF16 checkpoint.
    """
    base = BasaltFile(base_pack)
    out = BasaltFile(out_pack)
    ck = HFSafetensorsCheckpoint(checkpoint_dir)

    # 1. Verify every section checksum in out_pack
    section_checks = {sec: out.verify(sec) for sec in out.names()}
    if not all(section_checks.values()):
        bad = [k for k, v in section_checks.items() if not v]
        raise AssertionError(f"Section SHA-256 verification failed on: {bad}")

    # Optional cross-verification using upstream jesdga95/basalt ModelFile
    upstream_verified = False
    up_cls = _load_upstream_model_file_cls(basalt_repo)
    if up_cls is not None:
        um = up_cls(str(out_pack))
        for sec in um.names():
            assert um.verify(sec), f"Upstream basalt ModelFile.verify({sec!r}) failed!"
        upstream_verified = True

    # 2. Verify exact section list & bit-identity of ALL untouched sections
    assert set(out.names()) == set(base.names()), f"Section set changed: {set(out.names()) ^ set(base.names())}"
    untouched_secs = [s for s in base.names() if s not in ("dense", "dense_i8", "meta")]
    for sec in untouched_secs:
        assert out.section(sec)[1] == base.section(sec)[1], f"Untouched section {sec} size changed!"
        assert out.digest(sec) == base.digest(sec), f"Untouched section {sec} SHA-256 changed!"

    # 3. Verify `dense_i8` exact key-set preservation, untouched tensors bit-identical, GDN tensors exact
    b_meta = json.loads(base.read("meta").decode("utf-8"))
    o_meta = json.loads(out.read("meta").decode("utf-8"))
    b_di8 = b_meta["dense_i8"]
    o_di8 = o_meta["dense_i8"]
    assert set(o_di8["tensors"].keys()) == set(b_di8["tensors"].keys()), "dense_i8 key set changed (--one-copy violation)!"
    scale_kind = str(o_di8.get("scale", "fp32"))
    scale_bytes = 4 if scale_kind == "fp32" else 2

    b_di8_off, _ = base.section("dense_i8")
    o_di8_off, _ = out.section("dense_i8")

    di8_untouched_ok = 0
    di8_gdn_ok = 0
    di8_gdn_changed = 0
    for name, o_rec in o_di8["tensors"].items():
        b_rec = b_di8["tensors"][name]
        k_in, n_out = int(o_rec["in"]), int(o_rec["out"])
        c_len = k_in * n_out
        s_len = n_out * scale_bytes
        m = _BLK_RE.match(name)
        if m and m.group(2) in GDN_DENSE_I8_SPECS:
            q_exp, sc_exp, sc_zero, _ = encode_gdn_dense_i8(
                ck, int(m.group(1)), m.group(2), k_in, n_out, scale_kind=scale_kind
            )
            q_got = out.read_slice("dense_i8", int(o_rec["offset"]), c_len)
            sc_got = out.read_slice("dense_i8", int(o_rec["scales_offset"]), s_len)
            assert q_got == q_exp and sc_got == sc_exp, f"dense_i8 GDN mismatch on {name}!"
            assert int(o_rec.get("scales_zero", -1)) == sc_zero, f"dense_i8 scales_zero mismatch on {name}!"
            di8_gdn_ok += 1
            b_q_sha = _sha256_file_range(base.path, b_di8_off + int(b_rec["offset"]), c_len)
            if hashlib.sha256(q_got).hexdigest() != b_q_sha:
                di8_gdn_changed += 1
        else:
            b_c = _sha256_file_range(base.path, b_di8_off + int(b_rec["offset"]), c_len)
            o_c = _sha256_file_range(out.path, o_di8_off + int(o_rec["offset"]), c_len)
            b_s = _sha256_file_range(base.path, b_di8_off + int(b_rec["scales_offset"]), s_len)
            o_s = _sha256_file_range(out.path, o_di8_off + int(o_rec["scales_offset"]), s_len)
            assert b_c == o_c and b_s == o_s, f"Untouched dense_i8 tensor {name} mutated!"
            di8_untouched_ok += 1

    # 4. Verify `dense` float pool + zero-shift `dense.index`
    assert out.read("dense.index") == base.read("dense.index"), "dense.index bytes changed!"
    assert out.section("dense")[1] == base.section("dense")[1], "dense section total byte length changed!"
    dense_rows = parse_dense_index(out.read("dense.index"))
    b_d_off, _ = base.section("dense")
    o_d_off, _ = out.section("dense")

    dense_untouched_ok = 0
    dense_gdn_ok = 0
    dense_gdn_changed = 0
    for row in dense_rows:
        if row["file_bytes"] <= 0:
            continue
        m = _BLK_RE.match(row["name"])
        if m and m.group(2) in GDN_DENSE_BF16_SPECS:
            exp_bytes = encode_gdn_dense_bf16(ck, int(m.group(1)), m.group(2), row["ne0"], row["ne1"])
            got_bytes = out.read_slice("dense", row["file_off"], row["file_bytes"])
            assert got_bytes == exp_bytes, f"dense BF16 GDN mismatch on {row['name']}!"
            dense_gdn_ok += 1
            b_sha = _sha256_file_range(base.path, b_d_off + row["file_off"], row["file_bytes"])
            if hashlib.sha256(got_bytes).hexdigest() != b_sha:
                dense_gdn_changed += 1
        else:
            b_sha = _sha256_file_range(base.path, b_d_off + row["file_off"], row["file_bytes"])
            o_sha = _sha256_file_range(out.path, o_d_off + row["file_off"], row["file_bytes"])
            assert b_sha == o_sha, f"Untouched dense tensor {row['name']} mutated!"
            dense_untouched_ok += 1

    return {
        "passed": True,
        "upstream_basalt_verified": upstream_verified,
        "sections_verified": len(section_checks),
        "untouched_sections_sha256_identical": len(untouched_secs),
        "dense_i8_keys_preserved": len(o_di8["tensors"]),
        "dense_i8_untouched_sha256_identical": di8_untouched_ok,
        "dense_i8_gdn_verified_exact": di8_gdn_ok,
        "dense_i8_gdn_changed_vs_donor": di8_gdn_changed,
        "dense_index_bit_identical": True,
        "dense_untouched_sha256_identical": dense_untouched_ok,
        "dense_bf16_gdn_verified_exact": dense_gdn_ok,
        "dense_bf16_gdn_changed_vs_donor": dense_gdn_changed,
        "total_gdn_verified_exact": di8_gdn_ok + dense_gdn_ok,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Losslessly splice all 150 Qwen4 GDN-SAPO tensors (dense_i8 + dense BF16) into a published .basalt pack"
    )
    p.add_argument("--base-pack", type=Path, required=True, help="Published Qwen4-35B-A3B-NVFP4.basalt (--one-copy pack)")
    p.add_argument("--checkpoint", type=Path, required=True, help="Merged HF BF16 GDN-SAPO checkpoint directory")
    p.add_argument("--out", type=Path, required=True, help="Output .basalt pack path")
    p.add_argument("--basalt-repo", type=Path, default=None, help="Optional path to jesdga95/basalt repo for upstream ModelFile cross-check")
    p.add_argument("--model-name", type=str, default=None, help="Optional general.name override in meta.gguf_kv")
    p.add_argument("--report-json", type=Path, default=None, help="Optional JSON verification report output path")
    p.add_argument("--force", action="store_true", help="Overwrite --out if it exists")
    p.add_argument("--no-verify", action="store_true", help="Skip post-write cryptographic self-verification")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    res = splice_qwen4_basalt(
        base_pack=args.base_pack,
        checkpoint_dir=args.checkpoint,
        out_pack=args.out,
        basalt_repo=args.basalt_repo,
        model_name=args.model_name,
        force=args.force,
        verify=not args.no_verify,
        report_json=args.report_json,
    )
    v = res.get("verify", {})
    print(
        f"[OK] Spliced {res['total_gdn_updated']} GDN tensors "
        f"({res['dense_i8_gdn_updated']} dense_i8 + {res['dense_bf16_gdn_updated']} dense BF16) -> {res['out_pack']} "
        f"({res['out_bytes']:,} B, {res['wall_sec']:.2f}s) | verify.passed={v.get('passed')}"
    )


if __name__ == "__main__":
    main()
