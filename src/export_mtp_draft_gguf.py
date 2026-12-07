#!/usr/bin/env python3
"""
Standalone `blk.40` MTP (NextN) Draft GGUF Exporter for Qwen4-35B-A3B (`qwen4exp`).

Streams any Qwen4-35B-A3B core GGUF Shard 1 (`00001-of-00002.gguf` or single-file core)
with `< 100 MB` RAM and splits ONLY the `blk.40.*` Multi-Token Prediction (MTP / NextN)
layer (`30` tensors, `~0.46 GiB` in quantized core) into a clean, self-contained,
32-byte-aligned GGUF v3 draft shard ready for future `llama.cpp --draft-mtp` support!

Features:
  - Preserves exact raw quantized bytes (zero re-quantization, zero loss!).
  - Strips `split.*` keys so the exported draft file is a clean standalone single-shard GGUF v3.
  - Annotates `qwen4exp.mtp.source_block_index = 40`, `qwen4exp.mtp.tensor_count`, and
    `general.type = "mtp_draft"` while preserving all architecture KV metadata needed by loaders.
  - Optional `--include-output-head` to also carry `output_norm.weight` / `output.weight` if
    a future draft runner requires an embedded LM head.
  - Built-in cryptographic verifier (`verify_mtp_draft_gguf`) asserting exact tensor inventory,
    GGML shapes, quantization types, 32-byte alignment, and byte-for-byte SHA-256 identity!

Usage:
    python export_mtp_draft_gguf.py \
        --src-gguf Qwen4-35B-A3B-UD-Graft-00001-of-00002.gguf \
        --out-gguf Qwen4-35B-A3B-MTP-blk40-draft.gguf
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_DEFAULT_LLAMA_DIR = Path(
    os.environ.get(
        "LLAMA_CPP_DIR",
        "./llama.cpp",
    )
)
_GGUF_PY_DIR = _DEFAULT_LLAMA_DIR / "gguf-py"
if _GGUF_PY_DIR.is_dir() and str(_GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY_DIR))

import gguf  # type: ignore  # noqa: E402
import numpy as np  # noqa: E402

_SPLIT_AND_HEADER_KEYS = frozenset(
    {
        "GGUF.version",
        "GGUF.tensor_count",
        "GGUF.kv_count",
        "general.architecture",
        "general.type",
        "split.no",
        "split.count",
        "split.tensors.count",
    }
)

_OUTPUT_HEAD_NAMES = frozenset(
    {
        "output_norm.weight",
        "output.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
    }
)


def _close_gguf_reader(reader: gguf.GGUFReader) -> None:
    if hasattr(reader, "data") and getattr(reader.data, "_mmap", None) is not None:
        try:
            reader.data._mmap.close()
        except (OSError, BufferError):
            pass


def _read_gguf_string(reader: gguf.GGUFReader, key: str, default: str = "") -> str:
    if key not in reader.fields:
        return default
    f = reader.fields[key]
    return bytes(f.parts[f.data[0]]).decode("utf-8")


def _copy_kv_metadata(
    reader: gguf.GGUFReader,
    writer: gguf.GGUFWriter,
    *,
    skip_keys: Sequence[str] = (),
    strip_tokenizer: bool = False,
) -> int:
    skip = set(skip_keys) | _SPLIT_AND_HEADER_KEYS
    copied = 0
    for key, field in reader.fields.items():
        if key in skip:
            continue
        if strip_tokenizer and key.startswith("tokenizer."):
            continue
        vtype = field.types[0]
        if vtype == gguf.GGUFValueType.ARRAY:
            elem_type = field.types[1]
            if elem_type == gguf.GGUFValueType.STRING:
                vals = [bytes(field.parts[idx]).decode("utf-8") for idx in field.data]
                writer.add_array(key, vals)
            else:
                vals = [field.parts[idx][0].item() for idx in field.data]
                writer.add_key_value(key, vals, gguf.GGUFValueType.ARRAY, sub_type=elem_type)
        elif vtype == gguf.GGUFValueType.STRING:
            writer.add_string(key, bytes(field.parts[field.data[0]]).decode("utf-8"))
        elif vtype == gguf.GGUFValueType.BOOL:
            writer.add_bool(key, bool(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.UINT8:
            writer.add_uint8(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT8:
            writer.add_int8(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.UINT16:
            writer.add_uint16(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT16:
            writer.add_int16(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.UINT32:
            writer.add_uint32(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT32:
            writer.add_int32(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.UINT64:
            writer.add_uint64(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT64:
            writer.add_int64(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(key, float(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(key, float(field.parts[field.data[0]][0]))
        else:
            raise ValueError(f"Unsupported GGUF KV type {vtype} for key {key}")
        copied += 1
    return copied


def _is_mtp_tensor(name: str, mtp_block_idx: int, include_output_head: bool) -> bool:
    pfx = f"blk.{int(mtp_block_idx)}."
    if name.startswith(pfx) or name.startswith("mtp."):
        return True
    if include_output_head and name in _OUTPUT_HEAD_NAMES:
        return True
    return False


def _sha256_tensor_bytes(tensor: Any) -> str:
    return hashlib.sha256(tensor.data.view(np.uint8).tobytes()).hexdigest()


def verify_mtp_draft_gguf(
    src_gguf: Path,
    dst_mtp_gguf: Path,
    *,
    mtp_block_idx: int = 40,
    include_output_head: bool = False,
) -> Dict[str, Any]:
    """Cryptographically verify that `dst_mtp_gguf` contains byte-exact `blk.{mtp_block_idx}.*`
    payloads from `src_gguf`, 32-byte alignment, zero leaked non-MTP tensors, and stripped `split.*`."""
    src_rd = gguf.GGUFReader(str(src_gguf), mode="r")
    dst_rd = gguf.GGUFReader(str(dst_mtp_gguf), mode="r")
    try:
        expected = {
            t.name: t for t in src_rd.tensors
            if _is_mtp_tensor(t.name, mtp_block_idx=mtp_block_idx, include_output_head=include_output_head)
        }
        actual = {t.name: t for t in dst_rd.tensors}

        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        if missing or extra:
            raise AssertionError(f"MTP draft tensor mismatch: missing={missing}, extra={extra}")

        for sk in ("split.no", "split.count", "split.tensors.count"):
            if sk in dst_rd.fields:
                raise AssertionError(f"Forbidden split KV key {sk!r} still present in standalone MTP draft GGUF!")

        alignment = int(dst_rd.alignment)
        if alignment < 32 or (alignment % 32) != 0:
            raise AssertionError(f"Unexpected GGUF alignment {alignment} (expected multiple of 32)")

        alignment_errors = 0
        sha_mismatches = 0
        total_payload_bytes = 0
        for name in sorted(expected):
            ts = expected[name]
            td = actual[name]
            if tuple(int(x) for x in ts.shape) != tuple(int(x) for x in td.shape):
                raise AssertionError(f"Shape mismatch on {name}: src={ts.shape} vs dst={td.shape}")
            if ts.tensor_type != td.tensor_type:
                raise AssertionError(f"Type mismatch on {name}: src={ts.tensor_type} vs dst={td.tensor_type}")
            if int(td.data_offset) % 32 != 0:
                alignment_errors += 1
            if _sha256_tensor_bytes(ts) != _sha256_tensor_bytes(td):
                sha_mismatches += 1
            total_payload_bytes += int(td.data.nbytes)

        if alignment_errors > 0:
            raise AssertionError(f"Detected {alignment_errors} tensor(s) violating 32-byte alignment!")
        if sha_mismatches > 0:
            raise AssertionError(f"Detected {sha_mismatches} tensor payload SHA-256 mismatch(es)!")

        return {
            "verified": True,
            "tensor_count": len(actual),
            "alignment": alignment,
            "alignment_errors": alignment_errors,
            "sha256_mismatches": sha_mismatches,
            "payload_bytes": total_payload_bytes,
            "file_bytes": int(Path(dst_mtp_gguf).stat().st_size),
        }
    finally:
        _close_gguf_reader(src_rd)
        _close_gguf_reader(dst_rd)


def export_mtp_draft_gguf(
    src_gguf: Path,
    out_gguf: Path,
    *,
    mtp_block_idx: int = 40,
    include_output_head: bool = False,
    strip_tokenizer: bool = False,
    verify: bool = True,
) -> Dict[str, Any]:
    """Stream `blk.{mtp_block_idx}.*` from `src_gguf` into a standalone 32-byte-aligned MTP draft GGUF."""
    t0 = time.perf_counter()
    src_gguf = Path(src_gguf)
    out_gguf = Path(out_gguf)
    if not src_gguf.is_file():
        raise FileNotFoundError(f"Source GGUF not found: {src_gguf}")

    reader = gguf.GGUFReader(str(src_gguf), mode="r")
    try:
        arch = _read_gguf_string(reader, "general.architecture", "qwen4exp")
        selected = [
            t for t in reader.tensors
            if _is_mtp_tensor(t.name, mtp_block_idx=mtp_block_idx, include_output_head=include_output_head)
        ]
        if not selected:
            raise RuntimeError(
                f"No MTP tensors found matching blk.{mtp_block_idx}.* (or mtp.*) in {src_gguf}"
            )

        out_gguf.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_gguf.with_suffix(out_gguf.suffix + ".tmp")
        writer = gguf.GGUFWriter(str(tmp_out), arch=arch)

        # Copy non-split KV metadata + tag cleanly as a standalone MTP draft shard
        kv_copied = _copy_kv_metadata(reader, writer, strip_tokenizer=strip_tokenizer)
        writer.add_string("general.type", "mtp_draft")
        writer.add_uint32(f"{arch}.mtp.source_block_index", int(mtp_block_idx))
        writer.add_uint32(f"{arch}.mtp.tensor_count", len(selected))
        writer.add_bool(f"{arch}.mtp.includes_output_head", bool(include_output_head))
        writer.add_string(f"{arch}.mtp.source_file", src_gguf.name)

        qtype_counts: Dict[str, int] = {}
        payload_bytes = 0
        for t in selected:
            nbytes = int(t.data.nbytes)
            payload_bytes += nbytes
            qname = t.tensor_type.name if hasattr(t.tensor_type, "name") else str(t.tensor_type)
            qtype_counts[qname] = qtype_counts.get(qname, 0) + 1
            writer.add_tensor_info(
                t.name,
                tuple(int(x) for x in t.data.shape),
                t.data.dtype,
                nbytes,
                raw_dtype=t.tensor_type,
            )

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for t in selected:
            writer.write_tensor_data(t.data.view(np.uint8))
        writer.close()
        os.replace(tmp_out, out_gguf)
    finally:
        _close_gguf_reader(reader)

    ver_info = (
        verify_mtp_draft_gguf(
            src_gguf,
            out_gguf,
            mtp_block_idx=mtp_block_idx,
            include_output_head=include_output_head,
        )
        if verify
        else None
    )

    stats = {
        "src_gguf": str(src_gguf),
        "out_gguf": str(out_gguf),
        "arch": arch,
        "mtp_block_idx": int(mtp_block_idx),
        "include_output_head": bool(include_output_head),
        "kv_keys_copied": kv_copied,
        "tensor_count": len(selected),
        "qtype_counts": qtype_counts,
        "payload_mib": round(payload_bytes / (1024 ** 2), 2),
        "file_gib": round(out_gguf.stat().st_size / (1024 ** 3), 4),
        "verification": ver_info,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[ExportMTP] DONE -> {out_gguf.name} ({stats['tensor_count']} tensors, "
        f"{stats['payload_mib']:.2f} MiB payload, {stats['file_gib']:.4f} GiB file, "
        f"verified={bool(ver_info and ver_info.get('verified'))}) in {stats['wall_sec']}s",
        flush=True,
    )
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Extract standalone blk.40 MTP draft GGUF shard from a Qwen4-35B-A3B core GGUF")
    ap.add_argument("--src-gguf", type=Path, required=True, help="Source Qwen4 core GGUF (Shard 1 or single-file core)")
    ap.add_argument("--out-gguf", type=Path, required=True, help="Output standalone MTP draft GGUF path")
    ap.add_argument("--mtp-block-idx", type=int, default=40, help="MTP block index to extract (default: 40)")
    ap.add_argument(
        "--include-output-head",
        action="store_true",
        help="Also include output_norm.weight / output.weight / output_hc_*.weight in the draft shard",
    )
    ap.add_argument(
        "--strip-tokenizer",
        action="store_true",
        help="Omit tokenizer.* KV arrays for an ultra-compact draft shard",
    )
    ap.add_argument("--no-verify", action="store_true", help="Skip post-export SHA-256 verification")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional path to write JSON export report")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    stats = export_mtp_draft_gguf(
        src_gguf=args.src_gguf,
        out_gguf=args.out_gguf,
        mtp_block_idx=args.mtp_block_idx,
        include_output_head=args.include_output_head,
        strip_tokenizer=args.strip_tokenizer,
        verify=not args.no_verify,
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
