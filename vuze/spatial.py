"""Inject Spherical Video V2 metadata (st3d + sv3d/equi) into an MP4's video sample entry.

Handles 360 (full sphere) and VR180 (equirect with left/right bounds cropped by 1/4 each), with mono,
top-bottom or left-right stereo. Spec: https://github.com/google/spatial-media/blob/master/docs/spherical-video-v2-rfc.md
"""
from __future__ import annotations

import os
import struct
from pathlib import Path

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta"}
STEREO = {"mono": 0, "tb": 1, "lr": 2}


def _box(typ: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + typ + payload


def _full(typ: bytes, payload: bytes, version=0, flags=0) -> bytes:
    return _box(typ, struct.pack(">I", (version << 24) | flags) + payload)


def build_boxes(stereo: str, fov: str) -> bytes:
    st3d = _full(b"st3d", struct.pack(">B", STEREO[stereo]))
    svhd = _full(b"svhd", b"vuze-remaster-stitcher\x00")
    prhd = _full(b"prhd", struct.pack(">iii", 0, 0, 0))
    if fov == "360":
        bounds = (0, 0, 0, 0)
    elif fov == "180":
        q = 0x40000000  # 0.25 in 0.32 fixed point: crop a quarter of the sphere's width from each side
        bounds = (0, 0, q, q)
    else:
        raise ValueError(fov)
    equi = _full(b"equi", struct.pack(">IIII", *bounds))
    sv3d = _box(b"sv3d", svhd + _box(b"proj", prhd + equi))
    return st3d + sv3d


def _iter_boxes(data: bytes, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size, typ = struct.unpack(">I4s", data[pos:pos + 8])
        hdr = 8
        if size == 1:
            size = struct.unpack(">Q", data[pos + 8:pos + 16])[0]; hdr = 16
        elif size == 0:
            size = end - pos
        yield pos, size, hdr, typ
        pos += size


def inject(path: str | Path, stereo: str, fov: str) -> None:
    path = Path(path)
    data = bytearray(path.read_bytes()) if path.stat().st_size < 64 << 20 else None
    if data is None:
        _inject_large(path, stereo, fov)
        return
    out = _inject_bytes(bytes(data), stereo, fov)
    path.write_bytes(out)


def _inject_bytes(data: bytes, stereo: str, fov: str) -> bytes:
    top = list(_iter_boxes(data, 0, len(data)))
    moov = next(b for b in top if b[3] == b"moov")
    mdat_before = any(b[3] == b"mdat" and b[0] < moov[0] for b in top)
    new_moov = _patch_moov(data[moov[0]:moov[0] + moov[1]], stereo, fov, shift_chunks=not mdat_before)
    return data[:moov[0]] + new_moov + data[moov[0] + moov[1]:]


def _inject_large(path: Path, stereo: str, fov: str) -> None:
    """For big files, only rewrite the moov. Requires moov at the end (ffmpeg's default)."""
    size = path.stat().st_size
    with open(path, "r+b") as f:
        pos, boxes = 0, []
        while pos < size:
            f.seek(pos)
            hdr = f.read(16)
            bsize, typ = struct.unpack(">I4s", hdr[:8])
            if bsize == 1:
                bsize = struct.unpack(">Q", hdr[8:16])[0]
            elif bsize == 0:
                bsize = size - pos
            boxes.append((pos, bsize, typ))
            pos += bsize
        moov = next(b for b in boxes if b[2] == b"moov")
        if moov[0] + moov[1] != size:
            raise RuntimeError("moov is not the last box; cannot patch in place")
        f.seek(moov[0])
        old = f.read(moov[1])
        new = _patch_moov(old, stereo, fov, shift_chunks=False)
        f.seek(moov[0])
        f.write(new)
        f.truncate()


def _patch_moov(moov: bytes, stereo: str, fov: str, shift_chunks: bool) -> bytes:
    inserted = build_boxes(stereo, fov)

    def rec(buf: bytes, path: tuple) -> tuple[bytes, bool]:
        """Return the rebuilt box and whether it was patched."""
        size, typ = struct.unpack(">I4s", buf[:8])
        if typ in CONTAINERS:
            children, patched_any, out = [], False, b""
            for pos, bsize, hdr, ctyp in _iter_boxes(buf, 8, len(buf)):
                child, patched = rec(buf[pos:pos + bsize], path + (ctyp,))
                patched_any |= patched
                out += child
            return _box(typ, out), patched_any
        if typ == b"stsd":
            ver_flags, count = buf[8:12], buf[12:16]
            out, patched_any = b"", False
            for pos, bsize, hdr, etyp in _iter_boxes(buf, 16, len(buf)):
                entry = buf[pos:pos + bsize]
                if etyp in (b"hvc1", b"hev1", b"avc1", b"av01"):
                    # VisualSampleEntry: 8 header + 78 bytes of fields, then child boxes
                    kids = b"".join(entry[p:p + s] for p, s, h, t in _iter_boxes(entry, 86, len(entry))
                                    if t not in (b"st3d", b"sv3d"))
                    entry = _box(etyp, entry[8:86] + kids + inserted)
                    patched_any = True
                out += entry
            return _box(b"stsd", ver_flags + count + out), patched_any
        return buf, False

    new, patched = rec(moov, ())
    if not patched:
        raise RuntimeError("no video sample entry found")
    if shift_chunks:
        delta = len(new) - len(moov)
        new = _shift_chunk_offsets(new, delta)
    return new


def _shift_chunk_offsets(moov: bytes, delta: int) -> bytes:
    buf = bytearray(moov)

    def walk(start, end):
        for pos, size, hdr, typ in _iter_boxes(bytes(buf), start, end):
            if typ in CONTAINERS:
                walk(pos + hdr, pos + size)
            elif typ == b"stco":
                n = struct.unpack(">I", buf[pos + 12:pos + 16])[0]
                for i in range(n):
                    o = pos + 16 + 4 * i
                    struct.pack_into(">I", buf, o, struct.unpack(">I", buf[o:o + 4])[0] + delta)
            elif typ == b"co64":
                n = struct.unpack(">I", buf[pos + 12:pos + 16])[0]
                for i in range(n):
                    o = pos + 16 + 8 * i
                    struct.pack_into(">Q", buf, o, struct.unpack(">Q", buf[o:o + 8])[0] + delta)

    walk(8, len(buf))
    return bytes(buf)


def describe(path: str | Path) -> list[str]:
    """List spherical boxes found in a file (for verification)."""
    data = Path(path).read_bytes() if os.path.getsize(path) < 64 << 20 else None
    if data is None:
        with open(path, "rb") as f:
            f.seek(-min(os.path.getsize(path), 8 << 20), 2)
            data = f.read()
    found = []
    for tag in (b"st3d", b"sv3d", b"equi"):
        i = data.rfind(tag)
        if i >= 4:
            if tag == b"st3d":
                found.append(f"st3d stereo_mode={data[i + 8]}")
            elif tag == b"equi":
                found.append("equi bounds=" + str(struct.unpack(">IIII", data[i + 8:i + 24])))
            else:
                found.append("sv3d")
    return found
