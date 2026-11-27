"""infos du fichier, bornes et lecture d'un morceau.

Lecteur WAV en numpy pur (pas de soundfile / libsndfile). Les échantillons sont
normalisés comme le fait soundfile (et Octave audioread) : entier / 2^(bits-1),
float tel quel. Formats : PCM 8/16/24/32 bits, float 32/64, WAVE_FORMAT_EXTENSIBLE.
Pour un autre format (flac, ...), soundfile est utilisé s'il est installé.
"""
from dataclasses import dataclass
import math
import struct

import numpy as np


@dataclass(frozen=True)
class AudioInfo:
    sample_rate: int
    n_samples: int
    n_channels: int


@dataclass(frozen=True)
class _WavLayout:
    sample_rate: int
    n_channels: int
    n_frames: int
    format_tag: int      # 1 = PCM entier, 3 = float
    bits: int
    block_align: int
    data_offset: int


def _parse_wav(path):
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            return None
        f.seek(0, 2)
        file_size = f.tell()
        f.seek(12)
        fmt = None
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                raise ValueError("%s : pas de bloc 'data'" % path)
            cid, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
            if cid == b"fmt ":
                raw = f.read(size)
                tag, nch, sr, _, align, bits = struct.unpack("<HHIIHH", raw[:16])
                if tag == 0xFFFE and len(raw) >= 26:          # EXTENSIBLE : sous-format dans le GUID
                    tag = struct.unpack("<H", raw[24:26])[0]
                fmt = (tag, nch, sr, align, bits)
                if size % 2:
                    f.seek(1, 1)
            elif cid == b"data":
                if fmt is None:
                    raise ValueError("%s : bloc 'data' avant 'fmt '" % path)
                tag, nch, sr, align, bits = fmt
                offset = f.tell()
                size = min(size, file_size - offset)          # taille absente ou fichier tronqué
                if tag not in (1, 3):
                    raise ValueError("%s : format WAV %d non géré" % (path, tag))
                return _WavLayout(sr, nch, size // align, tag, bits, align, offset)
            else:
                f.seek(size + (size % 2), 1)


def _decode(raw, layout):
    nch, bits = layout.n_channels, layout.bits
    if layout.format_tag == 3:
        dt = {32: "<f4", 64: "<f8"}[bits]
        return np.frombuffer(raw, dtype=dt).astype(np.float64).reshape(-1, nch)
    if bits == 8:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0).reshape(-1, nch) / 128.0
    if bits == 16:
        return np.frombuffer(raw, dtype="<i2").astype(np.float64).reshape(-1, nch) / 32768.0
    if bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8)
             | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        return v.astype(np.float64).reshape(-1, nch) / 8388608.0
    if bits == 32:
        return np.frombuffer(raw, dtype="<i4").astype(np.float64).reshape(-1, nch) / 2147483648.0
    raise ValueError("WAV %d bits non géré" % bits)


def read_info(path):
    layout = _parse_wav(path)
    if layout is None:
        import soundfile                                       # repli optionnel
        info = soundfile.info(str(path))
        return AudioInfo(info.samplerate, info.frames, info.channels)
    return AudioInfo(layout.sample_rate, layout.n_frames, layout.n_channels)


def n_chunks(n_samples, sample_rate, chunk_duration):
    total_time = n_samples / sample_rate
    return math.floor(total_time / chunk_duration) + 1


def chunk_bounds(i, chunk_duration, sample_rate, n_samples):
    c_entry = (i - 1) * chunk_duration
    c_out = c_entry + chunk_duration
    initC = c_entry * sample_rate
    endC = c_out * sample_rate
    start = math.floor(max(initC, 1))
    end = math.floor(min(endC, n_samples))

    return start, end


def read_chunk(path, start, end):
    """échantillons start..end (indices 1-based inclus, comme Octave), tableau (n, canaux)."""
    layout = _parse_wav(path)
    if layout is None:
        import soundfile
        data, _ = soundfile.read(str(path), start=start - 1, stop=end, always_2d=True)
        return data
    first = max(start - 1, 0)
    last = min(end, layout.n_frames)
    with open(path, "rb") as f:
        f.seek(layout.data_offset + first * layout.block_align)
        raw = f.read(max(last - first, 0) * layout.block_align)
    return _decode(raw, layout)
