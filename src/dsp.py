"""DSP & audio feature extraction (STFT, Mel-Filterbank, MFCC, Delta, Spectral) using pure NumPy & SciPy."""

from __future__ import annotations

import io
import math
import wave
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import resample_poly

TARGET_SR = 16000
MIN_DURATION_S = 0.25
MAX_DURATION_S = 10.0


def _read_wav_pcm24_fallback(raw_bytes: bytes) -> tuple[int, np.ndarray]:
    """Fallback reader using stdlib wave module for 24-bit PCM WAV files."""
    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        frames = wf.readframes(n_frames)

    if sampwidth == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        # Sign-extend 24-bit little-endian to int32
        b0 = raw[:, 0].astype(np.int32)
        b1 = raw[:, 1].astype(np.int32) << 8
        b2 = raw[:, 2].astype(np.int32) << 16
        vals = b0 | b1 | b2
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        data = vals.astype(np.float32) / float(1 << 23)
        if n_channels > 1:
            data = data.reshape(-1, n_channels)
        return sr, data
    raise ValueError(f"Format lebar bit WAV tidak didukung ({sampwidth * 8}-bit).")


def _normalize_pcm(data: np.ndarray) -> np.ndarray:
    """Convert raw WAV integer/float samples to float32 in [-1, 1]."""
    if np.issubdtype(data.dtype, np.floating):
        y = data.astype(np.float32)
        max_abs = float(np.max(np.abs(y))) if y.size else 1.0
        if max_abs > 1.0:
            y = y / max_abs
        return y
    if data.dtype == np.uint8:
        return (data.astype(np.float32) - 128.0) / 128.0
    if data.dtype == np.int16:
        return data.astype(np.float32) / 32768.0
    if data.dtype == np.int32:
        return data.astype(np.float32) / 2147483648.0
    return data.astype(np.float32)


def load_and_validate_wav(
    source: str | Path | bytes | BinaryIO,
    target_sr: int = TARGET_SR,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load, validate, convert to mono, remove DC, and resample a WAV clip to target_sr."""
    meta: dict[str, Any] = {
        "valid": False,
        "error": None,
        "warnings": [],
        "orig_sr": None,
        "sr": target_sr,
        "channels": 0,
        "duration_s": 0.0,
        "n_samples": 0,
        "rms": 0.0,
        "peak": 0.0,
        "clipping_pct": 0.0,
    }

    try:
        if isinstance(source, (str, Path)):
            raw_bytes = Path(source).read_bytes()
        elif isinstance(source, bytes):
            raw_bytes = source
        else:
            raw_bytes = source.read()
    except Exception as exc:
        meta["error"] = f"Gagal membaca sumber audio: {exc}"
        return np.zeros(0, dtype=np.float32), meta

    if not raw_bytes or len(raw_bytes) < 44:
        meta["error"] = "File kosong atau bukan header WAV yang valid."
        return np.zeros(0, dtype=np.float32), meta

    try:
        orig_sr, raw_data = wavfile.read(io.BytesIO(raw_bytes))
        y = _normalize_pcm(raw_data)
    except Exception:
        try:
            orig_sr, y = _read_wav_pcm24_fallback(raw_bytes)
        except Exception as exc:
            meta["error"] = f"Format WAV tidak valid atau rusak: {exc}"
            return np.zeros(0, dtype=np.float32), meta

    meta["orig_sr"] = int(orig_sr)
    if y.ndim == 1:
        meta["channels"] = 1
    else:
        meta["channels"] = int(y.shape[1])
        y = np.mean(y, axis=1).astype(np.float32)
        meta["warnings"].append(f"Audio {meta['channels']} kanal dikonversi ke mono.")

    if y.size == 0 or not np.all(np.isfinite(y)):
        meta["error"] = "Audio mengandung nilai NaN/Inf atau tidak memiliki sampel."
        return np.zeros(0, dtype=np.float32), meta

    orig_dur = len(y) / float(orig_sr)
    if orig_dur < MIN_DURATION_S:
        meta["error"] = f"Durasi audio terlalu pendek ({orig_dur:.2f} s; minimal {MIN_DURATION_S} s)."
        return np.zeros(0, dtype=np.float32), meta

    if orig_sr != target_sr:
        g = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        y = resample_poly(y, up, down).astype(np.float32)
        meta["warnings"].append(f"Sampling rate {orig_sr} Hz di-resample ke {target_sr} Hz.")

    max_samples = int(MAX_DURATION_S * target_sr)
    if len(y) > max_samples:
        y = y[:max_samples]
        meta["warnings"].append(f"Durasi dipotong ke {MAX_DURATION_S:.0f} detik pertama untuk analisis.")

    # Remove DC offset
    y = (y - np.mean(y)).astype(np.float32)

    peak = float(np.max(np.abs(y))) if y.size else 0.0
    rms = float(np.sqrt(np.mean(y**2))) if y.size else 0.0
    clipping_pct = float(np.mean(np.abs(y) >= 0.995) * 100.0) if y.size else 0.0

    if rms < 1e-5:
        meta["warnings"].append("Amplitudo audio sangat lemah (hampir senyap).")
    if clipping_pct > 1.0:
        meta["warnings"].append(f"Terdeteksi clipping sebesar {clipping_pct:.1f}% sampel.")

    meta.update(
        {
            "valid": True,
            "sr": int(target_sr),
            "duration_s": round(len(y) / float(target_sr), 3),
            "n_samples": int(len(y)),
            "rms": rms,
            "peak": peak,
            "clipping_pct": clipping_pct,
        }
    )
    return y, meta


def compute_fft_spectrum(y: np.ndarray, sr: int = TARGET_SR) -> tuple[np.ndarray, np.ndarray]:
    """Compute Hann-windowed single-sided FFT magnitude spectrum in dB."""
    n = len(y)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    win = np.hanning(n).astype(np.float32)
    spec = np.fft.rfft(y * win)
    mag = np.abs(spec) / (np.sum(win) / 2.0 + 1e-12)
    mag_db = 20.0 * np.log10(mag + 1e-10)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    return freqs, mag_db


def _frame_signal(y: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """Slice 1D signal into overlapping frames of shape (n_frames, frame_length)."""
    if len(y) < frame_length:
        y = np.pad(y, (0, frame_length - len(y)), mode="constant")
    n_frames = 1 + (len(y) - frame_length) // hop_length
    strides = (y.strides[0] * hop_length, y.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        y, shape=(n_frames, frame_length), strides=strides
    ).copy()
    return frames


def compute_stft(
    y: np.ndarray,
    sr: int = TARGET_SR,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Hann-windowed STFT power & dB spectrogram.

    Returns:
        freqs: shape (n_fft // 2 + 1,)
        times: shape (n_frames,)
        power_spec: shape (n_bins, n_frames)
        db_spec: shape (n_bins, n_frames)
    """
    frames = _frame_signal(y.astype(np.float32), n_fft, hop_length)
    win = np.hanning(n_fft).astype(np.float32)
    windowed = frames * win[None, :]
    stft_complex = np.fft.rfft(windowed, n=n_fft, axis=1)
    # Transpose to (freq_bins, time_frames)
    power_spec = (np.abs(stft_complex.T) ** 2) / (np.sum(win**2) + 1e-12)
    db_spec = 10.0 * np.log10(power_spec + 1e-10)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    times = (np.arange(frames.shape[0]) * hop_length + n_fft / 2.0) / float(sr)
    return freqs, times, power_spec, db_spec


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    sr: int = TARGET_SR,
    n_fft: int = 1024,
    n_mels: int = 64,
    fmin: float = 20.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Create HTK Mel triangular filterbank of shape (n_mels, n_fft // 2 + 1)."""
    if fmax is None:
        fmax = sr / 2.0
    n_bins = n_fft // 2 + 1
    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        left_slope = (bin_freqs - f_left) / max(f_center - f_left, 1e-12)
        right_slope = (f_right - bin_freqs) / max(f_right - f_center, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(left_slope, right_slope))
        # Area normalization (Slaney-style)
        enorm = 2.0 / max(f_right - f_left, 1e-12)
        fb[m] *= enorm
    return fb.astype(np.float32)


def _compute_delta(feat: np.ndarray) -> np.ndarray:
    """Compute first-order temporal derivative (delta) along time axis (axis=1)."""
    if feat.shape[1] < 3:
        return np.zeros_like(feat)
    padded = np.pad(feat, ((0, 0), (1, 1)), mode="edge")
    return 0.5 * (padded[:, 2:] - padded[:, :-2])


def compute_mfcc(
    y: np.ndarray,
    sr: int = TARGET_SR,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mels: int = 64,
    n_mfcc: int = 13,
) -> dict[str, np.ndarray]:
    """Compute STFT, Mel-spectrogram (dB), MFCC (DCT-II), and Delta-MFCC."""
    freqs, times, power_spec, stft_db = compute_stft(y, sr=sr, n_fft=n_fft, hop_length=hop_length)
    fb = mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=20.0, fmax=sr / 2.0)
    mel_energy = np.dot(fb, power_spec)
    mel_db = 10.0 * np.log10(mel_energy + 1e-10)
    mfcc = dct(mel_db, type=2, axis=0, norm="ortho")[:n_mfcc, :]
    delta_mfcc = _compute_delta(mfcc)
    return {
        "stft_freqs": freqs,
        "stft_times": times,
        "power_spec": power_spec,
        "stft_db": stft_db,
        "mel_db": mel_db,
        "mfcc": mfcc,
        "delta_mfcc": delta_mfcc,
    }


def extract_feature_vector(
    y: np.ndarray,
    sr: int = TARGET_SR,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mels: int = 64,
    n_mfcc: int = 13,
    include_delta: bool = True,
    include_spectral: bool = True,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Extract fixed-length acoustic feature vector (default 58 features) + summary details."""
    res = compute_mfcc(
        y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, n_mfcc=n_mfcc
    )
    mfcc = res["mfcc"]
    delta_mfcc = res["delta_mfcc"]
    freqs = res["stft_freqs"]
    power = res["power_spec"]
    mag = np.sqrt(power + 1e-12)

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    feats: list[float] = []
    names: list[str] = []

    for i in range(n_mfcc):
        feats.append(float(mfcc_mean[i]))
        names.append(f"MFCC_{i + 1}_Mean")
    for i in range(n_mfcc):
        feats.append(float(mfcc_std[i]))
        names.append(f"MFCC_{i + 1}_Std")

    if include_delta:
        d_mean = np.mean(delta_mfcc, axis=1)
        d_std = np.std(delta_mfcc, axis=1)
        for i in range(n_mfcc):
            feats.append(float(d_mean[i]))
            names.append(f"Delta_MFCC_{i + 1}_Mean")
        for i in range(n_mfcc):
            feats.append(float(d_std[i]))
            names.append(f"Delta_MFCC_{i + 1}_Std")

    # Frame-level RMS & spectral descriptors
    frames = _frame_signal(y.astype(np.float32), n_fft, hop_length)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    rms_mean = float(np.mean(frame_rms))
    rms_std = float(np.std(frame_rms))

    mag_sum = np.sum(mag, axis=0) + 1e-12
    centroid_frames = np.sum(freqs[:, None] * mag, axis=0) / mag_sum
    bandwidth_frames = np.sqrt(
        np.sum(((freqs[:, None] - centroid_frames[None, :]) ** 2) * mag, axis=0) / mag_sum
    )

    # 85% Spectral Rolloff
    cum_power = np.cumsum(power, axis=0)
    total_power = cum_power[-1, :] + 1e-12
    rolloff_idx = np.argmax(cum_power >= 0.85 * total_power[None, :], axis=0)
    rolloff_frames = freqs[rolloff_idx]

    # Spectral Flatness (geometric mean / arithmetic mean of power)
    geo_mean = np.exp(np.mean(np.log(power + 1e-12), axis=0))
    arith_mean = np.mean(power + 1e-12, axis=0)
    flatness_frames = geo_mean / arith_mean

    spectral_summary = {
        "RMS_Mean": rms_mean,
        "RMS_Std": rms_std,
        "Spectral_Centroid": float(np.mean(centroid_frames)),
        "Spectral_Bandwidth": float(np.mean(bandwidth_frames)),
        "Spectral_Rolloff": float(np.mean(rolloff_frames)),
        "Spectral_Flatness": float(np.mean(flatness_frames)),
    }

    if include_spectral:
        for k, v in spectral_summary.items():
            feats.append(v)
            names.append(k)

    detail = {
        "stft_freqs": res["stft_freqs"],
        "stft_times": res["stft_times"],
        "stft_db": res["stft_db"],
        "mel_db": res["mel_db"],
        "mfcc": mfcc,
        "delta_mfcc": delta_mfcc,
        "mfcc_mean": mfcc_mean,
        "mfcc_std": mfcc_std,
        "spectral_summary": spectral_summary,
    }
    return np.asarray(feats, dtype=np.float32), names, detail
