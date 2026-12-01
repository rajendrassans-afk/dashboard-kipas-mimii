"""Generate a lightweight, realistic, MIMII-structured acoustic fan dataset (240 WAV clips, ~15 MB).

Folder structure mirrors MIMII:
    data/fan_dataset/{snr_label}/{fan_id}/{label}/{idx:04d}.wav
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATASET_DIR = DATA_DIR / "fan_dataset"
METADATA_PATH = DATA_DIR / "metadata.csv"

SR = 16000
DURATION_S = 2.0
N_SAMPLES = int(SR * DURATION_S)

FAN_PROFILES = {
    "id_00": {"rpm": 2550.0, "blades": 7, "res_hz": 1150.0},
    "id_02": {"rpm": 2880.0, "blades": 7, "res_hz": 1420.0},
    "id_04": {"rpm": 3120.0, "blades": 9, "res_hz": 1680.0},
    "id_06": {"rpm": 2700.0, "blades": 9, "res_hz": 1290.0},
}

SNR_LIST = [(-6, "-6dB"), (0, "0dB"), (6, "6dB")]
N_NORMAL_PER_GROUP = 12
N_ABNORMAL_PER_GROUP = 8


def _bandpass(sig: np.ndarray, low: float, high: float, order: int = 4) -> np.ndarray:
    nyq = SR / 2.0
    sos = butter(order, [max(low / nyq, 1e-4), min(high / nyq, 0.99)], btype="bandpass", output="sos")
    return sosfilt(sos, sig)


def _pink_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(np.fft.rfft(white) * scale, n=n)
    pink = pink / (np.std(pink) + 1e-12)
    return pink


def _synthesize_normal_fan(rng: np.random.Generator, profile: dict[str, float]) -> np.ndarray:
    t = np.arange(N_SAMPLES, dtype=np.float64) / SR
    rpm = profile["rpm"] * rng.uniform(0.95, 1.05)
    shaft_hz = rpm / 60.0
    bpf = shaft_hz * profile["blades"]

    # Gentle realistic RPM wander (0.3-1.2 Hz)
    wander_freq = rng.uniform(0.3, 1.2)
    wander_amp = rng.uniform(0.004, 0.014) * bpf
    inst_phase = 2.0 * np.pi * (bpf * t + (wander_amp / (2.0 * np.pi * wander_freq)) * np.sin(2.0 * np.pi * wander_freq * t))

    sig = np.zeros(N_SAMPLES, dtype=np.float64)
    # BPF fundamental + harmonics (2x..5x)
    harm_amps = [1.0, 0.48, 0.24, 0.13, 0.07]
    for h_idx, amp in enumerate(harm_amps, start=1):
        phase_off = rng.uniform(0, 2.0 * np.pi)
        amp_jit = amp * rng.uniform(0.85, 1.15)
        sig += amp_jit * np.sin(h_idx * inst_phase + phase_off)

    # Weak motor shaft fundamental
    sig += rng.uniform(0.08, 0.18) * np.sin(2.0 * np.pi * shaft_hz * t + rng.uniform(0, 2 * np.pi))

    # Smooth aerodynamic airflow broadband turbulence + enclosure resonance
    airflow = _bandpass(rng.standard_normal(N_SAMPLES), 350.0, 3200.0, order=3)
    airflow /= np.std(airflow) + 1e-12
    res_hz = profile["res_hz"] * rng.uniform(0.95, 1.05)
    res_band = _bandpass(rng.standard_normal(N_SAMPLES), res_hz - 180.0, res_hz + 180.0, order=3)
    res_band /= np.std(res_band) + 1e-12

    # Natural mild airflow gust envelope
    gust = 1.0 + rng.uniform(0.02, 0.09) * np.sin(2.0 * np.pi * rng.uniform(0.4, 1.8) * t + rng.uniform(0, 2 * np.pi))
    sig = (0.55 * sig + rng.uniform(0.42, 0.62) * airflow + rng.uniform(0.14, 0.28) * res_band) * gust

    # Normalize fan signal RMS to ~0.18
    sig = sig / (np.sqrt(np.mean(sig**2)) + 1e-12) * 0.18
    return sig


def _inject_anomaly(
    rng: np.random.Generator,
    normal_sig: np.ndarray,
    profile: dict[str, float],
    anomaly_type: str,
) -> np.ndarray:
    t = np.arange(N_SAMPLES, dtype=np.float64) / SR
    sig = normal_sig.copy()
    rms_ref = np.sqrt(np.mean(sig**2)) + 1e-12
    # Varying severity (moderate-subtle to clear) so classification at -6 dB remains genuinely challenging
    severity = rng.uniform(0.48, 1.02)

    if anomaly_type == "highfreq_roughness":
        # Bearing friction / dry lubricant hiss in 2.4 - 6.2 kHz
        f_lo = rng.uniform(2200.0, 3000.0)
        f_hi = rng.uniform(5000.0, 6500.0)
        hiss = _bandpass(rng.standard_normal(N_SAMPLES), f_lo, f_hi, order=4)
        hiss /= np.sqrt(np.mean(hiss**2)) + 1e-12
        # Mild periodic scraping modulation
        scrape_hz = rng.uniform(8.0, 22.0)
        mod = 1.0 + 0.35 * np.sin(2.0 * np.pi * scrape_hz * t + rng.uniform(0, 2 * np.pi))
        sig += (0.52 * severity * rms_ref) * hiss * mod

    elif anomaly_type == "shaft_imbalance":
        # Mechanical blade imbalance: AM wobble at shaft frequency + sub-harmonic rumble
        shaft_hz = (profile["rpm"] / 60.0) * rng.uniform(0.94, 1.06)
        am = 1.0 + (0.36 * severity) * np.sin(2.0 * np.pi * shaft_hz * t + rng.uniform(0, 2 * np.pi))
        sig = sig * am
        rumble = _bandpass(rng.standard_normal(N_SAMPLES), 70.0, 260.0, order=3)
        rumble /= np.sqrt(np.mean(rumble**2)) + 1e-12
        sig += (0.55 * severity * rms_ref) * rumble
        # Extra sub-harmonic tone
        sig += (0.32 * severity * rms_ref) * np.sin(2.0 * np.pi * (0.5 * shaft_hz) * t + rng.uniform(0, 2 * np.pi))

    elif anomaly_type == "intermittent_rattle":
        # Irregular damped mechanical clicks / housing rattle
        n_clicks = int(rng.integers(6, 18))
        click_sig = np.zeros(N_SAMPLES, dtype=np.float64)
        click_len = int(0.025 * SR)
        tc = np.arange(click_len) / SR
        for _ in range(n_clicks):
            pos = int(rng.integers(0, N_SAMPLES - click_len))
            f_click = rng.uniform(1600.0, 4400.0)
            decay = np.exp(-tc * rng.uniform(140.0, 280.0))
            amp = rng.uniform(0.7, 1.4)
            click_sig[pos : pos + click_len] += amp * decay * np.sin(2.0 * np.pi * f_click * tc)
        click_sig /= np.sqrt(np.mean(click_sig**2)) + 1e-12
        sig += (0.48 * severity * rms_ref) * click_sig

    # Re-normalize combined fan signal RMS close to reference so classifier cannot cheat on loudness alone
    sig = sig / (np.sqrt(np.mean(sig**2)) + 1e-12) * 0.18
    return sig


def _add_industrial_noise(rng: np.random.Generator, fan_sig: np.ndarray, snr_db: float) -> np.ndarray:
    t = np.arange(N_SAMPLES, dtype=np.float64) / SR
    pink = _pink_noise(rng, N_SAMPLES)
    # Panel electronics ambient hum (50 Hz + 100 Hz + 150 Hz) + broadband room noise
    hum = (
        rng.uniform(0.15, 0.35) * np.sin(2.0 * np.pi * 50.0 * t + rng.uniform(0, 2 * np.pi))
        + rng.uniform(0.08, 0.22) * np.sin(2.0 * np.pi * 100.0 * t + rng.uniform(0, 2 * np.pi))
        + rng.uniform(0.04, 0.12) * np.sin(2.0 * np.pi * 150.0 * t + rng.uniform(0, 2 * np.pi))
    )
    ambient = pink + hum + rng.uniform(0.15, 0.30) * rng.standard_normal(N_SAMPLES)
    ambient_rms = np.sqrt(np.mean(ambient**2)) + 1e-12
    sig_rms = np.sqrt(np.mean(fan_sig**2)) + 1e-12

    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    mixed = fan_sig + ambient * (target_noise_rms / ambient_rms)

    # Soft peak safety limit to avoid digital clipping while preserving dynamics
    peak = np.max(np.abs(mixed))
    if peak > 0.95:
        mixed = mixed * (0.95 / peak)
    return mixed.astype(np.float32)


def main() -> None:
    rng = np.random.default_rng(42)
    anomaly_types = ["highfreq_roughness", "shaft_imbalance", "intermittent_rattle"]
    rows: list[dict[str, object]] = []
    total_bytes = 0

    for snr_db, snr_label in SNR_LIST:
        for fan_id, profile in FAN_PROFILES.items():
            # Normal clips
            norm_dir = DATASET_DIR / snr_label / fan_id / "normal"
            norm_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(N_NORMAL_PER_GROUP):
                fan_sig = _synthesize_normal_fan(rng, profile)
                mixed = _add_industrial_noise(rng, fan_sig, snr_db)
                pcm = np.clip(mixed * 32767.0, -32768, 32767).astype(np.int16)
                out_path = norm_dir / f"{idx:04d}.wav"
                wavfile.write(out_path, SR, pcm)
                total_bytes += out_path.stat().st_size
                rows.append(
                    {
                        "filepath": str(out_path.relative_to(ROOT)).replace("\\", "/"),
                        "filename": out_path.name,
                        "fan_id": fan_id,
                        "snr_db": snr_db,
                        "snr_label": snr_label,
                        "label": "normal",
                        "y_true": 0,
                        "sr": SR,
                        "duration_s": DURATION_S,
                        "rms": round(float(np.sqrt(np.mean(mixed**2))), 5),
                        "anomaly_type": "none",
                    }
                )

            # Abnormal clips
            abn_dir = DATASET_DIR / snr_label / fan_id / "abnormal"
            abn_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(N_ABNORMAL_PER_GROUP):
                atype = anomaly_types[idx % len(anomaly_types)]
                base_fan = _synthesize_normal_fan(rng, profile)
                abn_fan = _inject_anomaly(rng, base_fan, profile, atype)
                mixed = _add_industrial_noise(rng, abn_fan, snr_db)
                pcm = np.clip(mixed * 32767.0, -32768, 32767).astype(np.int16)
                out_path = abn_dir / f"{idx:04d}.wav"
                wavfile.write(out_path, SR, pcm)
                total_bytes += out_path.stat().st_size
                rows.append(
                    {
                        "filepath": str(out_path.relative_to(ROOT)).replace("\\", "/"),
                        "filename": out_path.name,
                        "fan_id": fan_id,
                        "snr_db": snr_db,
                        "snr_label": snr_label,
                        "label": "abnormal",
                        "y_true": 1,
                        "sr": SR,
                        "duration_s": DURATION_S,
                        "rms": round(float(np.sqrt(np.mean(mixed**2))), 5),
                        "anomaly_type": atype,
                    }
                )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with METADATA_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Generated {len(rows)} WAV clips in {DATASET_DIR} "
        f"({total_bytes / (1024 * 1024):.2f} MB) -> {METADATA_PATH}"
    )


if __name__ == "__main__":
    main()
