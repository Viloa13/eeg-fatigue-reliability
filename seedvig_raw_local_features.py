"""Epoch-local SEED-VIG features derived from the released raw EEG.

The released ``de_movingAve`` tensor has unresolved temporal smoothing support.
This module derives a temporally local five-band differential-entropy
representation from each non-overlapping 8-s raw-data epoch independently, so
no feature calculation crosses a calibration or test epoch boundary.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io as sio

BASE_DIR=Path('SEED-VIG')
PERC_DIR=BASE_DIR/'perclos_labels'
PERC_KEY='perclos'
N_SAMPLES=885
EPOCH_DURATION_SEC=8.0

def discretize_perclos(perclos,low,high):
    return np.digitize(perclos,[low,high])

def minutes_to_epochs(minutes):
    return int(minutes*60//8)

RAW_DIR = BASE_DIR / "Raw_Data"
DEFAULT_CACHE_DIR = BASE_DIR / "derived_epoch_local_de_5bands"
FREQUENCY_BANDS = ((1.0, 4.0), (4.0, 8.0), (8.0, 14.0), (14.0, 31.0), (31.0, 50.0))


def epoch_local_differential_entropy(
    data: np.ndarray,
    sample_rate: float,
    epoch_seconds: float = EPOCH_DURATION_SEC,
    *,
    chunk_epochs: int = 64,
) -> np.ndarray:
    """Return epoch x channel x band DE features without cross-epoch smoothing.

    Band-limited variance is estimated from a Hann-windowed periodogram within
    each complete epoch. Under a Gaussian approximation, differential entropy
    is ``0.5 * log(2*pi*e*variance)``. Each epoch is transformed independently.
    """
    values = np.asarray(data)
    if values.ndim != 2:
        raise ValueError("data must have shape samples x channels")
    if sample_rate <= 0 or epoch_seconds <= 0:
        raise ValueError("sample_rate and epoch_seconds must be positive")
    samples_per_epoch = int(round(float(sample_rate) * float(epoch_seconds)))
    if samples_per_epoch <= 1 or values.shape[0] % samples_per_epoch:
        raise ValueError("data must contain an integer number of complete epochs")
    n_epochs = values.shape[0] // samples_per_epoch
    n_channels = values.shape[1]
    output = np.empty((n_epochs, n_channels, len(FREQUENCY_BANDS)), dtype=np.float32)
    window = np.hanning(samples_per_epoch).astype(np.float64)
    window_energy = float(np.sum(window * window))
    frequencies = np.fft.rfftfreq(samples_per_epoch, d=1.0 / float(sample_rate))

    for start in range(0, n_epochs, chunk_epochs):
        stop = min(start + chunk_epochs, n_epochs)
        chunk = np.asarray(
            values[start * samples_per_epoch : stop * samples_per_epoch],
            dtype=np.float64,
        ).reshape(stop - start, samples_per_epoch, n_channels)
        chunk -= chunk.mean(axis=1, keepdims=True)
        spectrum = np.fft.rfft(chunk * window[None, :, None], axis=1)
        periodogram = (np.abs(spectrum) ** 2) / (window_energy * float(sample_rate))
        for band_index, (low, high) in enumerate(FREQUENCY_BANDS):
            mask = (frequencies >= low) & (frequencies < high)
            band_variance = np.trapezoid(
                periodogram[:, mask, :], frequencies[mask], axis=1
            )
            entropy = 0.5 * np.log(
                2.0 * np.pi * np.e * np.maximum(band_variance, np.finfo(float).tiny)
            )
            output[start:stop, :, band_index] = entropy.astype(np.float32)
    return output


def _load_raw_eeg(path: Path) -> tuple[np.ndarray, float, list[str]]:
    eeg = sio.loadmat(
        str(path), variable_names=["EEG"], squeeze_me=True, struct_as_record=False
    )["EEG"]
    data = np.asarray(eeg.data)
    sample_rate = float(eeg.sample_rate)
    channels = [str(value) for value in np.atleast_1d(eeg.chn)]
    return data, sample_rate, channels


def load_raw_local_session(
    stem: str,
    low: float,
    high: float,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict:
    """Load one session, deriving and caching epoch-local raw EEG features."""
    raw_path = RAW_DIR / f"{stem}.mat"
    perclos_path = PERC_DIR / f"{stem}.mat"
    if not raw_path.exists() or not perclos_path.exists():
        raise FileNotFoundError(stem)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{stem}.npz"
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        tensor = np.asarray(cached["features"], dtype=np.float32)
        sample_rate = float(cached["sample_rate"])
        channels = [str(value) for value in cached["channels"]]
    else:
        data, sample_rate, channels = _load_raw_eeg(raw_path)
        tensor = epoch_local_differential_entropy(data, sample_rate)
        np.savez_compressed(
            cache_path,
            features=tensor,
            sample_rate=np.asarray(sample_rate),
            channels=np.asarray(channels),
        )
    if tensor.shape[0] != N_SAMPLES:
        raise ValueError(f"{stem}: expected {N_SAMPLES} epochs, found {tensor.shape[0]}")
    perclos = sio.loadmat(str(perclos_path))[PERC_KEY].ravel().astype(np.float64)
    if len(perclos) != tensor.shape[0]:
        raise ValueError(f"{stem}: feature/label length mismatch")
    labels = discretize_perclos(perclos, low, high)
    return {
        "subject": stem,
        "features": tensor.reshape(tensor.shape[0], -1).astype(np.float32),
        "labels": labels,
        "perclos": perclos,
        "sample_rate": sample_rate,
        "channels": channels,
        "feature_representation": "raw_epoch_local_de_5bands",
    }


def load_all_raw_local_sessions(
    low: float,
    high: float,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict]:
    stems = sorted(path.stem for path in RAW_DIR.glob("*.mat"))
    return [load_raw_local_session(stem, low, high, cache_dir) for stem in stems]
