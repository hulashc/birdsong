"""Audio → manifold pipeline.

This is the single Python implementation of feature extraction and manifold
projection. ``process_birds.py`` is a thin batch driver over it, and
``src/features.js`` is the browser port held in step by a conformance test.

Feature layout (must match features.js exactly):
  [mfcc_0..39, chroma_0..11, centroid, bandwidth, rolloff, zcr, onset]  → 57 dims

Shared-basis model (AUDIT.md decision D-1)
------------------------------------------
Species used to get their own PCA fit, which put every species in a different
coordinate system and made centroid comparison — the whole basis of the kNN
feature — meaningless. Instead ``fit_basis`` fits one StandardScaler + PCA
across the concatenation of every species, and ``apply_basis`` projects through
that shared basis. The basis is persisted in birdsong_data.json so the browser
can project uploads into the same space.
"""

from __future__ import annotations

from typing import Any

import numpy as np

SR = 22050
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512
N_PCA = 3

FEATURES_USED = [
    "mfcc_40", "chroma_12", "centroid",
    "bandwidth", "rolloff", "zcr", "onset",
]

# Number of feature dimensions produced by extract_features().
N_FEATURES = 57


def extract_features(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract the raw (frames, 57) feature matrix from an audio array.

    Returns
    -------
    (feature_matrix, centroid_row, n_frames)
        ``centroid_row`` is the un-normalised spectral centroid in Hz, returned
        alongside because callers need it for the display channel.

    Raises
    ------
    ValueError
        If the audio is too short to extract features from.
    """
    import librosa  # noqa: PLC0415

    if len(y) < N_FFT:
        raise ValueError(
            f"Audio too short ({len(y)} samples). Need at least {N_FFT}."
        )

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    chroma = librosa.feature.chroma_stft(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    bandwidth = librosa.feature.spectral_bandwidth(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    zcr = librosa.feature.zero_crossing_rate(
        y, frame_length=N_FFT, hop_length=HOP_LENGTH
    )
    onset_env = librosa.onset.onset_strength(
        y=y, sr=sr, hop_length=HOP_LENGTH
    )[np.newaxis, :]  # (1, frames)

    n_frames = min(
        mfcc.shape[1],
        chroma.shape[1],
        centroid.shape[1],
        bandwidth.shape[1],
        rolloff.shape[1],
        zcr.shape[1],
        onset_env.shape[1],
    )

    if n_frames < N_PCA + 1:
        raise ValueError(
            f"Too few frames ({n_frames}). Increase audio duration."
        )

    feature_matrix = np.vstack(
        [
            mfcc[:, :n_frames],       # 40
            chroma[:, :n_frames],     # 12
            centroid[:, :n_frames],   #  1
            bandwidth[:, :n_frames],  #  1
            rolloff[:, :n_frames],    #  1
            zcr[:, :n_frames],        #  1
            onset_env[:, :n_frames],  #  1
        ]
    ).T  # (frames, 57)

    return feature_matrix, centroid, n_frames


def fit_basis(matrices: list[np.ndarray]) -> dict[str, Any]:
    """Fit one shared StandardScaler + PCA across every species.

    Parameters
    ----------
    matrices:
        One (frames, 57) feature matrix per species.

    Returns
    -------
    A JSON-serialisable basis dict. ``coord_scale`` is a single global divisor
    chosen so the whole embedding fits in [-1, 1] — applying one shared scale
    rather than a per-species one is what keeps centroids comparable.
    """
    from sklearn.decomposition import PCA  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    if not matrices:
        raise ValueError("fit_basis needs at least one feature matrix")

    stacked = np.vstack(matrices)

    scaler = StandardScaler().fit(stacked)
    X = scaler.transform(stacked)
    pca = PCA(n_components=N_PCA, random_state=0).fit(X)

    basis: dict[str, Any] = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "pca_mean": pca.mean_.tolist(),
        "components": pca.components_.tolist(),
        "coord_scale": 1.0,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "features_used": FEATURES_USED,
        "n_features": N_FEATURES,
        "sr": SR,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "n_mfcc": N_MFCC,
    }

    # Choose the global scale from the projection of all species at once.
    all_coords = _project(stacked, basis)
    m = float(np.max(np.abs(all_coords))) if all_coords.size else 0.0
    basis["coord_scale"] = m if m > 0 else 1.0

    return basis


def _project(matrix: np.ndarray, basis: dict[str, Any]) -> np.ndarray:
    """Scale then project a feature matrix, without the coord_scale divisor."""
    mean = np.asarray(basis["mean"], dtype=np.float64)
    scale = np.asarray(basis["scale"], dtype=np.float64)
    pca_mean = np.asarray(basis["pca_mean"], dtype=np.float64)
    components = np.asarray(basis["components"], dtype=np.float64)

    X = (np.asarray(matrix, dtype=np.float64) - mean) / scale
    return (X - pca_mean) @ components.T


def apply_basis(matrix: np.ndarray, basis: dict[str, Any]) -> np.ndarray:
    """Project a feature matrix into the shared 3D basis."""
    coords = _project(matrix, basis)
    return coords / float(basis.get("coord_scale") or 1.0)


def frame_times(n_frames: int, sr: int) -> np.ndarray:
    import librosa  # noqa: PLC0415

    return librosa.frames_to_time(
        np.arange(n_frames), sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT
    )


def frame_energy(y: np.ndarray, n_frames: int) -> np.ndarray:
    """Per-frame RMS, normalised to [0, 1] against this clip's 95th percentile.

    Deliberately per-clip: energy drives the colour channel, so each recording
    should use the full colour range. Unlike xyz it is not compared across
    species.
    """
    import librosa  # noqa: PLC0415

    rms = librosa.feature.rms(
        y=y, frame_length=N_FFT, hop_length=HOP_LENGTH
    )[0, :n_frames]
    rms = rms / (float(np.percentile(rms, 95)) + 1e-9)
    return np.clip(rms, 0.0, 1.0)


def normalised_centroid(
    centroid_row: np.ndarray, n_frames: int, sr: int
) -> np.ndarray:
    """Spectral centroid normalised to [0, 1] by the Nyquist frequency.

    features.js must use the same normalisation; it previously min-max scaled
    this field, which gave the same key two incompatible meanings (B11).
    """
    nyquist = sr / 2.0
    return np.clip(centroid_row[0, :n_frames] / nyquist, 0.0, 1.0)


def process_audio(
    filepath: str,
    species: str = "unknown",
    duration: float = 10.0,
    basis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load one audio file and return its manifold dict.

    Parameters
    ----------
    filepath:
        Path to the audio file.
    species:
        Name tag embedded in the output.
    duration:
        Seconds to analyse. Longer files are truncated.
    basis:
        Shared basis from ``fit_basis``. When omitted a basis is fitted from
        this file alone, which is only meaningful for inspecting a single
        recording in isolation — coordinates from such a fit are NOT comparable
        with anything else.

    Raises
    ------
    ValueError
        If the audio is too short to extract features from.
    """
    import librosa  # noqa: PLC0415

    y, sr = librosa.load(filepath, sr=SR, duration=duration, mono=True)

    feature_matrix, centroid_row, n_frames = extract_features(y, sr)

    if basis is None:
        basis = fit_basis([feature_matrix])
    coords = apply_basis(feature_matrix, basis)

    return {
        "species": species,
        "sr": int(sr),
        "hop_length": int(HOP_LENGTH),
        "duration_s": float(len(y) / sr),
        "features_used": list(FEATURES_USED),
        "t": frame_times(n_frames, sr).tolist(),
        "xyz": coords.tolist(),
        "energy": frame_energy(y, n_frames).tolist(),
        "spectral_centroid": normalised_centroid(centroid_row, n_frames, sr).tolist(),
    }
