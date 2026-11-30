"""Unit tests for the audio pipeline and species store.

Run with:  pytest -v
"""

from __future__ import annotations

import math
import struct
import wave

import numpy as np
import pytest


def _make_sine_wav(
    path: str,
    duration: float = 2.0,
    sr: int = 22050,
    f0: float = 440.0,
) -> None:
    """Write a simple two-tone sine WAV file for testing."""
    n_samples = int(sr * duration)
    t = np.linspace(0, duration, n_samples, endpoint=False)
    # Mix two frequencies so chroma / MFCC are non-trivial
    signal = 0.5 * np.sin(2 * math.pi * f0 * t) + 0.3 * np.sin(2 * math.pi * 2 * f0 * t)
    signal = (signal * 32767).astype(np.int16)

    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(signal.tobytes())


# ---------------------------------------------------------------------------
# process_audio
# ---------------------------------------------------------------------------

def test_process_audio_returns_valid_schema(tmp_path):
    """process_audio should return a dict with all required keys."""
    wav_path = str(tmp_path / "test.wav")
    _make_sine_wav(wav_path, duration=3.0)

    from api.pipeline import process_audio

    result = process_audio(wav_path, species="test_bird", duration=3.0)

    required_keys = {
        "species", "sr", "hop_length", "duration_s",
        "features_used", "t", "xyz", "energy", "spectral_centroid",
    }
    assert required_keys.issubset(result.keys())
    assert result["species"] == "test_bird"
    assert len(result["xyz"]) == len(result["t"]) == len(result["energy"])
    assert all(len(pt) == 3 for pt in result["xyz"])
    assert result["sr"] == 22050


def test_process_audio_xyz_normalised(tmp_path):
    """All xyz coordinates should be in [-1, 1]."""
    wav_path = str(tmp_path / "test2.wav")
    _make_sine_wav(wav_path, duration=3.0)

    from api.pipeline import process_audio

    result = process_audio(wav_path, duration=3.0)
    coords = np.array(result["xyz"])
    assert coords.max() <= 1.0 + 1e-6
    assert coords.min() >= -1.0 - 1e-6


def test_process_audio_energy_clipped(tmp_path):
    """Energy values must all be in [0, 1]."""
    wav_path = str(tmp_path / "test3.wav")
    _make_sine_wav(wav_path, duration=3.0)

    from api.pipeline import process_audio

    result = process_audio(wav_path, duration=3.0)
    energy = np.array(result["energy"])
    assert energy.min() >= 0.0
    assert energy.max() <= 1.0


def test_process_audio_spectral_centroid_normalised(tmp_path):
    """spectral_centroid is Nyquist-normalised, so it must sit in [0, 1].

    features.js must use the same normalisation; it previously min-max scaled
    this field, giving the same key two incompatible meanings (B11).
    """
    wav_path = str(tmp_path / "test_sc.wav")
    _make_sine_wav(wav_path, duration=3.0, f0=1000.0)

    from api.pipeline import process_audio

    result = process_audio(wav_path, duration=3.0)
    sc = np.array(result["spectral_centroid"])
    assert sc.min() >= 0.0
    assert sc.max() <= 1.0
    # A 1 kHz + 2 kHz tone pair sits well below Nyquist (11025 Hz).
    assert 0.0 < sc.mean() < 0.5


def test_process_audio_too_short_raises(tmp_path):
    """Very short audio should raise ValueError."""
    wav_path = str(tmp_path / "short.wav")
    with wave.open(wav_path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(struct.pack("<100h", *([0] * 100)))

    from api.pipeline import process_audio

    with pytest.raises(ValueError, match="too short"):
        process_audio(wav_path, duration=1.0)


# ---------------------------------------------------------------------------
# Shared basis (decision D-1)
# ---------------------------------------------------------------------------

def _feature_matrix(tmp_path, name: str, f0: float) -> np.ndarray:
    import librosa

    from api.pipeline import SR, extract_features

    wav_path = str(tmp_path / name)
    _make_sine_wav(wav_path, duration=2.0, f0=f0)
    y, sr = librosa.load(wav_path, sr=SR, duration=2.0, mono=True)
    matrix, _, _ = extract_features(y, sr)
    return matrix


def test_fit_basis_shape_and_metadata(tmp_path):
    from api.pipeline import N_FEATURES, fit_basis

    matrices = [
        _feature_matrix(tmp_path, "a.wav", 440.0),
        _feature_matrix(tmp_path, "b.wav", 880.0),
    ]
    basis = fit_basis(matrices)

    assert len(basis["mean"]) == N_FEATURES
    assert len(basis["scale"]) == N_FEATURES
    assert len(basis["components"]) == 3
    assert all(len(row) == N_FEATURES for row in basis["components"])
    assert basis["coord_scale"] > 0
    assert len(basis["explained_variance_ratio"]) == 3


def test_apply_basis_is_shared_across_inputs(tmp_path):
    """The whole point of D-1: one basis projects every input into one space.

    Projecting two different clips through the same basis must put them in the
    same coordinate system, so the result is bounded by the shared coord_scale
    and is reproducible.
    """
    from api.pipeline import apply_basis, fit_basis

    m_a = _feature_matrix(tmp_path, "c.wav", 440.0)
    m_b = _feature_matrix(tmp_path, "d.wav", 1760.0)
    basis = fit_basis([m_a, m_b])

    coords_a = apply_basis(m_a, basis)
    coords_b = apply_basis(m_b, basis)

    assert coords_a.shape[1] == 3
    # Fitted over both, so the union is bounded by [-1, 1].
    both = np.vstack([coords_a, coords_b])
    assert np.abs(both).max() <= 1.0 + 1e-9

    # Deterministic: same input through same basis gives same coords.
    assert np.allclose(coords_a, apply_basis(m_a, basis))

    # Two clearly different signals must not collapse onto each other.
    assert np.linalg.norm(coords_a.mean(axis=0) - coords_b.mean(axis=0)) > 1e-3


def test_apply_basis_is_affine_not_refitted(tmp_path):
    """Projecting a subset must equal the matching rows of the full projection.

    A per-input refit (the old behaviour) would fail this, because the fit
    would change with the subset.
    """
    from api.pipeline import apply_basis, fit_basis

    matrix = _feature_matrix(tmp_path, "e.wav", 660.0)
    basis = fit_basis([matrix])

    full = apply_basis(matrix, basis)
    half = apply_basis(matrix[:20], basis)
    assert np.allclose(full[:20], half)


# ---------------------------------------------------------------------------
# SpeciesStore
# ---------------------------------------------------------------------------

def _manifold(name: str, n: int = 10, offset: float = 0.0) -> dict:
    xyz = [
        [math.sin(j + offset), math.cos(j + offset), 0.1 * j]
        for j in range(n)
    ]
    return {
        "sr": 22050, "hop_length": 512,
        "duration_s": 1.0, "features_used": [],
        "t": list(range(n)), "xyz": xyz,
        "energy": [0.5] * n, "spectral_centroid": [0.5] * n,
    }


def test_species_store_classify(tmp_path):
    """SpeciesStore.classify should return k results sorted by distance."""
    import json

    from api.store import SpeciesStore

    data = {
        name: _manifold(name, offset=float(i))
        for i, name in enumerate(["robin", "blackbird", "wren"])
    }
    data_path = tmp_path / "test_data.json"
    data_path.write_text(json.dumps({"version": 2, "basis": {}, "species": data}))

    store = SpeciesStore(data_path)
    assert len(store) == 3

    results = store.classify(data["robin"], k=3)
    assert len(results) == 3
    assert results[0]["species"] == "robin"
    assert results[0]["rank"] == 1
    assert results[0]["distance"] < 1e-6
    assert all(1 <= r["similarity_pct"] <= 100 for r in results)

    # Sorted by ascending distance.
    dists = [r["distance"] for r in results]
    assert dists == sorted(dists)


def test_species_store_version2_envelope_is_unwrapped(tmp_path):
    """"basis" and "version" must never be mistaken for species (trap T2)."""
    import json

    from api.store import SpeciesStore

    payload = {
        "version": 2,
        "basis": {"coord_scale": 2.0, "components": [[1.0], [0.0], [0.0]]},
        "species": {"robin": _manifold("robin"), "wren": _manifold("wren", offset=1.0)},
    }
    data_path = tmp_path / "v2.json"
    data_path.write_text(json.dumps(payload))

    store = SpeciesStore(data_path)
    names = [s["species"] for s in store.list_metadata()]

    assert store.version == 2
    assert names == ["robin", "wren"]
    assert "basis" not in names
    assert "version" not in names
    assert store.basis is not None
    assert store.basis["coord_scale"] == 2.0


def test_species_store_reads_legacy_species_map(tmp_path):
    """Version 1 files (a bare species map) must still load."""
    import json

    from api.store import SpeciesStore

    data_path = tmp_path / "v1.json"
    data_path.write_text(json.dumps({"robin": _manifold("robin")}))

    store = SpeciesStore(data_path)
    assert store.version == 1
    assert [s["species"] for s in store.list_metadata()] == ["robin"]
    assert store.basis is None


def test_species_store_reads_legacy_single_species(tmp_path):
    """Version 1 files holding one species inline must still load."""
    import json

    from api.store import SpeciesStore

    payload = _manifold("robin")
    payload["species"] = "robin"
    data_path = tmp_path / "single.json"
    data_path.write_text(json.dumps(payload))

    store = SpeciesStore(data_path)
    assert [s["species"] for s in store.list_metadata()] == ["robin"]


def test_species_store_missing_file_warns(tmp_path):
    from api.store import SpeciesStore

    with pytest.warns(UserWarning, match="not found"):
        store = SpeciesStore(tmp_path / "nope.json")
    assert len(store) == 0
    assert store.classify(_manifold("x"), k=3) == []


def test_dist_to_similarity_matches_knn_js():
    """store.py must agree with knn.js distToSimilarity() exactly.

    knn.js: Math.round(Math.max(1, Math.min(100, 100 * Math.exp(-1.5 * d))))
    """
    from api.store import _dist_to_similarity

    for dist in [0.0, 0.1, 0.5, 1.0, 1.4, 2.0, 5.0, 50.0]:
        expected = min(100, max(1, round(100.0 * math.exp(-1.5 * dist))))
        assert _dist_to_similarity(dist) == expected, f"mismatch at d={dist}"
