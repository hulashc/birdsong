"""Batch driver: birds/*.{mp3,wav,ogg,flac} → birdsong_data.json.

Thin wrapper over api/pipeline.py, which owns the feature extraction and
projection maths. This script only handles file discovery, the two-pass
global-basis fit, and serialisation.

Two passes are required (AUDIT.md decision D-1): every species' features must
be extracted before the shared StandardScaler + PCA can be fitted across all
of them, and only then can each species be projected. Fitting per species — as
this script used to — put each one in its own coordinate system, which made the
centroid distances underpinning the kNN feature meaningless.

Output format (version 2):
    {
      "version": 2,
      "basis":   { mean, scale, pca_mean, components, coord_scale, ... },
      "species": { "<slug>": { t, xyz, energy, spectral_centroid, ... } }
    }
"""

from __future__ import annotations

import json
import os
import sys
import traceback

import librosa

from api.pipeline import (
    FEATURES_USED,
    HOP_LENGTH,
    SR,
    apply_basis,
    extract_features,
    fit_basis,
    frame_energy,
    frame_times,
    normalised_centroid,
)

BIRDS_FOLDER = "birds"
OUT_PATH = "birdsong_data.json"
DURATION = 10.0
AUDIO_EXT = (".mp3", ".wav", ".ogg", ".oga", ".flac")
DATA_VERSION = 2


def _force_utf8_stdout() -> None:
    """Windows consoles default to cp1252, which cannot encode the arrows and
    dashes in this script's progress output. Without this the script dies with
    UnicodeEncodeError before processing anything."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main() -> int:
    _force_utf8_stdout()
    if not os.path.isdir(BIRDS_FOLDER):
        print(f"No '{BIRDS_FOLDER}' directory. Run scripts/download_birds.py first.")
        return 1

    # ── Pass 1: extract features for every species ─────────────────────────
    extracted: dict[str, dict] = {}

    for filename in sorted(os.listdir(BIRDS_FOLDER)):
        if not filename.lower().endswith(AUDIO_EXT):
            continue

        species = os.path.splitext(filename)[0].lower().replace(" ", "_")
        filepath = os.path.join(BIRDS_FOLDER, filename)
        print(f"Extracting: {filename} → '{species}'")

        try:
            y, sr = librosa.load(filepath, sr=SR, duration=DURATION, mono=True)
            feature_matrix, centroid_row, n_frames = extract_features(y, sr)
        except ValueError as e:
            print(f"  Skipped — {e}")
            continue
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            continue

        extracted[species] = {
            "matrix": feature_matrix,
            "duration_s": float(len(y) / sr),
            "sr": int(sr),
            "t": frame_times(n_frames, sr),
            "energy": frame_energy(y, n_frames),
            "spectral_centroid": normalised_centroid(centroid_row, n_frames, sr),
        }
        print(f"  {n_frames} frames, {extracted[species]['duration_s']:.2f}s")

    if not extracted:
        print("\nNo audio processed. Nothing written.")
        return 1

    # ── Pass 2: fit one shared basis, then project each species ────────────
    print(f"\nFitting shared PCA basis across {len(extracted)} species...")
    basis = fit_basis([e["matrix"] for e in extracted.values()])
    evr = basis["explained_variance_ratio"]
    print(
        "  explained variance: "
        + ", ".join(f"PC{i + 1} {v:.1%}" for i, v in enumerate(evr))
        + f"  (total {sum(evr):.1%})"
    )
    print(f"  coord_scale: {basis['coord_scale']:.4f}")

    species_out: dict[str, dict] = {}
    for species, e in extracted.items():
        coords = apply_basis(e["matrix"], basis)
        species_out[species] = {
            "sr": e["sr"],
            "hop_length": int(HOP_LENGTH),
            "duration_s": e["duration_s"],
            "features_used": list(FEATURES_USED),
            "t": [round(float(v), 4) for v in e["t"]],
            "xyz": [[round(float(c), 5) for c in row] for row in coords],
            "energy": [round(float(v), 4) for v in e["energy"]],
            "spectral_centroid": [round(float(v), 4) for v in e["spectral_centroid"]],
        }

    payload = {
        "version": DATA_VERSION,
        "basis": basis,
        "species": species_out,
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    size_kb = os.path.getsize(OUT_PATH) // 1024
    print(f"\nFinished. {len(species_out)} species written to {OUT_PATH} ({size_kb} KB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
