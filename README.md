# Birdsong Acoustic Manifold

[![CI](https://github.com/hulashc/birdsong/actions/workflows/ci.yml/badge.svg)](https://github.com/hulashc/birdsong/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/live%20demo-hulashc.github.io-brightgreen)](https://hulashc.github.io/birdsong/)
[![Python 3.11 | 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Three.js](https://img.shields.io/badge/Three.js-r160-black?logo=threedotjs)](https://threejs.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

An interactive 3D acoustic manifold visualisation of bird vocalisations. It extracts a
57-dimensional feature vector per audio frame, projects every species through **one
shared PCA basis** into 3D, ranks species by nearest-centroid distance, and serves it
through a FastAPI backend with a Three.js frontend and a conversational assistant.

**[Try the live demo →](https://hulashc.github.io/birdsong/)**

---

## How It Works

```
Raw audio (.ogg/.mp3/.wav/.flac)
    │
    ▼
[librosa] 57 features per 23 ms frame
    │  MFCC (40) + Chroma (12) + Centroid + Bandwidth + Rolloff + ZCR + Onset
    ▼
[scikit-learn] ONE StandardScaler + PCA fitted across ALL species
    │  PC1 Timbre | PC2 Texture | PC3 Spectral Range
    │  The basis is stored in birdsong_data.json and reused for every
    │  projection, which is what makes species comparable to each other.
    ▼
[Three.js] Animated 3D trajectory, coloured by frame energy
    ▼
[Nearest centroid] Euclidean distance in the shared space → ranked species
    ▼
[Groq / Llama 3.1] Conversational ornithology assistant
```

### Why one shared basis

Each species used to get its own PCA fit. That put every species in a different
coordinate system, so comparing their centroids — which is what the similarity ranking
does — compared numbers that had no common meaning. Fitting a single basis across the
whole corpus fixes this; every species now self-classifies correctly (20/20), and an
uploaded recording of a known species ranks as itself at 100%.

The three components capture 34.6% of total variance (PC1 15.4%, PC2 10.1%, PC3 9.0%).
That is modest by design: 57 heterogeneous audio features compressed to 3 dimensions for
visualisation, not a tuned classifier.

### A note on "kNN"

`src/knn.js` and `SpeciesStore.classify` implement **nearest-centroid** classification:
each species is reduced to the mean of its manifold points, and a query is ranked by
Euclidean distance to those centroids. `k` is how many results are returned, not a
neighbour count. The filename is historical.

---

## Architecture

```
birdsong/
├── .github/workflows/ci.yml     # ruff + pytest on Python 3.11 and 3.13
├── api/
│   ├── __init__.py              # __version__ — single source of truth
│   ├── main.py                  # FastAPI app + endpoints
│   ├── pipeline.py              # THE feature extraction + basis maths
│   ├── store.py                 # SpeciesStore + nearest-centroid ranking
│   ├── llm.py                   # Groq / Llama 3.1 integration
│   └── tests/                   # 51 tests (pipeline, store, API, LLM)
├── src/
│   ├── main.js                  # Three.js scene + animation loop
│   ├── features.js              # Browser extraction — FALLBACK ONLY (see below)
│   ├── knn.js                   # Browser-side nearest-centroid ranking
│   └── upload.js                # Drag-and-drop upload UI
├── vendor/three/                # Three.js r160, vendored (MIT)
├── birds/                       # 20 source recordings + CREDITS.md
├── birdsong_data.json           # Pre-processed manifolds + shared PCA basis
├── process_birds.py             # Batch driver over api/pipeline.py
├── scripts/download_birds.py    # Fetch recordings from Wikimedia Commons
├── index.html                   # The whole frontend
├── render.yaml                  # Render deployment config
├── requirements.txt             # Runtime dependencies
├── requirements-dev.txt         # + pytest, ruff
└── AUDIT.md                     # Remediation plan and findings register
```

### Where extraction runs

The demo needs **no backend**: it renders `birdsong_data.json` directly and ranks in the
browser, which is valid because everything already shares one basis.

Uploads are different. `api/pipeline.py` and `src/features.js` compute genuinely
different features — the spectral columns differ by a factor of ~11,000 (raw Hz versus
fractions of Nyquist), and the MFCCs differ in mel bank count, mel scale, dB conversion
and DCT normalisation. Browser features therefore cannot be projected through a basis
fitted on librosa's output. So uploads go to `POST /api/process`, which returns
coordinates already in the shared basis.

`src/features.js` remains a fallback for when that service is unreachable. Its output is
marked `basis: "local"`, the UI labels it *approximate*, and the similarity ranking is
suppressed rather than showing a meaningless score.

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/hulashc/birdsong.git
cd birdsong

# 2. Install (Python 3.11-3.13)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# 3. (Optional) re-fetch audio and rebuild the data file
python scripts/download_birds.py

# 4. Run the API
uvicorn api.main:app --reload      # http://localhost:8000/docs

# 5. Serve the frontend
python -m http.server 5173
# http://localhost:5173/index.html?api=http://localhost:8000
```

The repository ships the 20 recordings and a built `birdsong_data.json`, so steps 3 and 4
are only needed to rebuild the data or to use the upload and assistant features.

The `?api=` parameter points the frontend at a backend and is remembered for the session;
without it the published API is used.

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | For LLM features | Groq API key — free at [console.groq.com](https://console.groq.com) |
| `BIRDSONG_DATA_PATH` | No | Path to `birdsong_data.json` (default: `birdsong_data.json`) |
| `BIRDSONG_ALLOWED_ORIGINS` | No | Comma-separated CORS origins. Defaults to the demo plus localhost |

`.env` is loaded automatically:

```bash
cp .env.example .env    # then add your GROQ_API_KEY
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe + version + species count + LLM status |
| `GET` | `/api/species` | List all species with metadata |
| `POST` | `/api/process` | Upload audio → manifold in the shared PCA basis |
| `POST` | `/api/describe` | Classification result → LLM species description |
| `POST` | `/api/search` | Natural language query → ranked species |
| `POST` | `/api/chat` | Multi-turn conversational assistant |

Interactive docs at `/docs` when the API is running.

---

## Data Format

`birdsong_data.json` is version 2:

```jsonc
{
  "version": 2,
  "basis": {                 // the shared projection, reused for every species
    "mean": [57],            // StandardScaler
    "scale": [57],
    "pca_mean": [57],        // PCA centring
    "components": [3][57],   // principal axes
    "coord_scale": 10.0169,  // ONE global divisor, so all species share a scale
    "explained_variance_ratio": [3]
  },
  "species": {
    "blackbird": { "sr": 22050, "t": [...], "xyz": [[x,y,z], ...],
                   "energy": [...], "spectral_centroid": [...] }
  }
}
```

`species` is nested deliberately: consumers must not treat every top-level key as a
species, or `basis` and `version` show up as birds. `spectral_centroid` is normalised
against Nyquist, so multiply by `sr / 2` for Hz. `energy` is normalised per clip against
its own 95th percentile and is not comparable across species — it drives colour only.

---

## Running Tests

```bash
pytest -v          # 51 tests; pyproject sets pythonpath, no PYTHONPATH needed
ruff check .
```

Coverage includes the shared-basis properties, data-format unwrapping (including both
legacy layouts), every endpoint, upload guards, CORS, LLM retry scope and response
parsing, and exact agreement between `store.py` and `knn.js` similarity.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Audio features | librosa (MFCC, Chroma, Spectral) |
| Dimensionality reduction | scikit-learn — one global StandardScaler + PCA |
| Classification | Nearest centroid, Euclidean (browser + server) |
| Backend | FastAPI + Uvicorn |
| Frontend 3D | Three.js r160 (vendored) + OrbitControls |
| LLM | Groq / Llama 3.1 8B Instant |
| Deployment | Render (API) + GitHub Pages (frontend) |
| CI | GitHub Actions — ruff + pytest on 3.11 and 3.13 |

---

## Data Sources

All recordings come from [Wikimedia Commons](https://commons.wikimedia.org/).
`scripts/download_birds.py` resolves one recording per species through the Commons API
by scientific name, and writes [`birds/CREDITS.md`](birds/CREDITS.md) with the author and
licence of each file actually downloaded. **Licences vary per recording** (CC BY-SA 4.0,
CC BY 2.5, public domain) — check `CREDITS.md` before reuse.

Three.js is vendored under `vendor/three` under its own MIT licence.
