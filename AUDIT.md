# Birdsong — Audit & Remediation Plan

**Status:** Waves 0–5 complete · **Opened:** 2026-11-30 · **Baseline commit:** `c028db0`

> **Current state:** every finding below is resolved except where the Status column says
> otherwise. The suite is 51 tests (from 5), ruff is clean, and the demo is verified
> in-browser. Two decisions were revised during implementation on evidence that did not
> exist when the plan was written — see §1.2. Remaining optional work is in §7.

This file is the **single source of truth** for the audit sweep and its remediation.
It is written to be resumable from a cold start — a fresh session should be able to
read only this file plus the code and continue without re-deriving anything.

Finding IDs (`A1`, `B3`, `C1`, `D5`…) are **stable**. Never renumber them; cross-session
references depend on them. Mark progress in the Status column, and append to
**Session log** at the bottom when you finish a wave.

---

## 1. Decisions already made

These three forks were decided by the repo owner on 2026-11-30. They are **settled** —
do not relitigate them, build on them.

| ID | Decision | Consequence |
|---|---|---|
| **D-1** | **Fit one global PCA** across all species. Persist the fitted basis (mean, scale, components) in the data file; project every species through that shared basis. | `birdsong_data.json` must be regenerated and gains an envelope. Centroid comparison becomes valid, so the kNN feature becomes real rather than decorative. Resolves `C1`, enables `B1`. |
| **D-2** | **Browser stays authoritative for uploads.** Keep offline extraction in `src/features.js`; keep `api/pipeline.py` authoritative for batch. Add a conformance test pinning the two to identical output. Delete the uncalled `/api/process` and `/api/classify`. | Demo keeps working on GitHub Pages with no API dependency and no Render cold-start. Cost: two implementations must be held in step **by test, not by hope**. Resolves `C3`. |
| **D-3** | **Go to 20 species for real.** Run the downloader, regenerate, commit the audio, make `CREDITS.md` reflect only what actually landed. | Docs already claim 20, so this makes them true. Resolves `A5`, `C4`, `C5`. Risk: some Wikimedia URLs may 404 by now — see Trap T4. |

### 1.2 Decisions revised during implementation

Both were approved by the owner after the evidence came in. They supersede the
corresponding parts of §1 above.

| ID | Revision | Evidence that forced it |
|---|---|---|
| **D-2′** | Uploads are extracted **server-side** by `POST /api/process`, which returns coordinates already in the shared basis. `src/features.js` is demoted to a fallback whose output is marked `basis: "local"`, labelled *approximate* in the UI, and excluded from ranking. | D-2 assumed the two extractors differed only in scaling, so a conformance test could pin them together. They compute different features: spectral columns differ by ~11,000× (raw Hz vs fractions of Nyquist), and MFCCs differ in mel bank count, mel scale, dB conversion and DCT normalisation. Parity would have required porting librosa's MFCC, chroma and onset to JS (~400 lines of delicate DSP). The demo itself still needs no backend. |
| **A12′** | The dependency refresh (Wave 6) was **pulled forward to Wave 0**. | The only interpreter available is 3.13, and the pinned `numba==0.59.1` / `numpy==1.26.4` predate 3.13 support, so the baseline environment Wave 0 depends on could not be built at all. It was also *cheaper* early: Waves 2–3 regenerate the data file from scratch, so there was no old-vs-new numerical comparison to preserve. |

### 1.1 Derived architecture (consequence of D-1 + D-2)

```
api/pipeline.py          ← the ONE Python implementation
  extract_features(y, sr) -> (frames, 57)
  fit_basis(matrices)     -> {mean, scale, components}   # global, batch-only
  apply_basis(matrix, basis) -> (frames, 3)

process_birds.py         ← thin batch driver over api/pipeline.py
  1. extract_features for ALL species
  2. fit_basis on the concatenation
  3. apply_basis per species
  4. write envelope { version, basis, species: {...} }

src/features.js          ← browser: extract_features equivalent + apply_basis
  - NO PCA fitting. Loads the basis from birdsong_data.json.
  - pcaProject() power iteration is DELETED, not fixed.

api/store.py             ← reads the envelope; classify() retained as the
                           reference oracle that knn.js is pinned against
```

Two things to note about this shape:

- **`process_birds.py` is currently a third copy of feature extraction**
  (`process_birds.py:20-45` duplicates `api/pipeline.py:61-109`). The refactor collapses
  it to one. The original sweep described the duplication as two-way; it is three-way.
- **`api/store.py:classify` has no production caller** once `/api/classify` is deleted.
  Keep it anyway: it becomes the Python reference implementation that the `knn.js`
  conformance test asserts against, which is also how `B9` gets held shut.

---

## 2. Wave plan

Waves are **ordered by dependency**, not by severity. Each has an explicit exit gate.
Do not start a wave before its predecessor's gate is green.

### Wave 0 — Make the repo verifiable *(no behaviour change)*

Nothing below this line can be trusted until the test suite actually runs. As of the
baseline commit it does not: `pytest` is not installed in any local interpreter
(see Trap T1), so **every fix so far would have landed unverified**.

| ID | Task | File |
|---|---|---|
| `B4` | `build-backend` → `setuptools.build_meta` (current value is not a real backend; `pip install .` fails) | `pyproject.toml:13` |
| `D2` | Split `requirements.txt` (prod) from new `requirements-dev.txt` (pytest, pytest-asyncio, ruff) | `requirements.txt`, `render.yaml:8` |
| — | Create `.venv` on Python 3.11, install both, run the suite, **record the green baseline** | — |
| `B10` | Drop unused `json` / `numpy as np` imports | `api/main.py:17,23` |
| `A11` | Single-source the version (`pyproject` says 2.0.0, FastAPI app says 3.0.0) | `pyproject.toml:17`, `api/main.py:40` |
| `D3`+`A10` | Add ruff + config to CI; `select` must include `PLC` and `E` so the existing `# noqa: PLC0415` / `E401` suppressions become meaningful again | `.github/workflows/ci.yml`, `pyproject.toml` |
| `D4` | Drop redundant `PYTHONPATH=.` (pyproject already sets `pythonpath`) | `ci.yml:31`, `README.md:125` |

**Gate:** `ruff check` clean · `pytest` green locally · CI green on a branch.

---

### Wave 1 — Quick correctness fixes *(independent of the rework; safe to land early)*

| ID | Task | File |
|---|---|---|
| `B3` | Temp file leaks on oversized upload — the `413` fires inside the `NamedTemporaryFile(delete=False)` block, before the `try/finally` that owns `os.unlink` | `api/main.py:147-154` |
| `B6` | `.env` is documented but never loaded (no `python-dotenv` anywhere) — following the README leaves `GROQ_API_KEY` unset and every LLM endpoint 503ing | `requirements.txt`, `api/llm.py:26` |
| `D10` | Read `GROQ_API_KEY` lazily instead of at import, so `_available()` reflects the live environment. Pairs with `B6` | `api/llm.py:26` |
| `B7` | `llm.search` validates the normalised species name but returns the raw one — `"Great Tit"` passes and is emitted unnormalised | `api/llm.py:132,137` |
| `B9` | `knn.js` clamps similarity to a floor of 1%, `store.py` does not and can return 0 — both docstrings claim they are synced | `src/knn.js:78`, `api/store.py:125` |
| `D9` | `_call_groq` catches bare `Exception` and raises immediately, so `_MAX_RETRIES` only ever retries HTTP 429; timeouts and resets fail first try | `api/llm.py:76` |
| `D11` | `DescribeRequest.matches` is `list[dict[str, Any]]` but `llm.describe` requires `species` + `similarity_pct` on every element — a `KeyError` surfaces as a 502 "LLM error" instead of a 422 | `api/main.py:81`, `api/llm.py:95` |
| `C7` | `allow_origins=["*"]` on endpoints that spend the Groq quota — restrict to the Pages origin + localhost | `api/main.py:45` |
| `D5` | Delete the dead edge cache: the `WeakMap` is keyed on a `Float32Array` that `buildSlot` freshly allocates every call, so it can never hit | `src/main.js:225-245,336` |
| `D6` | Null-guard `select` / `overlay` / `playBtn` — unlike their neighbours these are unguarded, so a markup change silently aborts module load and kills the whole scene | `src/main.js:682,746,773` |
| `D7` | Replace control-flow `DOMException('AbortError')` with a plain early return | `src/main.js:667,675` |

**Gate:** suite still green · chat endpoint smoke-tested against a real key.

> `B2` (the `0.0k Hz` label) is deliberately **not** here — it depends on the data
> format decided in Wave 3. See `B2`/`B11` below.

---

### Wave 2 — Species set to 20 *(data-level; must precede Wave 3)*

**Ordering matters:** the global PCA basis must be fitted on the *final* corpus. Doing
Wave 3 first would mean regenerating everything twice.

| ID | Task | File |
|---|---|---|
| — | Run `python scripts/download_birds.py`; triage any 404s (Trap T4) | — |
| `C4` | `CREDITS.md` must list only successful downloads — the script currently writes all 20 URLs unconditionally, so the committed file credits 20 recordings for a repo containing 3. This is an attribution-accuracy problem, not cosmetics | `scripts/download_birds.py:148` |
| `C5` | Stop ignoring `birds/*.ogg` / `*.mp3` — three files are already tracked in defiance of the rule, and the live demo needs them committed, so the ignore rule is what's wrong. **Check total repo size impact before committing 20 files** | `.gitignore:16-19` |
| `A5` | README stops presenting 20 species as aspirational | `README.md:75` |

**Gate:** `species in birdsong_data.json` == `audio files in birds/` == `entries in CREDITS.md`.

---

### Wave 3 — The architecture rework *(the big one)*

Implements D-1 + D-2. Single largest change; do it on its own branch.

| ID | Task | File |
|---|---|---|
| — | Refactor into `extract_features` / `fit_basis` / `apply_basis` | `api/pipeline.py` |
| — | `process_birds.py` becomes a thin driver; fits the global basis; writes the new envelope. Collapses the third copy of feature extraction | `process_birds.py` |
| — | Read the envelope instead of treating every top-level key as a species (**Trap T2**) | `api/store.py:27-32`, `list_metadata` |
| — | Read the envelope (**Trap T2**) | `src/main.js:669-671` |
| `B1` | Delete `pcaProject` power iteration; apply the stored basis; scaling now matches by construction rather than by coincidence | `src/features.js:256-317,309-314` |
| `B11` | `spectral_centroid` is min-max normalised in JS but Nyquist-normalised in Python — same field, incomparable units. Unify on Nyquist | `src/features.js:401` vs `api/pipeline.py:127` |
| `B2` | Node labels always read `0.0k Hz` because the value is already normalised to `[0,1]`. Fix to `sc * sr/2`, which requires threading `sr` into `buildSlot` — note `features.js` does not currently emit `sr` at all, so add it | `src/main.js:437`, `src/features.js:428-435` |
| `C3` | Delete `/api/process`, `/api/classify` and their now-unused schemas (`ManifoldPayload`, `ClassifyRequest`) | `api/main.py:61-76,130-173` |
| — | **Conformance test**: one fixture `.wav` → Python coords vs JS coords within ~1e-4. Requires making the pure-math parts of `features.js` importable under `node --test`, plus a committed golden JSON and a Node step in CI. This test is the entire safety mechanism for D-2 — without it D-2 is just "keep both and hope" | new |
| `B9` | Pin `store.classify` ↔ `knn.js` by the same conformance mechanism | — |

**Gate:** conformance tests green · demo loads · uploading a file produces sane,
comparable kNN percentages.

---

### Wave 4 — Robustness + the real test gap

| ID | Task | File |
|---|---|---|
| `B8` | Clips under ~93 ms drive `nFrames` ≤ 0; the frame loop never runs and `pcaProject` dereferences `matrix[0].length` → bare `TypeError`. `nFrames === 1` also divides by zero in the downsampler. The server path guards this correctly; the browser path has no equivalent | `src/features.js:155,258,411` |
| `B5` | `disposeSlot` disposes the module-level shared `NODE_GEO`/`HALO_GEO` that the next `buildSlot` immediately reuses — limps along via re-upload from retained JS attributes, but forces a needless GPU re-upload per species switch | `src/main.js:274-275,280` |
| `C6` | Hardcoded `https://birdsong-fdaf.onrender.com/api/chat` with no override, and absent from the README env table — local dev requires editing source | `index.html:446` |
| `D8` | Add SRI hashes to the unpkg importmap, or vendor Three.js — the live demo trusts a third-party CDN at runtime | `index.html:388-389` |
| `A3` | Bump Three.js to current *or* fix the badge (`index.html` pins 0.160.0, badge claims r165) | `index.html:388`, `README.md:7` |
| `D1` | **The real gap.** Current tests cover only `process_audio` and one `store.classify` happy path. Nothing covers: any endpoint (no `TestClient` at all), `llm.search`'s JSON/fence parsing, the `_MAX_CHAT_HISTORY` cap, 413/415 upload rejection, or the envelope-vs-legacy branch in `SpeciesStore`. `pytest-asyncio` + `asyncio_mode = "auto"` exist for async tests that were never written | `api/tests/` |

**Gate:** every surviving endpoint has coverage · CI green.

---

### Wave 5 — Docs truth pass *(last, so docs describe the final state)*

| ID | Task | File |
|---|---|---|
| `A1` | `Birdsong_paper.pdf` is linked as "available in the repository" but does not exist — add it or drop the section | `README.md:154` |
| `A2` | "kNN (cosine similarity, k=5)" is wrong twice over: it is Euclidean centroid distance, default k=3. The README's own Tech Stack table contradicts the claim | `README.md:10,31,143` |
| `A4` | Tree root typo `birdssong/`; tree omits `index.html`, `CONTRIBUTING.md`, `run.ps1`, `LICENSE`, `.env.example` | `README.md:41` |
| `A6` | Phantom reference: `VITE_API_BASE` / `src/api.js` "once added in Phase 3" — neither exists, there is no Vite build | `CONTRIBUTING.md:36` |
| `A7` | Contradicts `render.yaml`: CONTRIBUTING prescribes an absolute path / Render Disk, `render.yaml:12` uses the relative tracked file | `CONTRIBUTING.md:47` |
| `A8` | Header comments describe an "OfflineAudioContext AnalyserNode FFT" pipeline that isn't there, and contradict themselves mid-block. Partly resolved by the Wave 3 deletion; finish the job | `src/features.js:4-9,144-169` |
| `A9` | Purge changelog-as-comment noise: "Performance fixes applied", "AESTHETIC OVERHAUL", "(unchanged logic, aesthetic tweaks only)", "`<-- intentionally commented out`" — these describe past edits and will keep rotting | `features.js:5`, `main.js:66,218`, `.gitignore:23` |
| `C2` | "kNN" is a misnomer throughout — both implementations are nearest-*centroid*, and `k` is a result count, not a neighbour count. **Recommendation: correct the docs, keep the filenames** (renaming `knn.js` is churn for little gain) | `README.md`, `src/knn.js` |

**Gate:** no doc claim contradicts the code. Re-read README and CONTRIBUTING end to end.

---

### Wave 6 — Dependency refresh *(isolated; highest regression risk; do last)*

| ID | Task |
|---|---|
| `A12` | Pins are ~2024-era: `numpy==1.26.4` (held below 2.x), `librosa==0.10.2`, `scikit-learn==1.4.2`, `numba==0.59.1`, `fastapi==0.111.0`, `uvicorn==0.29.0`. **`numba` is the binding constraint on numpy 2.x** — bump it first and let it dictate the numpy ceiling. |

**Gate:** full suite green · data regenerated · manifold output matches pre-bump within
tolerance (a silent numerical change here would invalidate the committed golden files
from Wave 3, so compare explicitly rather than assuming).

---

## 8. UI/UX phase

A second sweep, run after Waves 0–5, focused on the interface rather than
correctness. Findings use **`U*` IDs** on the same rules as the rest of this
file: stable, never renumbered.

**Direction (decided by the owner):** keep the existing editorial look and the
token system — which is better than the rendered result suggested — and invert
the hierarchy so the data reads louder than the scaffolding. Add two features:
a timeline scrubber and a species comparison explorer.

### 8.1 Bugs found during the UI work

These were not in the original UI audit; they surfaced while fixing it, and
three of them are rendering bugs rather than matters of taste.

| ID | Finding | Status |
|---|---|---|
| **U14** | **Node colours never rendered, in either theme.** `cloudMat` was `MeshBasicMaterial({ vertexColors: true })`, but `NODE_GEO` has no `color` attribute. Three defines `USE_COLOR` from `vertexColors` and runs `vColor *= color`; the missing attribute reads as **zero**, so every node was multiplied to black *before* `instanceColor` was applied. Confirmed by instrumenting the live scene: the instance buffer held `(0.549, 0.453, 0.339)` — correct tan — while the screen showed pure black. The per-node energy colours were computed and uploaded every frame, then discarded by the shader. Only size ever varied. `instanceColor` defines `USE_INSTANCING_COLOR` on its own; `vertexColors` must not be set. | fixed |
| **U15** | The energy ramp's top segment interpolated toward `(0.10, 0.04, 0.01)`, so the **loudest frames rendered darkest** — the inverse of the legend's pale-yellow "Peak", and worse because peak nodes are scaled largest. | fixed |
| **U16** | Legend swatches were hardcoded hex, free to drift from the renderer — which is exactly how a pale-yellow "Peak" came to advertise a near-black value. Now painted from the live ramp. | fixed |
| **U17** | The kNN edge graph was built, stored and recoloured **every frame at `opacity: 0`** — entirely invisible work. Now shown faintly so it earns its cost. | fixed |
| **U18** | `upload.js` set `#upload-status` to an inline `rgba(218,218,218,0.35)`, invisible on the light theme — and being inline, the stylesheet could never override it. Same class of bug as U3/U16. | fixed |

### 8.2 Original UI findings

| ID | Finding | Status |
|---|---|---|
| **U1** | Data occupied **under 3% of the viewport** (measured: node-label bounds 104×95 in 1707×838). | fixed |
| **U2** | Reference frame ~**4.5× larger than the data**: axes fixed at ±1.55, grid ±1.4, while a species spans ~±0.35 under the shared `coord_scale`. Most ticks fell outside the data entirely. | fixed |
| **U3** | Energy colormap not theme-aware — tuned for the dark background, so the light theme rendered ink blots and the legend's "Silence" swatch was literally black. | fixed |
| **U4** | Energy encoding illegible in practice. Root cause turned out to be U14 + U15. | fixed |
| **U5** | Side panel **overflowed by 141px** once results appeared, pushing the chat composer below the fold behind a hairline scrollbar. | fixed |
| **U6** | Composition hugs the bottom corners with a dead band across the top; no shared vertical rhythm. | partial — the transport now occupies the bottom-centre band; the wider composition is untouched |
| **U7** | Intro subtitle wrapped mid-phrase at `max-width: 36ch`. | fixed |
| **U8** | No transport beyond Play/Pause — no elapsed, duration or scrubbing, on a *time-series* visualisation. | fixed |
| **U9** | **No way to compare the 20 stored species.** The shared basis made them comparable, but ranking only appears after an upload — the capability exists in the data and is unreachable from the UI. | **next** |
| **U10** | Node labels render at 0.18 opacity for all but the active node: noise you can't read. | open |
| **U11** | Nothing signals the scene is orbit/zoom interactive. | open |
| **U12** | The `MFCC · PCA · 3D` pill occupies prime header space and informs nothing. | open |
| **U13** | **Mobile unverified.** `resize_window` does not work on a maximized Chrome window, so the bottom-sheet layout and the new transport strip have never been seen below 700px. | blocked — needs an unmaximized window |

### 8.3 Contrast (measured against `--surface`)

Alphas were solved for the *lowest* value reaching AA, to preserve hierarchy
rather than flattening it.

| Token | Dark before → after | Light before → after |
|---|---|---|
| `--text-faint` | 2.60 → **4.56** | 2.19 → **4.51** |
| `--text-muted` | 4.44 → **6.09** | 3.31 → **5.50** |
| `--clr-amber` | 6.99 (ok) | 4.33 → **5.64** |

### 8.4 Traps added by this phase

| ID | Trap |
|---|---|
| **T7** | **Never set `vertexColors: true` on an InstancedMesh material** whose geometry has no `color` attribute — see U14. It silently zeroes every colour. If nodes ever go black again, check this first. |
| **T8** | The transport's `const`s are declared above `loadSpecies` **deliberately**. `loadSpecies` runs during module init and calls `syncTransportDuration()`; moving the transport block back down reintroduces a temporal-dead-zone crash on startup. |
| **T9** | Two clocks drive time: `clockTime` (RAF accumulator) and `audio.currentTime`. Anything that moves the playhead must move both, via `seekTo` — and must snap `smoothIdx`, or the trajectory lerps across the discontinuity. |
| **T10** | Colours set as **inline styles** from JS cannot be themed and beat the stylesheet. U3, U16 and U18 were all this mistake. Style by class or CSS variable. |

---

## 7. Remaining / deliberately not done

Nothing here blocks anything; each is a judgement call left open on purpose.

| Item | Why it was left |
|---|---|
| **Three.js is pinned at r160** | The badge claimed r165 while the importmap pinned 0.160.0; the badge was simply wrong, so it was corrected rather than bumping a working dependency. r160 is verified in-browser. Bumping is a separate, testable change. |
| **`Birdsong_paper.pdf`** | README linked it as "available in the repository" but it does not exist. The section was removed rather than inventing a document. Restore the section if the paper is added. |
| **`knn.js` filename** | `C2` resolved by correcting the docs, not renaming. It is nearest-centroid, not kNN; renaming the file is churn across imports for no behavioural gain. The README now says so explicitly. |
| **JS↔Python conformance test** | `D-2′` removes the premise. The two extractors are now *expected* to differ, and the browser path is explicitly non-comparable. The equivalent guarantee is the server round-trip test asserting a reference upload still self-classifies. |
| **Fonts still load from fontshare.com** | Vendoring Three.js removed the runtime JS dependency; the webfont is a remaining third-party request, but it degrades to a system font and executes no code. |
| **`energy` is per-clip normalised** | Deliberate: it drives colour, so each recording should use the full range. Documented in the README so nobody compares it across species. |
| **PCA explains 34.6% of variance** | Expected for 57 heterogeneous features → 3 dimensions for visualisation. Raising it would mean changing the feature set or the number of components, which is a design change, not a fix. |

---

## 3. Traps — things that will bite a future session

| ID | Trap |
|---|---|
| **T1** | **The test suite does not run out of the box.** The system Python is 3.13 via the Windows Store and has no `pytest`. Wave 0 exists precisely to fix this. Do not interpret "no output" as "tests pass". |
| **T2** | **The envelope trap.** After Wave 3, `birdsong_data.json` has a `basis` key alongside species. Both `src/main.js:671` (`Object.keys(allData)`) and `api/store.py:30` (`raw.items()`) currently treat *every top-level key as a species* — miss these and `basis` renders as a bird in the dropdown. `store.py:27` also sniffs single-vs-multi-species by checking for a top-level `t` key; the envelope needs an explicit `version` field so this stops being guesswork. |
| **T3** | **`features.js` output is not `ManifoldPayload`-shaped.** It emits only `species, t, xyz, energy, spectral_centroid, duration_s` — no `sr`, `hop_length`, or `features_used`. Harmless today only because the browser never POSTs to `/api/classify`. `B2`'s fix needs `sr`, so add it. |
| **T4** | **Wikimedia URLs may have rotted.** `download_birds.py` has 20 hardcoded direct `upload.wikimedia.org` URLs, last known good at an unknown date. The script already handles 404 by giving up on that species. If several fail, prefer finding replacements over shipping fewer than 20 — and fix `C4` so `CREDITS.md` can't lie about it either way. |
| **T5** | **Don't fix `features.js` internals before Wave 3.** `B1`, `B8`, and part of `A8` all live in code that Wave 3 *deletes* (the power-iteration `pcaProject`). Fixing them first is wasted work. This is why `B2` is in Wave 3 and not Wave 1. |
| **T6** | **`store.classify` looks dead after Wave 3 but isn't.** It is retained deliberately as the reference oracle for the `knn.js` conformance test. Don't "clean it up". |

---

## 4. Evidence log

Facts established by direct inspection at the baseline commit. Recorded so they don't
need re-deriving, and so a future session can tell drift from mis-memory.

- `birdsong_data.json` top-level keys: exactly `['blackbird', 'chiffchaff', 'chirp']`.
  Frame counts 431 / 220 / 431. No `species` key inside any entry.
- `birds/` contains `blackbird.ogg`, `chiffchaff.ogg`, `chirp.mp3`, `CREDITS.md`.
  `CREDITS.md` lists **20** species (24 lines) — hence `C4`.
- **`B2` confirmed numerically:** `blackbird.spectral_centroid` spans `0.197 – 0.549`.
  Divided by 1000 and rounded to 1dp, every label is `0.0k Hz`.
- **`B1` confirmed numerically:** `blackbird` x-coords span `-1.0 – 0.419`, i.e. *not*
  axis-filling — consistent with Python's single global max-abs scaling
  (`pipeline.py:115`) and inconsistent with the per-axis min-max in
  `features.js:309-314`, which would force every axis to exactly `[-1, 1]`.
- **`B10` confirmed:** grep for `\bnp\.|\bjson\.` in `api/main.py` returns nothing.
- No `dotenv` reference anywhere in the repo — confirms `B6`.
- No ruff/flake8 dependency or config anywhere — confirms `A10`.
- `LICENSE` is MIT, © 2026 Hulash Chand. Matches the README badge. **No action.**
- `.python-version` 3.11.9 · `pyproject` `requires-python >=3.10` · `render.yaml`
  `PYTHON_VERSION 3.11`. Mutually consistent. **No action.**

---

## 5. Verification commands

```bash
# Wave 0 onward — the baseline the whole plan depends on
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt -r requirements-dev.txt
.venv/Scripts/python.exe -m pytest -q          # pyproject sets pythonpath; no PYTHONPATH needed
.venv/Scripts/python.exe -m ruff check .

# Data regeneration (Waves 2-3)
.venv/Scripts/python.exe scripts/download_birds.py
.venv/Scripts/python.exe process_birds.py

# Inspect the data file's shape — the T2 envelope check
.venv/Scripts/python.exe -c "import json;d=json.load(open('birdsong_data.json'));print(list(d.keys())[:5])"

# Serve the frontend
python -m http.server 5173     # then open http://localhost:5173

# API locally (Windows)
.\run.ps1
```

---

## 6. Session log

Append one entry per working session. Keep it terse — what moved, what the gate said.

- **2026-11-30** — Full sweep of all 30 tracked files. 40 findings recorded
  (`A1-A12`, `B1-B11`, `C1-C7`, `D1-D11`). `B11` found while deriving the data format.
  Forks D-1/D-2/D-3 decided by owner. Plan written. **No code changed yet.**
  Next action: Wave 0.
- **2026-11-30 (same session)** — Waves 0–5 executed on branch `audit-remediation`.
  - **Wave 0** (`088ca38`): A12 pulled forward out of necessity (see §1.2). Baseline
    established: ruff clean, tests green, `pip install .` works. Gate green.
  - **Wave 1** (`9efe902`): C3 pulled forward from Wave 3 so B3 was resolved by deleting
    the endpoint rather than patching it. Gate green.
  - **Wave 2 + Wave 3 Python** (`7efe248`): downloader rewritten to resolve via the
    Commons API — 3 of the 20 hardcoded URLs had rotted, and the spoofed Chrome UA was
    being 429-throttled, which is why the old script appeared to hang. 20/20 species
    downloaded. Shared basis implemented; **20/20 self-classification**. Gate green.
  - **Wave 3 frontend + D-2′** (`4edfedd`): uploads routed through the server; verified
    in-browser that `robin.mp3` ranks robin 100%, and that the fallback degrades
    correctly with the API down. Gate green.
  - **Wave 4** (`af02c18`): 14 → 51 tests; Three.js vendored. Gate green.
  - **Wave 5**: docs truth pass (this commit).
  - **Not done:** the JS↔Python conformance test, which D-2′ makes unnecessary — the two
    implementations are deliberately no longer expected to agree. See §7.
- **2026-11-30 (same session, UI phase)** — second sweep against the interface; see §8.
  - Supabase was considered for the backend and **rejected**: the only endpoint that
    needs a server (`/api/process`) requires librosa/numpy/numba, and Supabase Edge
    Functions are Deno/TypeScript. Moving it there would resurrect exactly the problem
    D-2′ solved. There is also no database in this project — no users, auth or
    persistence. Revisit if accounts, saved uploads or a community gallery are wanted,
    in which case it belongs *alongside* the Python service, not instead of it.
  - **UI Waves 1–2** (`b7c9eb7`): U14/U15/U16/U17/U18 rendering bugs, theme-aware ramp,
    data-scaled reference frame, contrast tokens, panel overflow. The energy encoding
    rendered for the first time.
  - **Scrubber** (`a75123b`): U8. Verified by measurement — seek to 75% of a 9.27s clip
    lands at 6.95s, advances 1.50s per 1.5s wall time from the seek point, holds without
    drift while paused.
  - **Next action:** U9, the species comparison explorer. Uploads and comparisons both
    target the `secondary` slot, so they must be made mutually exclusive, and the upload
    path needs re-verifying afterwards — it is the thing most at risk.
