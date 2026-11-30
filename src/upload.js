/**
 * upload.js
 * Dropzone UI + file-picker.
 *
 * Extraction strategy
 * -------------------
 * The server is tried first. It projects the upload into the SAME PCA basis as
 * the stored species, which is what makes the 3D overlay and the kNN ranking
 * meaningful. features.js is only a fallback for when the API is unreachable:
 * it computes different features (different mel banks, DCT normalisation and
 * spectral units), so its coordinates are NOT comparable with the stored
 * species and are flagged `basis: 'local'` so the caller can say so.
 *
 * Callbacks: onManifold(manifold, file), onError(err), onProgress(ratio).
 */

import { extractManifold } from './features.js';

const VALID_EXTENSIONS = new Set(['mp3', 'wav', 'ogg', 'oga', 'flac']);

/** Upload to /api/process and get back shared-basis coordinates. */
async function extractViaServer(file, apiBase, signal) {
  const body = new FormData();
  body.append('file', file, file.name);

  const res = await fetch(`${apiBase}/api/process`, { method: 'POST', body, signal });
  if (!res.ok) {
    const detail = await res.text().catch(() => '');
    throw new Error(`Server ${res.status}${detail ? `: ${detail.slice(0, 200)}` : ''}`);
  }
  const manifold = await res.json();
  if (!manifold.basis) manifold.basis = 'shared';
  return manifold;
}

export function initUpload({ onManifold, onError, onProgress, apiBase, serverTimeoutMs = 45000 }) {
  const dropzone   = document.getElementById('dropzone');
  const fileInput  = document.getElementById('audioFileInput');
  const statusEl   = document.getElementById('upload-status');
  const progressBg = document.getElementById('upload-progress-bg');
  const progressBar= document.getElementById('upload-progress-bar');

  if (!dropzone || !fileInput) return;

  // ── Status helpers
  function setStatus(msg, isError = false) {
    if (!statusEl) return;
    statusEl.textContent = msg;
    // Styled by class, not an inline colour. The hardcoded light grey this
    // replaced was invisible on the light theme's cream background, and the
    // CSS rule for #upload-status could never win against an inline style.
    statusEl.classList.toggle('is-error', isError);
  }

  function setProgress(ratio) {
    if (!progressBar) return;
    if (ratio <= 0) {
      progressBar.style.opacity = '0';
      progressBar.style.width   = '0%';
      return;
    }
    progressBar.style.opacity = '1';
    progressBar.style.width   = `${Math.round(ratio * 100)}%`;
    if (ratio >= 1) {
      setTimeout(() => {
        progressBar.style.opacity = '0';
        progressBar.style.width   = '0%';
      }, 900);
    }
  }

  // ── Validate by both MIME type and file extension
  function isAudioFile(file) {
    const ext = file.name.split('.').pop().toLowerCase();
    return file.type.startsWith('audio/') || VALID_EXTENSIONS.has(ext);
  }

  // ── Process a File object
  async function processFile(file) {
    if (!file || !isAudioFile(file)) {
      setStatus('Not an audio file. Supported: mp3, wav, ogg, flac', true);
      if (onError) onError(new Error('Not audio'));
      return;
    }
    if (file.size > 50 * 1024 * 1024) {
      setStatus('File too large (max 50 MB).', true);
      if (onError) onError(new Error('File too large'));
      return;
    }

    dropzone.classList.remove('drag-over');
    setProgress(0.02);

    let manifold = null;

    // ── Preferred path: server-side extraction in the shared basis
    if (apiBase) {
      setStatus('Analysing on server…');
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), serverTimeoutMs);
      try {
        // No byte-level progress available for a single POST, so show
        // indeterminate movement rather than a stalled bar.
        setProgress(0.35);
        if (onProgress) onProgress(0.35);
        manifold = await extractViaServer(file, apiBase, controller.signal);
        setProgress(0.95);
      } catch (err) {
        console.warn('[upload] server extraction unavailable, falling back:', err);
      } finally {
        clearTimeout(timer);
      }
    }

    // ── Fallback: local extraction (not comparable with stored species)
    if (!manifold) {
      setStatus('Analysing locally…');
      try {
        manifold = await extractManifold(file, (ratio) => {
          setProgress(ratio);
          if (ratio < 0.75) setStatus('Extracting features…');
          else if (ratio < 0.9) setStatus('Projecting…');
          else setStatus('Building manifold…');
          if (onProgress) onProgress(ratio);
        });
        manifold.basis = 'local';
      } catch (err) {
        console.error('[upload]', err);
        setStatus('Failed: ' + (err.message || 'unknown error'), true);
        setProgress(0);
        if (onError) onError(err);
        return;
      }
    }

    setProgress(1.0);
    setStatus(
      manifold.basis === 'shared'
        ? `Done — ${manifold.t.length} frames`
        : `Done — ${manifold.t.length} frames (approximate)`,
    );

    if (onManifold) onManifold(manifold, file);
  }

  // ── Click to open file picker
  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('keydown', e => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
  });
  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) processFile(fileInput.files[0]);
    fileInput.value = '';
  });

  // ── Drag-and-drop
  dropzone.addEventListener('dragover', e => {
    e.preventDefault();
    dropzone.classList.add('drag-over');
  });
  dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('drag-over');
  });
  dropzone.addEventListener('drop', e => {
    e.preventDefault();
    dropzone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) processFile(file);
  });
}
