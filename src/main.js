import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { initUpload } from './upload.js';
import { buildIndex, classify, distToSimilarity } from './knn.js';

// ── Renderers ──────────────────────────────────────────────────────────────
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.setClearColor(0x000000, 0);           // transparent — CSS bg shows through

// Mount into #canvas-root so layout stays clean
const canvasRoot = document.getElementById('canvas-root') ?? document.body;
canvasRoot.appendChild(renderer.domElement);

const css2d = new CSS2DRenderer();
css2d.setSize(innerWidth, innerHeight);
css2d.domElement.style.cssText = 'position:fixed;top:0;left:0;pointer-events:none;z-index:5;';
document.body.appendChild(css2d.domElement);

// ── Scene / Camera ────────────────────────────────────────────────────────
const scene  = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(55, innerWidth / innerHeight, 0.001, 200);
camera.position.set(2.4, 1.8, 3.4);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping   = true;
controls.dampingFactor   = 0.06;
controls.autoRotate      = true;
controls.autoRotateSpeed = 0.25;
controls.minDistance     = 0.5;
controls.maxDistance     = 12;

// ── Colour map (energy → heat colour) ────────────────────────────────────
// Two things were wrong with the previous ramp:
//
//  1. Its top segment interpolated toward (0.10, 0.04, 0.01) — so the LOUDEST
//     frames rendered near-black, the inverse of what the legend claimed, and
//     since peak nodes are also scaled largest the result was big dark blobs.
//  2. It was tuned for the dark background only. On the light theme the whole
//     ramp sat far below the cream page, so the trajectory read as ink blots
//     and the Silence→Peak encoding was unreadable.
//
// Both themes now get an explicit ramp that moves monotonically away from
// their own background, so energy stays legible either way.
let THEME = document.documentElement.getAttribute('data-theme') || 'dark';

const ENERGY_RAMPS = {
  // On near-black: ember → amber → near-white. Luminance rises with energy.
  dark: [
    [0.00, 0x5c4636],
    [0.25, 0x93491a],
    [0.50, 0xc96d11],
    [0.75, 0xefa62c],
    [1.00, 0xffe49a],
  ],
  // On cream the direction has to invert: quiet is a pale warm neutral and
  // peak is deeply saturated, so both ends stay distinguishable from the page.
  light: [
    [0.00, 0xcac0ae],
    [0.25, 0xd99f55],
    [0.50, 0xd97618],
    [0.75, 0xbc4a08],
    [1.00, 0x8a2104],
  ],
};

const _rampA = new THREE.Color();
const _rampB = new THREE.Color();

function heatColor(e) {
  const t = Math.max(0, Math.min(1, e));
  const ramp = ENERGY_RAMPS[THEME] ?? ENERGY_RAMPS.dark;
  const out = new THREE.Color();
  for (let i = 1; i < ramp.length; i++) {
    if (t <= ramp[i][0] || i === ramp.length - 1) {
      const [t0, c0] = ramp[i - 1];
      const [t1, c1] = ramp[i];
      const f = t1 === t0 ? 0 : clamp((t - t0) / (t1 - t0), 0, 1);
      _rampA.setHex(c0);
      _rampB.setHex(c1);
      return out.copy(_rampA).lerp(_rampB, f);
    }
  }
  return out.setHex(ramp[ramp.length - 1][1]);
}

// Emphasis cannot just scale brightness. On the light theme multiplying a
// colour toward white makes the active node disappear into the page, so
// emphasis there deepens and saturates instead.
function emphasise(color, amount) {
  if (amount <= 1) return color.multiplyScalar(amount);
  if (THEME === 'light') {
    const k = Math.min(1, (amount - 1) * 0.6);
    return color.offsetHSL(0, 0.10 * k, -0.13 * k);
  }
  return color.multiplyScalar(amount);
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

// ── Error display ─────────────────────────────────────────────────────────
function showError(msg) {
  const el = document.getElementById('error-state');
  if (el) { el.querySelector('.error-msg').textContent = msg; el.style.display = 'flex'; }
  const ov = document.getElementById('overlay');
  if (ov) ov.style.display = 'none';
}

// ═══════════════════════════════════════════════════════════════════════════
//  Reference frame — axes, grid, ticks, labels
// ═══════════════════════════════════════════════════════════════════════════
//
// This used to be built once at module load at a fixed extent (axes ±1.55,
// grid ±1.4). Now that every species shares one global coord_scale, a single
// trajectory spans roughly ±0.35, so the frame was ~4.5x larger than the data
// it framed: the scaffolding filled the screen and the subject was a smudge.
// The frame is therefore rebuilt around whatever is loaded.

const AX_R = 0xc0230a;   // PC1 Timbre  — red
const AX_G = 0x1a7a40;   // PC2 Texture — green
const AX_B = 0x1a44a8;   // PC3 Spectral — blue

const frameGroup = new THREE.Group();
scene.add(frameGroup);

function dashedLine(from, to, color, opacity, dashLen, gapLen) {
  const dir = new THREE.Vector3().subVectors(to, from);
  const totalLen = dir.length();
  dir.normalize();
  const pts = [];
  let cursor = 0;
  let drawing = true;
  while (cursor < totalLen) {
    const segLen = Math.min(drawing ? dashLen : gapLen, totalLen - cursor);
    if (drawing) {
      pts.push(
        from.clone().addScaledVector(dir, cursor),
        from.clone().addScaledVector(dir, cursor + segLen)
      );
    }
    cursor  += segLen;
    drawing  = !drawing;
  }
  if (!pts.length) return;
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
  frameGroup.add(new THREE.LineSegments(geo, mat));
}

function solidLine(from, to, color, opacity) {
  const geo = new THREE.BufferGeometry().setFromPoints([from, to]);
  frameGroup.add(new THREE.Line(geo, new THREE.LineBasicMaterial({ color, transparent: true, opacity })));
}

function addArrowTip(pos, dir, color, size) {
  const geo = new THREE.ConeGeometry(size * 0.3, size, 8);
  const mat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.75 });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(pos);
  // Rotate cone (default points +Y) to align with axis direction
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
  frameGroup.add(mesh);
}

function addAxisLabel(shortName, fullName, pos, hex) {
  const col = `#${hex.toString(16).padStart(6, '0')}`;
  const el  = document.createElement('div');
  el.className = 'axis-label';
  el.style.cssText = 'display:flex;flex-direction:column;align-items:center;pointer-events:none;user-select:none;line-height:1.25;text-align:center;';
  const strong = document.createElement('span');
  strong.textContent = shortName;
  strong.style.cssText = `font-family:var(--font);font-size:10px;font-weight:700;letter-spacing:0.03em;color:${col};opacity:0.92;white-space:nowrap`;
  const weak = document.createElement('span');
  weak.textContent = fullName;
  weak.style.cssText = `font-family:var(--font);font-size:8px;font-weight:500;letter-spacing:0.12em;text-transform:uppercase;color:${col};opacity:0.5;white-space:nowrap`;
  el.append(strong, weak);
  const obj = new CSS2DObject(el);
  obj.position.copy(pos);
  frameGroup.add(obj);
}

/** A round tick interval giving roughly 3-4 ticks per axis half. */
function niceStep(radius) {
  const raw = Math.max(radius, 1e-4) / 3;
  const pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const n   = raw / pow;
  const mult = n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10;
  return mult * pow;
}

let _frameRadius = 0;

function disposeFrame() {
  for (const obj of [...frameGroup.children]) {
    frameGroup.remove(obj);
    obj.geometry?.dispose?.();
    if (obj.material) {
      (Array.isArray(obj.material) ? obj.material : [obj.material]).forEach(m => m.dispose());
    }
    if (obj.element?.remove) obj.element.remove();
  }
}

function buildReferenceFrame(radius) {
  // Rebuilding is only worth it when the scale has meaningfully changed.
  if (_frameRadius && Math.abs(radius - _frameRadius) / _frameRadius < 0.08) return;
  _frameRadius = radius;
  disposeFrame();

  const axisLen = radius * 1.18;
  const tip     = axisLen * 0.045;
  const step    = niceStep(radius);
  const tickLen = radius * 0.035;
  const dash    = radius * 0.055;

  const dirs = [
    [new THREE.Vector3(1, 0, 0), AX_R],
    [new THREE.Vector3(0, 1, 0), AX_G],
    [new THREE.Vector3(0, 0, 1), AX_B],
  ];
  const origin = new THREE.Vector3(0, 0, 0);

  for (const [dir, col] of dirs) {
    const end = dir.clone().multiplyScalar(axisLen);
    solidLine(origin, end, col, 0.55);
    dashedLine(origin, end.clone().negate(), col, 0.20, dash, dash * 0.6);
    addArrowTip(dir.clone().multiplyScalar(axisLen + tip * 0.6), dir, col, tip);
  }

  // Ticks at round intervals, skipping the origin.
  for (let v = step; v <= axisLen; v += step) {
    for (const s of [v, -v]) {
      solidLine(new THREE.Vector3(s, -tickLen, 0), new THREE.Vector3(s, tickLen, 0), AX_R, 0.26);
      solidLine(new THREE.Vector3(-tickLen, s, 0), new THREE.Vector3(tickLen, s, 0), AX_G, 0.26);
      solidLine(new THREE.Vector3(0, -tickLen, s), new THREE.Vector3(0, tickLen, s), AX_B, 0.26);
    }
  }

  const off = radius * 0.14;
  addAxisLabel('Timbre',   'PC1', new THREE.Vector3(axisLen + off, off * 0.3, 0), AX_R);
  addAxisLabel('Texture',  'PC2', new THREE.Vector3(off * 0.3, axisLen + off, 0), AX_G);
  addAxisLabel('Spectral', 'PC3', new THREE.Vector3(off * 0.3, 0, axisLen + off), AX_B);

  // Ground grid on the XZ plane, aligned to the same tick interval so the
  // grid and the axis ticks agree rather than being two unrelated scales.
  const gridRange = Math.ceil((radius * 1.05) / step) * step;
  const gridMat = new THREE.LineBasicMaterial({
    color: THEME === 'light' ? 0x8a8370 : 0xb8b090,
    transparent: true,
    opacity: THEME === 'light' ? 0.10 : 0.07,
  });
  for (let v = -gridRange; v <= gridRange + 1e-9; v += step) {
    const gx = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(v, 0, -gridRange), new THREE.Vector3(v, 0, gridRange),
    ]);
    frameGroup.add(new THREE.Line(gx, gridMat));
    const gz = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-gridRange, 0, v), new THREE.Vector3(gridRange, 0, v),
    ]);
    frameGroup.add(new THREE.Line(gz, gridMat));
  }

  // Origin marker so the axes' convergence stays readable.
  const originGeo = new THREE.SphereGeometry(radius * 0.016, 12, 12);
  const originMat = new THREE.MeshBasicMaterial({
    color: THEME === 'light' ? 0x6f6752 : 0x999070, transparent: true, opacity: 0.5,
  });
  frameGroup.add(new THREE.Mesh(originGeo, originMat));
}

// ═══════════════════════════════════════════════════════════════════════════
//  SLOT SYSTEM
// ═══════════════════════════════════════════════════════════════════════════

const NODE_COUNT = 80;
const KNN_EDGES  = 3;
const TRAIL_HOPS = 20;

// Build the k-nearest-neighbour edge list for the node cloud.
// Note: this is intentionally not memoised. buildSlot() allocates a fresh
// nodePos array on every call, so a cache keyed on it could never hit.
function buildEdges(nodePos, N, k) {
  const edges = [];
  for (let i = 0; i < N; i++) {
    const ax = nodePos[i*3], ay = nodePos[i*3+1], az = nodePos[i*3+2];
    const dists = [];
    for (let j = 0; j < N; j++) {
      if (i === j) continue;
      const dx = ax - nodePos[j*3], dy = ay - nodePos[j*3+1], dz = az - nodePos[j*3+2];
      dists.push([j, dx*dx + dy*dy + dz*dz]);
    }
    dists.sort((a, b) => a[1] - b[1]);
    for (let ki = 0; ki < Math.min(k, dists.length); ki++) {
      const j = dists[ki][0];
      if (j > i) edges.push([i, j]);
    }
  }
  return edges;
}

function makeSlot() {
  return {
    manifold: null,
    audio: null, audioReady: false,
    nodes: null, nodeEnergy: null, nodeRawIdx: null,
    edges: null,
    edgeGeo: null, edgePos: null, edgeCol: null,
    cloud: null,
    labels: [],
    trail: [],
    trailGeo: null, trailPos: null, trailCol: null,
    halo: null, haloMat: null,
    objects: [], labelObjects: [],
    smoothIdx: 0,
    prevClockTime: -1,
    prevAni: -1,
    smoothScale: 1.0,
    smoothHaloOpacity: 0.0,
    smoothEnergy: 0.0,
  };
}

const primary   = makeSlot();
const secondary = makeSlot();

// ── Node geometry ─────────────────────────────────────────────────────────
// Spheres read more naturally as "data points" than cubes
// Sized relative to a typical species radius (~0.35 in the shared basis).
// These were tuned when each species filled the [-1,1] cube; at the shared
// scale they rendered as specks.
const NODE_GEO = new THREE.SphereGeometry(0.0052, 10, 10);
const HALO_GEO = new THREE.SphereGeometry(0.0150, 16, 16);

// Species radii in the shared basis range from ~0.35 to ~0.97, and the camera
// frames each one to fill the view. Without compensating, a wide species would
// render visibly smaller dots than a tight one. NODE_SCALE keeps apparent node
// size constant across species; it tracks the framed radius.
const NODE_REFERENCE_RADIUS = 0.35;
let NODE_SCALE = 1;

// NODE_GEO and HALO_GEO are module-level singletons reused by every slot, so
// they must survive disposal. Disposing them forced a pointless GPU re-upload
// on every species switch.
const SHARED_GEOMETRIES = new Set([NODE_GEO, HALO_GEO]);

function disposeSlot(slot) {
  for (const obj of slot.objects) {
    scene.remove(obj);
    if (obj.geometry && !SHARED_GEOMETRIES.has(obj.geometry)) obj.geometry.dispose();
    if (obj.material) (Array.isArray(obj.material) ? obj.material : [obj.material]).forEach(m => m.dispose());
  }
  for (const obj of slot.labelObjects) scene.remove(obj);
  slot.objects = []; slot.labelObjects = []; slot.labels = [];
  slot.edgeGeo?.dispose(); slot.trailGeo?.dispose();
  slot.edgeGeo = null; slot.trailGeo = null;
  slot.manifold = null; slot.cloud = null; slot.halo = null;
  slot.trail = [];
  slot.smoothIdx = 0;
  slot.smoothScale = 1.0;
  slot.smoothHaloOpacity = 0.0;
  slot.smoothEnergy = 0.0;
  slot.prevClockTime = -1;
  slot.prevAni = -1;
}

function clearTrail(slot) {
  slot.trail = [];
  if (slot.trailGeo) {
    slot.trailGeo.setDrawRange(0, 0);
    slot.trailGeo.attributes.position.needsUpdate = true;
  }
}

const _pauseDummy = new THREE.Object3D();
const _pauseColor = new THREE.Color();
function resetNodeScales(slot) {
  if (!slot.cloud || !slot.nodes || !slot.nodeEnergy) return;
  for (let i = 0; i < NODE_COUNT; i++) {
    _pauseDummy.position.set(slot.nodes[i*3], slot.nodes[i*3+1], slot.nodes[i*3+2]);
    _pauseDummy.scale.setScalar(NODE_SCALE);
    _pauseDummy.updateMatrix();
    slot.cloud.setMatrixAt(i, _pauseDummy.matrix);
    _pauseColor.copy(heatColor(slot.nodeEnergy[i])).multiplyScalar(0.90);
    slot.cloud.setColorAt(i, _pauseColor);
  }
  slot.cloud.instanceMatrix.needsUpdate = true;
  slot.cloud.instanceColor.needsUpdate  = true;
  slot.prevAni = -1;
  slot.smoothScale = 1.0;
  slot.smoothHaloOpacity = 0.0;
  slot.smoothEnergy = 0.0;
}

function buildSlot(slot, manifold) {
  disposeSlot(slot);

  const rawPts  = manifold.xyz.map(([x,y,z]) => new THREE.Vector3(x,y,z));
  const rawE    = manifold.energy || [];
  const times   = manifold.t;
  const dur     = manifold.duration_s ?? times[times.length - 1] ?? 10;
  const spectral = manifold.spectral_centroid || [];
  // spectral_centroid is stored normalised against Nyquist, so recovering Hz
  // needs the sample rate. Without this the label read "0.0k Hz" for every
  // node, since a [0,1] value divided by 1000 always rounds to 0.0.
  const nyquist = (manifold.sr ?? 22050) / 2;

  const N    = NODE_COUNT;
  const step = (rawPts.length - 1) / (N - 1);
  const nodePos = new Float32Array(N * 3);
  const nodeE   = new Float32Array(N);
  const nodeRaw = new Int32Array(N);
  const nodeSC  = new Float32Array(N);

  for (let i = 0; i < N; i++) {
    const ri = Math.round(i * step);
    const p  = rawPts[ri];
    nodePos[i*3]   = p.x;
    nodePos[i*3+1] = p.y;
    nodePos[i*3+2] = p.z;
    nodeE[i]   = rawE[ri] ?? 0;
    nodeRaw[i] = ri;
    nodeSC[i]  = spectral[ri] ?? 0;
  }

  slot.nodes      = nodePos;
  slot.nodeEnergy = nodeE;
  slot.nodeRawIdx = nodeRaw;

  const edges = buildEdges(nodePos, N, KNN_EDGES);
  slot.edges  = edges;

  const maxEdgePts = edges.length * 2;
  slot.edgePos = new Float32Array(maxEdgePts * 3);
  slot.edgeCol = new Float32Array(maxEdgePts * 3);
  slot.edgeGeo = new THREE.BufferGeometry();
  slot.edgeGeo.setAttribute('position', new THREE.BufferAttribute(slot.edgePos, 3));
  slot.edgeGeo.setAttribute('color',    new THREE.BufferAttribute(slot.edgeCol, 3));
  slot.edgeGeo.setDrawRange(0, maxEdgePts);

  for (let e = 0; e < edges.length; e++) {
    const [i, j] = edges[e];
    slot.edgePos[e*6+0] = nodePos[i*3];   slot.edgePos[e*6+1] = nodePos[i*3+1]; slot.edgePos[e*6+2] = nodePos[i*3+2];
    slot.edgePos[e*6+3] = nodePos[j*3];   slot.edgePos[e*6+4] = nodePos[j*3+1]; slot.edgePos[e*6+5] = nodePos[j*3+2];
    const e0 = Math.max(nodeE[i], nodeE[j]);
    const dc = heatColor(e0).multiplyScalar(0.85);
    for (let k = 0; k < 2; k++) {
      slot.edgeCol[(e*2+k)*3]   = dc.r;
      slot.edgeCol[(e*2+k)*3+1] = dc.g;
      slot.edgeCol[(e*2+k)*3+2] = dc.b;
    }
  }
  slot.edgeGeo.attributes.position.needsUpdate = true;
  slot.edgeGeo.attributes.color.needsUpdate    = true;

  const edgeLine = new THREE.LineSegments(slot.edgeGeo,
    // The edge graph was built, stored and recoloured every frame at opacity
    // 0 — entirely invisible work. Shown faintly so the structure it encodes
    // is actually visible, while staying quieter than the nodes themselves.
    new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.22 }));
  scene.add(edgeLine);
  slot.objects.push(edgeLine);

  // NOT vertexColors: true. InstancedMesh.instanceColor already defines
  // USE_INSTANCING_COLOR on its own, whereas vertexColors defines USE_COLOR,
  // which makes the shader run `vColor *= color` against a geometry `color`
  // attribute that NODE_GEO does not have. The missing attribute reads as
  // zero, so every node was multiplied to black before instanceColor was
  // applied — the energy encoding the legend advertises never rendered at all.
  const cloudMat = new THREE.MeshBasicMaterial({});
  const cloud    = new THREE.InstancedMesh(NODE_GEO, cloudMat, N);
  cloud.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  cloud.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(N * 3), 3);
  const dummy = new THREE.Object3D();
  const nc    = new THREE.Color();
  for (let i = 0; i < N; i++) {
    dummy.position.set(nodePos[i*3], nodePos[i*3+1], nodePos[i*3+2]);
    dummy.scale.setScalar(NODE_SCALE);
    dummy.updateMatrix();
    cloud.setMatrixAt(i, dummy.matrix);
    nc.copy(heatColor(nodeE[i])).multiplyScalar(0.90);
    cloud.setColorAt(i, nc);
  }
  cloud.instanceMatrix.needsUpdate = true;
  cloud.instanceColor.needsUpdate  = true;
  scene.add(cloud);
  slot.cloud = cloud;
  slot.objects.push(cloud);

  // ── Node labels ───────────────────────────────────────────────────────
  // Show every 10th node (less clutter), human-readable format:
  //   Energy value as a short percentage bar (▪▪▪▪▪░░░░░) + energy %
  //   Spectral centroid as "X.Xk Hz"
  const LABEL_EVERY = 10;
  for (let i = 0; i < N; i += LABEL_EVERY) {
    const e  = nodeE[i];
    const sc = nodeSC[i];

    // Progress bar: 5 filled + 5 empty blocks representing 0–100% energy
    const filled = Math.round(e * 5);
    const bar = '▪'.repeat(filled) + '░'.repeat(5 - filled);
    const energyPct = Math.round(e * 100);

    const el = document.createElement('div');
    el.className = 'node-label';

    // Energy line: bar + percentage
    const eLine = document.createElement('span');
    eLine.className = 'nl-e';
    // Colour shifts with energy: low=blue tint, high=amber tint
    const r = Math.round(40  + e * 180);
    const g = Math.round(40  + e * 80);
    const b = Math.round(160 - e * 140);
    eLine.style.color = `rgb(${r},${g},${b})`;
    eLine.textContent = `${bar} ${energyPct}%`;

    // Spectral centroid line (only if present)
    const scLine = document.createElement('span');
    scLine.className = 'nl-sc';
    if (sc > 0) scLine.textContent = `${((sc * nyquist) / 1000).toFixed(1)}k Hz`;

    el.appendChild(eLine);
    if (sc > 0) el.appendChild(scLine);

    const css = new CSS2DObject(el);
    css.position.set(nodePos[i*3], nodePos[i*3+1] + 0.028, nodePos[i*3+2]);
    scene.add(css);
    slot.labels.push({ css, el, nodeIdx: i });
    slot.labelObjects.push(css);
  }

  slot.haloMat = new THREE.MeshBasicMaterial({ color: 0xddccaa, transparent: true, opacity: 0, wireframe: true });
  slot.halo    = new THREE.Mesh(HALO_GEO, slot.haloMat);
  scene.add(slot.halo);
  slot.objects.push(slot.halo);

  // ── Trail geometry ────────────────────────────────────────────────────
  const trailPts = TRAIL_HOPS * 2;
  slot.trailPos  = new Float32Array(trailPts * 3);
  slot.trailCol  = new Float32Array(trailPts * 3);
  slot.trailGeo  = new THREE.BufferGeometry();
  slot.trailGeo.setAttribute('position', new THREE.BufferAttribute(slot.trailPos, 3));
  slot.trailGeo.setAttribute('color',    new THREE.BufferAttribute(slot.trailCol, 3));
  slot.trailGeo.setDrawRange(0, 0);
  const trailLine = new THREE.LineSegments(slot.trailGeo,
    new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 1.0 }));
  scene.add(trailLine);
  slot.objects.push(trailLine);

  slot.manifold = { times, energy: rawE, rawPts, duration_s: dur, N };
  slot.smoothIdx = 0;
  slot.smoothScale = 1.0;
  slot.smoothHaloOpacity = 0.0;
  slot.smoothEnergy = 0.0;
  slot.prevClockTime = -1;
  slot.prevAni = -1;
}

// ── Camera framing ────────────────────────────────────────────────────────
// Every species now shares one PCA basis and one global coord_scale, so a
// single species occupies only part of the [-1, 1] cube rather than filling
// it. A fixed camera therefore renders each trajectory far smaller than it
// used to be. Framing the camera on whatever is loaded keeps the view tight
// without distorting the coordinates that classification depends on.
const _frameBox    = new THREE.Box3();
const _frameSphere = new THREE.Sphere();
const _frameDir    = new THREE.Vector3(0.55, 0.42, 0.78).normalize();
const _frameOrigin = new THREE.Vector3(0, 0, 0);

function frameCamera() {
  const pts = [];
  if (primary.manifold)   pts.push(...primary.manifold.rawPts);
  if (secondary.manifold) pts.push(...secondary.manifold.rawPts);
  if (!pts.length) return;

  _frameBox.setFromPoints(pts);
  // Include the origin. In the shared basis it is the global PCA mean — the
  // "average" bird sound — so where a species sits relative to it is the most
  // informative thing the shared basis gives us. Framing the data alone pushed
  // the axes and grid out of shot, leaving the trajectory floating unanchored.
  _frameBox.expandByPoint(_frameOrigin);
  _frameBox.getBoundingSphere(_frameSphere);

  const radius = Math.max(_frameSphere.radius, 0.05);

  // Scale the reference frame to the data before framing, so the camera is
  // sizing the subject rather than the scaffolding around it.
  buildReferenceFrame(radius);
  NODE_SCALE = radius / NODE_REFERENCE_RADIUS;
  for (const slot of [primary, secondary]) {
    if (slot.manifold && !playing) resetNodeScales(slot);
    if (slot.manifold) slot.prevAni = -1;
  }

  const fov  = camera.fov * (Math.PI / 180);
  const dist = (radius / Math.sin(fov / 2)) * 1.6;

  controls.target.copy(_frameSphere.center);
  camera.position.copy(_frameSphere.center).addScaledVector(_frameDir, dist);
  camera.near = Math.max(dist / 500, 0.001);
  camera.far  = dist * 20;
  camera.updateProjectionMatrix();

  controls.minDistance = radius * 0.35;
  controls.maxDistance = dist * 5;
  controls.update();
}

// ── Clock ─────────────────────────────────────────────────────────────────
// Time comes from two sources: clockTime, a RAF accumulator, and the audio
// element's own currentTime once it can play. Seeking therefore has to move
// both, or they drift apart and the trajectory fights the sound.
let clockTime = 0;
let lastRAF   = null;
let playing   = false;
let scrubbing = false;

const MAX_DELTA = 1 / 30;

function currentTime(slot) {
  if (slot.audioReady && slot.audio && !slot.audio.paused) return slot.audio.currentTime;
  return clockTime;
}

/** Duration of the primary manifold — the timeline the transport displays. */
function timelineDuration() {
  const m = primary.manifold;
  if (!m) return 0;
  return m.duration_s || m.times?.[m.times.length - 1] || 0;
}

/** Current position within that timeline, wrapped into [0, duration). */
function timelinePosition() {
  const dur = timelineDuration();
  if (dur <= 0) return 0;
  const t = currentTime(primary);
  return ((t % dur) + dur) % dur;
}

/**
 * Jump both the clock and every slot's audio to `seconds`.
 *
 * Slots can have different durations (10.0s vs 1.13s), so each one wraps the
 * master time into its own length. The smoothing state is snapped rather than
 * lerped — without that the trajectory interpolates across the discontinuity
 * and whips through the manifold on every seek.
 */
function seekTo(seconds) {
  const dur = timelineDuration();
  if (dur <= 0) return;
  const t = clamp(seconds, 0, dur);

  clockTime = t;
  lastRAF   = null;   // don't bill the seek as elapsed time on the next frame

  for (const slot of [primary, secondary]) {
    if (!slot.manifold) continue;
    const sd = slot.manifold.duration_s || dur;
    if (slot.audio && slot.audioReady) {
      // Seeking an unbuffered element throws; the visual seek still stands.
      try { slot.audio.currentTime = sd > 0 ? t % sd : t; } catch { /* not seekable yet */ }
    }
    slot.smoothIdx     = fracNodeForTime(slot, t);
    slot.prevClockTime = t;
    slot.prevAni       = -1;
    clearTrail(slot);
  }

  // Paused seeks still need one update, since animate() only ticks when playing.
  if (!playing) {
    tickSlot(primary, 1 / 60);
    if (secondary.manifold) tickSlot(secondary, 1 / 60);
  }
  updateTransport();
}

function fracNodeForTime(slot, ct) {
  const { times, duration_s } = slot.manifold;
  const dur = duration_s ?? times[times.length - 1] ?? 10;
  const tt  = dur > 0 ? ct % dur : ct;

  if (slot.prevClockTime >= 0) {
    const prevTT = dur > 0 ? slot.prevClockTime % dur : slot.prevClockTime;
    if (prevTT - tt > dur * 0.4) slot.smoothIdx = 0;
  }
  slot.prevClockTime = ct;

  let lo = 0, hi = times.length - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (times[mid] < tt) lo = mid + 1; else hi = mid; }
  const rawIdx   = clamp(lo, 0, times.length - 1);
  const nodeStep = (times.length - 1) / (NODE_COUNT - 1);
  return clamp(rawIdx / nodeStep, 0, NODE_COUNT - 1);
}

// ── Per-frame update ──────────────────────────────────────────────────────
const _d = new THREE.Object3D();
const _c = new THREE.Color();

function lerpFactor(halfLifeSeconds, delta) {
  return 1.0 - Math.pow(0.5, delta / halfLifeSeconds);
}

function tickSlot(slot, delta) {
  if (!slot.manifold || !slot.cloud) return;
  const { nodes, nodeEnergy, edges } = slot;
  const N  = NODE_COUNT;
  const ct = currentTime(slot);

  const target = fracNodeForTime(slot, ct);

  const alpha = lerpFactor(0.040, delta);
  const prev  = slot.smoothIdx;

  if ((target - prev) < -(NODE_COUNT * 0.4)) {
    slot.smoothIdx = target;
  } else {
    slot.smoothIdx = prev + alpha * (target - prev);
  }

  const fracIdx = slot.smoothIdx;
  const ani     = clamp(Math.round(fracIdx), 0, N - 1);

  const nodeChanged = ani !== slot.prevAni;
  slot.prevAni = ani;

  const ae = nodeEnergy[ani];

  slot.smoothEnergy = slot.smoothEnergy + lerpFactor(0.060, delta) * (ae - slot.smoothEnergy);
  const se = slot.smoothEnergy;

  if (nodeChanged) {
    const neighbours = new Set();
    for (const [i, j] of edges) {
      if (i === ani) neighbours.add(j);
      if (j === ani) neighbours.add(i);
    }

    for (let i = 0; i < N; i++) {
      const e  = nodeEnergy[i];
      const isActive    = i === ani;
      const isNeighbour = neighbours.has(i);
      const bright = isActive    ? 1.6 + se * 0.8
                   : isNeighbour ? 1.1 + e  * 0.5
                   :               0.90 + e * 0.15;
      const scale  = isActive    ? 2.8 + se * 2.0
                   : isNeighbour ? 1.5 + e  * 0.6
                   :               0.85 + e  * 0.4;
      _d.position.set(nodes[i*3], nodes[i*3+1], nodes[i*3+2]);
      _d.scale.setScalar(scale * NODE_SCALE);
      _d.updateMatrix();
      slot.cloud.setMatrixAt(i, _d.matrix);
      emphasise(_c.copy(heatColor(e)), bright);
      slot.cloud.setColorAt(i, _c);
    }
    slot.cloud.instanceMatrix.needsUpdate = true;
    slot.cloud.instanceColor.needsUpdate  = true;

    const { edgeCol, edgeGeo } = slot;
    for (let ei = 0; ei < edges.length; ei++) {
      const [i, j]   = edges[ei];
      const isActive = i === ani || j === ani;
      const bright   = isActive ? 1.3 + se * 0.6 : 0.85;
      const e        = Math.max(nodeEnergy[i], nodeEnergy[j]);
      const c2       = emphasise(heatColor(e), bright);
      for (let k = 0; k < 2; k++) {
        edgeCol[(ei*2+k)*3]   = c2.r;
        edgeCol[(ei*2+k)*3+1] = c2.g;
        edgeCol[(ei*2+k)*3+2] = c2.b;
      }
    }
    edgeGeo.attributes.color.needsUpdate = true;

    // Labels: show only labels near active node, fade others
    for (const { el, nodeIdx } of slot.labels) {
      const dist   = Math.abs(nodeIdx - ani) / N;
      const active = dist < 0.08;   // slightly wider window than before
      el.style.opacity = active ? '1.0' : '0.18';  // others nearly invisible
      el.style.transform = active ? 'scale(1.08)' : 'scale(1)';
    }
  }

  // Smooth halo position (continuous sub-node interpolation)
  const loNode = Math.floor(fracIdx);
  const hiNode = Math.min(loNode + 1, N - 1);
  const t      = fracIdx - loNode;
  const hx = nodes[loNode*3]   + t * (nodes[hiNode*3]   - nodes[loNode*3]);
  const hy = nodes[loNode*3+1] + t * (nodes[hiNode*3+1] - nodes[loNode*3+1]);
  const hz = nodes[loNode*3+2] + t * (nodes[hiNode*3+2] - nodes[loNode*3+2]);
  slot.halo.position.set(hx, hy, hz);

  const targetScale   = 1.0 + se * 1.4;
  const targetOpacity = 0.28 + se * 0.42;
  slot.smoothScale       = slot.smoothScale       + lerpFactor(0.050, delta) * (targetScale   - slot.smoothScale);
  slot.smoothHaloOpacity = slot.smoothHaloOpacity + lerpFactor(0.050, delta) * (targetOpacity - slot.smoothHaloOpacity);
  slot.halo.scale.setScalar(slot.smoothScale * NODE_SCALE);
  slot.haloMat.opacity = slot.smoothHaloOpacity;

  // ── Trail: wider line feel via brighter colour gradient ───────────────
  if (slot.trail[slot.trail.length - 1] !== ani) slot.trail.push(ani);
  if (slot.trail.length > TRAIL_HOPS + 1) slot.trail.shift();

  const tLen = slot.trail.length;
  const segs = Math.max(0, tLen - 1);
  const { trailPos, trailCol, trailGeo } = slot;
  for (let s = 0; s < segs; s++) {
    const a  = slot.trail[s], b = slot.trail[s + 1];
    const ea = nodeEnergy[a], eb = nodeEnergy[b];
    const f  = (s + 1) / segs;        // 0 = oldest, 1 = newest
    // Newer segments much brighter; older fade to near-zero
    const bright = Math.pow(f, 0.6) * 2.6;
    const alpha  = Math.pow(f, 1.2);  // additional fade encoded in colour brightness
    trailPos[s*6+0] = nodes[a*3];   trailPos[s*6+1] = nodes[a*3+1]; trailPos[s*6+2] = nodes[a*3+2];
    trailPos[s*6+3] = nodes[b*3];   trailPos[s*6+4] = nodes[b*3+1]; trailPos[s*6+5] = nodes[b*3+2];
    emphasise(_c.copy(heatColor(ea)), bright * alpha);
    trailCol[s*6+0] = _c.r; trailCol[s*6+1] = _c.g; trailCol[s*6+2] = _c.b;
    emphasise(_c.copy(heatColor(eb)), bright);
    trailCol[s*6+3] = _c.r; trailCol[s*6+4] = _c.g; trailCol[s*6+5] = _c.b;
  }
  trailGeo.setDrawRange(0, segs * 2);
  trailGeo.attributes.position.needsUpdate = true;
  trailGeo.attributes.color.needsUpdate    = true;
}

// ── Audio helpers ─────────────────────────────────────────────────────────
function loadAudioForSlot(slot, key) {
  if (slot.audio) { slot.audio.pause(); slot.audio.src = ''; }
  slot.audioReady = false;
  const audio = new Audio();
  audio.loop = true;
  slot.audio = audio;
  let idx = 0;
  const cands = [`./birds/${key}.ogg`, `./birds/${key}.mp3`];
  function tryNext() {
    if (idx >= cands.length) return;
    audio.src = cands[idx++]; audio.load();
  }
  audio.addEventListener('canplaythrough', () => {
    slot.audioReady = true;
    if (playing) audio.play().catch(() => {});
  }, { once: true });
  audio.addEventListener('error', tryNext);
  tryNext();
}

// ── Load data ─────────────────────────────────────────────────────────────
// init() returns false when the scene cannot be built, so the module finishes
// loading with the error state visible instead of aborting mid-file.
async function loadData() {
  try {
    const res = await fetch('./birdsong_data.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    showError(`Failed to load data: ${err.message}`);
    console.error('[birdsong] Data load failed:', err);
    return null;
  }
}

const allData = await loadData();

// Unwrap any supported data-file layout.
// Version 2 nests species under "species" alongside "version" and the shared
// PCA "basis". Treating every top-level key as a species — as this did before
// — would list "basis" and "version" in the dropdown as if they were birds.
function unwrapSpecies(data) {
  if (!data) return { species: {}, basis: null };
  if (typeof data.version === 'number' && data.species) {
    return { species: data.species, basis: data.basis ?? null };
  }
  // Legacy: a single species serialised on its own, or a bare species map.
  if (Array.isArray(data.t) && Array.isArray(data.xyz)) {
    return { species: { [data.species || 'birdsong']: data }, basis: null };
  }
  const bare = {};
  for (const [k, v] of Object.entries(data)) {
    if (v && typeof v === 'object' && Array.isArray(v.xyz)) bare[k] = v;
  }
  return { species: bare, basis: null };
}

const { species: speciesMap, basis: sharedBasis } = unwrapSpecies(allData);
const speciesKeys = Object.keys(speciesMap);

if (allData && !speciesKeys.length) {
  showError('birdsong_data.json is empty or malformed.');
}

// ── Required DOM nodes ────────────────────────────────────────────────────
// These are load-bearing: without them there is no scene to drive, so fail
// loudly here rather than throwing from an unrelated line further down.
const select  = document.getElementById('speciesSelect');
const overlay = document.getElementById('overlay');
const playBtn = document.getElementById('playBtn');

const missing = [
  ['speciesSelect', select],
  ['overlay', overlay],
  ['playBtn', playBtn],
].filter(([, el]) => !el).map(([id]) => id);

if (missing.length) {
  showError(`Page markup is missing required element(s): ${missing.join(', ')}`);
  console.error('[birdsong] Missing DOM elements:', missing);
}

const canStart = Boolean(speciesKeys.length) && missing.length === 0;

const knnIndex = canStart ? buildIndex(speciesMap) : [];

// ── Dropdown ──────────────────────────────────────────────────────────────
if (canStart) {
  select.innerHTML = '';
  for (const key of speciesKeys) {
    const opt = document.createElement('option');
    opt.value = key;
    opt.textContent = key.replace(/_/g, ' ');
    select.appendChild(opt);
  }
}

function setTitleLabels(name) {
  const p = name.replace(/_/g, ' ');
  const titleEl = document.getElementById('titleSpecies');
  if (titleEl) titleEl.textContent = p;
  document.title = `${p} · Birdsong Acoustic Manifold`;
}

function updateManifoldLegend() {
  const el = document.getElementById('manifold-legend');
  if (el) el.classList.toggle('visible', !!secondary.manifold);
  const lp = document.getElementById('legend-primary');
  if (lp) lp.textContent = select.value.replace(/_/g, ' ');
}

function showKnnResults(results) {
  const panel = document.getElementById('knn-results');
  const list  = document.getElementById('knn-list');
  if (!panel || !list) return;
  list.innerHTML = '';
  results.forEach(({ species, distance, rank }) => {
    const pct = distToSimilarity(distance);
    const row = document.createElement('div'); row.className = 'knn-row';
    row.innerHTML = `<span class="knn-rank">${rank}</span><span class="knn-species">${species.replace(/_/g,' ')}</span><span class="knn-pct">${pct}%</span>`;
    const bar = document.createElement('div'); bar.className = 'knn-bar';
    bar.innerHTML = `<div class="knn-bar-fill" style="width:${pct}%"></div>`;
    list.appendChild(row); list.appendChild(bar);
  });
  panel.style.display = 'block';
}

function hideKnnResults() {
  const panel = document.getElementById('knn-results');
  if (panel) panel.style.display = 'none';
}

// Shown when an upload was extracted locally: the manifold is still drawn, but
// its coordinates are not in the stored species' basis, so it cannot be ranked
// against them.
function showKnnUnavailable() {
  const panel = document.getElementById('knn-results');
  const list  = document.getElementById('knn-list');
  if (!panel || !list) return;
  list.innerHTML = '';
  const note = document.createElement('div');
  note.className = 'knn-note';
  note.textContent =
    'Analysed locally — the API was unreachable. The shape is shown, but it '
    + 'cannot be compared with the reference species.';
  list.appendChild(note);
  panel.style.display = 'block';
}

// ── Transport ─────────────────────────────────────────────────────────────
const transportEl = document.getElementById('transport');
const tpTrack     = document.getElementById('tpTrack');
const tpFill      = document.getElementById('tpFill');
const tpHandle    = document.getElementById('tpHandle');
const tpElapsed   = document.getElementById('tpElapsed');
const tpDuration  = document.getElementById('tpDuration');

function formatTime(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) seconds = 0;
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

let _lastElapsedLabel = '';

function updateTransport() {
  if (!tpTrack) return;
  const dur = timelineDuration();
  const pos = timelinePosition();
  const pct = dur > 0 ? (pos / dur) * 100 : 0;

  if (tpFill)   tpFill.style.width = `${pct}%`;
  if (tpHandle) tpHandle.style.left = `${pct}%`;

  // The text only changes once a second; skip the DOM write on other frames.
  const label = formatTime(pos);
  if (label !== _lastElapsedLabel) {
    _lastElapsedLabel = label;
    if (tpElapsed) tpElapsed.textContent = label;
    tpTrack.setAttribute('aria-valuetext', `${label} of ${formatTime(dur)}`);
  }
  tpTrack.setAttribute('aria-valuenow', pos.toFixed(1));
}

function syncTransportDuration() {
  if (!tpTrack) return;
  const dur = timelineDuration();
  if (tpDuration) tpDuration.textContent = formatTime(dur);
  tpTrack.setAttribute('aria-valuemax', dur.toFixed(1));
  _lastElapsedLabel = '';
  updateTransport();
}

function seekFromPointer(clientX) {
  const r = tpTrack.getBoundingClientRect();
  if (r.width <= 0) return;
  seekTo(((clientX - r.left) / r.width) * timelineDuration());
}

if (tpTrack) {
  let resumeAfterScrub = false;

  tpTrack.addEventListener('pointerdown', e => {
    e.preventDefault();
    tpTrack.setPointerCapture(e.pointerId);
    scrubbing = true;
    // Let go of the audio while dragging, otherwise it keeps advancing and
    // fights every seek.
    resumeAfterScrub = playing;
    primary.audio?.pause();
    secondary.audio?.pause();
    seekFromPointer(e.clientX);
  });

  tpTrack.addEventListener('pointermove', e => {
    if (scrubbing) seekFromPointer(e.clientX);
  });

  function endScrub(e) {
    if (!scrubbing) return;
    scrubbing = false;
    try { tpTrack.releasePointerCapture(e.pointerId); } catch { /* already released */ }
    if (resumeAfterScrub) {
      primary.audio?.play().catch(() => {});
      if (secondary.audio) secondary.audio.play().catch(() => {});
    }
  }
  tpTrack.addEventListener('pointerup', endScrub);
  tpTrack.addEventListener('pointercancel', endScrub);

  // The scene had no keyboard affordance at all before this.
  tpTrack.addEventListener('keydown', e => {
    const dur  = timelineDuration();
    const step = e.shiftKey ? 5 : 1;
    const pos  = timelinePosition();
    let handled = true;
    switch (e.key) {
      case 'ArrowLeft':  case 'ArrowDown': seekTo(pos - step); break;
      case 'ArrowRight': case 'ArrowUp':   seekTo(pos + step); break;
      case 'Home':                         seekTo(0); break;
      case 'End':                          seekTo(Math.max(0, dur - 0.05)); break;
      case ' ': case 'Enter':
        if (playing) pausePlayback(); else startPlayback();
        break;
      default: handled = false;
    }
    if (handled) e.preventDefault();
  });
}

function loadSpecies(key) {
  const mRaw = speciesMap[key];
  if (!mRaw) return;
  const m = { ...mRaw, duration_s: mRaw.duration_s ?? mRaw.t[mRaw.t.length-1] ?? 10 };
  buildSlot(primary, m);
  loadAudioForSlot(primary, key);
  setTitleLabels(key);
  updateManifoldLegend();
  frameCamera();

  // Restart the timeline: species durations differ (1.1s to 10s), so carrying
  // the old position over would put the playhead somewhere arbitrary.
  clockTime = 0;
  lastRAF   = null;
  syncTransportDuration();
}

if (canStart) {
  loadSpecies(speciesKeys[0]);
  select.value = speciesKeys[0];
  select.addEventListener('change', () => {
    if (primary.audio) primary.audio.pause();
    loadSpecies(select.value);
  });

  playBtn.style.display = 'block';
  playBtn.textContent   = 'Play';
  transportEl?.classList.add('ready');
}

// ── Overlay / Pause ───────────────────────────────────────────────────────

function startPlayback() {
  playing = true;
  playBtn.textContent = 'Pause';
  playBtn.classList.add('playing');
  lastRAF = null;
  primary.audio?.play().catch(() => {});
  if (secondary.audio) secondary.audio.play().catch(() => {});
}

function pausePlayback() {
  playing = false;
  playBtn.textContent = 'Play';
  playBtn.classList.remove('playing');
  lastRAF = null;
  primary.audio?.pause();
  secondary.audio?.pause();
  clearTrail(primary);
  clearTrail(secondary);
  if (primary.haloMat)   primary.haloMat.opacity = 0;
  if (secondary.haloMat) secondary.haloMat.opacity = 0;
  resetNodeScales(primary);
  resetNodeScales(secondary);
}

if (canStart) {
  overlay.addEventListener('click', () => {
    overlay.classList.add('hidden');
    setTimeout(() => { overlay.style.display = 'none'; }, 900);
    startPlayback();
  }, { once: true });

  overlay.addEventListener('keydown', e => {
    if (e.key === 'Enter' || e.key === ' ') overlay.click();
  });

  playBtn.addEventListener('click', e => {
    e.stopPropagation();
    if (playing) pausePlayback(); else startPlayback();
  });
}

// ── Upload ────────────────────────────────────────────────────────────────
initUpload({
  apiBase: window.BIRDSONG_API_BASE || '',
  onManifold(m, file) {
    buildSlot(secondary, m);
    if (secondary.audio) { secondary.audio.pause(); secondary.audio.src = ''; }
    secondary.audioReady = false;
    const audio = new Audio(URL.createObjectURL(file));
    audio.loop = true; secondary.audio = audio;
    audio.addEventListener('canplaythrough', () => {
      secondary.audioReady = true;
      if (playing) audio.play().catch(() => {});
    }, { once: true });
    const mb = document.getElementById('mode-badge');
    if (mb) mb.textContent = m.species.replace(/_/g, ' ');
    const ls = document.getElementById('legend-secondary');
    if (ls) ls.textContent = m.species.replace(/_/g, ' ');
    updateManifoldLegend();
    frameCamera();

    // Only rank when the upload shares the stored species' PCA basis.
    // Locally-extracted coordinates come from different features entirely, so
    // a similarity score against the stored centroids would be meaningless.
    if (m.basis === 'local') {
      showKnnUnavailable();
    } else {
      showKnnResults(classify(m, knnIndex, 3));
    }
  },
  onError(err) {
    console.error('Upload error:', err);
    const status = document.getElementById('upload-status');
    if (status) status.textContent = 'Error: ' + (err?.message || String(err));
    hideKnnResults();
  },
  onProgress(pct) {
    const bar = document.getElementById('upload-progress-bar');
    const bg  = document.getElementById('upload-progress-bg');
    if (bar) { bar.style.opacity = '1'; bar.style.width = pct + '%'; }
    if (bg)  bg.setAttribute('aria-valuenow', pct);
    if (pct >= 100) setTimeout(() => { if (bar) bar.style.opacity = '0'; }, 800);
  },
});

// ── Theme changes ─────────────────────────────────────────────────────────
// The energy ramp, the reference frame tint and the legend swatches are all
// theme-dependent, so switching theme has to repaint the scene — otherwise
// the dark ramp stays on the cream page and every node is an ink blot.
function paintLegendSwatches() {
  for (const el of document.querySelectorAll('.swatch[data-energy]')) {
    const e = parseFloat(el.dataset.energy);
    if (Number.isFinite(e)) el.style.background = `#${heatColor(e).getHexString()}`;
  }
}

function repaintForTheme() {
  const next = document.documentElement.getAttribute('data-theme') || 'dark';
  if (next === THEME) return;
  THEME = next;

  paintLegendSwatches();

  // Force the reference frame to rebuild with theme-appropriate tints.
  const radius = _frameRadius;
  _frameRadius = 0;
  if (radius) buildReferenceFrame(radius);

  // Repaint node/edge colours. When paused these are not otherwise redrawn.
  for (const slot of [primary, secondary]) {
    if (!slot.manifold) continue;
    slot.prevAni = -1;             // forces tickSlot to rebuild colours
    if (!playing) resetNodeScales(slot);
  }
}

new MutationObserver(repaintForTheme).observe(document.documentElement, {
  attributes: true,
  attributeFilter: ['data-theme'],
});

paintLegendSwatches();

// ── Animation loop ────────────────────────────────────────────────────────
function animate(ts) {
  requestAnimationFrame(animate);
  controls.update();

  let delta = 0;
  if (lastRAF !== null) delta = Math.min((ts - lastRAF) / 1000, MAX_DELTA);
  lastRAF = ts;

  // While scrubbing the clock is driven by the pointer, not by elapsed time.
  if (playing && !scrubbing) clockTime += delta;

  if ((playing || scrubbing) && delta > 0) {
    tickSlot(primary, delta);
    if (secondary.manifold) tickSlot(secondary, delta);
    updateTransport();
  }

  renderer.render(scene, camera);
  css2d.render(scene, camera);
}

animate(0);

window.addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  css2d.setSize(innerWidth, innerHeight);
});
