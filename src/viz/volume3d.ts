/**
 * 3D cross-attention volume.
 *
 * The signature view is a stack of 16 semi-transparent attention slices, one
 * per UNet cross-attention layer, ordered by execution. Plane size follows the
 * layer resolution so the stack pinches into an hourglass at the 8x8 mid block.
 * A self-organizing-map point cloud can share the same cube.
 *
 * No postprocessing: additive slices, a dark backing card per plane, one
 * wireframe box, fog and a floor grid are enough to keep depth readable.
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type {
  ActivationSet,
  ManifestLayer,
  SomResult,
  ViewMode,
  VolumeLens,
} from "../types";
import { heatColor, tokenColor } from "../palette";
import {
  attentionCentroid,
  buildConceptPixels,
  buildDeltaPixels,
  buildEntropyPixels,
  SLICE_TEX_SIZE,
} from "./volumeLens";

export interface VolumeViewOptions {
  onLayerPick?: (layer: number) => void;
  onConceptPick?: (concept: number) => void;
}

export interface VolumeView {
  setActivations(a: ActivationSet | null): void;
  setConcept(concept: number): void;
  setLayer(layer: number): void;
  setMode(mode: ViewMode): void;
  /**
   * Switch the per-layer texture source.
   * - `concept`: the selected token's attention (default).
   * - `delta`: edited minus original attention, supplied by `setComparison`.
   * - `entropy`: per-site attention entropy over the prompt tokens.
   */
  setLens(lens: VolumeLens): void;
  /** Supply the pair used by the delta lens. Either side may be null. */
  setComparison(original: ActivationSet | null, edited: ActivationSet | null): void;
  /** Toggle the concept-route polyline through per-layer attention centroids. */
  setRoutes(on: boolean): void;
  setSom(som: SomResult | null): void;
  setRotation(on: boolean): void;
  resetView(): void;
  resize(): void;
  destroy(): void;
}

const FALLBACK_LAYERS = 16;
const FALLBACK_RES = [64, 64, 32, 32, 16, 16, 8, 16, 16, 16, 32, 32, 32, 64, 64, 64];
const SPACING = 0.13;
const BASE_SIZE = 2.2;
const FOG_COLOR = 0x04060c;
/** Sixteen additive planes pile up; keep the core from clipping to flat white. */
const SLICE_ALPHA_GAIN = 0.22;
/** A lone focused plane has nothing to accumulate with, so it gets its own gain. */
const FOCUS_ALPHA_GAIN = 0.7;
const PLANE_OPACITY = 0.72;
/** Content may occupy this fraction of NDC 0..1; the rest is breathing room. */
const FIT_FRACTION = 0.84;
/** Side-by-side layer contact sheet: equal display size, 8 columns x 2 rows. */
const EXPLODE_SIZE = 0.92;
const EXPLODE_COLS = 8;
const EXPLODE_SPACING = 1.08;
const EXPLODE_ROW_SPACING = 1.32;
const EXPLODE_ALPHA_GAIN = 0.62;
const EXPLODE_LABEL_W = 0.82;
const EXPLODE_HOME_POSITION = new THREE.Vector3(0, 0.95, 5.2);
const EXPLODE_HOME_TARGET = new THREE.Vector3(0, -0.06, 0);

/**
 * Declutter: only the first and last planes carry a permanent label; the
 * focused layer always reveals its own. The rail lists the rest.
 */
const LABEL_INDICES = new Set([0, 15]);
const LABEL_W = 0.62;
const LABEL_H = 0.155;
/** Lift the route off each slice in z so it never z-fights the texture. */
const ROUTE_Z_OFFSET = 0.035;

const HOME_POSITION = new THREE.Vector3(2.05, 1.35, 3.15);
const HOME_TARGET = new THREE.Vector3(0, 0.08, 0);

interface LayerVisual {
  index: number;
  size: number;
  group: THREE.Group;
  plane: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  backing: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  border: THREE.LineLoop<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  label: THREE.Sprite | null;
  textureGain: number;
}

interface StackState {
  group: THREE.Group;
  visuals: LayerVisual[];
  picks: THREE.Mesh[];
}

function layerSize(res: number): number {
  const r = Math.max(1, Math.min(64, res));
  return BASE_SIZE * (0.4 + 0.6 * (r / 64));
}

/**
 * Wrap one 64x64 RGBA buffer in a DataTexture. The slice helpers in
 * `volumeLens.ts` already flipped the rows, so `flipY` stays false.
 */
function makeSliceTexture(bytes: Uint8Array): THREE.DataTexture {
  const tex = new THREE.DataTexture(
    bytes,
    SLICE_TEX_SIZE,
    SLICE_TEX_SIZE,
    THREE.RGBAFormat,
    THREE.UnsignedByteType,
  );
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.flipY = false;
  tex.needsUpdate = true;
  return tex;
}

function makeLabelSprite(
  layer: ManifestLayer,
  align: "left" | "center" | "right" = "right",
): THREE.Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.clearRect(0, 0, 256, 64);
    ctx.font =
      '500 27px ui-monospace, "SFMono-Regular", "Cascadia Code", Menlo, Consolas, monospace';
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    const text = `${layer.label} · ${layer.res}²`;
    const x = align === "center" ? 128 : align === "left" ? 12 : 252;
    // Dark halo keeps the label readable over bright attention cores.
    ctx.strokeStyle = "rgba(3, 5, 10, 0.9)";
    ctx.lineWidth = 5;
    ctx.lineJoin = "round";
    ctx.strokeText(text, x, 34);
    ctx.fillStyle = "#dfe9ff";
    ctx.fillText(text, x, 34);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  const mat = new THREE.SpriteMaterial({
    map: tex,
    transparent: true,
    opacity: 0.62,
    depthWrite: false,
    depthTest: false,
    fog: false,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(LABEL_W, LABEL_H, 1);
  sprite.renderOrder = 30;
  return sprite;
}

function makePointTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 32;
  canvas.height = 32;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    const g = ctx.createRadialGradient(16, 16, 0, 16, 16, 16);
    g.addColorStop(0, "rgba(255, 255, 255, 1)");
    g.addColorStop(0.32, "rgba(255, 255, 255, 0.72)");
    g.addColorStop(1, "rgba(255, 255, 255, 0)");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 32, 32);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

function disposeMaterial(material: THREE.Material | THREE.Material[]): void {
  if (Array.isArray(material)) {
    for (const m of material) disposeMaterial(m);
    return;
  }
  const mapped = material as THREE.Material & { map?: THREE.Texture | null };
  if (mapped.map) mapped.map.dispose();
  material.dispose();
}

function disposeObject(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const renderable = obj as THREE.Object3D & {
      geometry?: THREE.BufferGeometry;
      material?: THREE.Material | THREE.Material[];
    };
    if (renderable.geometry) renderable.geometry.dispose();
    if (renderable.material) disposeMaterial(renderable.material);
  });
}

export function createVolumeView(
  container: HTMLElement,
  opts: VolumeViewOptions = {},
): VolumeView {
  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    alpha: true,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const canvas = renderer.domElement;
  canvas.style.cssText =
    "position:absolute;inset:0;width:100%;height:100%;display:block;outline:none;touch-action:none;";
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", "Cross-attention activation volume, orbitable in 3D");
  container.appendChild(canvas);

  const scene = new THREE.Scene();
  scene.background = null;
  scene.fog = new THREE.Fog(FOG_COLOR, 3.6, 7.2);

  const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 120);
  camera.position.copy(HOME_POSITION);

  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(HOME_TARGET);
  controls.enableDamping = true;
  controls.dampingFactor = 0.075;
  controls.rotateSpeed = 0.65;
  controls.zoomSpeed = 0.8;
  controls.enablePan = false;
  controls.minDistance = 2.3;
  controls.maxDistance = 50;
  controls.minPolarAngle = 0.14;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.autoRotateSpeed = 0.55;
  controls.update();

  // ── stage frame: bounding box, floor grid ───────────────────────────────
  const frame = new THREE.Group();
  frame.name = "stage-frame";

  const boxW = BASE_SIZE + 0.28;
  const boxD = (FALLBACK_LAYERS - 1) * SPACING + 0.34;
  const boxSource = new THREE.BoxGeometry(boxW, boxW, boxD);
  const boxEdges = new THREE.EdgesGeometry(boxSource);
  boxSource.dispose();
  const boxMat = new THREE.LineBasicMaterial({
    color: 0x3d527a,
    transparent: true,
    opacity: 0.13,
    depthWrite: false,
  });
  const box = new THREE.LineSegments(boxEdges, boxMat);
  frame.add(box);

  const grid = new THREE.GridHelper(6, 24, 0x30476c, 0x172238);
  grid.position.y = -BASE_SIZE / 2 - 0.3;
  grid.material.transparent = true;
  grid.material.opacity = 0.24;
  grid.material.depthWrite = false;
  frame.add(grid);
  scene.add(frame);

  // ── state ───────────────────────────────────────────────────────────────
  let activation: ActivationSet | null = null;
  let concept = 0;
  let mode: ViewMode = "volume";
  let lens: VolumeLens = "concept";
  let comparisonOriginal: ActivationSet | null = null;
  let comparisonEdited: ActivationSet | null = null;
  let routesOn = false;
  let routeLine: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial> | null = null;
  let som: SomResult | null = null;
  let selectedLayer = -1;
  let hoveredLayer = -1;
  let stack: StackState | null = null;
  let cloud: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial> | null = null;

  let raf = 0;
  let destroyed = false;
  let tweenActive = false;
  let tweenStart = 0;
  const tweenFrom = new THREE.Vector3();
  const tweenTargetFrom = new THREE.Vector3();
  const tweenHomeTarget = new THREE.Vector3().copy(HOME_TARGET);

  const raycaster = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();
  const cameraRight = new THREE.Vector3();
  const cameraUp = new THREE.Vector3();
  const fitCamera = new THREE.PerspectiveCamera(45, 1, 0.05, 200);
  const fitDir = new THREE.Vector3();
  const fitPoint = new THREE.Vector3();
  const fitRight = new THREE.Vector3();
  const fitUp = new THREE.Vector3();
  const homeTargetPosition = HOME_POSITION.clone();
  let lastFitCheck = 0;

  /**
   * Labels are annotations, not geometry: re-anchor them every frame to a
   * camera-relative column left of the stack, so they never overlap the
   * attention cores while orbiting.
   */
  function updateLabelAnchors(): void {
    if (!stack) return;
    if (mode === "explode") {
      for (const visual of stack.visuals) {
        const label = visual.label;
        if (!label) continue;
        label.position.set(
          visual.group.position.x,
          visual.group.position.y - visual.size / 2 - 0.2,
          0.02,
        );
      }
      return;
    }
    cameraRight.set(1, 0, 0).applyQuaternion(camera.quaternion);
    cameraUp.set(0, 1, 0).applyQuaternion(camera.quaternion);

    // Distance from the target plane to the near edge of the widest slice,
    // expressed in target-plane world units, plus half a label and a gap.
    const frontZ = ((stack.visuals.length - 1) / 2) * SPACING;
    const distance = Math.max(0.4, camera.position.distanceTo(controls.target));
    const nearest = Math.max(0.35, distance - frontZ);
    const anchor = (BASE_SIZE / 2) * (distance / nearest) + LABEL_W / 2 + 0.08;

    const last = stack.visuals.length - 1;
    for (let i = 0; i < stack.visuals.length; i++) {
      const label = stack.visuals[i].label;
      if (!label || !label.visible) continue;
      const y = i === 0 ? 0.2 : i === last ? -0.2 : 0;
      label.position.set(
        -cameraRight.x * anchor + cameraUp.x * y,
        -cameraRight.y * anchor + cameraUp.y * y,
        -cameraRight.z * anchor + cameraUp.z * y,
      );
    }
  }

  /**
   * True when the wireframe cube and the visible label column fit inside the
   * viewport with FIT_FRACTION to spare, viewed from `dir` at `distance`.
   * The labels are camera-relative, so they are rebuilt here for each probe.
   */
  function fitsAt(distance: number, dir: THREE.Vector3, target: THREE.Vector3): boolean {
    fitCamera.fov = camera.fov;
    fitCamera.aspect = camera.aspect;
    fitCamera.position.copy(target).addScaledVector(dir, distance);
    fitCamera.lookAt(target);
    fitCamera.updateProjectionMatrix();
    fitCamera.updateMatrixWorld();
    fitRight.set(1, 0, 0).applyQuaternion(fitCamera.quaternion);
    fitUp.set(0, 1, 0).applyQuaternion(fitCamera.quaternion);

    let halfX: number;
    let halfY: number;
    let halfZ: number;
    if (mode === "explode" && stack) {
      const count = stack.visuals.length;
      const cols = Math.min(EXPLODE_COLS, count);
      const rows = Math.ceil(count / cols);
      halfX =
        ((cols - 1) * EXPLODE_SPACING + Math.max(EXPLODE_SIZE, EXPLODE_LABEL_W)) / 2 +
        0.18;
      halfY =
        ((rows - 1) / 2) * EXPLODE_ROW_SPACING + EXPLODE_SIZE / 2 + 0.36;
      halfZ = 0.35;
    } else {
      halfX = (BASE_SIZE + 0.28) / 2;
      halfY = halfX;
      halfZ = ((FALLBACK_LAYERS - 1) * SPACING + 0.34) / 2;
    }
    for (let sx = -1; sx <= 1; sx += 2) {
      for (let sy = -1; sy <= 1; sy += 2) {
        for (let sz = -1; sz <= 1; sz += 2) {
          fitPoint.set(sx * halfX, sy * halfY, sz * halfZ).project(fitCamera);
          if (Math.abs(fitPoint.x) > FIT_FRACTION || Math.abs(fitPoint.y) > FIT_FRACTION) {
            return false;
          }
        }
      }
    }

    if (activation && mode === "volume" && stack) {
      const frontZ = ((stack.visuals.length - 1) / 2) * SPACING;
      const nearest = Math.max(0.35, distance - frontZ);
      const anchor = (BASE_SIZE / 2) * (distance / nearest) + LABEL_W / 2 + 0.08;
      const yExtent = 0.2 + LABEL_H / 2;
      for (const dx of [-LABEL_W / 2, LABEL_W / 2]) {
        for (const dy of [-yExtent, yExtent]) {
          fitPoint
            .copy(target)
            .addScaledVector(fitRight, -anchor + dx)
            .addScaledVector(fitUp, dy)
            .project(fitCamera);
          if (Math.abs(fitPoint.x) > FIT_FRACTION || Math.abs(fitPoint.y) > FIT_FRACTION) {
            return false;
          }
        }
      }
    }
    return true;
  }

  /** Smallest distance >= `start` along `dir` that fits, within [min, max]. */
  function fittingDistance(dir: THREE.Vector3, target: THREE.Vector3, start: number): number {
    let lo = Math.max(controls.minDistance, start);
    if (fitsAt(lo, dir, target)) return lo;

    let hi = Math.max(lo * 1.5, 6);
    let guard = 0;
    while (!fitsAt(hi, dir, target) && guard++ < 16) hi *= 1.35;
    for (let i = 0; i < 22; i++) {
      const mid = (lo + hi) / 2;
      if (fitsAt(mid, dir, target)) hi = mid;
      else lo = mid;
    }
    return hi;
  }

  /**
   * Only ever pulls the camera farther out along the current view direction.
   * Resizing or new data must not destroy the user's orbit.
   */
  function ensureCameraFit(): void {
    const dir = fitDir.copy(camera.position).sub(controls.target);
    const distance = dir.length();
    if (distance < 1e-5) return;
    dir.divideScalar(distance);
    const need = fittingDistance(dir, controls.target, distance);
    const clamped = Math.min(controls.maxDistance, Math.max(controls.minDistance, need));
    if (clamped > distance + 0.01) {
      camera.position.copy(controls.target).addScaledVector(dir, clamped);
    }
  }

  // ── stack construction ──────────────────────────────────────────────────
  function disposeStack(): void {
    if (!stack) return;
    scene.remove(stack.group);
    disposeObject(stack.group);
    stack = null;
    // The route is a child of the stack group; it was disposed above.
    routeLine = null;
  }

  function refreshLayerTexture(visual: LayerVisual, alphaGain: number): void {
    const mat = visual.plane.material;
    const old = mat.map;
    mat.map = null;
    if (old) old.dispose();

    const probe = activation?.layers[visual.index] ?? null;
    let bytes: Uint8Array | null = null;
    if (probe) {
      if (lens === "concept") {
        bytes = buildConceptPixels(probe, concept, alphaGain);
      } else if (lens === "delta") {
        const original = comparisonOriginal?.layers[visual.index] ?? null;
        const edited = comparisonEdited?.layers[visual.index] ?? null;
        bytes = buildDeltaPixels(original, edited, concept, alphaGain);
      } else {
        bytes = buildEntropyPixels(probe, activation?.tokens.length ?? 0, alphaGain);
      }
    }

    const tex = bytes ? makeSliceTexture(bytes) : null;
    visual.textureGain = tex ? alphaGain : 0;
    if (tex) {
      mat.map = tex;
      mat.color.set(0xffffff);
    } else {
      mat.color.set(0x0a1422);
    }
    mat.needsUpdate = true;
  }

  function updateTextures(): void {
    if (!stack) return;
    for (const visual of stack.visuals) {
      // A focused slice is alone on screen, so it can carry much more alpha
      // than the sixteen-plane stack without clipping. An exploded strip has
      // no additive pile-up at all, so every plane gets the higher gain.
      const gain = textureGainFor(visual.index);
      refreshLayerTexture(visual, gain);
    }
    applyAppearance();
  }

  function textureGainFor(index: number): number {
    if (mode === "explode") return EXPLODE_ALPHA_GAIN;
    return index === selectedLayer ? FOCUS_ALPHA_GAIN : SLICE_ALPHA_GAIN;
  }

  // ── concept route ───────────────────────────────────────────────────────
  function clearRoute(): void {
    if (!routeLine) return;
    routeLine.removeFromParent();
    routeLine.geometry.dispose();
    routeLine.material.dispose();
    routeLine = null;
  }

  /**
   * Connect the selected concept's attention centroid in every layer. The
   * route always reads `activation` (the displayed set), even in delta lens;
   * `attentionCentroid` skips layers with zero or non-finite mass.
   */
  function updateRoute(): void {
    clearRoute();
    if (!routesOn || !stack || !activation || mode === "cloud") return;
    if (concept < 0 || concept >= activation.tokens.length) return;

    const count = Math.min(stack.visuals.length, activation.layers.length);
    if (count < 2) return;

    // Nudge the line toward the viewer's z side of the stack. depthTest is off
    // as a second guard, so the route stays legible while orbiting.
    const zOffset =
      ROUTE_Z_OFFSET * (camera.position.z >= controls.target.z ? 1 : -1);

    const points: THREE.Vector3[] = [];
    for (let i = 0; i < count; i++) {
      const visual = stack.visuals[i];
      const centroid = attentionCentroid(activation.layers[i], concept);
      if (!centroid) continue;
      points.push(
        new THREE.Vector3(
          visual.group.position.x + (centroid.u - 0.5) * visual.size,
          visual.group.position.y + (0.5 - centroid.v) * visual.size,
          visual.group.position.z + zOffset,
        ),
      );
    }
    if (points.length < 2) return;

    const token = activation.tokens[concept];
    const geometry = new THREE.BufferGeometry().setFromPoints(points);
    const material = new THREE.LineBasicMaterial({
      color: token?.color ?? "#6ee7ff",
      transparent: true,
      opacity: 0.85,
      depthTest: false,
      depthWrite: false,
      fog: false,
    });
    const line = new THREE.Line(geometry, material);
    line.name = "concept-route";
    line.renderOrder = 25;
    line.frustumCulled = false;
    stack.group.add(line);
    routeLine = line;
  }

  function buildStack(): void {
    disposeStack();
    const source = activation;
    const resList = source
      ? source.layers.map((l) => l.info.res)
      : FALLBACK_RES.slice(0, FALLBACK_LAYERS);
    const count = resList.length || FALLBACK_LAYERS;
    const isExplode = mode === "explode";
    const group = new THREE.Group();
    group.name = "attention-stack";
    const visuals: LayerVisual[] = [];
    const picks: THREE.Mesh[] = [];

    const [br, bg, bb] = heatColor(0.34);
    const borderColor = new THREE.Color().setRGB(br, bg, bb, THREE.SRGBColorSpace);

    for (let i = 0; i < count; i++) {
      const res = resList[i] ?? 64;
      const size = isExplode ? EXPLODE_SIZE : layerSize(res);
      const cols = isExplode ? Math.min(EXPLODE_COLS, count) : 1;
      const rows = isExplode ? Math.ceil(count / cols) : 1;
      const col = i % cols;
      const row = Math.floor(i / cols);
      const x = isExplode ? (col - (cols - 1) / 2) * EXPLODE_SPACING : 0;
      const y = isExplode ? ((rows - 1) / 2 - row) * EXPLODE_ROW_SPACING : 0;
      const z = isExplode ? 0 : (i - (count - 1) / 2) * SPACING;
      const planeGroup = new THREE.Group();
      planeGroup.position.set(x, y, z);
      planeGroup.name = `layer-${i}`;

      const backingMat = new THREE.MeshBasicMaterial({
        color: 0x03060d,
        transparent: true,
        opacity: 0.5,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const backing = new THREE.Mesh(new THREE.PlaneGeometry(size * 1.015, size * 1.015), backingMat);
      backing.position.z = -0.008;
      backing.renderOrder = 0;

      const half = size / 2;
      const borderGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(-half, -half, 0.003),
        new THREE.Vector3(half, -half, 0.003),
        new THREE.Vector3(half, half, 0.003),
        new THREE.Vector3(-half, half, 0.003),
      ]);
      const borderMat = new THREE.LineBasicMaterial({
        color: borderColor,
        transparent: true,
        opacity: 0.4,
        depthWrite: false,
      });
      const border = new THREE.LineLoop(borderGeo, borderMat);
      border.renderOrder = 1;

      const planeMat = new THREE.MeshBasicMaterial({
        color: 0x0a1422,
        transparent: true,
        opacity: PLANE_OPACITY,
        depthWrite: false,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
      });
      const plane = new THREE.Mesh(new THREE.PlaneGeometry(size, size), planeMat);
      plane.renderOrder = 2;
      plane.userData.layer = i;
      picks.push(plane);

      let label: THREE.Sprite | null = null;
      if (source?.layers[i]) {
        label = makeLabelSprite(source.layers[i].info, isExplode ? "center" : "right");
        if (isExplode) {
          label.scale.set(EXPLODE_LABEL_W, LABEL_H, 1);
          label.position.set(x, y - size / 2 - 0.2, 0.02);
          label.visible = true;
        } else {
          // Right-aligned in its canvas; animate() re-anchors labels to a
          // camera-relative column so they never drift over the data.
          label.position.set(-1.8, 0, 0.02);
          label.visible = false;
        }
      }

      planeGroup.add(backing, border, plane);
      group.add(planeGroup);
      // Labels are annotations on the stack root, re-anchored in screen
      // space every frame instead of inheriting a slice's z.
      if (label) group.add(label);
      visuals.push({
        index: i,
        size,
        group: planeGroup,
        plane,
        backing,
        border,
        label,
        textureGain: 0,
      });
    }

    scene.add(group);
    stack = { group, visuals, picks };
    updateTextures();
    updateRoute();
    ensureCameraFit();
  }

  // ── cloud construction ──────────────────────────────────────────────────
  function disposeCloud(): void {
    if (!cloud) return;
    scene.remove(cloud);
    disposeObject(cloud);
    cloud = null;
  }

  function buildCloud(): void {
    disposeCloud();
    if (!som || !som.positions.length) return;
    const n = Math.min(
      som.nNeurons,
      Math.floor(som.positions.length / 3),
      som.assignments.length,
    );
    if (n <= 0) return;

    const positions = new Float32Array(n * 3);
    const colors = new Float32Array(n * 3);
    const color = new THREE.Color();

    for (let i = 0; i < n; i++) {
      positions[i * 3] = (som.positions[i * 3] - 0.5) * 2.15;
      positions[i * 3 + 1] = (som.positions[i * 3 + 1] - 0.5) * 2.15;
      positions[i * 3 + 2] = (som.positions[i * 3 + 2] - 0.5) * 1.95;

      const cell = som.assignments[i];
      const dominant = som.dominant[cell] ?? 0;
      color.set(tokenColor(dominant));
      colors[i * 3] = color.r;
      colors[i * 3 + 1] = color.g;
      colors[i * 3 + 2] = color.b;
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geometry.computeBoundingSphere();

    const material = new THREE.PointsMaterial({
      size: 0.018,
      sizeAttenuation: true,
      map: makePointTexture(),
      vertexColors: true,
      transparent: true,
      opacity: 0.9,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    const points = new THREE.Points(geometry, material);
    points.name = "som-cloud";
    points.renderOrder = 3;
    points.visible = false;
    scene.add(points);
    cloud = points;
  }

  // ── appearance ──────────────────────────────────────────────────────────
  function applyAppearance(): void {
    if (!stack) return;
    const hasData = activation !== null;
    const isCloud = mode === "cloud";
    const isExplode = mode === "explode";
    const showCloud = isCloud && som !== null;
    const cloudDim = isCloud && som === null;

    frame.visible = !isExplode;
    stack.group.visible = !showCloud;
    if (cloud) cloud.visible = showCloud;

    for (const visual of stack.visuals) {
      const active = selectedLayer < 0 || selectedLayer === visual.index;
      const focused = selectedLayer === visual.index;
      const hovered = hoveredLayer === visual.index && !isCloud && hasData;

      let factor = selectedLayer < 0 ? 1 : active ? 1 : isExplode ? 0.55 : 0.11;
      if (hovered) factor = Math.min(1.2, factor * 1.3);
      const globalDim = cloudDim ? 0.16 : 1;

      visual.plane.visible = hasData && !!visual.plane.material.map;
      visual.plane.material.opacity =
        (focused ? 1 : isExplode ? 0.92 : PLANE_OPACITY) * factor * globalDim;

      // In focus mode the selected slice may sit at the back of the stack.
      // The other planes are additive and harmless, but their normal-blended
      // dark backing cards would sit in front of it and wash it out. Hide them.
      const hideBacking =
        hasData && selectedLayer >= 0 && !focused && !cloudDim && !isExplode;
      visual.backing.visible = !hideBacking;
      visual.backing.material.opacity =
        (hasData ? (isExplode ? 0.5 : focused || selectedLayer < 0 ? 0.5 : 0.03) : 0.24) *
        (cloudDim ? 0.5 : 1);

      // Draw the selected plane after the rest so no residual card can mute it.
      visual.plane.renderOrder = focused && selectedLayer >= 0 ? 12 : 2;
      visual.border.renderOrder = focused && selectedLayer >= 0 ? 13 : 1;

      visual.border.material.opacity =
        ((hasData
          ? isExplode
            ? focused
              ? 0.95
              : 0.5
            : focused
              ? 0.9
              : selectedLayer < 0
                ? 0.4
                : 0.14
          : 0.28) *
          (hovered ? 1.35 : 1)) *
        (cloudDim ? 0.4 : 1);

      if (visual.label) {
        visual.label.visible =
          hasData &&
          !cloudDim &&
          (isExplode || LABEL_INDICES.has(visual.index) || focused || hovered);
        visual.label.material.opacity = isExplode
          ? focused
            ? 1
            : hovered
              ? 0.9
              : 0.78
          : focused
            ? 1
            : hovered
              ? 0.72
              : selectedLayer < 0
                ? 0.46
                : 0.16;
        visual.label.material.color.set(focused ? 0x9be9ff : 0xffffff);
      }
    }
  }

  // ── picking / hover ─────────────────────────────────────────────────────
  function raycastPlane(event: PointerEvent): THREE.Intersection | null {
    if (!stack) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) return null;
    pointerNdc.set(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1,
    );
    raycaster.setFromCamera(pointerNdc, camera);
    const hits = raycaster.intersectObjects(stack.picks, false);
    return hits[0] ?? null;
  }

  function setHover(layer: number): void {
    if (layer === hoveredLayer) return;
    hoveredLayer = layer;
    applyAppearance();
  }

  let downX = 0;
  let downY = 0;
  let downPointer = -1;

  const events = new AbortController();
  const { signal } = events;

  canvas.addEventListener(
    "pointerdown",
    (event) => {
      if (event.button !== 0) return;
      downX = event.clientX;
      downY = event.clientY;
      downPointer = event.pointerId;
    },
    { signal },
  );

  canvas.addEventListener(
    "pointerup",
    (event) => {
      if (event.button !== 0 || event.pointerId !== downPointer) return;
      downPointer = -1;
      const moved = Math.hypot(event.clientX - downX, event.clientY - downY);
      if (moved > 5 || !activation || (mode !== "volume" && mode !== "explode")) return;
      const hit = raycastPlane(event);
      if (!hit) return;
      const layer = hit.object.userData.layer;
      if (typeof layer === "number") opts.onLayerPick?.(layer);
    },
    { signal },
  );

  canvas.addEventListener(
    "pointermove",
    (event) => {
      if ((mode !== "volume" && mode !== "explode") || !activation) {
        setHover(-1);
        canvas.style.cursor = "grab";
        return;
      }
      const hit = raycastPlane(event);
      setHover(hit ? (hit.object.userData.layer as number) : -1);
      canvas.style.cursor = hit ? "pointer" : "grab";
    },
    { passive: true, signal },
  );

  canvas.addEventListener(
    "pointerleave",
    () => {
      setHover(-1);
      canvas.style.cursor = "grab";
    },
    { signal },
  );

  canvas.addEventListener("dblclick", () => resetView(), { signal });

  controls.addEventListener("start", () => {
    tweenActive = false;
    setHover(-1);
  });

  // ── loop / resize ───────────────────────────────────────────────────────
  function resetView(): void {
    tweenFrom.copy(camera.position);
    tweenTargetFrom.copy(controls.target);

    const homePos = mode === "explode" ? EXPLODE_HOME_POSITION : HOME_POSITION;
    const homeTgt = mode === "explode" ? EXPLODE_HOME_TARGET : HOME_TARGET;
    tweenHomeTarget.copy(homeTgt);

    // Reset to the home direction at a distance that fits this aspect ratio.
    const homeDir = fitDir.copy(homePos).sub(homeTgt).normalize();
    const baseDistance = homePos.distanceTo(homeTgt);
    const need = fittingDistance(homeDir, homeTgt, baseDistance);
    const homeDistance = Math.min(
      controls.maxDistance,
      Math.max(controls.minDistance, need),
    );
    homeTargetPosition.copy(homeTgt).addScaledVector(homeDir, homeDistance);

    tweenStart = performance.now();
    tweenActive = true;
  }

  function animate(now: number): void {
    if (destroyed) return;
    raf = requestAnimationFrame(animate);

    if (tweenActive) {
      const u = Math.min(1, (now - tweenStart) / 560);
      const k = 1 - Math.pow(1 - u, 3);
      camera.position.lerpVectors(tweenFrom, homeTargetPosition, k);
      controls.target.lerpVectors(tweenTargetFrom, tweenHomeTarget, k);
      if (u >= 1) {
        tweenActive = false;
        ensureCameraFit();
      }
    }

    controls.update();
    if (controls.autoRotate && !tweenActive && now - lastFitCheck > 500) {
      lastFitCheck = now;
      ensureCameraFit();
    }
    updateFog();
    updateLabelAnchors();
    renderer.render(scene, camera);
  }

  function updateFog(): void {
    const fog = scene.fog;
    if (!(fog instanceof THREE.Fog)) return;
    const distance = camera.position.distanceTo(controls.target);
    fog.near = Math.max(0.12, distance - 1.1);
    fog.far = Math.max(fog.near + 0.5, distance + 4.2);
  }

  function resize(): void {
    const w = container.clientWidth;
    const h = container.clientHeight;
    if (w < 2 || h < 2) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    ensureCameraFit();
    updateFog();
  }

  const resizeObserver = new ResizeObserver(() => resize());
  resizeObserver.observe(container);
  resize();

  buildStack();
  applyAppearance();
  raf = requestAnimationFrame(animate);

  return {
    setActivations(next: ActivationSet | null): void {
      activation = next;
      selectedLayer = -1;
      hoveredLayer = -1;
      if (!next) concept = 0;
      else if (concept < 0 || concept >= next.tokens.length) concept = 0;
      buildStack();
      applyAppearance();
    },

    setConcept(next: number): void {
      concept = Number.isFinite(next) ? Math.round(next) : -1;
      updateTextures();
      updateRoute();
    },

    setLens(next: VolumeLens): void {
      const normalized: VolumeLens =
        next === "delta" || next === "entropy" ? next : "concept";
      if (lens === normalized) return;
      lens = normalized;
      updateTextures();
      updateRoute();
    },

    setComparison(original: ActivationSet | null, edited: ActivationSet | null): void {
      comparisonOriginal = original;
      comparisonEdited = edited;
      updateTextures();
      updateRoute();
    },

    setRoutes(on: boolean): void {
      const next = !!on;
      if (routesOn === next) return;
      routesOn = next;
      updateRoute();
    },

    setLayer(layer: number): void {
      const previous = selectedLayer;
      selectedLayer = Number.isFinite(layer) && layer >= 0 ? Math.round(layer) : -1;
      if (stack && selectedLayer >= stack.visuals.length) selectedLayer = -1;

      if (stack && selectedLayer !== previous) {
        if (previous >= 0 && previous < stack.visuals.length) {
          refreshLayerTexture(stack.visuals[previous], textureGainFor(previous));
        }
        if (selectedLayer >= 0) {
          refreshLayerTexture(stack.visuals[selectedLayer], textureGainFor(selectedLayer));
        }
      }
      applyAppearance();
    },

    setMode(next: ViewMode): void {
      if (mode === next) return;
      mode = next;
      buildStack();
      applyAppearance();
      resetView();
    },

    setSom(next: SomResult | null): void {
      som = next;
      buildCloud();
      applyAppearance();
      ensureCameraFit();
    },

    setRotation(on: boolean): void {
      controls.autoRotate = on;
    },

    resetView,

    resize,

    destroy(): void {
      destroyed = true;
      cancelAnimationFrame(raf);
      resizeObserver.disconnect();
      events.abort();
      controls.dispose();
      disposeStack();
      disposeCloud();
      scene.remove(frame);
      disposeObject(frame);
      renderer.dispose();
      canvas.remove();
    },
  };
}
