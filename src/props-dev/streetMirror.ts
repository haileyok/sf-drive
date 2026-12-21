// What polished things reflect: the real street around the parked cars nearest to the camera, instead of a cube with sky above and one
// grey below. Without it paint, chrome and window glass look like plastic, above all in the shade, where reflections are all a car has.
//
// One cube of 512 pixels, one face per frame while the camera moves, now and then when it stands still. It sits among the nearest
// cars, not at the camera, and moves smoothly with it, so nothing jumps. The cars themselves aren't in it.
// Shared materials with `mirror: true` in the manifest use it (loader.ts).
import { ReflectionProbe } from "@babylonjs/core/Probes/reflectionProbe";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { ShaderMaterial } from "@babylonjs/core/Materials/shaderMaterial";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { pieces, view } from "../core/view";
import { type Store, storeOf } from "./gang";

const SIZE = 512;
/** Streets and hills smaller than this share of their distance don't show in it. */
export const GROUND = 0.25;
/**
 * What a car door shows: sky, ground, houses and trees. Poles, signs and all the small things of a street are lost in it, and there are hundreds of them:
 * with them each face of this cube was a larger picture than the one on the screen. The number: smaller than this share of a face is left out.
 */
const KEEP: [RegExp, number][] = [[/^(sky|houses)/, 0.03], [/^(ground|hill|far ground)/, GROUND], [/^backdrop/, 0.03], [/^far city/, 0.1], [/^far (tree|palm)/, 0], [/^(tree|palm)_/, 0], [/^props lamp_glow/, 0]]; // of the last only those near by (gang.ts)
/** The cube stands a metre above the street: straight up it sees no ground and nothing far away, straight down two metres of ground and nothing else. */
const UP = /^(sky|houses|far city|(tree|palm)_|props lamp_glow)/, DOWN = /^(ground|hill|far ground)/;
const AXES = [new Vector3(1, 0, 0), new Vector3(-1, 0, 0), new Vector3(0, 1, 0), new Vector3(0, -1, 0), new Vector3(0, 0, 1), new Vector3(0, 0, -1)];

interface Rtt {
  _renderToTarget(face: number, ...rest: unknown[]): void;
  _texture: { _sphericalPolynomial: unknown } | null;
}

/** The street lamps: only while they burn. */
const LAMP = /^props lamp_glow/;
/** Trunks, stakes and tufts: whoever races past does without them. */
const FINE = /^(tree|palm)_\S+ (bark|tree_stake|tree_bits)/;

export class StreetMirror {
  /** set by whoever has done much work for this picture: the mirror then waits for the next one */
  static late = false;
  /** the street lamps burn */
  static lit = false;
  private static readonly all = new WeakMap<Scene, StreetMirror>();
  static for(scene: Scene): StreetMirror {
    return this.all.get(scene) ?? this.all.set(scene, new StreetMirror(scene)).get(scene)!;
  }

  readonly probe: ReflectionProbe;
  /** meshes with thin instances that say where the cars are */
  private readonly cars = new Map<Mesh, Store>();
  private readonly users = new Set<PBRMaterial>();
  private readonly at = new Vector3(0, -1e6, 0);
  private readonly want = new Vector3();
  private face = 0;
  private first = 12; // faces to draw at once in the beginning
  private tick = 0;
  /** draw calls per face, for the curious */
  drawn = 0;

  private constructor(private readonly scene: Scene) {
    const p = (this.probe = new ReflectionProbe("streetMirror", SIZE, scene, true, true, true));
    const t = p.cubeTexture, r = t as unknown as Rtt;
    t.lodGenerationScale = 0.8;
    t.refreshRate = 1e9;                                                  // only when step() asks. Not 0: with that Babylon checks every mesh in full, its shadows too
    t.renderList = null;
    const draw = r._renderToTarget.bind(t);
    r._renderToTarget = (face, ...rest) => {
      if (face !== this.face) return;
      draw(face, ...rest);
      if (face === 5) return; // made its smaller versions itself
      if (this.first > 0) scene.getEngine().generateMipMapsForCubemap(t.getInternalTexture()!, true);
    };
    t.getCustomRenderList = (_f, list, n) => this.seen(list as AbstractMesh[] | null, n);
    // The sun's disc would shimmer in so few pixels, and the sun lights the cars directly anyway.
    let dome: ShaderMaterial | null = null;
    t.onBeforeRenderObservable.add(() => (dome ??= (scene.getMeshByName("sky")?.material as ShaderMaterial) ?? null)?.setFloat("withDisc", 0));
    t.onAfterRenderObservable.add(() => dome?.setFloat("withDisc", 1));
    scene.onBeforeRenderObservable.add(() => this.step());
    this.soften();
  }

  /**
   * Its soft light is the sky's; the city dims that. Said from the start and not only with the first picture: whoever asks before (a material that wants to know
   * which program it needs) makes Babylon read all six faces back from the card and work it out, seven seconds where the browser compiles nothing.
   */
  private soften(): void {
    const env = this.scene.environmentTexture as BaseTexture & { _texture: { _sphericalPolynomial?: unknown } | null } | null, tex = (this.probe.cubeTexture as unknown as Rtt)._texture;
    if (tex && env?._texture?._sphericalPolynomial) tex._sphericalPolynomial = env._texture._sphericalPolynomial;
  }

  use(m: PBRMaterial): void {
    m.reflectionTexture = this.probe.cubeTexture;
    this.users.add(m);
  }
  /** a mesh whose instances are cars */
  watch(m: Mesh): void {
    this.cars.set(m, storeOf(m));
  }

  /** pictures since the last face */
  private since = 0;
  private readonly shown: AbstractMesh[] = [];
  /** the material each mesh had when it was last asked for, and how large it must look to be in the mirror (9: never), above and below too */
  private readonly fits = new WeakMap<AbstractMesh, { mat: unknown; small: number; up: boolean; down: boolean }>();
  private fit(m: AbstractMesh, up: number): number {
    const mat = m.material as PBRMaterial | null;
    let f = this.fits.get(m);
    if (!f || f.mat !== mat) {
      const small = !mat || mat.reflectionTexture === this.probe.cubeTexture /* copies of the materials too */ || /^far tree shadows/.test(m.name) ? 9 : (KEEP.find(([k]) => k.test(m.name))?.[1] ?? 9);
      this.fits.set(m, (f = { mat, small, up: UP.test(m.name), down: DOWN.test(m.name) }));
    }
    return up > 0 && !f.up ? 9 : up < 0 && !f.down ? 9 : f.small;
  }
  private seen(_list: AbstractMesh[] | null, _n: number): AbstractMesh[] {
    const out = this.shown, P = this.probe.position, a = AXES[this.face];
    const fast = view.speed > 16;
    out.length = 0;
    view.reflect(P.x, P.y, P.z, a.x, a.y, a.z);
    for (const m of this.scene.meshes) {
      if (!m.isEnabled() || !m.isVisible || !m.subMeshes?.length || m.getTotalVertices() === 0) continue;
      const small = this.fit(m, a.y);
      if (small > 1 || (fast && FINE.test(m.name)) || (!StreetMirror.lit && LAMP.test(m.name))) continue;
      if (m.name !== "sky" && !m.alwaysSelectAsActiveMesh) {
        const s = m.getBoundingInfo().boundingSphere, c = s.centerWorld;
        if (!view.faces(c.x, c.y, c.z, s.radiusWorld, small)) continue;
      }
      const p = pieces.get(m);
      if (p && !p.pick()) continue;
      out.push(m);
    }
    this.drawn = out.length;
    return out;
  }

  private step(): void {
    const { scene, want, at } = this, cam = scene.activeCamera;
    if (!cam || !this.users.size) return;
    const { late } = StreetMirror;
    StreetMirror.late = false;
    this.tick++;
    const eye = cam.globalPosition;
    // among the cars nearby, the nearest first; changes smoothly while one walks
    let w = 0, x = 0, y = 0, z = 0;
    if (this.tick % 256 === 0) for (const m of this.cars.keys()) if (m.isDisposed()) this.cars.delete(m);
    for (const s of this.cars.values()) {
      const n = s.instancesCount, M = s.matrixData;
      if (!n || !M) continue;
      for (let i = 0; i < n; i++) {
        const X = M[i * 16 + 12], Y = M[i * 16 + 13], Z = M[i * 16 + 14], q = (X - eye.x) ** 2 + (Z - eye.z) ** 2;
        if (q > 3600) continue;
        const k = 1 / (1 + (q / 30) ** 2);
        w += k; x += X * k; y += Y * k; z += Z * k;
      }
    }
    // far from any car the camera itself
    const own = 0.05;
    want.set((x + eye.x * own) / (w + own), (y + (eye.y - 1.6) * own) / (w + own) + 1.0, (z + eye.z * own) / (w + own));
    const far = Vector3.DistanceSquared(want, at) > 0.04;
    if (far) this.first = Math.max(this.first, Vector3.DistanceSquared(want, at) > Math.max(400, view.speed * view.speed) ? 6 : 0); // a jump: all six at once
    this.soften();
    // one of the dearest pictures of a frame; who races past sees no more than streaks in it
    if (this.first <= 0 && ++this.since < (far ? (view.speed < 6 ? 2 : view.speed < 25 ? 3 : 5) : 6)) return;
    if (this.first <= 0 && late && this.since < 8) return;
    this.since = 0;
    at.copyFrom(want);
    this.probe.position.copyFrom(want);
    this.face = (this.face + 1) % 6;
    if (this.first > 0) this.first--;
    this.probe.cubeTexture.resetRefreshCounter();
  }
}
