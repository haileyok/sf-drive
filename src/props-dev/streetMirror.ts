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

const SIZE = 512;
/**
 * What a car door shows: sky, ground, houses and trees. Poles, signs and all the small things of a street are lost in it, and there are hundreds of them:
 * with them each face of this cube was a larger picture than the one on the screen. The number: smaller than this share of a face is left out.
 */
const KEEP: [RegExp, number][] = [[/^(sky|houses)/, 0.03], [/^(ground|hill|far ground)/, 0.25], [/^backdrop/, 0.03], [/^far city/, 0.1], [/^far (tree|palm)/, 0], [/^(tree|palm)_/, 0]];
/** Trees with leaves of their own up to here, metres; behind that the flat ones. */
const TREES = 42;
const AXES = [new Vector3(1, 0, 0), new Vector3(-1, 0, 0), new Vector3(0, 1, 0), new Vector3(0, -1, 0), new Vector3(0, 0, 1), new Vector3(0, 0, -1)];

interface Rtt {
  _renderToTarget(face: number, ...rest: unknown[]): void;
  _texture: { _sphericalPolynomial: unknown } | null;
}

export class StreetMirror {
  private static readonly all = new WeakMap<Scene, StreetMirror>();
  static for(scene: Scene): StreetMirror {
    return this.all.get(scene) ?? this.all.set(scene, new StreetMirror(scene)).get(scene)!;
  }

  readonly probe: ReflectionProbe;
  /** meshes with thin instances that say where the cars are */
  private readonly cars = new Set<Mesh>();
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
    this.cars.add(m);
  }

  private readonly shown: AbstractMesh[] = [];
  /** the material each mesh had when it was last asked for, and how large it must look to be in the mirror; 9: never */
  private readonly fits = new WeakMap<AbstractMesh, { mat: unknown; small: number; near: boolean; asked: number }>();
  private fit(m: AbstractMesh): number {
    const mat = m.material as PBRMaterial | null;
    let f = this.fits.get(m);
    if (!f || f.mat !== mat) {
      const small = !mat || mat.reflectionTexture === this.probe.cubeTexture /* copies of the materials too */ ? 9 : (KEEP.find(([k]) => k.test(m.name))?.[1] ?? 9);
      this.fits.set(m, (f = { mat, small, near: true, asked: -1e9 }));
    }
    if (f.small === 0 && !m.name.startsWith("far")) {                     // a batch of trees all over the place: is one of them near?
      if (this.tick - f.asked > 30) {
        f.asked = this.tick - (m.uniqueId % 8);
        const M = (m as unknown as { _thinInstanceDataStorage: { matrixData: Float32Array | null } })._thinInstanceDataStorage?.matrixData, P = this.probe.position;
        f.near = false;
        if (M) for (let i = 0, n = (m as Mesh).thinInstanceCount; i < n && !f.near; i++) f.near = (M[i * 16 + 12] - P.x) ** 2 + (M[i * 16 + 14] - P.z) ** 2 < TREES * TREES;
      }
      if (!f.near) return 9;
    }
    return f.small;
  }
  private seen(_list: AbstractMesh[] | null, _n: number): AbstractMesh[] {
    const out = this.shown, P = this.probe.position, a = AXES[this.face];
    out.length = 0;
    view.reflect(P.x, P.y, P.z);
    for (const m of this.scene.meshes) {
      if (!m.isEnabled() || !m.isVisible || !m.subMeshes?.length || m.getTotalVertices() === 0) continue;
      const small = this.fit(m);
      if (small > 1) continue;
      if (m.name !== "sky") {
        if (!m.alwaysSelectAsActiveMesh) {
          // a ball against the pyramid of this face
          const s = m.getBoundingInfo().boundingSphere, c = s.centerWorld, r = s.radiusWorld;
          const x = c.x - P.x, y = c.y - P.y, z = c.z - P.z, d = Math.sqrt(x * x + y * y + z * z);
          if (r < d * small) continue;
          const along = x * a.x + y * a.y + z * a.z;
          if (d > r && along < -r) continue;
          const u = Math.sqrt(Math.max(0, d * d - along * along)); // off the axis; the corners of the face stand at sqrt(2)
          if (u > Math.max(0, along) * 1.4143 + r * 1.7321) continue;
        }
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
    this.tick++;
    const eye = cam.globalPosition;
    // among the cars nearby, the nearest first; changes smoothly while one walks
    let w = 0, x = 0, y = 0, z = 0;
    for (const m of this.cars) {
      if (m.isDisposed()) { this.cars.delete(m); continue; }
      if (!m.isEnabled()) continue;
      const M = (m as unknown as { _thinInstanceDataStorage: { matrixData: Float32Array | null } })._thinInstanceDataStorage?.matrixData;
      if (!M) continue;
      for (let i = 0, n = m.thinInstanceCount; i < n; i++) {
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
    if (far) this.first = Math.max(this.first, Vector3.DistanceSquared(want, at) > 400 ? 6 : 0);
    this.soften();
    // one of the dearest pictures of a frame; who races past sees no more than streaks in it
    if (this.first <= 0 && this.tick % (far ? (view.speed < 6 ? 2 : view.speed < 25 ? 3 : 5) : 6)) return;
    at.copyFrom(want);
    this.probe.position.copyFrom(want);
    this.face = (this.face + 1) % 6;
    if (this.first > 0) this.first--;
    this.probe.cubeTexture.resetRefreshCounter();
  }
}
