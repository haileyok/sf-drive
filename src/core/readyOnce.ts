import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import { Effect } from "@babylonjs/core/Materials/effect";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import type { SubMesh } from "@babylonjs/core/Meshes/subMesh";

type Check = (mesh: AbstractMesh, subMesh: SubMesh, useInstances?: boolean) => boolean;
interface Wrapper { effect: { isReady(): boolean } | null; _wasPreviouslyReady: boolean; _wasPreviouslyUsingInstances: boolean | null }

/**
 * Babylon asks every mesh in every pass of every frame whether its shader is still the right one, and works out all the flags again for the answer:
 * a quarter of the processor's time. Lights, textures and settings that change mark the flags as dirty; without such a mark the answer of last time
 * holds. To be safe each mesh is still checked in full every 128th frame.
 */
export function readyOnce(): void {
  const P = PBRMaterial.prototype as unknown as { isReadyForSubMesh: Check }, full = P.isReadyForSubMesh;
  P.isReadyForSubMesh = function (this: PBRMaterial, mesh, subMesh, useInstances) {
    const w = (subMesh as unknown as { _drawWrapper: Wrapper })._drawWrapper;
    if (w.effect && w._wasPreviouslyReady && w._wasPreviouslyUsingInstances === !!useInstances && subMesh.materialDefines && !subMesh.materialDefines.isDirty
      && (this.getScene().getFrameId() + mesh.uniqueId) % 128) return true;
    return full.call(this, mesh, subMesh, useInstances);
  };
}

interface Caster { _opacityTexture: unknown; _usesMaterialAlphaTest: boolean; _alphaFromRed: boolean; isReady(subMesh: SubMesh, useInstances: boolean, isTransparent: boolean): boolean }
interface Known { until: number; material: unknown; texture: unknown; tests: boolean; red: boolean }
/**
 * The same for the shadow maps: for each thing in each map Babylon writes a list of flags, joins it to a text and compares that with the one of last time.
 * The answer holds for as long as the thing keeps its material, and is worked out again after a hundred frames.
 */
export function shadowsReadyOnce(shadows: CascadedShadowGenerator): void {
  const S = shadows as unknown as Caster, full = S.isReady.bind(shadows), known = new WeakMap<SubMesh, Map<number, Known>>();
  S.isReady = (subMesh, useInstances, isTransparent) => {
    const scene = subMesh.getMesh().getScene(), frame = scene.getFrameId(), material = subMesh.getMaterial(), key = scene.getEngine().currentRenderPassId * 4 + (useInstances ? 2 : 0) + (isTransparent ? 1 : 0);
    let all = known.get(subMesh);
    const k = all?.get(key);
    if (k && k.until > frame && k.material === material) {
      S._opacityTexture = k.texture; S._usesMaterialAlphaTest = k.tests; S._alphaFromRed = k.red;            // full() leaves these for the drawing
      return true;
    }
    const yes = full(subMesh, useInstances, isTransparent);
    if (yes) {
      if (!all) known.set(subMesh, (all = new Map()));
      all.set(key, { until: frame + 100 + (subMesh.getMesh().uniqueId % 50), material, texture: S._opacityTexture, tests: S._usesMaterialAlphaTest, red: S._alphaFromRed });
    } else all?.delete(key);
    return yes;
  };
}

/**
 * Flags for reading vertices the WebGPU way, of no use here. They differ between short and long index lists, though, and with each value Babylon
 * would build every shader once more, in the middle of a drive.
 */
export function sameShader(engine: AbstractEngine): void {
  Effect.PersistentMode = true; // no program is thrown away with the last thing that used it: the next house or tree of its kind would have it made again, while one moves
  const E = engine as unknown as { createEffect(name: unknown, options: { defines?: string }, ...rest: unknown[]): unknown }, make = E.createEffect.bind(engine);
  E.createEffect = (name, options, ...rest) => {
    if (typeof options?.defines === "string") options.defines = options.defines.replace(/#define VERTEX_PULLING_\w+ *\w*\n?/g, "");
    return make(name, options, ...rest);
  };
}
