import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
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

/**
 * Flags for reading vertices the WebGPU way, of no use here. They differ between short and long index lists, though, and with each value Babylon
 * would build every shader once more, in the middle of a drive.
 */
export function sameShader(engine: AbstractEngine): void {
  const E = engine as unknown as { createEffect(name: unknown, options: { defines?: string }, ...rest: unknown[]): unknown }, make = E.createEffect.bind(engine);
  E.createEffect = (name, options, ...rest) => {
    if (typeof options?.defines === "string") options.defines = options.defines.replace(/#define VERTEX_PULLING_\w+ *\w*\n?/g, "");
    return make(name, options, ...rest);
  };
}
