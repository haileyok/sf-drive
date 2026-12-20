import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import type { SubMesh } from "@babylonjs/core/Meshes/subMesh";

type Check = (mesh: AbstractMesh, subMesh: SubMesh, useInstances?: boolean) => boolean;
interface Wrapper { effect: { isReady(): boolean } | null; _wasPreviouslyReady: boolean; _wasPreviouslyUsingInstances: boolean | null }

/**
 * Babylon asks every mesh in every pass of every frame whether its shader is still the right one, and works out all the flags again for the answer:
 * a quarter of the processor's time. Lights, textures and settings that change mark the flags as dirty; without such a mark the answer of last time
 * holds. To be safe each mesh is still checked in full every 32nd frame.
 */
export function readyOnce(): void {
  const P = PBRMaterial.prototype as unknown as { isReadyForSubMesh: Check }, full = P.isReadyForSubMesh;
  P.isReadyForSubMesh = function (this: PBRMaterial, mesh, subMesh, useInstances) {
    const w = (subMesh as unknown as { _drawWrapper: Wrapper })._drawWrapper;
    if (w.effect && w._wasPreviouslyReady && w._wasPreviouslyUsingInstances === !!useInstances && subMesh.materialDefines && !subMesh.materialDefines.isDirty
      && (this.getScene().getFrameId() + mesh.uniqueId) % 32) return true;
    return full.call(this, mesh, subMesh, useInstances);
  };
}
