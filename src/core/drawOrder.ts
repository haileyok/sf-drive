import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Effect } from "@babylonjs/core/Materials/effect";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import type { SubMesh } from "@babylonjs/core/Meshes/subMesh";
import type { Scene } from "@babylonjs/core/scene";
import { pieces, view } from "./view";

/**
 * Things of one material and one shader right after each other, the nearest first. Babylon sorts by material only: walls and windows
 * share a material but not a shader, took turns, and every one of them had all its textures bound again.
 */
const order = (a: SubMesh, b: SubMesh): number => {
  const m = (a.getMaterial()?.uniqueId ?? 0) - (b.getMaterial()?.uniqueId ?? 0);
  if (m) return m;
  const e = (a.effect?.uniqueId ?? 0) - (b.effect?.uniqueId ?? 0);
  return e || a._distanceToCamera - b._distanceToCamera;
};

export function sortDraws(scene: Scene): void {
  scene.setRenderingOrder(0, order, order);
}

/** The cascades' matrices are the same for the whole frame; Babylon sends them again with every single mesh. */
export function bindCascadesOnce(scene: Scene, shadows: CascadedShadowGenerator): void {
  const bind = shadows.bindShadowLight.bind(shadows);
  let last: Effect | null = null, id = -1;
  shadows.bindShadowLight = (index, effect) => {
    if (effect === last && scene.getRenderId() === id) return;
    last = effect;
    id = scene.getRenderId();
    bind(index, effect);
  };
}

/**
 * Only what the camera can see gets as far as Babylon, which asks every mesh there is whether its shader is ready, also the hidden half of
 * them, before it looks whether it's switched on.
 */
export function onlyShown(scene: Scene): void {
  const shown = { data: [] as AbstractMesh[], length: 0 };
  scene.getActiveMeshCandidates = () => {
    let n = 0;
    const cam = scene.activeCamera;
    if (cam) view.look(cam, scene.getTransformMatrix());
    for (const m of scene.meshes) {
      if (!m.isEnabled() || m.layerMask === 0) continue;
      const p = cam && pieces.get(m);
      if (p) {
        if (!p.pick()) continue;
      } else if (cam && !m.alwaysSelectAsActiveMesh && !m.infiniteDistance) {
        const b = m.getBoundingInfo().boundingBox, lo = b.minimumWorld, hi = b.maximumWorld;
        if (!view.sees(lo.x, lo.y, lo.z, hi.x, hi.y, hi.z)) continue;
      }
      shown.data[n++] = m;
    }
    shown.data.length = shown.length = n;
    return shown as unknown as ReturnType<Scene["getActiveMeshCandidates"]>;
  };
  scene.onBeforeDrawPhaseObservable.add(() => { view.pass = "picture"; view.map = -1; }); // the sun's maps and the mirror were drawn before
}
