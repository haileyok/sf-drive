import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Effect } from "@babylonjs/core/Materials/effect";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import type { SubMesh } from "@babylonjs/core/Meshes/subMesh";
import type { Scene } from "@babylonjs/core/scene";
import { pieces, view } from "./view";

/**
 * What usually stands before what: the card works out no pixel that something nearer has covered already. Before, materials came in the order they were made in, the sky and the
 * land far away first: a tenth of the picture's time in a narrow street (order.mjs: 4.2 against 3.7 ms, with the far things first 4.7).
 */
const ROWS = [/^(figure|crowd|rider)/, /^props/, /^houses near/, /^items/, /^houses/, /^landmark|primitive/, /^far trees|impostor/, /^(tree|palm)/, /^grass|ivy/, /^ground/, /^(far|backdrop|bridge|hills)/, /^sky/];
/** Those that come after their place in the list: pictures of far trees, before the land behind them. And whatever has no place: wires, rails, boards. */
const LATE = 9.5;
/** The depth of leaves costs little and hides much: after the houses near by, before all that may stand behind a crown. */
const FORE = 2.5, rows = new WeakMap<AbstractMesh, number>();
function row(m: AbstractMesh): number {
  let r = rows.get(m);
  if (r === undefined) { const i = ROWS.findIndex((k) => k.test(m.name)); rows.set(m, (r = / fore$/.test(m.name) ? FORE : i < 0 || i === 6 ? LATE : i)); }
  return r;
}

/**
 * Things of one material and one shader right after each other, the nearest first. Babylon sorts by material only: walls and windows
 * share a material but not a shader, took turns, and every one of them had all its textures bound again.
 */
const order = (a: SubMesh, b: SubMesh): number => {
  const w = row(a.getRenderingMesh()) - row(b.getRenderingMesh());
  if (w) return w;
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
  scene.onBeforeDrawPhaseObservable.add(() => {
    view.picture(); // the sun's maps and the mirror were drawn before
    // Babylon empties the picture only at its own first draw call. What draws past it (the crowd, first in line) would be wiped away again.
    (scene.getEngine() as unknown as { _flushLazyClear(): void })._flushLazyClear();
  });
}
