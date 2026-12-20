import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import { pieces, view } from "./view";

/** For casters that exist in several levels of detail: which one this is, and which ones are there. */
export const casterLevel = new WeakMap<AbstractMesh, { level: number; has: boolean[] }>();
/** For casters that only matter to some of the four maps. */
export const casterLayers = new WeakMap<AbstractMesh, boolean[]>();
/** The level each cascade would like: fine where the shadow falls at our feet, coarse for whole streets. */
const WANT = [0, 1, 2, 2];
/** Next to the camera only the finest and the coarsest are loaded, and the coarsest are merged for the two far maps: the second map takes the finest then. */
const pick = (has: boolean[], want: number): number => (has[want] ? want : want === 1 && has[0] ? 0 : has[2] ? 2 : has[1] ? 1 : 0);

/**
 * Babylon draws every caster into every cascade. This keeps, for each cascade, only the casters whose bounds touch
 * its footprint (looking along the light), and drops those smaller than a few texels.
 */
export function cullCascades(shadows: CascadedShadowGenerator): void {
  const map = shadows.getShadowMap()!;
  const lists: AbstractMesh[][] = [];
  map.getCustomRenderList = (layer, list, n) => {
    const out = (lists[layer] ??= []);
    out.length = 0;
    const T = shadows.getCascadeTransformMatrix(layer);
    if (!T || !list) return null;
    const m = T.m;
    view.shine(m, shadows.mapSize, layer);
    const ax = Math.abs(m[0]), bx = Math.abs(m[4]), cx = Math.abs(m[8]), ay = Math.abs(m[1]), by = Math.abs(m[5]), cy = Math.abs(m[9]);
    for (let i = 0; i < n; i++) {
      const o = list[i] as AbstractMesh;
      if (!o.isEnabled()) continue;
      if (casterLayers.get(o)?.[layer] === false) continue;
      const lv = casterLevel.get(o);
      if (lv && pick(lv.has, WANT[layer]) !== lv.level) continue;
      const p = pieces.get(o);
      if (p) {
        if (p.pick()) out.push(o);
        continue;
      }
      const b = o.getBoundingInfo().boundingBox, c = b.centerWorld, e = b.extendSizeWorld;
      const x = c.x * m[0] + c.y * m[4] + c.z * m[8] + m[12], y = c.x * m[1] + c.y * m[5] + c.z * m[9] + m[13];
      const rx = e.x * ax + e.y * bx + e.z * cx, ry = e.x * ay + e.y * by + e.z * cy;
      if (Math.abs(x) - rx > 1 || Math.abs(y) - ry > 1) continue;
      if (Math.max(rx, ry) * shadows.mapSize < 3) continue;
      out.push(o);
    }
    return out;
  };
}
