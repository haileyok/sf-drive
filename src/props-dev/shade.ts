import { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import type { Scene } from "@babylonjs/core/scene";

const materials = new WeakMap<Scene, StandardMaterial>();

/** A part of a model; `at`: moved there (a wheel at its hub), turned around when it sits on the left. */
export interface Part { mesh: Mesh; at?: number[] }

/**
 * The parts of a model joined into one mesh without colours, for the shadow maps only: one draw per map instead of one per material, and each corner
 * counted once. `shrink`: metres taken off each side, so that a coarse form stays inside the fine one it stands for and doesn't shade it.
 */
export function shadeMesh(scene: Scene, name: string, parts: Part[], shrink = 0): Mesh {
  let nv = 0, ni = 0;
  const data = parts.map(({ mesh, at }) => {
    const p = mesh.getVerticesData("position")!, i = mesh.getIndices()!;
    nv += p.length / 3; ni += i.length;
    return { p, i, at };
  });
  let size = 1; while (size < nv * 2) size <<= 1;
  const table = new Int32Array(size).fill(-1), P = new Float32Array(nv * 3), I = new Uint32Array(ni), key = new Int32Array(nv * 3);
  let n = 0, k = 0;
  for (const { p, i, at } of data) {
    const f = at && at[0] < 0 ? -1 : 1, map = new Uint32Array(p.length / 3);
    for (let v = 0; v < map.length; v++) {
      const x = p[v * 3] * f + (at?.[0] ?? 0), y = p[v * 3 + 1] + (at?.[1] ?? 0), z = p[v * 3 + 2] * f + (at?.[2] ?? 0);
      const a = Math.round(x * 2048), b = Math.round(y * 2048), c = Math.round(z * 2048);
      let h = (Math.imul(a, 73856093) ^ Math.imul(b, 19349663) ^ Math.imul(c, 83492791)) & (size - 1);
      while (table[h] >= 0 && (key[table[h] * 3] !== a || key[table[h] * 3 + 1] !== b || key[table[h] * 3 + 2] !== c)) h = (h + 1) & (size - 1);
      if (table[h] < 0) {
        table[h] = n;
        key[n * 3] = a; key[n * 3 + 1] = b; key[n * 3 + 2] = c;
        P[n * 3] = x; P[n * 3 + 1] = y; P[n * 3 + 2] = z;
        n++;
      }
      map[v] = table[h];
    }
    for (let q = 0; q < i.length; q += 3) {
      const a = map[i[q]], b = map[i[q + 1]], c = map[i[q + 2]];
      if (a !== b && b !== c && a !== c) { I[k++] = a; I[k++] = b; I[k++] = c; }
    }
  }
  if (shrink) {
    let x = 0, y = 0, z = 0;
    for (let v = 0; v < n * 3; v += 3) { x = Math.max(x, Math.abs(P[v])); y = Math.max(y, P[v + 1]); z = Math.max(z, Math.abs(P[v + 2])); }
    for (let v = 0; v < n * 3; v += 3) { P[v] *= 1 - shrink / x; P[v + 1] *= 1 - shrink / y; P[v + 2] *= 1 - shrink / z; }
  }
  const mesh = new Mesh(name, scene), d = new VertexData();
  d.positions = P.slice(0, n * 3);
  d.indices = I.slice(0, k);
  d.applyToMesh(mesh);
  let m = materials.get(scene);
  if (!m) {
    materials.set(scene, (m = new StandardMaterial("shade", scene)));
    m.disableLighting = true;
    m.backFaceCulling = false;
  }
  mesh.material = m;
  mesh.isPickable = false;
  mesh.doNotSyncBoundingInfo = true;
  mesh.isInFrustum = () => false; // never in the picture
  mesh.setEnabled(false);
  return mesh;
}
