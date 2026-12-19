import { Buffer, VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import { Constants } from "@babylonjs/core/Engines/constants";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import type { MeshData } from "./sfm";

/** Uploads MeshData as it is: byte attributes stay bytes on the GPU. */
export function toMesh(name: string, d: MeshData, scene: Scene, rename: Record<string, string> = {}): Mesh {
  const mesh = new Mesh(name, scene);
  const engine = scene.getEngine();
  for (const [key, a] of Object.entries(d.attributes)) {
    const type = a.data instanceof Float32Array ? Constants.FLOAT : a.data instanceof Int8Array ? Constants.BYTE : Constants.UNSIGNED_BYTE;
    const buf = new Buffer(engine, a.data, false, a.size * a.data.BYTES_PER_ELEMENT, false, false, true);
    // a normal is three numbers; the fourth byte only keeps the stride a multiple of four
    const size = key === "normal" ? 3 : a.size;
    mesh.setVerticesBuffer(new VertexBuffer(engine, buf, rename[key] ?? key, false, false, a.size * a.data.BYTES_PER_ELEMENT, false, 0, size, type, a.normalized, true, 1, true));
  }
  mesh.setIndices(d.vertexCount < 65536 ? new Uint16Array(d.index) : d.index, d.vertexCount);
  const p = d.attributes.position.data;
  const lo = new Vector3(Infinity, Infinity, Infinity), hi = new Vector3(-Infinity, -Infinity, -Infinity);
  for (let i = 0; i < p.length; i += 3) {
    lo.x = Math.min(lo.x, p[i]); hi.x = Math.max(hi.x, p[i]);
    lo.y = Math.min(lo.y, p[i + 1]); hi.y = Math.max(hi.y, p[i + 1]);
    lo.z = Math.min(lo.z, p[i + 2]); hi.z = Math.max(hi.z, p[i + 2]);
  }
  mesh.setBoundingInfo(new BoundingInfo(lo, hi));
  mesh.isPickable = false;
  mesh.doNotSyncBoundingInfo = false;
  return mesh;
}
