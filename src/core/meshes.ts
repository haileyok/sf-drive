import { Buffer, VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Constants } from "@babylonjs/core/Engines/constants";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Geometry } from "@babylonjs/core/Meshes/geometry";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { type MeshData, pack } from "./sfm";

const TYPE = [[Float32Array, Constants.FLOAT], [Int8Array, Constants.BYTE], [Uint8Array, Constants.UNSIGNED_BYTE], [Int16Array, Constants.SHORT], [Uint16Array, Constants.UNSIGNED_SHORT]] as const;

/**
 * Uploads MeshData as it is: byte attributes stay bytes on the graphics card. Everything of a mesh lies in one buffer: thousands of small
 * buffers of their own made the driver run out of room when jumping across town. What comes from a worker is packed already.
 */
export function toMesh(name: string, d: MeshData, scene: Scene, rename: Record<string, string> = {}, wide = false): Mesh {
  const mesh = new Mesh(name, scene), engine = scene.getEngine(), { bytes, at, box } = (d.packed ? d : pack(d)).packed!;
  const bounds = new BoundingInfo(new Vector3(box[0], box[1], box[2]), new Vector3(box[3], box[4], box[5]));
  // known beforehand, or Babylon reads all positions once more
  const g = Geometry.CreateGeometryForMesh(mesh);
  g.useBoundingInfoFromGeometry = true;
  (g as unknown as { _boundingInfo: BoundingInfo })._boundingInfo = bounds;
  const buf = new Buffer(engine, bytes, false, 0, false, false, true), kinds = Object.keys(d.attributes).sort((a, b) => at[a] - at[b]);
  kinds.forEach((key, i) => {
    const a = d.attributes[key], type = TYPE.find(([T]) => a.data instanceof T)![1];
    // a normal is three numbers; the fourth only keeps the stride a multiple of four
    const size = key === "normal" ? 3 : a.size;
    mesh.setVerticesBuffer(new VertexBuffer(engine, buf, rename[key] ?? key, false, false, a.size * a.data.BYTES_PER_ELEMENT, false, at[key], size, type, a.normalized, true, 1, i === 0), true, d.vertexCount);
  });
  (buf as unknown as { _data: null })._data = null;                    // the graphics card has it now
  mesh.setIndices(!wide && d.vertexCount < 65536 ? new Uint16Array(d.index) : d.index, d.vertexCount);
  mesh.setBoundingInfo(bounds);
  mesh.isPickable = false;
  mesh.doNotSyncBoundingInfo = false;
  return mesh;
}
