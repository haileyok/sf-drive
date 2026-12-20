import type { Material } from "@babylonjs/core/Materials/material";
import { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import type { Scene } from "@babylonjs/core/scene";
import { joinedForm } from "./shadeForms";

const materials = new WeakMap<Scene, StandardMaterial>();

/** A part of a model; `at`: moved there (a wheel at its hub), turned around when it sits on the left. */
export interface Part { mesh: Mesh; at?: number[] }

/** The parts of a model joined into one mesh for the shadow maps only (shadeForms.ts), for models that Babylon's own loader has read. */
export function shadeMesh(scene: Scene, name: string, parts: Part[], shrink = 0): Mesh {
  const f = joinedForm(parts.map(({ mesh, at }) => ({ p: mesh.getVerticesData("position")!, i: mesh.getIndices()!, at })), shrink), mesh = new Mesh(name, scene), d = new VertexData();
  d.positions = f.position;
  d.indices = f.index;
  d.applyToMesh(mesh);
  return shadeOnly(scene, mesh);
}

/** This mesh is never in the picture, only in shadow maps. `leaf`: the material that cuts out its leaves. */
export function shadeOnly(scene: Scene, mesh: Mesh, leaf: Material | null = null): Mesh {
  let m = materials.get(scene);
  if (!m) {
    materials.set(scene, (m = new StandardMaterial("shade", scene)));
    m.disableLighting = true;
    m.backFaceCulling = false;
  }
  mesh.material = leaf ?? m;
  mesh.isPickable = false;
  mesh.doNotSyncBoundingInfo = true;
  mesh.isInFrustum = () => false;
  mesh.setEnabled(false);
  return mesh;
}
