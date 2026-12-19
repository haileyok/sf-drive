// Reference for drawing the trees of blender/props/trees.py (docs/PROPS.md, "Trees: how to draw them").
//
// Vertex colours are data, not colour: R = sway, G = flutter, B = phase, A = crown occlusion. Babylon would multiply them
// into the albedo, so useVertexColors goes off and this plugin reads the attribute itself.
// On impostors (LOD2, material "impostor_*") blue marks the quad (0, 1/4, 2/4, 3/4); the plugin keeps quad 0, turns it to
// the camera and picks one of the eight views of the atlas. Without the plugin the four fixed quads are a fair stand-in.
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";

/** wind.x/z = direction times strength in metres at the crown's edge, y = strength of the leaf flutter in metres */
export const wind = { x: 0, z: 0, flutter: 0, time: 0 };

export class TreePlugin extends MaterialPluginBase {
  constructor(material: PBRMaterial, private readonly impostor: boolean) {
    super(material, "Tree", 180, { TREE: false, TREE_IMPOSTOR: false });
    this._enable(true);
  }
  override getClassName() { return "TreePlugin"; }
  override prepareDefines(d: MaterialDefines) { d.TREE = true; d.TREE_IMPOSTOR = this.impostor; }
  override getAttributes(a: string[]) { if (!a.includes("color")) a.push("color"); }
  override getUniforms() {
    return { ubo: [{ name: "treeWind", size: 4, type: "vec4" }], vertex: "#ifdef TREE\nuniform vec4 treeWind;\n#endif" };
  }
  override bindForSubMesh(u: UniformBuffer) { u.updateFloat4("treeWind", wind.x, wind.z, wind.flutter, wind.time); }
  override getCustomCode(shader: string): Record<string, string> | null {
    if (shader === "vertex") return {
      CUSTOM_VERTEX_DEFINITIONS: `
#ifndef VERTEXCOLOR
attribute vec4 color;
#endif
varying float vCrownOpen;`,
      CUSTOM_VERTEX_UPDATE_POSITION: `
#ifdef INSTANCES
mat4 treeM = mat4(world0, world1, world2, world3);
#else
mat4 treeM = world;
#endif
#ifdef TREE_IMPOSTOR
{
  vCrownOpen = 1.0;
  if (color.b > 0.1) positionUpdated = vec3(0.0);           // quads 1-3 are only for renderers without this plugin
  else {
    vec3 toEye = vEyePosition.xyz - treeM[3].xyz;
    vec2 d = normalize(vec2(dot(toEye, treeM[0].xyz), dot(toEye, treeM[2].xyz)));
    float a = atan(-d.x, d.y);                                // view k stands at (-sin a, cos a), a = k * 45 degrees
    float k = mod(floor(a / 0.78539816 + 0.5), 8.0);
    float h = -positionUpdated.x;
    positionUpdated = vec3(-cos(a) * h, positionUpdated.y, -sin(a) * h);
    #ifdef UV1
    uvUpdated.x += k / 8.0;
    #endif
  }
}
#else
vCrownOpen = color.a;
#endif
{
  float ph = dot(treeM[3].xz, vec2(0.13, 0.17));
  float t = treeWind.w;
  float sway = color.r * (0.55 + 0.45 * sin(t * 1.1 + ph) + 0.25 * sin(t * 2.3 + ph * 1.7 + color.b * 6.28));
  vec3 w = vec3(treeWind.x, 0.0, treeWind.y) * sway;
  positionUpdated += vec3(dot(w, normalize(treeM[0].xyz)), 0.0, dot(w, normalize(treeM[2].xyz)));
  #ifndef TREE_IMPOSTOR
  float fl = color.g * treeWind.z;
  positionUpdated += fl * vec3(sin(t * 5.1 + position.x * 3.0 + color.b * 40.0), 0.7 * sin(t * 6.7 + position.z * 3.0 + color.b * 25.0), cos(t * 5.7 + position.y * 3.0));
  #endif
}`,
      CUSTOM_VERTEX_UPDATE_NORMAL: `
#if defined(TREE_IMPOSTOR) && defined(NORMAL)
{
  vec3 e = vEyePosition.xyz - treeM[3].xyz;
  vec2 q = normalize(vec2(dot(e, treeM[0].xyz), dot(e, treeM[2].xyz)));
  normalUpdated = vec3(q.x, 0.0, q.y);
}
#endif`,
    };
    if (shader === "fragment") return {
      CUSTOM_FRAGMENT_DEFINITIONS: "varying float vCrownOpen;",
      // Twig cards seen from the edge are streaks: fade them out with a dither.
      CUSTOM_FRAGMENT_MAIN_BEGIN: `
#if defined(ALPHATEST) && !defined(TREE_IMPOSTOR)
{
  vec3 fn = normalize(cross(dFdx(vPositionW), dFdy(vPositionW)));
  float facing = abs(dot(fn, normalize(vEyePosition.xyz - vPositionW)));
  float dither = fract(sin(dot(floor(gl_FragCoord.xy), vec2(12.9898, 78.233))) * 43758.5453);
  if (facing < 0.06 + 0.12 * dither) discard;
}
#endif`,
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: `
#ifndef TREE_IMPOSTOR
{
  float open = vCrownOpen;
  finalDiffuse *= mix(0.5, 1.0, open);
  #ifdef REFLECTION
  finalIrradiance *= open;
  finalRadianceScaled *= open;
  #endif
  #ifdef SPECULARTERM
  finalSpecularScaled *= mix(0.4, 1.0, open);
  #endif
}
#else
finalDiffuse *= 0.75;                                         // the shade that near trees throw on themselves
#endif`,
    };
    return null;
  }
}

/** call once per mesh that comes out of loadProps() for a tree_* or palm_* kind */
export function setupTree(m: Mesh, plugin = true) {
  const mat = m.material as PBRMaterial & { _tree?: boolean };
  m.useVertexColors = false;
  m.hasVertexAlpha = false;
  if (mat._tree) return;
  mat._tree = true;
  // The crown normals point out of the crown on both sides of a card: never flip them.
  mat.twoSidedLighting = false;
  if (plugin) new TreePlugin(mat, mat.name.startsWith("impostor"));
}
