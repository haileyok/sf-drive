import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { Effect } from "@babylonjs/core/Materials/effect";
import type { SubMesh } from "@babylonjs/core/Meshes/subMesh";
import type { Scene } from "@babylonjs/core/scene";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";

class Defines {
  INSTGLOW = false;
}

/** Lets each thin instance switch its lamp on and off through a `glow` attribute (0..1). A `glow` below zero follows the street lights:
 * on when `night` is 1. */
export class InstanceGlowPlugin extends MaterialPluginBase {
  /** Radiance of a lit lens by day, enough to read in sunlight. */
  strength = 5;

  /** `dark`: radiance at night (accents.ts); `beam`: how many times brighter still for whoever looks straight into it */
  constructor(m: PBRMaterial, private readonly color: [number, number, number], private readonly night?: () => number, private readonly dark = 5, private readonly beam = 0) {
    super(m, "InstanceGlow", 210, new Defines() as unknown as Record<string, boolean>);
    this.registerForExtraEvents = true;                        // or hardBindForSubMesh is never called
    this._enable(true);
  }
  override getClassName() {
    return "InstanceGlowPlugin";
  }
  override prepareDefines(d: MaterialDefines): void {
    (d as unknown as Defines).INSTGLOW = true;
  }
  override getAttributes(a: string[]) {
    a.push("glow");
  }
  override getUniforms() {
    return { externalUniforms: ["glowColor", "glowNight"] };
  }
  override hardBindForSubMesh(_u: UniformBuffer, _s: Scene, _e: AbstractEngine, sub: SubMesh) {
    if (sub.effect) this.numbers(sub.effect);
  }
  /** What one lamp has for itself (plain.ts). */
  numbers(e: Effect): void {
    const n = this.night?.() ?? 0, k = this.strength + (this.dark - this.strength) * n;
    e.setFloat3("glowColor", this.color[0] * k, this.color[1] * k, this.color[2] * k);
    e.setFloat4("glowNight", n, this.beam * n, 0, 0);
  }
  override getCustomCode(type: string): Record<string, string> {
    return type === "vertex"
      ? { CUSTOM_VERTEX_DEFINITIONS: "attribute float glow; varying float vGlow;", CUSTOM_VERTEX_MAIN_END: "vGlow = glow;" }
      : { CUSTOM_FRAGMENT_DEFINITIONS: "varying float vGlow; uniform vec3 glowColor; uniform vec4 glowNight;", CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: `{ float g_to = clamp(dot(normalW, viewDirectionW), 0.0, 1.0);
          finalEmissive += glowColor * (vGlow < 0.0 ? -vGlow * glowNight.x : vGlow) * (1.0 + glowNight.y * g_to * g_to * g_to * g_to * g_to * g_to); }` };
  }
}
