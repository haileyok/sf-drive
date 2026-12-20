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
  /** Radiance of a lit lens; enough to bloom at night and to read in sunlight. */
  strength = 5;

  constructor(m: PBRMaterial, private readonly color: [number, number, number], private readonly night?: () => number) {
    super(m, "InstanceGlow", 210, new Defines() as unknown as Record<string, boolean>);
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
    return { ubo: [{ name: "glowColor", size: 3, type: "vec3" }, { name: "glowNight", size: 1, type: "float" }], fragment: "uniform vec3 glowColor; uniform float glowNight;" };
  }
  override bindForSubMesh(u: UniformBuffer) {
    const k = this.strength;
    u.updateFloat3("glowColor", this.color[0] * k, this.color[1] * k, this.color[2] * k);
    u.updateFloat("glowNight", this.night?.() ?? 0);
  }
  override getCustomCode(type: string): Record<string, string> {
    return type === "vertex"
      ? { CUSTOM_VERTEX_DEFINITIONS: "attribute float glow; varying float vGlow;", CUSTOM_VERTEX_MAIN_END: "vGlow = glow;" }
      : { CUSTOM_FRAGMENT_DEFINITIONS: "varying float vGlow;", CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: "finalEmissive += glowColor * (vGlow < 0.0 ? -vGlow * glowNight : vGlow);" };
  }
}
