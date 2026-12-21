// Most things of the street are drawn with a dozen or two materials that differ in their pictures and in a few numbers: colour, how see-through, metal, rough,
// what they give off, and the lamp's. Each group of those with the same flags (plain, mirroring, paint, glass, lamps) is one material here; every one of them puts on what is its
// own (Look in gang.ts). For Babylon that is five binds a picture instead of forty.
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import type { Effect } from "@babylonjs/core/Materials/effect";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import { MoverPlugin } from "../core/movers";
import { InstanceGlowPlugin } from "../world/instanceGlow";
import { Look, looks } from "./gang";
import { slotMaterial } from "./loader";

class OwnPlugin extends MaterialPluginBase {
  constructor(m: PBRMaterial) {
    super(m, "Own", 150, { OWN: false });                      // before those that change the colour
    this._enable(true);
  }
  override getClassName() { return "OwnPlugin"; }
  override prepareDefines(d: MaterialDefines) { d.OWN = true; }
  override getUniforms() { return { externalUniforms: ["ownColor", "ownRough", "ownGlow"] }; }
  override getCustomCode(type: string): Record<string, string> | null {
    return type === "vertex" ? null : {
      CUSTOM_FRAGMENT_DEFINITIONS: "uniform vec4 ownColor; uniform vec2 ownRough; uniform vec3 ownGlow;",
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: "surfaceAlbedo *= ownColor.rgb;",
      CUSTOM_FRAGMENT_UPDATE_ALPHA: "alpha *= ownColor.a;",
      CUSTOM_FRAGMENT_UPDATE_METALLICROUGHNESS: "metallicRoughness *= ownRough;",
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: "finalEmissive += ownGlow;",
    };
  }
}

class PlainLook extends Look {
  private readonly own: number[];
  constructor(lead: PBRMaterial, name: string, of: PBRMaterial, private readonly glow: InstanceGlowPlugin | null) {
    const maps: [string, BaseTexture][] = [["albedoSampler", of.albedoTexture!], ["bumpSampler", of.bumpTexture!], ["reflectivitySampler", of.metallicTexture!]];
    if (of.clearCoat.texture) maps.push(["clearCoatSampler", of.clearCoat.texture]);
    super(lead, name, maps, null);
    const c = of.albedoColor, g = of.emissiveColor;
    this.own = [c.r, c.g, c.b, of.alpha, of.metallic ?? 1, of.roughness ?? 1, g.r, g.g, g.b];
  }
  protected numbers(e: Effect): void {
    const o = this.own;
    e.setFloat4("ownColor", o[0], o[1], o[2], o[3]);
    e.setFloat2("ownRough", o[4], o[5]);
    e.setFloat3("ownGlow", o[6], o[7], o[8]);
    this.glow?.numbers(e);
  }
}

/** Finds the group of a material of the manifest. Call it when its plugins are on, and before the first mesh with it joins a gang. Whatever is special in another way stays as it is. */
export function plainLook(m: PBRMaterial): void {
  if (looks.has(m) || location.search.includes("nolooks")) return;
  const glow = m.pluginManager?.getPlugin<InstanceGlowPlugin>("InstanceGlow") ?? null, glass = m.transparencyMode === PBRMaterial.PBRMATERIAL_ALPHABLEND, coat = m.clearCoat;
  if (!m.albedoTexture || !m.bumpTexture || !m.metallicTexture || m.transparencyMode === PBRMaterial.PBRMATERIAL_ALPHATEST || !m.backFaceCulling || m.metallicF0Factor !== 1) return;
  if (m.emissiveTexture || m.pluginManager?.getPlugin("SfBlade") || (coat.isEnabled && !coat.texture) || (m.albedoTexture.hasAlpha && !glass)) return;
  const mirror = !!m.reflectionTexture, lamp = m.name === "lamp_glow"; // street lamps stay by themselves: the mirror picks them by their name
  const name = `all_${lamp ? "street_lamps" : glow ? "lamps" : coat.isEnabled ? "paint" : glass ? "glass" : "plain"}${mirror ? "_mirror" : ""}`;
  const lead = slotMaterial(m.getScene(), "", { kinds: {}, materials: { [name]: { color: "#ffffff", metallic: 1, roughness: 1, ...(mirror ? { mirror: true } : {}), ...(glass ? { alpha: 1 } : {}) } } }, name)!;
  if (!lead.pluginManager?.getPlugin("Own")) {
    if (coat.isEnabled) {
      lead.clearCoat.isEnabled = true;
      lead.clearCoat.intensity = coat.intensity;
      lead.clearCoat.roughness = coat.roughness;
      lead.clearCoat.texture = lead.metallicTexture;
    }
    lead.maxSimultaneousLights = m.maxSimultaneousLights;
    lead.zOffset = m.zOffset;
    new OwnPlugin(lead);
    if (glow) new InstanceGlowPlugin(lead, [0, 0, 0]);
    MoverPlugin.on(lead);                                      // parked and moving cars share them, and one program
  }
  looks.set(m, new PlainLook(lead, lamp ? "props lamp_glow all" : `props ${name}`, m, glow));
}
