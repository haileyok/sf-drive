import { ShaderStore } from "@babylonjs/core/Engines/shaderStore";
import "@babylonjs/core/Shaders/ShadersInclude/pbrDirectLightingFalloffFunctions";

/**
 * Babylon's physical light grows weaker with the square of its distance and never ends, but the lamps of the cluster are cut off at their range: on wet ground the
 * reflection of a street light broke off in a hard line 34 m away. Here it goes to nothing towards the range, as it does for glTF lights.
 *
 * Import this before any material compiles: it changes Babylon's shader texts.
 */
const S = ShaderStore.IncludesShadersStore, at = "pbrDirectLightingFalloffFunctions", from = "return computeDistanceLightFalloff_Physical(lightDistanceSquared);";
if (!S[at].includes(from)) throw new Error("Babylon's falloff functions read differently now");
S[at] = S[at].replace(from, "return computeDistanceLightFalloff_GLTF(lightDistanceSquared,inverseSquaredRange);");
