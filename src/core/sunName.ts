import type { Material } from "@babylonjs/core/Materials/material";

/**
 * How a shader calls the sun's direction (w unused). Babylon gives Chrome on a Mac no uniform buffers (its ExceptionList), and without them the light's
 * values have other names. Babylon renames them in its own includes only, so whatever we write into a shader has to ask here.
 * `?noubo` in the address shows the page as it is on such a Mac.
 */
export const sunName = (m: Material): string => (m.getScene().getEngine().supportsUniformBuffers ? "light0.vLightData" : "vLightData0");
