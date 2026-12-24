/** Where one stands at first, world coordinates and compass: on the pavement of Columbus, the Pyramid ahead (the opening, tools/opening.mjs, is made for this view);
 *  or, with `?at=castro` in the address, behind her at that place (places.ts). */
import { eyeFor, startPlace } from "./places";

const at = startPlace();
export const START = at ? eyeFor(at) : { x: 823.5, z: 2155.2, yaw: 135 };
