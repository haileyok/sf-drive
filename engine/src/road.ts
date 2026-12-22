/**
 * What the coupe and the traffic know of each other, shared within the page: src/moves/coupe.ts writes `me` in every step, src/moves/traffic.ts reads it (its
 * cars brake behind the coupe and wait for it at junctions) and writes its own cars into `cars`, which the coupe and she can run into (solid.ts). Scene coordinates.
 */
export const MOST_CARS = 128;

export const road = {
  /** the coupe: whether it is there, the middle of its outline, heading as a unit vector (x, z), speed along it and over the ground, half length and width */
  me: { on: false, x: 0, z: 0, hx: 0, hz: 1, v: 0, vx: 0, vz: 0, hl: 2.25, hw: 0.95, horn: false },
  /** her on foot (main.ts writes it), as the coupe: cars brake for her when she stands or steps in their way */
  her: { on: false, x: 0, z: 0, hx: 0, hz: 1, v: 0, vx: 0, vz: 0, hl: 0.3, hw: 0.3, horn: false },
  /** the traffic's cars near the coupe or near her, 8 numbers each: x, z, half along, half across, cos and sin of the heading (z and x of its forward), vx, vz */
  cars: new Float32Array(MOST_CARS * 8),
  count: 0,
};
