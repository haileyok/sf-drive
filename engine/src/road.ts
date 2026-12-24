/**
 * What the coupe and the traffic know of each other, shared within the page: src/moves/coupe.ts writes `me` in every step, src/moves/traffic.ts reads it (its
 * cars brake behind the coupe and wait for it at junctions, and for her and the crowd's people on the road) and writes its own cars into `cars`, which the coupe and she can run into
 * (solid.ts) and the crowd looks out for. Scene coordinates.
 */
export const MOST_CARS = 128;
/** at most so many people of the crowd on a roadway at once that cars know of */
export const MOST_FEET = 32;
/** and so many of them nearest to her, whom she doesn't walk through */
export const MOST_FOLK = 12;
/** at most so many cyclists of the traffic's at once, each with a rider of the crowd's on it */
export const MOST_RIDERS = 40;

export const road = {
  /** the coupe: whether it is there, the middle of its outline, heading as a unit vector (x, z), speed along it and over the ground, half length and width */
  me: { on: false, x: 0, y: NaN, z: 0, hx: 0, hz: 1, v: 0, vx: 0, vz: 0, hl: 2.25, hw: 0.95, horn: false },
  /** her on foot (main.ts writes it), as the coupe: cars brake for her when she stands or steps in their way */
  her: { on: false, x: 0, y: NaN, z: 0, hx: 0, hz: 1, v: 0, vx: 0, vz: 0, hl: 0.3, hw: 0.3, horn: false },
  /** the camera behind her while she walks (her.ts writes it): the crowd keeps out of it */
  lens: { on: false, x: 0, z: 0 },
  /** the crowd's people nearest to her (moves/walkers.ts writes them, `n` of them, every frame): x, z, speed to x, to z; she doesn't walk through them, nor the camera */
  folk: { n: 0, data: new Float32Array(MOST_FOLK * 4) },
  /** where the eye looks, as a unit vector (x, z), for the crowd (moves/walkers.ts), who come and go where nobody looks; main.ts writes it */
  view: { dx: 0, dz: 1 },
  /** the crowd's people on a roadway (moves/walkers.ts writes them, `n` of them, every frame), each as her: cars wait for them as for her */
  feet: { n: 0, list: Array.from({ length: MOST_FEET }, () => ({ on: true, x: 0, y: NaN, z: 0, hx: 0, hz: 1, v: 0, vx: 0, vz: 0, hl: 0.3, hw: 0.3, horn: false })) },
  /** the traffic's cars near the coupe or near her, 8 numbers each: x, z, half along, half across, cos and sin of the heading (z and x of its forward), vx, vz */
  cars: new Float32Array(MOST_CARS * 8),
  /** and how high each stands: one on the street over a tunnel is in nobody's way in the tunnel */
  carY: new Float32Array(MOST_CARS),
  count: 0,
  /** the traffic's cyclists (src/moves/traffic.ts writes them, `n` of them, every frame), on each of which moves/walkers.ts sets a rider of the crowd's: an
   * id that stays with it, the bicycle's origin (the ground midway between its axles), heading as a unit vector (x, z), how far it leans to its right
   * and how far its front is down (radians), metres ridden (the cranks turn once in 5.2 m times its size) and its size (moves_walkers.json `bike`: those numbers times it) */
  riders: { n: 0, list: Array.from({ length: MOST_RIDERS }, () => ({ id: 0, x: 0, y: 0, z: 0, hx: 0, hz: 1, lean: 0, pitch: 0, ridden: 0, size: 1 })) },
};
