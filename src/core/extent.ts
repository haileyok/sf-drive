/** The part of the map with full detail, in tiles: i in [I0, I1), j in [J0, J1). The same numbers as in pipeline/common.py. */
export const TILE = 256, I0 = -14, I1 = 9, J0 = -13, J1 = 10;
/** Its edges in metres; every picture of the whole map (aerial, roads, lamps, sky) covers exactly this. */
export const X0 = I0 * TILE, X1 = I1 * TILE, Z0 = J0 * TILE, Z1 = J1 * TILE;
export const inside = (i: number, j: number): boolean => i >= I0 && i < I1 && j >= J0 && j < J1;
/** GLSL: where the place `p` (a vec2 of x and z) lies in such a picture. */
export const mapUv = (p: string): string => `((${p} + vec2(${(-X0).toFixed(1)}, ${(-Z0).toFixed(1)})) / vec2(${(X1 - X0).toFixed(1)}, ${(Z1 - Z0).toFixed(1)}))`;
