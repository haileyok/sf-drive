/** How many lamps there is room for on the card, the last of them for those that move. */
export const MOST_LIGHTS = 65536, MOVING_LIGHTS = 64;
/** Bytes of what tells where each moving thing and bone was one frame ago (movers.ts `back`); as many lie free at the end of `words` (wgsl/live.wgsl BACKS). */
export const BACKS = 12288 * 48;
