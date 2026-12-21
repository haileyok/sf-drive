import { I0, I1, J0, J1 } from "../core/extent";

const TILES = (I1 - I0) * (J1 - J0);
/**
 * Vertices in one buffer of houses.ts: next to the camera, then levels 1 to 3; walls, glass and panes. A new buffer would hold up the picture, so these are all there are, with
 * room for the fullest parts of the city; if one is full nevertheless, the houses farthest away go back to a plainer form. The last one has to hold the whole city: what
 * finds no room there cannot be seen from afar. dev/room.ts says how full they get; run it whenever there are new tiles, and keep the last one below 80 %.
 */
export const ROOM = [[1700e3, 160e3, 24e3], [1900e3, 340e3], [1300e3, 320e3], [4100 * TILES, 2150 * TILES]];
/** Indices for each vertex. Next to the camera the walls list the triangles of the sun's maps a second time, see sink.ts. */
export const PER = [2.3, 1.95, 1.6, 1.6];
/**
 * Indices in one list. Whenever something is added to a list, all of it goes to the card once more (houses.ts), but each costs a call in every pass that sees anything of it: so they are small where much
 * comes and goes. At level 1 the walls of a tile have to fit into one, up to 300 000.
 */
export const LIST = [[1 << 18, 1 << 16, 1 << 16], [1 << 19, 1 << 18], [1 << 18, 1 << 18], [1 << 19, 1 << 19]];
