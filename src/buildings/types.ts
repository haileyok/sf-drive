/** Building description as written by the BUILDINGS pipeline (docs/ARCHITECTURE.md). Tile-local x/z, absolute y. */
export interface Edge {
  k: "street" | "side" | "party" | "rear";
  /** Height of the pavement or yard, as drawn, in front of the middle of the wall and at both ends. Missing where the wall stands on something else. */
  w?: number;
  wa?: number;
  wb?: number;
  /** The same between the ends where it is not straight: u, y, u, y, ... with u in metres from the start of the edge. */
  gp?: number[];
  /** Distance to the curb. */
  d?: number;
  /** Has a shop on the ground floor. */
  shop?: number;
  /** Hidden below this elevation by a neighbour or a lower part of the same building. */
  lo?: number;
}

export interface Roof {
  type: "flat" | "gable" | "hip" | "shed" | "dome" | "pyramid";
  /** Absolute elevation of the highest line or point. */
  ridge?: number;
  /** Heading of the ridge, radians from +z. */
  axis?: number;
  parapet?: number;
}

export interface Part {
  ring: number[];
  holes?: number[][];
  y0: number;
  y1: number;
  edges: Edge[];
  holeEdges?: Edge[][];
  roof?: Roof;
}

export type Style =
  | "victorian" | "edwardian" | "marina" | "midcentury" | "modern_res" | "apartment_old" | "commercial_old" | "warehouse"
  | "storefront" | "office_mid" | "tower_glass" | "tower_stone" | "civic" | "church" | "shed" | "pavilion";

export interface Building {
  id?: string;
  use: string;
  style: Style;
  year: number;
  stories: number;
  units: number;
  seed: number;
  /** which draw from the paint schemes this house got, so that it differs from its neighbours; set by `paintStreet` (palette.ts) */
  alt?: number;
  name?: string;
  base: number;
  parts: Part[];
  color?: number[];
  roofColor?: number[];
  /** Flights of steps in front of doors, solved on the drawn ground: x, z on the wall, reach, level of the foot, lowest point of the sides, porch. */
  steps?: number[][];
  /** Garage doors to leave out, because no drive could reach them: x, z on the wall. */
  shut?: number[][];
  /** Real trees, meters, sign posts, lamps, poles and hydrants of the street in front of it, that no garage drive may run through: x, z, how far from the middle it is in the way (pipeline/buildings_drives.py). */
  keep?: number[][];
  /** 0: no fire escape, its lowest deck would hang over a public flight of steps or too low over the ground (pipeline/buildings_escapes.py). */
  escape?: 0;
  /** A large house comes in slabs (index.ts `pieces`): a direction dx, dy, dz, then where (x, y, z)·d is cut, ascending (dev/slabs.ts, pipeline/buildings_slabs.py). */
  slabs?: number[];
  /** A roof on posts over a filling station: which of the three companies (items: gas_pump, price_sign) it is, for the band round its edge (pipeline/buildings_roofs.py). */
  fuel?: number;
  /** Boards or shingles outside, whatever the style says (houseboats). */
  wood?: 1;
  /** What its shops are called where chance gave neighbours the same trade: key of the shop, number of the name, ... (dev/shops.ts). */
  signs?: number[];
  landmark?: string;
  /**
   * The part of town it stands in, where that changes how it looks (set by the exporter from the streets round it): Chinatown, Jackson Square's old brick, the edge of the
   * Financial District, the foot of Telegraph Hill, North Beach, the clubs of Broadway; and further out the Mission, the Castro and Noe Valley, Hayes Valley, South of
   * Market, the Marina and Cow Hollow, the edge of the Richmond.
   */
  district?: District;
}

export type District = "chinatown" | "jackson" | "fidi" | "hill" | "northbeach" | "strip" | "mission" | "castro" | "hayes" | "soma" | "marina" | "richmond";

export interface TileJson {
  buildings: Building[];
}

/** 0 up to a hundred metres or so, 3 beyond a kilometre */
export type Lod = 0 | 1 | 2 | 3;

/** Numbers per building in the table of `buildTile`. */
export const ROW = 13;
/** Numbers per block of neighbouring houses: box, the first of its rows and how many, HOUSES at the most. */
export const BLOCK = 8, HOUSES = 8;
