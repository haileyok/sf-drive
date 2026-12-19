/** Building description as written by the BUILDINGS pipeline (docs/ARCHITECTURE.md). Tile-local x/z, absolute y. */
export interface Edge {
  k: "street" | "side" | "party" | "rear";
  /** Ground height in front of the middle of the wall, and at both ends. Missing where the wall stands on something else. */
  w?: number;
  wa?: number;
  wb?: number;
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
  | "storefront" | "office_mid" | "tower_glass" | "tower_stone" | "civic" | "church" | "shed";

export interface Building {
  id?: string;
  use: string;
  style: Style;
  year: number;
  stories: number;
  units: number;
  seed: number;
  name?: string;
  base: number;
  parts: Part[];
  color?: number[];
  roofColor?: number[];
  landmark?: string;
}

export interface TileJson {
  buildings: Building[];
}

export type Lod = 0 | 1 | 2;
