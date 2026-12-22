/**
 * Texture layers shared by the generator and the material, in the order of the texture arrays.
 * size: metres covered by one tile (0 = atlas, uv given in 0..1). gain: the albedo factor for a white tint.
 * Layers are written by blender/facades/build_textures.py.
 */
export const LAYERS = [
  { name: "lap", size: 1.6, gain: 2 },
  { name: "drop", size: 1.6, gain: 2 },
  { name: "stucco", size: 2.2, gain: 2 },
  { name: "trim", size: 1.1, gain: 2 },
  { name: "brickred", size: 1.62, gain: 1 },
  { name: "brickdark", size: 1.12, gain: 1 },
  { name: "brickbuff", size: 2.1, gain: 1 },
  { name: "brickpaint", size: 1.12, gain: 2 },
  { name: "ashlar", size: 2.4, gain: 2 },
  { name: "granite", size: 2.4, gain: 2 },
  { name: "concrete", size: 2.6, gain: 2 },
  { name: "boardform", size: 2.4, gain: 2 },
  { name: "fish", size: 1.2, gain: 2 },
  { name: "shake", size: 1.4, gain: 2 },
  { name: "slat", size: 1.4, gain: 1 },
  { name: "corr", size: 1.216, gain: 2 },
  { name: "tar", size: 2.2, gain: 2 },
  { name: "membrane", size: 4, gain: 2 },
  { name: "asphshingle", size: 2.4, gain: 2 },
  { name: "clay", size: 2.6, gain: 1 },
  { name: "doors", size: 0, gain: 2 },
  { name: "garage", size: 0, gain: 2 },
  { name: "ornament", size: 0, gain: 2 },
  // the names on the sign boards, 32 each: grey, as one block of a packed texture can't hold three pictures that have nothing to do with each other
  { name: "names0", size: 0, gain: 1 },
  { name: "names1", size: 0, gain: 1 },
  { name: "names2", size: 0, gain: 1 },
] as const;

export type LayerName = (typeof LAYERS)[number]["name"];
export const L = Object.fromEntries(LAYERS.map((l, i) => [l.name, i])) as Record<LayerName, number>;

/** Homes (each with five groups of light: day, ceiling, lamps, television, hall), 8 other rooms (day, ceiling), 4 sheets of things for the sill, 16 more shops, 3 halls. */
export const HOME_ROOMS = 12;
export const SILL_LAYER = HOME_ROOMS * 5 + 8 * 2;
export const MORE_SHOPS = SILL_LAYER + 4;
export const MORE_ROOMS = MORE_SHOPS + 8 * 2;
export const HALL_ROOMS = MORE_ROOMS + 8 * 2;
export const ROOMS = HALL_ROOMS + 3 * 2;
/**
 * Shops that one looks into from close by have their furniture as geometry (furniture.ts), and the bare room behind it from textures of their own, for each of the 19 and of the halls: its light, and
 * in another one (far.ts) how far what is on its walls stands before them (`roomFar`, window.ts).
 */
export const DEEP_ROOMS = 22;
/**
 * The halls behind the doors of big houses are drawn like shops: these are the three light bytes that no shop has. Old hotels and offices (marble, brass, red chairs), new offices
 * (a counter, gates, lines of light), flats (a wall of boards, a bench, a rack for parcels). They are the last three deep rooms and the last three pictures.
 */
export const HALL = 253;
/** What is behind each of the 96 names on the sign boards (SIGNS in blender/facades/build_textures.py): how many of them have which room, 0 shelves, 1 clothes, 2 cafe, 3 restaurant, 4 laundromat, 5 barber, 6 gallery, 7 corner store, 8 bar, 9 records and books, 10 empty. */
export const SHOP_ROOMS: readonly number[] = [16, 10, 12, 20, 5, 7, 9, 9, 5, 2, 1].flatMap((n, kind) => Array<number>(n).fill(kind));
export const SHOP_KINDS = 11;
/**
 * Some kinds have more than one room. Which one a shop has is told by the rest of its light byte (kind * 23 + 0..22): below 8 the usual one, 8 to 12, 13 to 17 and 18 to 22 the next
 * ones. Here for each kind which of the rooms after the first eight (0 flowers, 1 ceramics and lamps, 2 optician, 3 diner, 4 noodle bar, 5 apothecary, 6 bakery, 7 wine and spirits)
 * those are, and which look a name has, from the first name of its kind on, so that name and room agree.
 */
export const LOOKS: Readonly<Record<number, readonly number[]>> = { 0: [5, 1], 2: [6], 3: [3, 4], 6: [0, 1, 2], 7: [7] };
export const LOOK_OF: Readonly<Record<number, string>> = { 0: "0110221012010000", 2: "010101100101", 3: "10222220110201020100", 6: "013020012", 7: "100100010" };

/** Sash types: panes across and down in the upper and lower part, height of the split, frame width in metres, depth step. */
export const SASH = {
  fixed: 0, hung: 1, hung2: 2, hungMulti: 3, casement: 4, slider: 5, industrial: 6, curtain: 7, shop: 8, chicago: 9, picture: 10, french: 11, lancet: 12, punched: 13, transom: 14, louvre: 15,
} as const;
/** [cols top, rows top, cols bottom, rows bottom, split 0..1, frame width, muntin width, setback of the lower sash] */
export const SASH_TABLE: readonly (readonly number[])[] = [
  [1, 1, 1, 1, 0, 0.045, 0.02, 0], // fixed
  [1, 1, 1, 1, 0.5, 0.055, 0.02, 0.035], // hung
  [2, 1, 2, 1, 0.5, 0.055, 0.022, 0.035], // hung2
  [3, 2, 1, 1, 0.55, 0.055, 0.018, 0.035], // hungMulti
  [2, 1, 2, 1, 0.72, 0.055, 0.05, 0], // casement with transom
  [1, 1, 2, 1, 1, 0.04, 0.045, 0], // slider
  [4, 2, 4, 2, 0.5, 0.045, 0.022, 0], // industrial
  [1, 1, 1, 1, 0, 0.03, 0.03, 0], // curtain
  [3, 1, 1, 1, 0.76, 0.06, 0.04, 0], // shop
  [3, 1, 3, 1, 0.7, 0.06, 0.06, 0], // chicago
  [3, 1, 3, 1, 1, 0.05, 0.05, 0], // picture
  [2, 1, 2, 3, 0.8, 0.06, 0.03, 0], // french
  [2, 5, 2, 5, 0.5, 0.05, 0.02, 0], // lancet
  [1, 1, 2, 1, 1, 0.05, 0.05, 0], // punched office pair
  [1, 1, 1, 1, 0.75, 0.05, 0.05, 0], // transom
  [1, 6, 1, 6, 0.5, 0.05, 0.05, 0], // louvre
];
/** Who is behind the glass: decides rooms, curtains and when the light is on. */
export const USE = { home: 0, office: 1, shop: 2, lobby: 3, service: 4, spandrel: 5, church: 6, hotel: 7, spill: 8 } as const;
/** Set on top of the sash type when the head of the opening is a semicircle. */
export const ARCHED = 16;
/** Set when the sashes are geometry (relief.ts): the shader draws only the pane and what is behind it. */
export const BARE = 64;
/** Not a texture: bare metal in the given colour, `wear` is its roughness. */
export const METAL = 100;
/** Not a texture either: something in a shop. Colour, and how much light of the day and of the lamps it has, in the bytes of height and wear. */
export const FURNITURE = 101;
/** Set when what stands in the shop behind this pane is geometry. */
export const FURNISHED = 128;
/**
 * What makes the board over a shop shine. Letters, boards and lenses say it in the byte where walls have their height above the ground:
 * this times 32, a colour (TONES, shader.ts) times 4, and two bits for the hour when it goes out. `band`: the lit band round the roof of a filling station, a box without
 * letters that burns all night; with 1 in the hour bits its ceiling, which shines much less.
 */
export const BOARD = { plain: 0, lamps: 1, box: 2, letters: 3, halo: 4, neon: 5, lens: 6, band: 7 } as const;
/** Light that shops throw on what is around them (Sink.spill): on the ground before them, evenly on what is right beside the glass, around a board; and what the windows of flats throw on their reveals and sills. */
export const SPILL = { ground: 0, near: 1, board: 2, home: 3 } as const;
/** Sash paint, index stored with the trim colour. */
export const SASH_COLORS: readonly (readonly [number, number, number])[] = [
  [236, 233, 224], [214, 206, 188], [40, 42, 44], [86, 60, 42], [58, 74, 66], [150, 152, 152], [96, 78, 56], [120, 40, 34], [34, 48, 66], [180, 160, 116],
];
