/**
 * Invented names for the shops of the parts of town outside Columbus (engine/export/houses.ts, signs): each in the trade of its sheet name (SIGN_NAMES' place, which ITEMS
 * fills its window by, stays), in the manner of its part of town: Spanish along Mission Street and 24th, playful in the Castro, spare and crafted in Hayes Valley, works and
 * workshops South of Market, nautical in the Marina, Chinese and Russian in the Richmond. Every name is made up here from words; none is a firm's. The words were held
 * against the firms of San Francisco and the country that one knows of, and what was or is one taken out; what the words could still make of one is in DENY.
 *
 * No two alike within 300 m: names are shared out over a grid of 128 m cells in 4 x 4 colours (a name only where its colour is, so the same name stands 384 m apart at the
 * least), and within one run a list of those already put up turns away a name that stands within 300 m (namesNear).
 */

/** For each of the 96 sheet names: its trade in English, in Spanish (no accents: the fonts have plain letters), and the group of trades it is in. */
export const TRADES: [string, string, number][] = [
  ["HARDWARE", "FERRETERIA", 0], ["HERBS", "HIERBERIA", 0], ["NOTIONS", "MERCERIA", 0], ["PAINT", "PINTURAS", 0], ["LIGHTING", "LAMPARAS", 0], ["KITCHENWARE", "COCINA", 0],
  ["STATIONERY", "PAPELERIA", 0], ["TOYS", "JUGUETES", 0], ["VITAMINS", "NUTRICION", 0], ["HOUSEWARES", "HOGAR", 0], ["DRY GOODS", "NOVEDADES", 0], ["PHARMACY", "FARMACIA", 0],
  ["VARIETY", "VARIEDADES", 0], ["LOCKSMITH", "CERRAJERIA", 0], ["PET SUPPLY", "MASCOTAS", 0], ["SHELVING", "MUEBLES", 0],
  ["BOUTIQUE", "BOUTIQUE", 1], ["FABRICS", "TELAS", 1], ["SHOES", "ZAPATERIA", 1], ["HATS", "SOMBREROS", 1], ["HOSIERY", "CALCETERIA", 1], ["BRIDAL", "NOVIAS", 1],
  ["THRIFT", "SEGUNDA MANO", 1], ["VINTAGE", "ROPA USADA", 1], ["TAILOR", "SASTRERIA", 1], ["CLEANERS", "TINTORERIA", 1],
  ["COFFEE", "CAFE", 2], ["BAKERY", "PANADERIA", 2], ["COFFEE", "CAFE", 2], ["BREAD", "PANADERIA", 2], ["TEA", "TE Y CAFE", 2], ["GELATO", "PALETERIA", 2], ["DONUTS", "DONAS", 2],
  ["JUICE", "JUGOS", 2], ["BOBA", "BOBA", 2], ["CREPES", "CREPAS", 2], ["TEA ROOM", "SALON DE TE", 2], ["PIES", "PASTELERIA", 2],
  ["TAQUERIA", "TAQUERIA", 3], ["PIZZA", "PIZZERIA", 3], ["PHO", "PHO", 3], ["KITCHEN", "COCINA", 3], ["SUSHI", "SUSHI", 3], ["THAI", "THAI", 3], ["NOODLES", "FIDEOS", 3],
  ["SEAFOOD", "MARISCOS", 3], ["BURGERS", "HAMBURGUESAS", 3], ["COMEDOR", "COMEDOR", 3], ["GRILL", "ASADOR", 3], ["RAMEN", "RAMEN", 3], ["BISTRO", "BISTRO", 3],
  ["DINER", "LONCHERIA", 3], ["KABOB", "KABOB", 3], ["DUMPLINGS", "DUMPLINGS", 3], ["TRATTORIA", "TRATTORIA", 3], ["BBQ", "BARBACOA", 3], ["CURRY", "CURRY", 3],
  ["OYSTERS", "MARISCOS", 3],
  ["LAUNDROMAT", "LAVANDERIA", 4], ["WASH & FOLD", "LAVANDERIA", 4], ["LAUNDRY", "LAVANDERIA", 4], ["COIN LAUNDRY", "LAVAMATICO", 4], ["LAUNDROMAT", "LAVANDERIA", 4],
  ["BARBER", "PELUQUERIA", 5], ["NAILS", "UNAS", 5], ["SALON", "SALON DE BELLEZA", 5], ["BARBERS", "BARBERIA", 5], ["HAIR", "ESTETICA", 5], ["TATTOO", "TATUAJES", 5],
  ["LASH & BROW", "ESTETICA", 5],
  ["GALLERY", "GALERIA", 6], ["FLOWERS", "FLORERIA", 6], ["OPTICAL", "OPTICA", 6], ["FRAMES", "MARCOS", 6], ["CERAMICS", "CERAMICA", 6], ["GALLERY", "GALERIA", 6],
  ["PRINTS", "IMPRENTA", 6], ["PLANTS", "PLANTAS", 6], ["LIGHTING", "LAMPARAS", 6],
  ["LIQUORS", "LICORES", 7], ["MARKET", "MERCADO", 7], ["PRODUCE", "FRUTERIA", 7], ["LIQUOR & DELI", "LICORES Y DELI", 7], ["GROCERY", "ABARROTES", 7], ["MARKET", "MINI MERCADO", 7],
  ["MERCADO", "MERCADO", 7], ["TOBACCO & NEWS", "TABAQUERIA", 7], ["PRODUCE", "FRUTERIA", 7],
  ["WINE BAR", "VINOS", 8], ["TAVERN", "CANTINA", 8], ["BAR", "BAR", 8], ["COCKTAILS", "COCTELES", 8], ["LOUNGE", "CANTINA", 8],
  ["BOOKS", "LIBRERIA", 9], ["USED BOOKS", "LIBROS", 9],
  ["FOR LEASE", "SE RENTA", 10],
];

/** Words for names, by part of town. */
const MISSION_ES = ["LA ESPIGUITA", "EL COLIBRI", "DOS LUNAS", "LA CANDELA", "EL CARDON", "LA JACARANDA", "EL ZAFIRO", "LAS GOLONDRINAS", "EL PUENTE ROJO", "CIELITO", "LA MAZORCA",
  "EL CENZONTLE", "LA CHINAMPA", "TRES ROSAS", "EL TULE", "LA CEIBA", "SOL DE MAYO", "LA PITAYA", "EL VOLCAN", "EL MANANTIAL", "LA HUERTA", "LUNA NUEVA", "EL MEZQUITE",
  "LA GARZA", "SAN JACINTO", "LA PALMILLA", "EL GIRASOL", "LA LOMITA", "LOS ALCATRACES", "EL AGAVE", "LA BRISA", "LA TORMENTA", "EL ARCO IRIS", "LA PALOMA AZUL", "OJO DE AGUA",
  "LA NORIA", "EL ZOCALO", "LA AURORA", "EL CANDIL", "MARIPOSA REAL", "LA AMAPOLA", "EL JILGUERO", "LA ESTRELLA DEL SUR", "EL MOLCAJETE", "LA CAZUELA", "EL PORTAL", "VERACRUZANA",
  "LA MIXTECA", "EL SALVADORENO", "LA IZALQUENA", "EL QUETZAL", "LA ANTIGUA", "PUERTO ESCONDIDO", "LA LAGUNA", "EL TRIUNFO", "DONA LUPE", "DON CHUY", "TIA MECHE"];
const MISSION_EN = ["SIXTEEN TONS", "LUCKY ANVIL", "THE THIRD EYE", "PAPER CRANE", "VELVET FOX", "WILD CARD", "NIGHT OWL", "LOW BROW", "GOLDEN HOUR", "SECOND STORY", "THE ODD PEACH",
  "SILVER SPOON", "RED DOOR", "COPPER KETTLE", "INKY THUMB", "BRASS MONKEY", "BLUE MAGUEY", "SLOW BURN", "SUGAR SKULL", "CACTUS FLOWER", "FERAL", "NEON MOTH", "SALT CELLAR"];
const CASTRO = ["VIOLET DUSK", "SILVER FOX", "QUEEN ANNE", "GILDED LILY", "MARQUEE", "PRISM", "LILAC & LACE", "BIG SKY", "BOLD ROOSTER", "SEQUIN", "GLITTER BOX", "OPAL",
  "RAINBOW THREAD", "PINK FLAMINGO", "THE LAVENDER LAMP", "STARDUST", "CABARET", "LOVEBIRD", "HEARTTHROB", "VELVET ROPE", "FOXGLOVE", "PEACOCK", "TINSEL", "LUCKY BUTTON",
  "HIGH HEEL", "MAGPIE", "COCKATOO", "MERMAID", "DIVINE", "FABULOUS"];
const HAYES = ["FIELD & FENNEL", "NORTH LIGHT", "GREY HERON", "MERIDIAN", "KESTREL", "OAK & ASH", "LINEN ROOM", "TALL GRASS", "SLATE", "BRASS TACK", "LOW SUN", "FOG LINE",
  "FOLD", "WOVEN", "HAND & EYE", "PLAIN SPOKEN", "STILL LIFE", "BIRCH", "WREN", "THE GOOD FORM", "QUARRY", "PLUMB LINE", "PALE ALE", "FLINT", "CHALK & SLATE", "WHITE OAK",
  "MOSS", "STEAM", "COMMON THREAD", "SPOKESHAVE"];
const SOMA = ["IRONWORKS", "FOUNDRY", "BOLT & RIVET", "STEAM PLANT", "TIN SHED", "SPROCKET", "LOADING DOCK", "FREIGHT", "GANTRY", "RAIL YARD", "CINDER", "WAREHOUSE NINE",
  "MACHINE ROOM", "BOILER HOUSE", "ANVIL", "FORKLIFT", "PALLET", "CRANE", "SHIFT", "GIRDER", "TURBINE", "BLUEPRINT", "SIGNAL", "SPARK", "TORQUE", "GEARBOX", "SMELTER",
  "DRY DOCK", "FLYWHEEL", "VOLT"];
const MARINA = ["HARBOR LIGHT", "SALT & SAIL", "WINDJAMMER", "SEA GLASS", "MOORING", "FOGHORN", "GULL & ANCHOR", "BRIGANTINE", "CORAL", "MARINER", "TIDEPOOL", "BLUE PENNANT",
  "SPINNAKER", "SEXTANT", "LIGHTHOUSE", "SEA LION", "SAND DOLLAR", "BOWLINE", "KEEL", "ROPE & PULLEY", "PELICAN", "SAILCLOTH", "STARBOARD", "SEABREEZE", "SHORELINE",
  "BREAKWATER", "PIER SIX", "DECKHAND", "HALYARD", "WHITECAP"];
const RICHMOND = ["GOLDEN LOTUS", "JADE MOON", "LUCKY CLOUD", "TWIN CRANE", "TROIKA", "MATRYOSHKA", "BELKA", "ZOLOTO", "WHITE BIRCH", "NEW HARBOR", "EAST WIND", "RED LANTERN",
  "PEONY", "BAMBOO GROVE", "SILVER CARP", "PLUM BLOSSOM", "SUNRISE", "FIRST SNOW", "AMBER", "KALINKA", "VOLGA", "DOUBLE HAPPINESS", "GOLDEN BELL", "HAPPY FAMILY", "GREEN WILLOW",
  "BIRCH & BREAD", "NEVSKY", "TEN THOUSAND", "SEA PEARL", "MOON GATE"];
const ANYWHERE = ["BLUE DOOR", "CORNERSTONE", "KIND NEIGHBOR", "UPHILL", "SUNNYSIDE", "TWO BIRDS", "FOGGY DAY", "OLD OAK", "BELL & WHISTLE", "LITTLE BEAR", "STEEP STREET",
  "CABLE CAR", "WILD ROSE", "HONEYBEE", "NORTHWIND", "PARLOR", "QUINCE TREE", "LANTERN", "TOP HAT", "SWALLOWTAIL", "THE BRAMBLE", "GREENWOOD", "CROWN & ANCHOR", "SILVER BELL",
  "MOONSTONE", "THE WATCHTOWER", "BAY LEAF", "FORTY STEPS", "PINECONE", "BLUEBIRD"];
/** First names and surnames for "X's" shops (made up as pairs, none a real firm). */
const OWNERS = ["ROSA", "TONY", "LUPE", "SAL", "MAE", "HANK", "IRMA", "GIL", "NELL", "OSCAR", "DOT", "VIC", "LIN", "MEI", "KWAN", "PAVEL", "OLGA", "IVAN", "RUTH", "ABE",
  "CHUY", "NENA", "PACO", "TERE", "BEA", "FRANK", "JUNE", "ARLO", "ED", "PEG"];

/** Words for "the X Y" names anywhere. */
const ADJ = ["GOLDEN", "SILVER", "LITTLE", "BIG", "OLD", "NEW", "BLUE", "RED", "GREEN", "LUCKY", "HAPPY", "QUIET", "SUNNY", "FOGGY", "WILD", "HONEST", "NIMBLE", "CROOKED", "HUMBLE", "BRIGHT",
  "WANDERING", "SLEEPY", "BRAVE", "HIDDEN", "NORTHERN", "COPPER", "VELVET", "SALTY", "STEADY", "MERRY"];
const NOUN = ["SPOON", "LANTERN", "KEY", "SPARROW", "ANCHOR", "TROLLEY", "CLOVER", "PEAR", "ACORN", "FEATHER", "COMPASS", "LADDER", "BELL", "THIMBLE", "KITE", "BRIDGE", "HARBOR",
  "GARDEN", "CORNER", "WINDOW", "FOX", "OWL", "HERON", "OTTER", "RABBIT", "TEAPOT", "BICYCLE", "BUTTON", "CANDLE", "COMET"];
const LISTS: Record<string, string[]> = { castro: CASTRO, hayes: HAYES, soma: SOMA, marina: MARINA, richmond: RICHMOND };

/**
 * Names that are or were real firms (in San Francisco or across the country), and words that would make one with a trade after them: no printed name may hold one.
 * Every list of names in houses.ts goes through `denied` too.
 */
export const DENY = ["GOLDEN GATE", "MERCHANTS", "MONTGOMERY", "PACIFIC", "EMBARCADERO", "SANSOME", "BAYSIDE CAPITAL", "WELLS", "FARGO", "SCHWAB", "TRANSAMERICA", "BANK OF", "CROCKER",
  "HIBERNIA", "GHIRARDELLI", "LEVI", "FOLGER", "HILLS BROS", "BLUE BOTTLE", "RITUAL", "PHILZ", "TARTINE", "BI-RITE", "BI RITE", "GUS'S", "TONY'S PIZZA", "GOLDEN SPOON", "LITTLE OWL",
  "BLUE FOX", "GOLDEN DRAGON", "NEW ASIA", "WING LEE", "GOOD LUCK DIM SUM", "HONG KONG BANK", "GOOD NEIGHBOR PHARMACY", "ORCHARD SUPPLY", "ORCHARD HARDWARE", "LA CUMBRE",
  "LA OAXAQUENA", "PAPER TIGER", "LUCKY HORSESHOE", "DOG EARED", "VIOLET HOUR", "LUCKY PENNY", "THE LOOKOUT", "TRESTLE", "DYNAMO DONUT", "SEVEN HILLS", "THE IVY",
  "STARLITE", "SAPPHIRE", "CONDOR", "HUNGRY I", "VESUVIO", "TOSCA", "CAFFE TRIESTE", "CAFFE ROMA", "CAFFE GRECO", "LIGURIA", "MOLINARI", "COMPASS ROSE", "TIDEWATER",
  "CABLE CAR CLOTHIERS", "SMITTEN", "ZUNI", "SWAN OYSTER", "SAM WO", "HANG AH", "GOLDEN GATE BAKERY", "LA TAQUERIA", "EL FAROLITO",
  "LA PALMA", "DOLORES PARK CAFE", "ATLAS CAFE", "HOLLOW CAFE", "SALT & STONE", "OSTERIA DEL FORNO", "DA FLORA", "TRATTORIA CONTADINA", "PINOCCHIO"];
/** Does name s hold a real firm's name (DENY)? */
export const denied = (s: string) => { const u = ` ${s.toUpperCase().replace(/[^A-Z0-9&' -]/g, " ").replace(/\s+/g, " ")} `; return DENY.some((d) => u.includes(` ${d} `)); };

export const fh = (x: number) => { const s = Math.sin(x * 12.9898 + 78.233) * 43758.5453; return s - Math.floor(s); };
const hashStr = (s: string) => { let h = 2166136261; for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619) >>> 0; return h; };

/** A name for sheet name `idx` in part of town d, the k-th way it can be made (k from 0; a seed picks the words). */
export function nameFor(idx: number, d: string | undefined, seed: number, k: number): string {
  const [en, es, grp] = TRADES[idx] ?? TRADES[0];
  if (grp === 10) return k % 2 ? "FOR RENT" : "FOR LEASE";
  const q = (j: number) => fh(seed * 1.913 + j * 7.37 + k * 3.11), pick = <T,>(a: T[], j: number) => a[Math.floor(q(j) * a.length)];
  if (d === "mission") {
    const f = q(1);
    if (f < 0.42) return `${es} ${pick(MISSION_ES, 2)}`;
    if (f < 0.62) return `${pick(MISSION_ES, 2)}`;
    if (f < 0.72) return `${pick(MISSION_ES, 2)} ${es}`;
    return `${pick(MISSION_EN, 4)} ${en}`;
  }
  const list = LISTS[d ?? ""] ?? ANYWHERE, f = q(1);
  if (f < 0.4) return `${pick(list, 2)} ${en}`;
  if (f < 0.5) return pick(list, 2);
  if (f < 0.66) return `THE ${pick(ADJ, 6)} ${pick(NOUN, 7)}${q(8) < 0.5 ? " " + en : ""}`;
  if (f < 0.78) return `${pick(OWNERS, 3)}'S ${en}`;
  if (f < 0.86) { const i = Math.floor(q(3) * OWNERS.length); return `${OWNERS[i]} & ${OWNERS[(i + 1 + Math.floor(q(9) * (OWNERS.length - 1))) % OWNERS.length]}`; }
  return `${en} ${pick(SUFFIX[grp], 5)}`;
}
/** What may follow a trade in a name, by group of trades. */
const SUFFIX = [["SUPPLY", "& CO.", "SHOP", "EMPORIUM"], ["& CO.", "SHOP", "ROOM", "STUDIO"], ["HOUSE", "& CO.", "COMPANY", "SHOP"], ["HOUSE", "KITCHEN", "PLACE", "& CO."],
  ["CENTER", "PLUS", "EXPRESS", "& CO."], ["STUDIO", "PARLOR", "LOUNGE", "& CO."], ["STUDIO", "& CO.", "WORKS", "HOUSE"], ["& CO.", "EXPRESS", "PLUS", "STOP"],
  ["ROOM", "HALL", "CLUB", "HOUSE"], ["& CO.", "EXCHANGE", "ROOM", "HOUSE"]];

/** Which of 16 colours the 128 m cell of (world x, z) is; and a name's own. */
const cellColour = (x: number, z: number) => (((Math.floor(x / 128) % 4) + 4) % 4) * 4 + (((Math.floor(z / 128) % 4) + 4) % 4);
const nameColour = (s: string) => hashStr(s) % 16;

/** The names put up in this run, for which sheet name, where (world x, z). */
const putUp: { s: string; idx: number; x: number; z: number }[] = [];
export const nameStats = { asked: 0, own: 0, tries: 0, gaveUp: 0, denied: 0 };
/**
 * A name for a shop of sheet name idx at world (x, z) in part of town d: the first of the ways nameFor makes it whose colour is the cell's and that no shop within 300 m
 * has; null when 400 tries find none (the sheet's own name then).
 */
export function namesNear(idx: number, d: string | undefined, seed: number, x: number, z: number): string | null {
  nameStats.asked++;
  const c = cellColour(x, z);
  for (let k = 0; k < 400; k++) {
    const s = nameFor(idx, d, seed, k);
    nameStats.tries++;
    if (denied(s)) { nameStats.denied++; continue; }
    if (nameColour(s) !== c && TRADES[idx]?.[2] !== 10) continue;
    if (TRADES[idx]?.[2] !== 10 && putUp.some((p) => p.s === s && Math.hypot(p.x - x, p.z - z) < 300)) continue;
    putUp.push({ s, idx, x, z });
    nameStats.own++;
    return s;
  }
  nameStats.gaveUp++;
  return null;
}
/**
 * The name of the shop of sheet name idx at world (x, z), the same for each of its signs (board, blade, window, the tiles of its door): the one given within 15 m for that
 * sheet name, else a new one (namesNear), else null (the sheet's own).
 */
export function shopTitle(idx: number, d: string | undefined, seed: number, x: number, z: number): string | null {
  let best: string | null = null, bd = 15;
  for (const p of putUp) { if (p.idx !== idx) continue; const e = Math.hypot(p.x - x, p.z - z); if (e < bd) { bd = e; best = p.s; } }
  return best ?? namesNear(idx, d, seed, x, z);
}
