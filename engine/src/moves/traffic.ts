/**
 * Part traffic (engine/export/traffic.mjs): the cars, buses, streetcars and cable cars over the whole map, and the lit lenses of the signals near the eye.
 * The rules are the game's (src/world/traffic/sim.ts, signals.ts): lanes, gaps, signals with right on red, stop signs, who yields to whom, never into a full junction,
 * buses that halt at their stops; they stop for the coupe, for her and for the crowd's people on the road (road.ts). Where a street bends so tightly that cars
 * meeting there would touch (Beaver Street's hairpin: a lane's `narrow`), they go through one way at a time, whoever waited longest first; one that would
 * have to stop in the junction before such a bend waits at its stop line.
 *
 * The lanes come by tile (moves_traffic.<i>_<j>.json, beside moves_traffic.json): those within 600 m of the eye are loaded, a few paths a frame, those beyond
 * 800 m forgotten once no car uses them. A turn into a lane of a tile that isn't here yet is not taken. Cars live within 350 m of the eye, 90 at most: they
 * come where nobody sees them (beyond 250 m, or out of the view: road.view) and go the same way (never in view nearer than 250 m), except at the first
 * pictures and after a jump of the eye, when they come anywhere over some twenty frames: those out of sight at once, those in sight after a few seconds of
 * driving, the farthest first, and nearer than 60 m only those that then stand in a queue (fill). Transit vehicles keep to the turns of their
 * line (moves_traffic.json routes, from Muni's routes): buses, the F line's streetcars on Market and the Embarcadero, cable cars on California, Powell,
 * Hyde and Mason.
 *
 * Freeways and their ramps (lanes marked `fast`) are part of it, on their decks: a car goes from one fast lane into the next without waiting for room as on a
 * street (only for one standing at its start), freeways don't cross on one level where the map has them crossing, a ramp that merges yields (`yield`; two that
 * yield to each other: who came first), and behind a freeway's end a car is ready to stop at the line. Where a lane runs into a tunnel or off the map with
 * nothing after it (`portal` 1) a car is gone at its end; where one comes out of one (`portal` 2, `onto` metres from its start) cars may come in sight. A long
 * freeway lane lies in the tile of its end: a turn into it names that tile (`home`), which is asked for while the turn's tile is near.
 *
 * Lanes beside each other the same way (one street's: export/traffic.mjs names them `edge:dir:n`) let a car change over: to pass one that stands or crawls by
 * itself (a van double parked, a bus at its stop, a cable car with room ahead; not a queue before a junction), or, as it comes onto a lane, to get to a turn
 * that only the lane beside it has (LC_TURNS of those that could). Its blinker goes LC_SIGNAL seconds first; it moves over in LC_SECS seconds (LC_MIN to
 * LC_MAX metres) only when the gaps behind and ahead in the other lane are safe for both speeds, never nearer than LC_STOP to the stop line except to turn,
 * and done before it; one that can't get over in time for its turn keeps to its own way. Whoever follows in the old lane keeps behind it until it is out.
 * Delivery vans double park in the kerb lane of such streets downtown, in Chinatown and in the Mission (DPARK_AT): DPARK_MIN to DPARK_MAX seconds in the
 * middle of a block, hazards on, a little over towards the parked cars; some are there already when the eye comes.
 *
 * Time: every car looks around and moves 15 times a second, a quarter of them at a time, so that every frame does about as much; those beyond 125 m half as often (back
 * at the full rate nearer than 115 m), half of them in one step and half in the next. What is drawn lies one step behind (two for those at half the rate) and glides
 * between the poses on either side of that moment: the body, the two front wheels (they steer), the rear wheels as one (rolling). Going from one rate to the other the
 * picture lags less or more by a tenth of the time that passes, so that nobody sees a car stand or jump. The nearest cars within 70 m get a driver from a few places of their own.
 * Instance word of a body: paint 0-23 | dirt 24-27 | braking 28 | left blinker lit 29 | right blinker lit 30 | lamps on 31 (car_paint.wgsl, car_lamp.wgsl); hazards: both blinkers.
 * Lenses: the 128 signal heads nearest the eye within 150 m get a place each, its lit lens as its plan says (the heads of part props are dark where a plan rules them).
 * Where the heads of part props shine by themselves (moves.json without forms: export/signal_lenses.mjs) there are no such places.
 * People on bicycles (data.bikes) ride a sim of their own made by the same program (their lanes: painted ones, else a strip along the right edge between those
 * who drive and those who park; export/traffic_net.mjs riderNetwork), with the same signals and stop signs, under the cars' places. Each sim sees the other's
 * near the eye as it sees the coupe (meet): a car follows a rider in its way, and passes one at the edge of its lane moved over a little to the left (SHY_CAR);
 * a rider follows a car in its way (filters past a queue where there is room to its right) and rides round one that stands (a bus at its stop, a van double
 * parked: SHY_BIKE). They lean into bends; at night a lamp burns in front and a red one behind, steady or flashing. A bicycle (data.bike) is drawn in six
 * places (frame, front wheel, cranks, rear wheel, the two pedals), scaled by its size (SIZES), the cranks turning with the metres ridden; its rider is
 * moves/walkers.ts's, from road.riders, which the riders' sim fills every frame (the bicycle's origin, heading, lean, metres ridden, size). Riders near her
 * or the coupe go into road.cars after the cars, so that she and the coupe run into them as into cars.
 * Sparks: at night a streetcar's shoe flashes blue-white on the wire now and then, mostly where it crosses a junction (the overhead's crossings and switches)
 * and as it pulls away: the mesh data.spark at the body's `pole` for a tenth of a second or so, flickering, with a light of its own (SPARKS places).
 */
import { road, MOST_CARS, MOST_RIDERS } from "../road.ts";   // with its ending, so that node (tools/drive_test.ts) finds it too
import { fetchPacked } from "../packed.ts";
export interface Put { (slot: number, mesh: string, m: ArrayLike<number>, x?: number, tint?: number): void }
export interface Mover {
  slots: number;
  step(time: number, dt: number, eye: [number, number, number], put: Put): void;
  lights?(add: (l: { pos: number[]; dir: number[]; lumens: number; color: number[]; angle: [number, number] }) => void): void;
}
/** The other sim's cars near the eye (the riders for the cars, the cars for the riders), and in which cell of 32 m each lies (as a sim's own: first, after). */
interface Others { n: number; list: Car[]; first: Int16Array; after: Int16Array }
/** What start() gives: a mover, and for tests and for the sim beside it what goes on. */
export interface Traffic extends Mover {
  stats: Record<string, number>;
  look(i: number): Record<string, unknown> | null;
  /** puts its own near the eye (within `r` metres) into `into`, for the other sim to see */
  share(into: Others, r: number): void;
  /** the riders' sim (null: none) */
  riders: Traffic | null;
}

// ---------------------------------------------------------------- moves.json and the tiles' files

interface BodyJ { key: string; kind: string; body: string; wheel: string | null; rear: string | null; whole?: string | null; driver: number[] | null; length: number; width: number; height: number; base: number; front: number; hubs: number[][] | null; radius: number; share: number; kerb?: boolean; vmax?: number; paints?: [number, number][]; /** where the trolley pole's shoe touches the wire (streetcar) */ pole?: number[];
  /** a bicycle: one front wheel (the second of `hubs` is the same), and it leans; its cranks with the chainring (about their axle, the right arm up) and a pedal
   *  (about its spindle), each a mesh of its own */ bike?: boolean; cranks?: string; pedal?: string }
/** a bicycle at size 1 (metres; x right, y up, z ahead, the origin on the ground midway between the axles): the wheels' radius, the axles' z, the crank axle's y and
 *  z, the cranks' length, the pedals' x, metres ridden for a turn of the cranks */
interface BikeJ { wheel_r: number; axles: number[]; bb: number[]; crank: number; pedal_x: number; metres: number }
interface PlanJ { id: string; cycle: number; offset: number; phases: { green: number; yellow: number; allred: number; approaches: string[] }[] }
/** box: metres at its start where turns from elsewhere cross (nobody stands there) */
/** narrow: where a car going the other way would touch it in a bend (export/traffic_net.mjs narrows): [from, to, the other lane, its from, its to, ...], the metres
 *  along each where the middle of a van may be then (NARROW_HALF) */
interface LaneJ { name?: string; street?: string; ctl: string; group: string | null; left: string | null; stop: number; busy: number; turns: number[]; halts: number[] | null; box?: number; narrow?: number[]; portal?: number; onto?: number; fast?: number }
/** conflicts: [turn, metres along that turn past which its car is out of this one's way, ...]; clear: metres after its end until its car is out of the way */
interface TurnJ { from: number; to: number; way: string; skip: number; lead: number[] | null; trail: number[] | null; conflicts: number[]; clear?: number; home?: string }
/** y: the ground every metre along it, [left, middle, right], world y; or yc: the same in cm, each the difference from the one a metre before on its side (export/traffic.mjs) */
interface PathJ { id: number; pts: number[]; speed: number; y?: number[]; yc?: number[]; bends?: number[]; lane?: LaneJ; turn?: TurnJ }
/** a head: its form (node of the library), group, 1 for people on foot, the 12 numbers of its place */
type HeadJ = (string | number)[];
export interface TileJ { tile?: number[]; plans: PlanJ[]; paths: PathJ[]; heads?: HeadJ[] }
interface RouteJ { name: string; kind: string; pairs: number[]; spawn: number[] }
interface Data {
  bodies: BodyJ[]; paints: [number, number][]; clear: number; start: number; cars?: number; night?: number; drivers?: string[];
  /** the mesh of a spark at the shoe of a trolley pole */
  spark?: string;
  /** people on bicycles: the tiles of their lanes (moves_traffic.bikes.<i>_<j>.json), their bodies, how many ride near the eye by day and at night */
  bikes?: { tiles: string[]; bodies: BodyJ[]; cars?: number; night?: number; bike?: BikeJ };
  /** the bicycles' measures (the riders' sim has them from data.bikes) */
  bike?: BikeJ;
  /** form -> the meshes of its lenses lit: red, yellow, green, walk, hand, hand with the count, count */
  forms?: Record<string, (string | null)[]>;
  routes?: RouteJ[];
  /** the tiles that have a file */
  tiles?: string[];
  /** all lanes in this one file (tests: tools/drive_test.ts merges tiles so) */
  plans?: PlanJ[]; paths?: PathJ[]; heads?: HeadJ[];
}
/** Moves.json with the given tiles' files in it, as one (for tests in node, which have no page to load from). */
export function inline(data: unknown, tiles: TileJ[]): unknown {
  const d = data as Data, plans = new Map<string, PlanJ>();
  for (const t of tiles) for (const p of t.plans) plans.set(p.id, p);
  return { ...d, tiles: [], plans: [...plans.values()], paths: tiles.flatMap((t) => t.paths), heads: tiles.flatMap((t) => t.heads ?? []) };
}
/**
 * For tests in node: moves.json with the files of the tiles within `reach` metres of the given places (scene x, z) in it, as one (inline()). `read(key)` gives
 * a tile's file (moves.<i>_<j>.json beside moves.json), or null. Data that has its lanes in it already comes back as it is.
 */
export function inlineNear(data: unknown, read: (key: string) => TileJ | null, places: number[][], reach = 700): unknown {
  const d = data as Data;
  if (d.paths) return d;
  const keys = (d.tiles ?? []).filter((key) => {
    const [i, j] = key.split('_').map(Number);
    return places.some(([x, z]) => Math.hypot(Math.max(0, Math.abs(x - i * 256) - 128), Math.max(0, Math.abs(z - j * 256) - 128)) < reach);
  });
  return inline(d, keys.map(read).filter((t): t is TileJ => !!t));
}

// ---------------------------------------------------------------- the network

/** at, c, left: the light as last worked out, at which time (light()) */
interface Group { plan: PlanJ; phases: number[]; at: number; c: number; left: number }
interface Lane { name: string; street: string; ctl: number; group: Group | null; left: Group | null; stop: number; busy: number; turns: Path[]; halts: number[] | null; box: number; narrow: Nar[] | null;
  /** 1: a car is gone at its end, seen or not (it runs into a tunnel, or all its ways lead off the map); 2: one may come in at its start in sight (out of a
   *  tunnel, or from off the map: `onto` metres from its start, where it comes onto it) */
  portal: number; onto: number;
  /** a freeway's or its ramp's: from one into another a car goes on while the one ahead beyond moves (no queue on the way as at a street's junction) */
  fast: boolean;
  /** the lane beside it on the left and on the right, the same way (of the same street, 2 to 5.5 m away): a car may change over to it */
  lc: Path | null; rc: Path | null }
/** A bend that two lanes of one street going opposite ways share: one way at a time. held: the cars in it (or on their way in) from either side; wait: those
 *  that stand before it; n: the lanes here that have it */
interface Sec { key: string; held: [Car[], Car[]]; wait: [Car[], Car[]]; n: number }
/** a lane's part of a Sec: which side it is, metres along it where the middle of a van touches one coming the other way (a longer body: so much earlier and later) */
interface Nar { sec: Sec; side: number; from: number; to: number }
/** half the length of the van the bends were measured with: a car as long or shorter fits in it */
const NARROW_HALF = 3;
/** to: null while the tile of that lane isn't here; conflicts with, for each, the metres along it past which its car is out of the way (meet); want: the file's
 *  pairs (a conflict of another tile comes in when that one does) */
interface Turn { from: Path; to: Path | null; toId: number; way: number; skip: number; lead: number[] | null; trail: number[] | null; conflicts: Path[]; meet: number[]; want: number[]; clear: number }
interface Path { id: number; pts: Float64Array; cum: Float64Array; len: number; speed: number; lane: Lane | null; turn: Turn | null; bends: number[] | null; y: Float32Array; on: Car[]; held: Car[]; feeds: Path[]; tile: Tile; raw: PathJ | null }
interface Head { form: (string | null)[]; group: Group | null; ped: boolean; m: Float32Array; x: number; z: number; slot: number; d2: number }
interface Tile {
  key: string; i: number; j: number; data: TileJ | null; built: number; paths: Path[]; lanes: Path[];
  /** lanes where cars may come in, by length and how busy; the lanes of transit lines where their vehicles may [lane, route] */
  cum: Float64Array; total: number; transit: [Path, number][]; heads: Head[]; d: number;
}
interface Spot { x: number; z: number; dx: number; dz: number }

/** YIELD: a ramp's lane where it runs into a freeway's lane: it gives way to whoever comes on the freeway, without stopping when nobody does. */
const NONE = 0, STOP = 1, SIGNAL = 2, YIELD = 3;
const STRAIGHT = 0, RIGHT = 1, LEFT = 2, BACK = 3;
const GREEN = 0, YELLOW = 1, RED = 2;
const WAYS: Record<string, number> = { straight: STRAIGHT, right: RIGHT, left: LEFT, back: BACK }, WEIGHT = [4, 1.1, 0.8, 0.5];

/** Point and direction at distance s; before the start and past the end the line goes straight on (network.ts). */
function at(p: Path, s: number, out: Spot): void {
  const c = p.cum, n = c.length;
  let lo = 0, hi = n - 2;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (c[m] <= s) lo = m; else hi = m - 1; }
  const l = c[lo + 1] - c[lo] || 1e-6, t = (s - c[lo]) / l, x = p.pts[lo * 2], z = p.pts[lo * 2 + 1], ex = p.pts[lo * 2 + 2] - x, ez = p.pts[lo * 2 + 3] - z;
  out.x = x + ex * t; out.z = z + ez * t; out.dx = ex / l; out.dz = ez / l;
}
/** The metres along p nearest to (x, z), looking within 25 m of `guess`. */
function nearest(p: Path, x: number, z: number, guess: number): number {
  const c = p.cum, n = c.length;
  let best = guess, bd = 1e18;
  for (let i = 0; i + 1 < n; i++) {
    if (c[i + 1] < guess - 25 || c[i] > guess + 25) continue;
    const ax = p.pts[i * 2], az = p.pts[i * 2 + 1], ex = p.pts[i * 2 + 2] - ax, ez = p.pts[i * 2 + 3] - az, l2 = ex * ex + ez * ez || 1e-9;
    const t = Math.max(0, Math.min(1, ((x - ax) * ex + (z - az) * ez) / l2)), dx = ax + ex * t - x, dz = az + ez * t - z, d = dx * dx + dz * dz;
    if (d < bd) { bd = d; best = c[i] + t * (c[i + 1] - c[i]); }
  }
  return best;
}
/** Metres to the right that a car keeps from its lane `k` metres before or behind a junction. */
function beside(o: number[] | null, k: number): number {
  if (!o || k >= o.length - 1) return 0;
  const i = Math.max(0, Math.floor(k)), t = Math.max(0, k - i);
  return o[i] * (1 - t) + o[i + 1] * t;
}
/** The ground under a path: k = 0 left, 1 middle, 2 right of it (0.78 m), metres along it. */
function yOn(p: Path, s: number, k: number): number {
  const y = p.y, n = y.length / 3 - 1, u = s < 0 ? 0 : s > n ? n : s, i = Math.floor(u), j = i < n ? i + 1 : n, a = y[i * 3 + k];
  return a + (y[j * 3 + k] - a) * (u - i);
}
/** heights from cm steps (PathJ yc) */
function fromCm(c: number[]): Float32Array {
  const y = new Float32Array(c.length);
  let a = 0, b = 0, d = 0;
  for (let i = 0; i + 2 < c.length; i += 3) { a += c[i]; b += c[i + 1]; d += c[i + 2]; y[i] = a / 100; y[i + 1] = b / 100; y[i + 2] = d / 100; }
  return y;
}

// ---------------------------------------------------------------- cars

interface Body { kind: string; mesh: string; wheel: string | null; rear: string | null; whole: string | null; driver: number[] | null; length: number; width: number; mid: number; base: number; share: number; radius: number; transit: boolean; kerb: boolean; vmax: number; hubs: number[][] | null; lamp: number[]; paints: [number, number][] | null; pole: number[] | null; bike: boolean; cranks: string | null; pedal: string | null }
interface Car {
  slot: number; live: boolean; id: number; body: Body; path: Path; s: number; v: number; a: number; length: number; base: number;
  next: Path | null; go: boolean; since: number; stood: number; stuck: number; prev: Path | null; tail: Path[]; tailLeft: number[];
  bold: number; side: number; still: number; x: number; z: number; heading: number; steer: number; hx: number; hz: number; brake: boolean; blink: number;
  halt: number; wait: number; over: number;
  /** its driver's place (-1: none); the frame in which it last went away */
  seat: number; gone: number;
  /** who drives it (a mesh of data.drivers) */
  who: string;
  /** the line it keeps to (lane -> turn), and which (-1: none) */
  route: Map<number, number> | null; line: number;
  /** paint and dirt; the hour after which its lamps burn; when its blinker flashes */
  word: number; dusk: number; beat: number;
  /** the bend it holds or waits for (narLeft < 0: waits, since narSince), its side; holding: how far it drives until it is out of it */
  nar: Sec | null; narSide: number; narLeft: number; narSince: number;
  /** x, y, z, heading, pitch, roll, steer, spin: at the end of its last three steps (pc the last), and their times */
  pa: Float64Array; pb: Float64Array; pc: Float64Array; ta: number; tb: number; tc: number; y: number; pitch: number; roll: number; pv: number;
  /** how far behind its steps it is drawn (seconds); it is far away (steps at half the rate once it lags two steps: slow); its last step left it where it was */
  lag: number; far: boolean; slow: boolean; same: boolean;
  m: Float32Array[]; d2: number;
  /** it stood still over its last step; its matrices hold that place; they were made near (wheels that turn) */
  rest: boolean; drawn: boolean; near: boolean;
  /** not shown yet: one of the first cars (or after a jump) whose group still drives its first seconds */
  hid: boolean;
  /** changing lanes: the side it wants to go to (-1 left, 1 right, its blinker), since when, why (PASS, TURN), to which lane and for which turn of it (TURN);
   *  while it moves over: the lane it comes from, metres along its new lane where it begins (its front axle) and how long it takes, how far to the right the
   *  old lane lies, the old lane's metres minus the new one's */
  lcWant: number; lcAt: number; lcWhy: number; lcTo: Path | null; lcTurn: Path | null; lcFrom: Path | null; lcS0: number; lcLen: number; lcOff: number; lcDs: number;
  /** double parked: seconds it still stands there with its hazards on (0: it drives); where on its lane it means to stop for it (0: nowhere), and how long */
  dpark: number; dparkS: number; dparkFor: number;
  /** its spark (a streetcar's) flashes until then (seconds of the program), turned so about the upright; it is lit in this frame */
  sparkEnd: number; sparkTurn: number; sparkOn: boolean;
  /** moved over to the left to pass somebody of the other sim (metres), and how far it wants to be; seconds it has stood for one of them, which (its number, -1:
   *  none), and until when it no longer waits for them */
  shy: number; shyWant: number; metWait: number; metBy: number; metFree: number;
  /** a bicycle's size (1: BIKE as it is) and the metres it has been ridden (its cranks turn with them); as drawn this frame: its lean to the right, the metres */
  size: number; ridden: number; dLean: number; dRidden: number; dPitch: number;
}

/** It stands so many seconds at a stop, and moves over by so much for it (buses). */
const STAND = 9, OVER = 0.55;
const ACC = 1.7, DEC = 2.3, GAP = 2.1, HEAD = 1.25;
/** Cars live within ALIVE metres of the eye; nearer than SEEN (250 m and what a car moves in a step) one sees them where they are in the view; those that drive off go beyond GONE; seconds a car may stand in a jam nobody sees. */
const ALIVE = 350, SEEN = 256, GONE = 210, NEAR = 130, JAM = 90;
/** Out of the view: the cosine of the angle to where the eye looks below this (and nearer than 12 m behind it nothing is seen either); a car comes no nearer than CLOSE. */
const VIEW = 0.45, CLOSE = 45;
/** Tiles within LOAD metres of the eye are loaded, those beyond FORGET forgotten; numbers built per frame at most; tiles asked for at once. */
const LOAD = 600, FORGET = 800, BUDGET = 6000, ASKING = 3;
/** The eye moving further than this in a frame is a jump: the cars start anew round it (fill). */
const JUMP = 150;
/** Nearer than this (squared metres) wheels turn and steer, each in a place of its own; beyond it a car is one mesh, its wheels in it (body.whole). */
const NEAR_WHEELS = 100 * 100;
/** Places for drivers, and how near a car must be to get one (squared metres). */
const DRIVERS = 24, SEATED = 70 * 70;
/** Places for lit lenses, the heads nearer than so many metres. */
const LENSES = 128, LENS_NEAR = 150;
/** At most so many transit vehicles round the eye. */
const CAP: Record<string, number> = { bus: 5, streetcar: 2, cable: 3 };
/** How often every car looks and moves, seconds. */
const TICK = 1 / 15;
/** Beyond FAR metres (squared) a car steps at half the rate, nearer than NEARER at the full one again; how fast the picture's lag goes from the one to the other (seconds a second). */
const FAR = 125 * 125, NEARER = 115 * 115, CATCH = 0.1;
const CELL = 32, ROW = 64;
/** Springs: how fast the body follows the road and the brakes, at one step. */
const K9 = 1 - Math.exp(-9 * TICK), K22 = 1 - Math.exp(-22 * TICK), K9_2 = 1 - Math.exp(-18 * TICK), K22_2 = 1 - Math.exp(-44 * TICK);
/**
 * Lane changes: metres it takes to move over at speed v (LC_SECS seconds, LC_MIN to LC_MAX metres); seconds its blinker goes before it moves; nearer than
 * LC_STOP to the stop line nobody begins one, except to get to its turn; how much further back it waits behind one that stands while it wants to pass it.
 */
const LC_SECS = 3.5, LC_MIN = 7, LC_MAX = 45, LC_SIGNAL = 1.4, LC_STOP = 25, LC_ROOM = 3.5, PASS = 1, TURN = 2;
/** Of the cars that come onto a lane beside which another one goes where this one doesn't (a turn), so many want that turn and change over for it. */
const LC_TURNS = 0.3;
/**
 * Double parking: delivery vans stop in the kerb lane of a street with a lane beside it the same way, hazards on, DPARK_MIN to DPARK_MAX seconds, in the
 * middle of a block, downtown, in Chinatown and in the Mission (scene x, z and radius; the full share within half of it). Of the cars that come in there,
 * DPARK_VANS are vans; of the vans that come onto such a lane, DPARK_SHARE stop.
 */
const DPARK_AT: number[][] = [[320, -985, 750], [120, -1385, 500], [620, -1435, 450], [40, -375, 380], [-1250, -3735, 650], [-1080, -4635, 750]];
const DPARK_MIN = 60, DPARK_MAX = 240, DPARK_VANS = 0.12, DPARK_SHARE = 0.35;
const dparkHere = (x: number, z: number): number => { let w = 0; for (const [cx, cz, r] of DPARK_AT) w = Math.max(w, Math.min(1, Math.max(0, (1 - Math.hypot(x - cx, z - cz) / r) * 2))); return w; };
/**
 * Sparks: places for them; how often one flashes at night (a second) while a streetcar crosses a junction, while it pulls away, otherwise; how long (seconds,
 * the shortest and how much longer at most); none beyond SPARK_FAR metres; its light.
 */
const SPARKS = 2, SPARK_TURN = 0.5, SPARK_PULL = 0.12, SPARK_RUN = 0.025, SPARK_MIN = 0.05, SPARK_MORE = 0.12, SPARK_FAR = 300;
const SPARK = { lumens: 4000, color: [0.7, 0.82, 1], angle: [150, 179] as [number, number] };
/**
 * The other sim: how far a car moves over to pass a rider at the edge of its lane, and a rider to ride round a car that stands (metres); the room each keeps
 * to the other's side; seconds after which one that waits for the other goes anyhow (two waiting for each other); within SHARE metres of the eye (wherever either lives) each sim
 * sees the other. At most MOST_RIDING riders at once; their bicycles' sizes between SIZES (each its own).
 */
const SHY_CAR = 0.6, SHY_BIKE = 3, ROOM_CAR = 0.4, ROOM_BIKE = 0.25, MET_WAIT = 12, SHARE = 370, MOST_RIDING = 30, SIZES = [0.92, 1.08];
/** Nearer than so many metres a bicycle is drawn in its parts (its rider's feet go round with the pedals), farther as it stands (data.bikes.bodies[].whole). */
const PARTS_AT = 120 * 120;
/** A rider leans into a bend as far as so much sideways pull asks (m/s2; 20 degrees): more looks reckless at a town's speeds, where the lanes' corners are tight. */
const LEAN_MOST = 3.6;
/** W: a part of a bicycle whose frame's matrix is M (scaled by its size), at (px, py, pz) on it (metres at size 1), turned by `a` about the x axis (its top ahead). */
function turned(W: Float32Array, M: Float32Array, px: number, py: number, pz: number, a: number): void {
  const ca = Math.cos(a), sa = Math.sin(a);
  W[0] = M[0]; W[4] = M[4]; W[8] = M[8];
  W[1] = ca * M[1] + sa * M[2]; W[5] = ca * M[5] + sa * M[6]; W[9] = ca * M[9] + sa * M[10];
  W[2] = ca * M[2] - sa * M[1]; W[6] = ca * M[6] - sa * M[5]; W[10] = ca * M[10] - sa * M[9];
  W[3] = px * M[0] + py * M[1] + pz * M[2] + M[3]; W[7] = px * M[4] + py * M[5] + pz * M[6] + M[7]; W[11] = px * M[8] + py * M[9] + pz * M[10] + M[11];
}
/** A bicycle's matrices from its frame's (c.m[0] as heading, pitch and lean make it): that one scaled by its size; with `parts` its wheels (c.m[1], c.m[3]) turned
 *  by the metres ridden, its cranks (c.m[4]: the right one up at 0, a turn for k.metres x size), the pedals at their ends (c.m[5] right, c.m[6] left), toes down
 *  by 16 - 3 cos - 10 sin degrees of their crank's angle (walkers_ride.py's feet do so). */
function cycle(c: Car, parts: boolean, k: BikeJ): void {
  const M = c.m[0], s = c.size, rd = c.dRidden;
  M[0] *= s; M[1] *= s; M[2] *= s; M[4] *= s; M[5] *= s; M[6] *= s; M[8] *= s; M[9] *= s; M[10] *= s;
  if (!parts) return;
  const R = k.wheel_r, spin = rd / (R * s), th = (2 * Math.PI * rd) / (k.metres * s), by = k.bb[0], bz = k.bb[1], L = k.crank, px = k.pedal_x;
  turned(c.m[1], M, 0, R, k.axles[1], spin);
  turned(c.m[3], M, 0, R, k.axles[0], spin);
  turned(c.m[4], M, 0, by, bz, th);
  const cr = Math.cos(th), sr = Math.sin(th);
  turned(c.m[5], M, px, by + L * cr, bz + L * sr, (16 - 3 * cr - 10 * sr) * (Math.PI / 180));
  turned(c.m[6], M, -px, by - L * cr, bz - L * sr, (16 + 3 * cr + 10 * sr) * (Math.PI / 180));
}
/** Head lamps: so many cars get lights of their own, two each. */
const LAMPS = 12, LAMP = { lumens: 1100, color: [1, 0.85, 0.74], angle: [14, 38] as [number, number] };

const pull = (v: number, g: number, vl: number, s0: number): number => { const s = (s0 + Math.max(0, v * HEAD + (v * (v - vl)) / (2 * Math.sqrt(ACC * DEC)))) / Math.max(0.2, g); return s * s; };
const clamp = (v: number, a: number): number => (v < -a ? -a : v > a ? a : v);

export default function start(raw: unknown, clock: () => number, files = "", others: Others | null = null, inner = false): Traffic {
  const data = raw as Data;
  /** riders: half the rate of looking around from nearer on (they are slow), and one mesh with its wheels in it from nearer on */
  /** how far beyond its own reach somebody of the other sim may be and still come into its way (meet's D: a long, fast car for a rider; a rider for a car) */
  const OTHER_REACH = inner ? 22 : 13;
  const FAR_AT = inner ? 50 * 50 : FAR, NEARER_AT = inner ? 45 * 45 : NEARER, WHEELS_AT = inner ? 40 * 40 : NEAR_WHEELS;
  let seed = 7;
  const rnd = (): number => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };

  // ---- signals: plans come with the tiles that use them
  const groups = new Map<string, Group>(), plans = new Set<string>();
  const addPlans = (list: PlanJ[]): void => {
    for (const p of list) {
      if (plans.has(p.id)) continue;
      plans.add(p.id);
      p.phases.forEach((ph, i) => { for (const a of ph.approaches) { const g = groups.get(a); if (!g) groups.set(a, { plan: p, phases: [i], at: -1, c: 0, left: 0 }); else if (g.plan === p) g.phases.push(i); } });
    }
  };
  let T = 0, left = 0;
  /** The colour of a group at T (signals.ts state()); `left`: seconds of green still to come. */
  const light = (g: Group | null): number => {
    left = 99;
    if (!g) return GREEN;
    if (g.at === T) { left = g.left; return g.c; }
    const p = g.plan;
    let t = (((T + p.offset) % p.cycle) + p.cycle) % p.cycle, c = RED;
    left = 0;
    for (let i = 0; i < p.phases.length; i++) {
      const ph = p.phases[i], len = ph.green + ph.yellow + ph.allred;
      if (t < len) {
        if (g.phases.indexOf(i) < 0) c = RED;
        else if (t < ph.green) { left = ph.green - t; c = GREEN; }
        else c = t < ph.green + ph.yellow ? YELLOW : RED;
        break;
      }
      t -= len;
    }
    g.at = T; g.c = c; g.left = left;
    return c;
  };

  // ---- bodies and their looks
  const people = data.drivers?.length ? data.drivers : ['driver'];
  const bodies: Body[] = data.bodies.map((b) => ({
    kind: b.kind, mesh: b.body, wheel: b.wheel ?? null, rear: b.rear ?? null, whole: b.whole ?? null, driver: b.driver, length: b.length, width: b.width ?? 1.8, mid: b.front - b.length / 2, base: b.base, share: b.share, radius: b.radius,
    transit: b.kind === 'bus' || b.kind === 'streetcar' || b.kind === 'cable', kerb: b.kerb ?? b.kind === 'bus', vmax: b.vmax ?? 99, hubs: b.hubs, paints: b.paints ?? null,
    lamp: [b.width / 2 - 0.36, Math.min(0.75, b.height * 0.45), b.front - 0.12], pole: data.spark && b.pole ? b.pole : null, bike: !!b.bike,
    cranks: b.bike && b.cranks && data.bike ? b.cranks : null, pedal: b.bike && b.pedal && data.bike ? b.pedal : null,
  }));
  const ofKind = (k: string): Body[] => bodies.filter((b) => b.kind === k);
  const ordinary = bodies.filter((b) => b.share > 0 && !b.transit), vans = ofKind('van');
  let shareSum = 0;
  for (const b of ordinary) shareSum += b.share;

  // ---- transit lines: for each, the turn to take from each of its lanes; where its vehicles may come in
  const routes = data.routes ?? [], follow: Map<number, number>[] = [], spawnAt = new Map<number, number[]>(), kindOf: Body[][] = [];
  routes.forEach((r, k) => {
    const m = new Map<number, number>();
    for (let i = 0; i + 1 < r.pairs.length; i += 2) m.set(r.pairs[i], r.pairs[i + 1]);
    follow.push(m);
    kindOf.push(ofKind(r.kind));
    for (const id of r.spawn) { const l = spawnAt.get(id); if (l) l.push(k); else spawnAt.set(id, [k]); }
  });
  const kinds: Record<string, number> = { bus: 0, streetcar: 0, cable: 0 };

  // ---- the tiles: loaded near the eye, forgotten far away
  const tiles = new Map<string, Tile>(), byId = new Map<number, Path>(), waiting = new Map<number, Path[]>(), secs = new Map<string, Sec>();
  /** Tiles two or more away that hold a long lane which a turn of a tile here runs into, and the tiles that want them (a freeway lane lies in the tile of its end). */
  const far = new Map<string, Set<Tile>>();
  const have = new Set(data.tiles ?? []), asked = new Set<string>(), failed = new Set<string>(), came: [string, TileJ][] = [];
  let asking = 0, building: Tile | null = null, frame = 0;
  const out = <X>(list: X[], c: X): void => { const i = list.indexOf(c); if (i >= 0) list.splice(i, 1); };
  const wait = (id: number, p: Path): void => { const w = waiting.get(id); if (w) w.push(p); else waiting.set(id, [p]); };
  const grp = (id: string | null): Group | null => (id === null ? null : groups.get(id) ?? null);
  const boxD = (i: number, j: number, ex: number, ez: number): number => Math.hypot(Math.max(0, Math.abs(ex - i * 256) - 128), Math.max(0, Math.abs(ez - j * 256) - 128));
  const make = (j: PathJ, tile: Tile): Path => {
    const pts = Float64Array.from(j.pts), cum = new Float64Array(pts.length / 2);
    for (let i = 1; i < cum.length; i++) cum[i] = cum[i - 1] + Math.hypot(pts[i * 2] - pts[i * 2 - 2], pts[i * 2 + 1] - pts[i * 2 - 1]);
    return { id: j.id, pts, cum, len: cum[cum.length - 1], speed: j.speed, lane: null, turn: null, bends: j.bends ?? null, y: j.y ? Float32Array.from(j.y) : fromCm(j.yc ?? [0, 0, 0]), on: [], held: [], feeds: [], tile, raw: j };
  };
  // the lit lenses' places (filled further down; a forgotten tile gives its heads' places up)
  const lensOf: (Head | null)[] = new Array(LENSES).fill(null), lensFreed = new Int32Array(LENSES).fill(-1);
  const link = (t: Tile): void => {
    const d = t.data!;
    addPlans(d.plans);
    for (const p of t.paths) byId.set(p.id, p);
    for (const p of t.paths) {
      const j = p.raw!;
      if (j.lane) {
        const l = j.lane;
        p.lane = { name: l.name ?? '', street: l.street ?? '', ctl: l.ctl === 'signal' ? SIGNAL : l.ctl === 'stop' ? STOP : l.ctl === 'yield' ? YIELD : NONE, group: grp(l.group), left: grp(l.left), stop: l.stop, busy: l.busy, turns: [], halts: l.halts, box: l.box ?? 0, narrow: null, portal: l.portal ?? 0, onto: l.onto ?? 0, fast: !!l.fast, lc: null, rc: null };
        const nw = l.narrow;
        if (nw) {                                                           // the same bend from either lane, whichever tile comes first
          p.lane.narrow = [];
          for (let k = 0; k + 4 < nw.length; k += 5) {
            const first = p.id < nw[k + 2], key = first ? `${p.id} ${nw[k + 2]} ${nw[k]}` : `${nw[k + 2]} ${p.id} ${nw[k + 3]}`;
            let sec = secs.get(key);
            if (!sec) secs.set(key, (sec = { key, held: [[], []], wait: [[], []], n: 0 }));
            sec.n++;
            p.lane.narrow.push({ sec, side: first ? 0 : 1, from: nw[k], to: nw[k + 1] });
          }
        }
        if (p.lane.ctl === SIGNAL && !p.lane.group) p.lane.ctl = NONE;
        t.lanes.push(p);
      } else if (j.turn) {
        const k = j.turn, from = byId.get(k.from);
        if (from) p.turn = { from, to: null, toId: k.to, way: WAYS[k.way] ?? STRAIGHT, skip: k.skip, lead: k.lead, trail: k.trail, conflicts: [], meet: [], want: k.conflicts, clear: k.clear ?? 0 };
      }
    }
    for (const p of t.paths) {
      const j = p.raw!;
      if (p.lane) { for (const id of j.lane!.turns) { const q = byId.get(id); if (q && q.turn) p.lane.turns.push(q); } }
      else if (p.turn) {
        const w = p.turn.want;
        for (let i = 0; i + 1 < w.length; i += 2) {
          const q = byId.get(w[i]);
          if (!q || !q.turn) continue;
          p.turn.conflicts.push(q); p.turn.meet.push(w[i + 1]);
          if (q.tile !== t) { const v = q.turn.want; for (let k = 0; k + 1 < v.length; k += 2) if (v[k] === p.id) { q.turn.conflicts.push(p); q.turn.meet.push(v[k + 1]); break; } }   // and back, from a tile here before
        }
        const to = byId.get(p.turn.toId), home = j.turn!.home;
        if (to && to.lane) { p.turn.to = to; to.feeds.push(p); } else wait(p.turn.toId, p);
        if (home) { const w = far.get(home); if (w) w.add(t); else far.set(home, new Set([t])); }
      }
      p.raw = null;
    }
    for (const p of t.lanes) { const w = waiting.get(p.id); if (w) { for (const q of w) { q.turn!.to = p; p.feeds.push(q); } waiting.delete(p.id); } }
    // the lanes beside each other the same way (one street's: `edge:dir:n`, all in the tile of their end): the nearest on either side 2 to 5.5 m away over
    // the middle, in line with it
    const ways = new Map<string, Path[]>(), q: Spot = { x: 0, z: 0, dx: 0, dz: 0 }, r: Spot = { x: 0, z: 0, dx: 0, dz: 0 };
    for (const p of t.lanes) { const nm = p.lane!.name, k = nm.lastIndexOf(':'); if (k > 0) { const key = nm.slice(0, k), w = ways.get(key); if (w) w.push(p); else ways.set(key, [p]); } }
    for (const w of ways.values()) if (w.length > 1) for (const p of w) {
      at(p, p.len / 2, q);
      let left = -1e9, right = 1e9;
      for (const o2 of w) {
        if (o2 === p || Math.abs(o2.len - p.len) > 0.25 * p.len + 3) continue;
        at(o2, nearest(o2, q.x, q.z, o2.len / 2), r);
        if (r.dx * q.dx + r.dz * q.dz < 0.95) continue;
        const lat = (r.x - q.x) * q.dz - (r.z - q.z) * q.dx;
        if (lat >= 2 && lat <= 5.5 && lat < right) { right = lat; p.lane!.rc = o2; }
        if (lat <= -2 && lat >= -5.5 && lat > left) { left = lat; p.lane!.lc = o2; }
      }
    }
    // where cars come in: lanes long enough that somebody drives on, by length and how busy they are
    const cum = new Float64Array(t.lanes.length);
    let sum = 0;
    t.lanes.forEach((p, i) => { const l = p.lane!; sum += l.busy > 0 && p.len >= 14 && l.turns.length ? p.len * (0.3 + l.busy) : 0; cum[i] = sum; const r = spawnAt.get(p.id); if (r) for (const k of r) t.transit.push([p, k]); });
    t.cum = cum; t.total = sum;
    for (const h of d.heads ?? []) {
      const form = data.forms?.[h[0] as string], g = groups.get(String(h[1]));
      if (form && g) t.heads.push({ form, group: g, ped: h[2] === 1, m: Float32Array.from(h.slice(3, 15) as number[]), x: h[6] as number, z: h[14] as number, slot: -1, d2: 0 });
    }
    t.data = null;
    tiles.set(t.key, t);
  };
  /** Builds a few more paths of the tile; links it once all are there. Returns whether it is done. */
  const build = (t: Tile, budget: number): boolean => {
    const list = t.data!.paths;
    while (t.built < list.length && budget > 0) { const j = list[t.built++]; t.paths.push(make(j, t)); budget -= (j.yc ?? j.y ?? []).length + j.pts.length + 20; }
    if (t.built < list.length) return false;
    link(t);
    return true;
  };
  /** Does any car use a path of the tile, or one that leads into it? */
  const uses = (t: Tile): boolean => {
    for (const c of pool) {
      if (!c.live) continue;
      if (c.path.tile === t || c.path.turn?.to?.tile === t || c.next?.tile === t || c.next?.turn?.to?.tile === t || c.prev?.tile === t) return true;
      for (const p of c.tail) if (p.tile === t) return true;
    }
    return false;
  };
  const forget = (t: Tile): void => {
    for (const p of t.paths) if (p.turn) for (const q of p.turn.conflicts) if (q.tile !== t) { const u = q.turn!, i = u.conflicts.indexOf(p); if (i >= 0) { u.conflicts.splice(i, 1); u.meet.splice(i, 1); } }
    for (const p of t.paths) if (p.turn) {
      const to = p.turn.to;
      if (to) { if (to.tile !== t) out(to.feeds, p); }
      else { const w = waiting.get(p.turn.toId); if (w) { out(w, p); if (!w.length) waiting.delete(p.turn.toId); } }
    }
    for (const p of t.lanes) for (const f of p.feeds) if (f.tile !== t) { f.turn!.to = null; wait(p.id, f); }
    for (const p of t.paths) byId.delete(p.id);
    for (const p of t.lanes) for (const n of p.lane!.narrow ?? []) if (--n.sec.n <= 0) secs.delete(n.sec.key);
    for (const h of t.heads) if (h.slot >= 0) { lensOf[h.slot] = null; lensFreed[h.slot] = frame; h.slot = -1; }
    for (const [k, w] of far) if (w.delete(t) && !w.size) far.delete(k);
    tiles.delete(t.key); asked.delete(t.key);
  };
  const newTile = (key: string, i: number, j: number, d: TileJ): Tile => ({ key, i, j, data: d, built: 0, paths: [], lanes: [], cum: new Float64Array(0), total: 0, transit: [], heads: [], d: 0 });
  /** The tiles that should be here: asks for the nearest missing one, forgets those far away; `near`: those within ALIVE, nearest first; `ready`: all of those are here. */
  const near: Tile[] = [];
  let ready = false;
  /** Is a far tile still run into from one within LOAD? */
  const wanted = (t: Tile): boolean => { const w = far.get(t.key); if (w) for (const n of w) if (n.d < LOAD) return true; return false; };
  const tend = (ex: number, ez: number): void => {
    const i0 = Math.floor((ex - LOAD + 128) / 256), i1 = Math.floor((ex + LOAD + 128) / 256), j0 = Math.floor((ez - LOAD + 128) / 256), j1 = Math.floor((ez + LOAD + 128) / 256);
    let missing = 0, best = '', bestD = 1e9, forgot = false;
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const key = `${i}_${j}`;
      if (tiles.has(key) || !have.has(key) || failed.has(key)) continue;
      const d = boxD(i, j, ex, ez);
      if (d > LOAD) continue;
      if (d < ALIVE) missing++;
      if (!asked.has(key) && d < bestD) { bestD = d; best = key; }
    }
    for (const [key, w] of far) {                                           // a far one that a near tile runs into, as near as that tile
      if (tiles.has(key) || asked.has(key) || !have.has(key) || failed.has(key)) continue;
      let d = 1e9;
      for (const t of w) d = Math.min(d, t.d);
      if (d < ALIVE && d < bestD) { bestD = d; best = key; }
    }
    if (best && asking < ASKING && files) {
      const key = best;
      asked.add(key); asking++;
      fetchPacked(`${files}.${key}.json`).then((r) => r.json()).then((d: TileJ) => { came.push([key, d]); }).catch(() => { failed.add(key); }).finally(() => { asking--; });
    }
    near.length = 0;
    for (const t of tiles.values()) {
      t.d = boxD(t.i, t.j, ex, ez);
      if (t.d > FORGET && t.key !== 'inline' && !forgot && !uses(t) && !wanted(t)) { forget(t); forgot = true; continue; }   // one a time: after a jump there are many
      if (t.d < ALIVE || t.key === 'inline') near.push(t);
    }
    near.sort((a, b) => a.d - b.d);
    ready = missing === 0 && !building && (have.size === 0 || tiles.size > 0);
  };

  // ---- the cars: one place in the pool each, for as long as they live
  // a bicycle has six places (frame, front wheel, cranks, rear wheel, two pedals) and seven matrices (the fifth unused); a car four places and five matrices
  const cycles = bodies.some((b) => b.bike), PER = cycles ? 6 : 4, MATS = cycles ? 7 : 5;
  const N = Math.min(data.cars ?? 90, cycles ? MOST_RIDING : 90), pool: Car[] = [];
  for (let i = 0; i < N; i++) pool.push({
    slot: i, live: false, id: 0, body: bodies[0], path: null as unknown as Path, s: 0, v: 0, a: 0, length: 4, base: 2.6, next: null, go: false, since: 0, stood: 0, stuck: 0, prev: null, tail: [], tailLeft: [], nar: null, narSide: 0, narLeft: -1, narSince: 0,
    bold: 1, side: 0, still: 0, x: 0, z: 0, heading: 0, steer: 0, hx: 0, hz: 1, brake: false, blink: 0, halt: 0, wait: 0, over: 0, seat: -1, gone: -1, who: 'driver', route: null, line: -1, word: 0, dusk: 18, beat: 0,
    pa: new Float64Array(8), pb: new Float64Array(8), pc: new Float64Array(8), ta: -2 * TICK, tb: -TICK, tc: 0, y: 0, pitch: 0, roll: 0, pv: 0, lag: TICK, far: false, slow: false, same: false, m: Array.from({ length: MATS }, () => new Float32Array(12)), d2: 0,
    rest: false, drawn: false, near: false, hid: false,
    lcWant: 0, lcAt: 0, lcWhy: 0, lcTo: null, lcTurn: null, lcFrom: null, lcS0: 0, lcLen: 0, lcOff: 0, lcDs: 0, dpark: 0, dparkS: 0, dparkFor: 0,
    sparkEnd: 0, sparkTurn: 0, sparkOn: false, shy: 0, shyWant: 0, metWait: 0, metBy: -1, metFree: 0, size: 1, ridden: 0, dLean: 0, dRidden: 0, dPitch: 0,
  });
  if (data.paths) {                                                        // all in this one file: one tile that is never forgotten
    const t = newTile('inline', 0, 0, { plans: data.plans ?? [], paths: data.paths, heads: data.heads ?? [] });
    build(t, 1e12);
  }
  let count = 0, live = 0, now = 0, EX = 0, EZ = 0;
  /** As many cars as the hour wants: all of them by day, data.night of them from midnight to five, and between the two in the hours before and after. */
  const NIGHT = Math.min(N, data.night ?? Math.round(N * 0.4));
  const crowd = (h: number): number => {
    const k = h >= 7 && h <= 22 ? 1 : h > 22 ? 1 - (h - 22) / 2 : h < 5 ? 0 : (h - 5) / 2;
    return Math.round(NIGHT + (N - NIGHT) * k);
  };
  let want = crowd(clock());
  const first = new Int16Array(ROW * ROW), after = new Int16Array(N);
  const q: Spot = { x: 0, z: 0, dx: 0, dz: 0 }, f: Spot = { x: 0, z: 0, dx: 0, dz: 0 }, r: Spot = { x: 0, z: 0, dx: 0, dz: 0 }, o: Spot = { x: 0, z: 0, dx: 0, dz: 0 };
  /** Can the eye see a car at (x, z), `d` metres away? */
  const seen = (x: number, z: number, d: number): boolean => d < SEEN && (d < 12 || (x - EX) * road.view.dx + (z - EZ) * road.view.dz > 0.3 * d);
  /** May a car come in at (x, z) without being seen to? */
  const hidden = (x: number, z: number, d: number): boolean => d > SEEN || (d > CLOSE && (x - EX) * road.view.dx + (z - EZ) * road.view.dz < VIEW * d);

  const drop = (c: Car): void => {
    out(c.path.on, c);
    if (c.next) { out(c.next.on, c); out(c.next.held, c); }
    out(c.path.held, c);
    for (const p of c.tail) out(p.held, c);
    c.tail.length = 0; c.tailLeft.length = 0;
    loose(c);
    if (c.body.transit) kinds[c.body.kind]--;
    c.live = false; live--; c.gone = frame; c.route = null; c.line = -1; c.next = null; c.prev = null; c.hid = false;
    c.lcWant = 0; c.lcAt = 0; c.lcWhy = 0; c.lcTo = null; c.lcTurn = null; c.lcFrom = null; c.dpark = 0; c.dparkS = 0;
  };
  const hold = (p: Path, c: Car): void => { if (p.held.indexOf(c) < 0) p.held.push(c); };
  /** It lets go of its bend, or stops waiting for it. */
  const loose = (c: Car): void => {
    const sec = c.nar;
    if (!sec) return;
    out(sec.held[c.narSide], c); out(sec.wait[c.narSide], c);
    c.nar = null; c.narLeft = -1;
  };
  /**
   * Into a bend where those coming the other way would touch it: only while nobody of the other side is in it or on the way in, and nobody there has waited
   * longer than it (so that a line on one side lets the other through in turn). Else it waits: `left`, how far it drives until it is out.
   */
  const claim = (c: Car, n: Nar, left: number): boolean => {
    const sec = n.sec, side = n.side, o = 1 - side;
    if (c.nar !== sec) { loose(c); c.nar = sec; c.narSide = side; c.narLeft = -1; c.narSince = now; sec.wait[side].push(c); }
    let ok = sec.held[o].length === 0;
    if (ok) for (const k of sec.wait[o]) if (k.narSince < c.narSince || (k.narSince === c.narSince && k.id < c.id)) { ok = false; break; }
    if (!ok) return false;
    out(sec.wait[side], c); sec.held[side].push(c); c.narLeft = left;
    return true;
  };
  /** The bend at the start of the lane beyond its next junction, if that is too near for it to stop before out of the junction (it waits at the stop line then). */
  const NARROW_IN = 10;
  const extra = (c: Car): number => Math.max(0, c.length / 2 - NARROW_HALF);
  const entry = (c: Car): Nar | null => {
    const to = c.next?.turn?.to;
    if (to) for (const n of to.lane!.narrow ?? []) if (n.from - extra(c) < NARROW_IN) return n;
    return null;
  };

  /** An ordinary body: most are cars, a few vans and cabs. */
  const draw = (): Body => {
    let x = rnd() * shareSum;
    for (const b of ordinary) if ((x -= b.share) < 0) return b;
    return ordinary[0] ?? bodies[0];
  };
  const paint = (list: [number, number][]): number => {
    let sum = 0;
    for (const [, w] of list) sum += w;
    let x = rnd() * sum;
    for (const [c, w] of list) if ((x -= w) < 0) return c;
    return 0xeceae5;
  };
  /** The stops of the lane a bus is on; null for everybody else. */
  const stops = (c: Car): number[] | null => (c.body.transit && c.path.lane ? c.path.lane.halts : null);

  /** Its way at the end of its lane. `plan`: as it comes onto the lane, it may want a turn that only the lane beside it has, and change over for it. */
  const choose = (c: Car, plan = false): void => {
    const lane = c.path.lane!, t = lane.turns;
    c.go = false; c.stood = 0; c.since = 0; c.stuck = 0;
    if (c.route) {
      const id = c.route.get(c.path.id);
      if (id !== undefined) for (const p of t) if (p.id === id && p.turn!.to) { c.next = p; return; }
    }
    let sum = 0;
    for (const p of t) { const to = p.turn!.to; if (to) sum += WEIGHT[p.turn!.way] * (0.4 + to.lane!.busy); }
    c.next = null;
    if (sum > 0) {
      let x = rnd() * sum;
      for (const p of t) { const to = p.turn!.to; if (!to) continue; c.next = p; if ((x -= WEIGHT[p.turn!.way] * (0.4 + to.lane!.busy)) <= 0) break; }
    }
    if (!plan || c.body.transit) return;
    // a van in the kerb lane of a street with a lane beside it: a delivery, double parked in the middle of the block
    if (c.body.kind === 'van' && lane.lc && !lane.rc && !lane.fast && !lane.narrow && c.dpark <= 0) {
      const lo = Math.max(c.s + 15, 30), hi = lane.stop - 45;
      if (hi > lo) { at(c.path, (lo + hi) / 2, o); if (rnd() < DPARK_SHARE * dparkHere(o.x, o.z)) { c.dparkS = lo + rnd() * (hi - lo); c.dparkFor = DPARK_MIN + rnd() * (DPARK_MAX - DPARK_MIN); return; } }
    }
    if (c.path.len - c.s < 60 || rnd() > LC_TURNS) return;
    // a turn of the lane beside it that its own lane doesn't have (either side first)
    const first = rnd() < 0.5 ? -1 : 1;
    for (let side = first, n = 0; n < 2; n++, side = -side) {
      const o2 = side < 0 ? lane.lc : lane.rc;
      if (!o2) continue;
      let w = 0, pick: Path | null = null;
      for (const p of o2.lane!.turns) {
        const tn = p.turn!, to = tn.to;
        if (!to || t.some((u) => u.turn!.way === tn.way)) continue;
        const k = WEIGHT[tn.way] * (0.4 + to.lane!.busy);
        w += k;
        if (rnd() * w < k) pick = p;
      }
      if (pick) { c.lcWant = side; c.lcAt = 0; c.lcWhy = TURN; c.lcTo = o2; c.lcTurn = pick; return; }
    }
  };

  const add = (c: Car, lane: Path, s: number, body: Body, line: number, vmax: number): void => {
    c.live = true; live++; c.id = count++; c.body = body; c.path = lane; c.s = s; c.v = Math.min(lane.speed * 0.6, body.vmax * 0.6, vmax); c.a = 0; c.length = body.length; c.base = body.base;
    c.next = null; c.go = false; c.since = 0; c.stood = 0; c.stuck = 0; c.prev = null; c.tail.length = 0; c.tailLeft.length = 0; c.nar = null; c.narLeft = -1;
    c.lcWant = 0; c.lcAt = 0; c.lcWhy = 0; c.lcTo = null; c.lcTurn = null; c.lcFrom = null; c.dpark = 0; c.dparkS = 0; c.shy = 0; c.shyWant = 0; c.metWait = 0; c.metBy = -1; c.metFree = 0;
    c.hid = hiding; c.bold = 0.82 + 0.3 * rnd(); c.side = body.transit && !body.kerb ? 0 : (rnd() - 0.5) * 0.35; c.still = now; c.halt = 0; c.wait = 0; c.over = 0; c.brake = false; c.blink = 0; c.rest = false; c.drawn = false;
    const dirt = Math.min(15, Math.floor(rnd() * rnd() * 14 + 1));
    c.word = ((paint(body.paints ?? data.paints) & 0xffffff) | 1 | (dirt << 24)) >>> 0; c.dusk = 0.7 * rnd(); c.beat = rnd();
    c.who = people[Math.floor(rnd() * people.length)];
    if (body.bike) { c.size = SIZES[0] + (SIZES[1] - SIZES[0]) * rnd(); c.ridden = rnd() * 20; } else c.size = 1;
    c.line = line; c.route = line >= 0 ? follow[line] : null;
    if (body.transit) kinds[body.kind]++;
    const calls = stops(c);
    while (calls && c.halt < calls.length && calls[c.halt] < s + c.length / 2) c.halt++;
    choose(c, true);
    if (c.dparkS > 0 && s > 30 && s < lane.lane!.stop - 45 && rnd() < 0.5) { c.dpark = c.dparkFor * (0.2 + 0.8 * rnd()); c.dparkS = 0; c.v = 0; c.over = 0.35; }   // there already
    const l = lane.on;
    l.push(c); l.sort((a, b) => b.s - a.s);
    place(c);
    pose(c, TICK, true);
    c.tc = now; c.tb = now - TICK; c.ta = now - 2 * TICK;
    const far = (c.x - EX) * (c.x - EX) + (c.z - EZ) * (c.z - EZ) > FAR_AT;     // far away it is drawn two steps behind from the start
    c.far = far; c.slow = far; c.lag = far ? 2 * TICK : TICK;
  };

  // ---- may a car drive into the junction now (sim.ts may())
  let full = false, heldUp = false;
  const may = (c: Car, line: number): boolean => {
    const lane = c.path.lane!, t = c.next!, turn = t.turn!, to = turn.to!, d = line - c.s - c.length / 2;
    const ahead = to.on, last = ahead.length ? ahead[ahead.length - 1] : null;
    // into the junction only with room in the lane beyond for the whole body, after those on their way into it from whichever side, and counting as if all there stood
    // at its stop line (nobody blocks the junction); into an empty one that nobody else is driving into always
    let coming = 0, packed = 0;
    for (const u of to.feeds) coming += u.held.length;
    for (const k of ahead) packed += k.length + GAP;
    const room = Math.min(last ? last.s - last.length / 2 : 1e9, to.lane!.stop - packed) - to.lane!.box;   // nobody stands in the box behind it
    full = lane.fast && to.lane!.fast ? !!last && last.v < 3 && last.s - last.length / 2 - to.lane!.box < c.length + GAP + 0.4 : (!!last || coming > 0) && room < c.length + GAP + 0.4 + coming * 6.5;
    heldUp = false;
    if (full) return false;
    let yields = false, own = GREEN;
    if (lane.ctl === SIGNAL) {
      own = light(lane.group);
      const arrow = turn.way === LEFT && lane.left ? light(lane.left) : RED;
      if (arrow === GREEN) own = GREEN;
      else if (turn.way === LEFT) yields = true;
      if (own === RED) {
        if (turn.way !== RIGHT || c.stood < 1.4) return false;          // right on red, after a stop
        yields = true;
      } else if (own === YELLOW && d > (c.v * c.v) / (2 * 3.2)) return false;
    } else if (lane.ctl === STOP) {
      if (c.stood < 0.7 + 0.5 * c.bold) return false;
      yields = true;
    } else if (lane.ctl === YIELD || turn.way === LEFT || turn.way === BACK) yields = true;
    const free = lane.fast && to.lane!.fast;
    for (let n = 0; n < turn.conflicts.length; n++) {
      const o2 = turn.conflicts[n], meet = o2.turn!.to === to ? 1e9 : turn.meet[n];
      if (free && meet < 1e9 && o2.turn!.from.lane!.fast && o2.turn!.to?.lane?.fast) continue;   // freeways don't cross on one level: one goes over the other where the map has them on one
      for (const k of o2.held) if (!(k.path === o2 && k.s - k.length / 2 > meet + 1)) { heldUp = true; return false; }   // a car there out of the way already: its rear is past the last place it touches this one
      const from = o2.turn!.from, other = from.lane!, waiting = from.on[0];
      if (!waiting || waiting.next !== o2 || waiting === c || (waiting.nar && waiting.narLeft < 0)) continue;   // (one that waits for a bend beyond lets the others go)
      const far = other.stop - waiting.s - waiting.length / 2, soon = far / Math.max(3, waiting.v);
      if (lane.ctl === STOP && other.ctl === STOP) {
        if (waiting.stood > 0 && waiting.since < c.since) return false;   // whoever came first goes first
      } else if (other.ctl === SIGNAL) {
        if (yields && light(other.group) === GREEN && soon < 4.2 && !(o2.turn!.way === LEFT && waiting.v < 1)) return false;
      } else if (other.ctl === NONE && lane.ctl !== SIGNAL || other.ctl === YIELD && lane.ctl === YIELD) {
        const first = !!waiting.since && (waiting.since < c.since || (waiting.since === c.since && waiting.id < c.id));
        if ((other.ctl === YIELD ? first : yields || first) && soon < 4.2 && !(lane.ctl === NONE && waiting.v < 0.5 && waiting.id > c.id)) return false;   // two that yield: who came first
      }
    }
    return true;
  };

  // ---- changing lanes
  const stats = { changes: 0, passing: 0, turning: 0, gaveUp: 0, parked: 0 };
  const sp: Spot = { x: 0, z: 0, dx: 0, dz: 0 };
  const lcLen = (v: number): number => Math.min(LC_MAX, Math.max(LC_MIN, v * LC_SECS));
  /** How far to the right of its new lane a car that changes over is, u metres along that lane (its old lane's offset, going to nothing). */
  const lcShift = (c: Car, u: number): number => { const t = (u - c.lcS0) / c.lcLen; return t <= 0 ? c.lcOff : t >= 1 ? 0 : c.lcOff * (1 - t * t * (3 - 2 * t)); };
  /** Does it stand or crawl by itself, so that those behind may pass it: double parked, a bus at its stop, one slower by make (a cable car) with room ahead. */
  const stands = (k: Car, want: number): boolean => {
    if (k.dpark > 0) return true;
    if (k.body.kerb && (k.wait > 0 || (k.over > 0.15 && k.v < 3))) return true;
    if (k.body.vmax + 2 > want || !k.path.lane) return false;
    const row = k.path.on, i = row.indexOf(k);
    return i < 1 ? k.path.lane.stop - k.s - k.length / 2 > 40 : row[i - 1].s - row[i - 1].length / 2 - k.s - k.length / 2 > 20;
  };
  /** The one that stands ahead of car i of a row, or at the head of the queue it waits in; null if it waits for the junction or follows a moving car. */
  const standing = (row: Car[], i: number, want: number): Car | null => {
    for (let j = i - 1, n = 0; j >= 0 && n < 6; j--, n++) {
      const k = row[j];
      if (stands(k, want)) return k;
      if (k.v > 2 || j === 0 || row[j - 1].s - row[j - 1].length / 2 - k.s - k.length / 2 > 12) return null;
    }
    return null;
  };
  /** Is there room on lane B, sB metres along it, for car c to come over in L metres (and in front of it then up to its stop line)? */
  const safe = (c: Car, B: Path, sB: number, L: number, turning: boolean): boolean => {
    const bl = B.lane!, half = c.length / 2, h = c.base / 2;
    if (bl.narrow || sB < 18 || bl.stop - (sB + L + 2 * h) - half < (turning ? 4 : 8)) return false;
    for (const k of B.on) {
      if (k.s > sB) { const g = k.s - k.length / 2 - sB - half; if (g < 4 + c.v * 0.9 + Math.max(0, c.v - k.v) * 1.5 || (!turning && g < 40 && k.v < 2.5)) return false; }
      else { const g = sB - half - k.s - k.length / 2; if (g < 3 + k.v * 1.1 + Math.max(0, k.v - c.v) * 1.8) return false; }
    }
    for (const u of B.feeds) for (const k of u.on) { const g = sB - half - (k.s - u.len) - k.length / 2; if (g < 3 + k.v * 1.1 + Math.max(0, k.v - c.v) * 1.8) return false; }
    // one moving out of B, still partly in it
    for (const k of pool) if (k.live && k.lcFrom === B) { const sk = k.s + k.lcDs; if (sk > sB - k.length - 8 && sk < sB + L + k.length + 8) return false; }
    at(B, Math.min(B.len, sB + L / 2), sp);
    if (road.me.on && Math.hypot(road.me.x - sp.x, road.me.z - sp.z) < L / 2 + 12) return false;
    if (road.her.on && Math.hypot(road.her.x - sp.x, road.her.z - sp.z) < L / 2 + 8) return false;
    return true;
  };
  /**
   * Car c on a lane with another beside it the same way: wants to change over to pass one that stands or crawls ahead (not a queue before the junction),
   * or to get to a turn of the lane beside it (choose()); blinks LC_SIGNAL seconds, then moves over in lcLen() metres when the gaps behind and ahead there
   * are safe. Nobody begins one nearer than LC_STOP to the stop line, except to turn; one that can't get over for its turn in time keeps to its own way.
   */
  const changeLanes = (c: Car): void => {
    const p = c.path, lane = p.lane!, h = c.base / 2, d = lane.stop - c.s - c.length / 2, L = lcLen(c.v);
    if (c.nar || c.go || c.dpark > 0 || (!lane.lc && !lane.rc)) { if (c.lcWhy === TURN) stats.gaveUp++; c.lcWant = 0; c.lcWhy = 0; c.lcTo = null; c.lcTurn = null; return; }
    const row = p.on, i = row.indexOf(c), want = Math.min(p.speed * c.bold, c.body.vmax);
    let k: Car | null = null;
    if (c.lcWhy === TURN) {
      if (d < L + 2 * h + 4 || !c.lcTurn!.turn!.to || (c.lcTo !== lane.lc && c.lcTo !== lane.rc)) { stats.gaveUp++; c.lcWant = 0; c.lcWhy = 0; c.lcTo = null; c.lcTurn = null; return; }
    } else {
      k = i > 0 && c.s > 12 && d > LC_STOP + L + 2 * h ? standing(row, i, want) : null;
      if (!k) { c.lcWant = 0; c.lcWhy = 0; return; }
      if (!c.lcWhy) { c.lcWhy = PASS; c.lcWant = lane.lc ? -1 : 1; c.lcAt = 0; }
    }
    if (!c.lcAt) c.lcAt = Math.max(now, 1e-6);
    if (now - c.lcAt < LC_SIGNAL) return;
    // room before the one ahead in its own lane to move out
    if (i > 0) { const a = row[i - 1], g = a.s - a.length / 2 - c.s - c.length / 2; if (g < 0.55 * L + 1.5) return; }
    at(p, c.s, o);
    const B = c.lcWhy === TURN ? c.lcTo! : c.lcWant < 0 ? lane.lc! : lane.rc!, sB = nearest(B, o.x, o.z, c.s * B.len / p.len);
    if (!safe(c, B, sB, L, c.lcWhy === TURN)) {
      const other = c.lcWhy === PASS ? (c.lcWant < 0 ? lane.rc : lane.lc) : null;    // to pass, the other side will do too
      if (other) { const s2 = nearest(other, o.x, o.z, c.s * other.len / p.len); if (safe(c, other, s2, L, false)) { c.lcWant = -c.lcWant; c.lcAt = now; } }
      return;
    }
    at(B, sB, q);
    c.lcOff = (o.x - q.x) * q.dz - (o.z - q.z) * q.dx; c.lcDs = c.s - sB; c.lcLen = L; c.lcS0 = sB + h; c.lcFrom = p;
    out(row, c);
    const n = B.on; n.push(c);
    c.s = sB; c.path = B; c.prev = null; c.dparkS = 0;
    for (let j = n.length - 1; j > 0 && n[j].s > n[j - 1].s; j--) { const t = n[j]; n[j] = n[j - 1]; n[j - 1] = t; }
    const turn = c.lcWhy === TURN ? c.lcTurn : null;
    if (turn && turn.turn!.from === B && turn.turn!.to) { c.next = turn; c.go = false; c.stood = 0; c.since = 0; c.stuck = 0; } else choose(c);
    if (c.lcWhy === TURN) stats.turning++; else stats.passing++;
    stats.changes++;
    c.lcWhy = 0; c.lcTo = null; c.lcTurn = null;
  };

  // ---- looking around (sim.ts think(), without people and bicycles)
  let gap = 0, lead = 0;
  /** Car `c` follows `o` too, if that one is ahead of it on a way that runs into its own. */
  const behind = (c: Car, o2: Car): void => {
    const dx = o2.x - c.x, dz = o2.z - c.z;
    if (dx * dx + dz * dz > 400) return;
    const hx = c.hx, hz = c.hz, fw = dx * hx + dz * hz, ox = o2.hx, oz = o2.hz, w = ox * hx + oz * hz;
    if (fw <= 1 || w < 0.6) return;
    const back = -(dx * ox + dz * oz);
    if (back > 0 && (back > fw || (back === fw && o2.id > c.id))) return;
    const p = c.path, rear = o2.length / 2 - 0.4, tx = o2.x - ox * rear, tz = o2.z - oz * rear, u = c.s + Math.max(0, (tx - c.x) * hx + (tz - c.z) * hz);
    if (u > p.len && !p.turn && !c.next) return;
    spot(c, u, q);                                                    // where it will drive, moved aside as it will be before and after a junction
    if ((tx - q.x) ** 2 + (tz - q.z) ** 2 > (o2.lcFrom === p ? 5.3 : 2.7)) return;   // (one moving out of this lane: until it is out)
    const g = u - c.s - c.length / 2 - 0.4;
    if (g < gap && g > -1.5) { gap = Math.max(0.3, g); lead = Math.max(0, o2.v * w); }
  };
  /**
   * The coupe one drives (road.ts) in the way: somewhere on this car's way ahead (its path, then the next), as it stands now or as it will be in a second,
   * within a reach that grows with speed. Followed like a car ahead at its speed along this one's heading: behind it a car brakes, before a coupe that
   * crosses it stops, and at a junction it waits until the coupe is through.
   */
  const guest = (c: Car, me: typeof road.me): void => {
    const dx = me.x - c.x, dz = me.z - c.z;
    if (dx * dx + dz * dz > 50 * 50 || Math.abs(me.y - c.y) > 3.5) return;                       // (the other: in the tunnel under it, or on the street over it)
    const reach = 6 + c.v * 2.4, w = c.body.width / 2 + 0.5, p = c.path, n = p.turn ? p.turn.to : c.next;
    for (let u = 0; u <= reach; u += 1.25) {
      const s = c.s + c.length / 2 + u;
      if (s <= p.len) at(p, s, q); else if (n) at(n, Math.min(n.len, s - p.len), q); else return;
      for (let k = 0; k < 2; k++) {
        const mx = me.x + me.vx * k, mz = me.z + me.vz * k, ex = q.x - mx, ez = q.z - mz;
        const al = ex * me.hx + ez * me.hz, ac = ex * me.hz - ez * me.hx;
        if (Math.abs(al) > me.hl + w || Math.abs(ac) > me.hw + w) continue;
        const g = Math.max(0.3, u - 0.6), along = me.vx * c.hx + me.vz * c.hz;
        if (g < gap) { gap = g; lead = k === 0 && along > 0 ? along : 0; }
        return;
      }
    }
  };
  /** The way ahead of the car that thinks, from its front every SAMPLE metres as far as guest() looks (x, z, dx, dz each), made when meet() first needs it. */
  const SAMPLE = 1.25, ahead = new Float64Array(64 * 4);
  let aheadN = -1;
  const sampled = (c: Car): number => {
    if (aheadN >= 0) return aheadN;
    aheadN = 0;
    const reach = 6 + c.v * 2.4, p = c.path, n = p.turn ? p.turn.to : c.next;
    for (let u = 0; u <= reach && aheadN < 64; u += SAMPLE) {
      const s = c.s + c.length / 2 + u;
      if (s <= p.len) at(p, s, q); else if (n) at(n, Math.min(n.len, s - p.len), q); else break;
      const o = aheadN++ * 4;
      ahead[o] = q.x; ahead[o + 1] = q.z; ahead[o + 2] = q.dx; ahead[o + 3] = q.dz;
    }
    return aheadN;
  };
  /** who of the other sim holds up the car that thinks (null: nobody) */
  let met: Car | null = null;
  /**
   * Somebody of the other sim (`others`) near the way ahead, as it is now or will be in a second: followed as the coupe is (guest), unless it can be passed
   * with a little room to its side by moving over to the left: a rider ahead the same way, for a car (SHY_CAR); a car that stands the same way (double parked,
   * at its stop), for a rider (SHY_BIKE). Beside it, it keeps moved over until it is past.
   */
  const meet = (c: Car, g: Car): void => {
    const gb = g.body, gx = g.x + g.hx * gb.mid, gz = g.z + g.hz * gb.mid, dx = gx - c.x, dz = gz - c.z, gv = g.v, ghl = g.length / 2, ghw = gb.width / 2, w0 = c.body.width / 2, half = c.length / 2;
    const D = half + 6 + c.v * 2.4 + ghl + ghw + w0 + 2 + gv;
    if (dx * dx + dz * dz > D * D) return;
    const fw = dx * c.hx + dz * c.hz;
    if (fw < -half - ghl - 1 - gv) return;                                     // behind it
    const bike = c.body.bike, room = bike ? ROOM_BIKE : ROOM_CAR, most = bike ? SHY_BIKE : SHY_CAR, same = g.hx * c.hx + g.hz * c.hz;
    const stands = gv < 0.5 && (g.dpark > 0 || g.wait > 0 || g.over > 0.15);   // (double parked, at its stop: not in a queue)
    const passable = same > 0.8 && (bike ? !gb.bike && stands : gb.bike), base = c.side + c.over, at0 = base - c.shy;
    if (passable && Math.abs(fw) < half + ghl + 1.5) {                        // beside it, in the way if it hadn't moved over
      const lat = dx * c.hz - dz * c.hx + at0, need = w0 + ghw + room;
      if (Math.abs(lat - base) < need && need - lat + base <= most) c.shyWant = Math.max(c.shyWant, need - lat + base);
    }
    const n = sampled(c), gvx = g.hx * gv, gvz = g.hz * gv;
    for (let i = 0; i < n; i++) {
      const o = i * 4, qx = ahead[o], qz = ahead[o + 1], qdx = ahead[o + 2], qdz = ahead[o + 3];
      const cs = Math.abs(g.hx * qdx + g.hz * qdz), sn = Math.sqrt(Math.max(0, 1 - cs * cs)), ext = ghl * cs + ghw * sn + SAMPLE * 0.6, need = w0 + ghl * sn + ghw * cs + room;
      for (let k = 0; k < 2; k++) {
        const ex = gx + gvx * k - qx, ez = gz + gvz * k - qz;
        if (Math.abs(ex * qdx + ez * qdz) > ext) continue;
        const lat = ex * qdz - ez * qdx, round = passable && need - lat + base <= most;
        if (round && Math.abs(lat - base) < need) c.shyWant = Math.max(c.shyWant, need - lat + base);   // round it: moves over
        if (Math.abs(lat - at0) >= need) continue;
        if (round && i * SAMPLE > 3 + c.v * 0.8) return;                       // and slows only if it can't in time
        const g2 = Math.max(0.3, i * SAMPLE - 0.6);
        if (g2 < gap) { gap = g2; lead = k === 0 ? Math.max(0, gv * same) : 0; met = g; }
        return;
      }
    }
  };
  const beyond = (c: Car, rest: number): void => {
    const t = c.next!, a = t.on;
    if (a.length) { const k = a[a.length - 1], g = rest + k.s - k.length / 2 - c.length / 2; if (g < gap) { gap = g; lead = k.v; } return; }
    const b = t.turn!.to!.on;
    if (b.length) { const k = b[b.length - 1], g = rest + t.len + k.s - k.length / 2 - c.length / 2; if (g < gap) { gap = g; lead = k.v; } }
  };
  const think = (c: Car, dt: number): void => {
    aheadN = -1; met = null; c.shyWant = 0;
    if (c.path.lane && !c.lcFrom && !c.body.transit && (c.lcWhy || c.path.lane.lc || c.path.lane.rc)) changeLanes(c);
    const p = c.path;
    let want = Math.min(p.speed * (p.lane ? c.bold : 1), c.body.vmax);
    gap = 1e9; lead = 0;
    const row = p.on, i = row.indexOf(c);
    if (i > 0) { gap = row[i - 1].s - row[i - 1].length / 2 - c.s - c.length / 2; lead = row[i - 1].v; if (c.lcWhy === PASS) gap = Math.max(0.3, gap - LC_ROOM); }   // room to pull out
    if (c.lcFrom) {
      // moving over: the one ahead in the old lane is in the way until the front is out of it
      const off = Math.abs(c.lcOff - lcShift(c, c.s + c.base / 2));
      if (off < c.body.width / 2 + 1.35) {
        const so = c.s + c.lcDs, a = c.lcFrom.on;
        for (let j = a.length - 1; j >= 0; j--) { const k = a[j]; if (k.s <= so) continue; const g = k.s - k.length / 2 - so - c.length / 2; if (g < gap) { gap = Math.max(0.3, g); lead = k.v; } break; }
      }
    }
    let stop = 1e9, halt = 1e9;
    if (c.dparkS > 0) {                                                // on its way to double park: stops there
      const left = c.dparkS - c.s;
      if (left < 0.8 && c.v < 0.3) { c.dpark = c.dparkFor; c.dparkS = 0; stats.parked++; } else stop = Math.max(0.01, left);
    }
    if (c.dpark > 0) { stop = 0.01; if ((c.dpark -= dt) <= 0) c.dpark = 0; }
    const calls = stops(c);
    if (calls && c.halt < calls.length) {
      halt = calls[c.halt] - c.s - c.length / 2;
      if (c.v < 0.25 && halt < 1.6) { if (!c.wait) c.wait = STAND * (0.7 + 1.1 * rnd()); if ((c.wait -= dt) <= 0) { c.wait = 0; c.halt++; halt = 1e9; } }
      else if (halt < -2) { c.halt++; c.wait = 0; halt = 1e9; }
    }
    const parks = c.dpark > 0 || (c.dparkS > 0 && c.dparkS - c.s < 14);
    if (c.body.kerb || c.over || parks) c.over += ((halt < 16 && c.body.kerb ? OVER : parks ? 0.35 : 0) - c.over) * Math.min(1, dt * Math.min(1.2, c.v * 0.35));   // (a double parked van as near the parked cars as it gets)
    if (p.lane) {
      const lane = p.lane, d = lane.stop - c.s - c.length / 2, bends = p.bends;
      if (bends) for (let k = 0; k < bends.length; k += 3) if (c.s < bends[k + 1] + 1 && bends[k] - c.s < 60) want = Math.min(want, Math.sqrt(bends[k + 2] * bends[k + 2] + 2 * 1.6 * Math.max(0, bends[k] - c.s)));
      if (!c.next && lane.turns.length && p.len - c.s < 40) choose(c);   // a way that wasn't there: its tile may have come since
      // a bend ahead on this lane that it shares with the other way, or the one beyond the junction: one way at a time
      const there = c.nar && c.narLeft < 0 ? c.nar : null, e = extra(c);
      let bend: Nar | null = null, blocked = false;
      if (!c.nar || there) {
        if (lane.narrow) for (const n of lane.narrow) if ((n.sec === there && c.s < n.to + e) || (n.from - e > c.s - 0.6 && n.from - e - c.s < (c.v * c.v) / (2 * DEC) + 8)) { bend = n; break; }   // (one that waits may have crept up to it)
        if (bend) { if (!claim(c, bend, bend.to + e - c.s)) { stop = Math.max(0.01, bend.from - e - 0.5 - c.s); blocked = true; } }
        else if (there && !(i === 0 && c.next && !c.go && entry(c)?.sec === there)) loose(c);   // no longer on its way to the one it waited for
      }
      if (i === 0 && c.next) {
        if (!c.go) {
          if (d < 40 && !c.since) c.since = now;
          c.stood = c.v < 0.25 && d < 2.6 ? c.stood + dt : c.stood;
          const reach = (c.v * c.v) / (2 * DEC) + 7, n = bend || (c.nar && c.narLeft >= 0) ? null : entry(c);
          if (d < reach && halt > 1e8 && !blocked && may(c, lane.stop) && (!n || claim(c, n, p.len - c.s + c.next.len - c.next.turn!.skip + n.to + e))) { c.go = true; hold(c.next, c); }
          else if (d < reach && (full || heldUp) && c.v < 0.2 && (c.stuck += dt) > 14 && lane.turns.length > 1) { choose(c); c.stuck = 6; }   // jammed that way: another one
          if (!c.go) stop = Math.min(stop, Math.max(0.01, d));
        }
        if (c.next) {
          const v = c.next.speed;
          want = Math.min(want, Math.sqrt(v * v + 2 * 1.6 * Math.max(0, p.len - c.s)));
          if (c.go) beyond(c, p.len - c.s);
        }
      } else if (!c.next) want = Math.min(want, 0.5 + Math.sqrt(2 * 1.6 * Math.max(0, p.len - c.s)));
      else if (lane.fast && !c.go && !c.next.turn!.to?.lane!.fast) stop = Math.min(stop, Math.max(0.01, d));   // fast behind one at a freeway's end: ready to stop at the line too, as it may be the first there any moment
    } else {
      const to = p.turn!.to!.on, last = to.length ? to[to.length - 1] : null;
      if (last) { const g = p.len - c.s + last.s - last.length / 2 - c.length / 2; if (g < gap) { gap = g; lead = last.v; } }
      for (const o2 of p.turn!.from.lane!.turns) {                         // the car in front may just have turned another way
        if (o2 === p || !o2.on.length) continue;
        const k = o2.on[o2.on.length - 1];
        if (k.s >= c.s && k.s - k.length / 2 < 5 && k.s - c.s < 12) { const g = k.s - k.length / 2 - c.s - c.length / 2; if (g < gap) { gap = Math.max(0.3, g); lead = k.v; } }
      }
    }
    // whoever is ahead on the own way is followed, whatever lane it is on
    const i0 = Math.floor((c.x - 20) / CELL), i1 = Math.floor((c.x + 20) / CELL), k0 = Math.floor((c.z - 20) / CELL), k1 = Math.floor((c.z + 20) / CELL);
    for (let k = k0; k <= k1; k++) for (let j = i0; j <= i1; j++) for (let n = first[(k & (ROW - 1)) * ROW + (j & (ROW - 1))]; n >= 0; n = after[n]) { const o2 = pool[n]; if (o2 !== c && o2.path !== p) behind(c, o2); }
    if (road.me.on) guest(c, road.me);
    if (road.her.on) guest(c, road.her);
    for (let k = 0; k < road.feet.n; k++) guest(c, road.feet.list[k]);
    if (others && others.n && now >= c.metFree) {
      const saved = gap, savedLead = lead, O = others, R = 6 + c.v * 2.4 + c.length / 2 + OTHER_REACH;
      // those in the cells round it
      const i0 = Math.floor((c.x - R) / CELL), i1 = Math.floor((c.x + R) / CELL), k0 = Math.floor((c.z - R) / CELL), k1 = Math.floor((c.z + R) / CELL);
      for (let k = k0; k <= k1; k++) for (let j = i0; j <= i1; j++) for (let n = O.first[(k & (ROW - 1)) * ROW + (j & (ROW - 1))]; n >= 0; n = O.after[n]) meet(c, O.list[n]);
      // two that wait for each other: after a while this one goes anyhow, for a few seconds
      const by = met as Car | null;
      c.metBy = by ? by.id : -1;
      if (by && c.v < 0.2) { if ((c.metWait += dt) > MET_WAIT && by.metBy === c.id && by.v < 0.2) { c.metWait = 0; c.metFree = now + 4; gap = saved; lead = savedLead; } }
      else c.metWait = 0;
    }
    // moved over to pass somebody of the other sim, and back: as fast as it drives allows
    if (c.shy || c.shyWant) { c.shy += (c.shyWant - c.shy) * Math.min(1, dt * (0.3 + c.v * 0.25)); if (Math.abs(c.shy) < 0.005 && !c.shyWant) c.shy = 0; }
    const free = 1 - (c.v / Math.max(0.5, want)) ** 4;
    let a = ACC * (free - (gap < 1e8 ? pull(c.v, gap, lead, GAP) : 0));
    if (halt < 1e8) stop = Math.min(stop, Math.max(0.01, halt));
    if (stop < 1e8) a = Math.min(a, ACC * (free - pull(c.v, stop + 0.9, 0, 1.0)));
    c.a += (Math.max(-7, Math.min(ACC, a)) - c.a) * Math.min(1, dt * 8);
  };

  // ---- moving on (sim.ts move())
  const move = (c: Car, dt: number): void => {
    const v = Math.max(0, c.v + c.a * dt), ds = ((c.v + v) / 2) * dt;
    c.s += ds;
    for (let i = c.tail.length - 1; i >= 0; i--) if ((c.tailLeft[i] -= ds) <= 0) { out(c.tail[i].held, c); c.tail.splice(i, 1); c.tailLeft.splice(i, 1); }
    if (c.nar && c.narLeft >= 0 && (c.narLeft -= ds) <= 0) loose(c);
    if (c.lcFrom && c.s - c.base / 2 >= c.lcS0 + c.lcLen) { c.lcFrom = null; c.lcWant = 0; c.lcAt = 0; }   // over
    c.brake = c.a < -0.5 || (v < 0.3 && c.v < 0.3);
    c.v = v;
    while (c.s > c.path.len) {
      const p = c.path;
      let to: Path;
      if (p.lane) {
        if (!c.next) {                                                     // at an end of the map, or a way not here yet: gone where nobody sees it, else it waits
          if (p.lane.portal & 1 || !seen(c.x, c.z, Math.hypot(c.x - EX, c.z - EZ))) { drop(c); return; }   // into a tunnel or off the map it is gone anyhow
          c.s = p.len; c.v = 0; break;
        }
        if (!c.go) { c.s = p.len; c.v = 0; break; }
        to = c.next;
      } else to = p.turn!.to!;
      out(p.on, c);
      if (c.lcFrom) { c.lcFrom = null; c.lcWant = 0; c.lcAt = 0; }
      if (p.turn) { c.tail.push(p); c.tailLeft.push(c.length / 2 + p.turn.clear); }   // the junction is free again once the tail is out, and out of the way
      c.s -= p.len - (p.turn ? p.turn.skip : 0); c.prev = p; c.path = to;
      const n = to.on; n.push(c);
      for (let i = n.length - 1; i > 0 && n[i].s > n[i - 1].s; i--) { const t = n[i]; n[i] = n[i - 1]; n[i - 1] = t; }
      if (to.lane) { c.next = null; c.lcWant = 0; c.lcWhy = 0; c.lcAt = 0; c.lcTo = null; c.lcTurn = null; c.dparkS = 0; choose(c, true); c.halt = 0; c.wait = 0; }
    }
  };

  // ---- where it is (sim.ts spot(), place())
  const aside = (p: Path, s: number, off: number[] | null, k: number, out: Spot): void => { at(p, s, out); const by = beside(off, k); out.x += out.dz * by; out.z -= out.dx * by; };
  const spot = (c: Car, s: number, out: Spot): void => {
    const p = c.path, n = p.turn ? p : c.next, l = p.turn ? p : c.prev;
    let w = p.turn ? s : s - p.len;
    if (n && w > 0 && (n !== p || w > n.len)) {
      if (n !== p && w <= n.len) return at(n, w, out);
      w += n.turn!.skip - n.len;
      return aside(n.turn!.to!, w, n.turn!.trail, w, out);
    }
    const t = l ? l.turn : null;
    if (t) {
      w = p.turn ? s : s + l!.len - t.skip;
      if (w < 0) return aside(t.from, t.from.len + w, t.lead, -w, out);
      if (p.turn || w < l!.len) return at(l!, w, out);
      if (t.trail && s < t.trail.length) return aside(p, s, t.trail, s, out);
    }
    if (n && n.turn!.lead && p.len - s < 16) return aside(p, s, n.turn!.lead, p.len - s, out);
    at(p, s, out);
  };
  const place = (c: Car): void => {
    const h = c.base / 2;
    spot(c, c.s + h, f);
    spot(c, c.s - h, r);
    if (c.lcFrom) { const a = lcShift(c, c.s + h), b = lcShift(c, c.s - h); f.x += f.dz * a; f.z -= f.dx * a; r.x += r.dz * b; r.z -= r.dx * b; }   // moving over
    const dx = f.x - r.x, dz = f.z - r.z, l = Math.hypot(dx, dz) || 1, turn = Math.atan2(f.dx * dz - f.dz * dx, f.dx * dx + f.dz * dz), side = c.side + c.over - c.shy;
    c.x = (f.x + r.x) / 2 + (dz / l) * side; c.z = (f.z + r.z) / 2 - (dx / l) * side;
    c.heading = Math.atan2(dx, dz); c.hx = dx / l; c.hz = dz / l;
    c.steer = -turn;
    const t = c.path.turn ?? (c.next ? c.next.turn : null), way = t ? t.way : STRAIGHT;
    c.blink = way === LEFT || way === BACK ? -1 : way === RIGHT ? 1 : 0;
    if (c.path.lane && c.path.len - c.s > 45) c.blink = 0;
    if (c.over > 0.12) c.blink = c.wait > 1.5 || (c.v > 0.3 && c.a < 0) ? 1 : -1;   // to the kerb, and out again
    if (c.lcWant && (c.lcFrom || c.lcAt)) c.blink = c.lcWant;                       // to the lane beside it
    if (c.dpark > 0 || (c.dparkS > 0 && c.dparkS - c.s < 12)) c.blink = 2;          // hazards
  };

  /** The ground under the car `s` metres along its path, on its way before or after. */
  const ground = (c: Car, s: number, k: number): number => {
    const p = c.path;
    if (s > p.len) { const n = p.turn ? p.turn.to : c.next; if (n) return yOn(n, s - p.len + (p.turn ? p.turn.skip : 0), k); }
    else if (s < 0 && c.prev) return yOn(c.prev, c.prev.len + s, k);
    return yOn(p, s, k);
  };
  /** Stands on its four wheels; springs even out the road, the nose dips when braking, the body leans out of a bend (traffic.ts pose()); after a step of dt seconds. */
  const pose = (c: Car, dt: number, born: boolean): void => {
    // far away the middle of the road will do (no leaning to the side)
    const b = c.base / 2, near = born || c.d2 < WHEELS_AT, fl = ground(c, c.s + b, near ? 0 : 1), fr = near ? ground(c, c.s + b, 2) : fl, rl = ground(c, c.s - b, near ? 0 : 1), rr = near ? ground(c, c.s - b, 2) : rl;
    const a = born ? 0 : Math.max(-6, Math.min(3, (c.v - c.pv) / dt)), two = dt > TICK * 1.5, k9 = two ? K9_2 : K9, k22 = two ? K22_2 : K22;
    c.pv = c.v;
    const slope = clamp(Math.atan2((fl + fr - rl - rr) / 2, c.base), 0.42), lean = clamp(Math.atan2((fl + rl - fr - rr) / 2, 1.56), 0.26), sideways = (c.v * c.v * Math.tan(c.steer)) / c.base;
    const pitch = -slope - 0.0065 * a, roll = c.body.bike ? -Math.atan(clamp(sideways, LEAN_MOST) / 9.81) : -lean + 0.006 * clamp(sideways, 6), mean = (fl + fr + rl + rr) / 4;   // (a rider leans into a bend)
    if (born) { c.pitch = pitch; c.roll = roll; c.y = mean; }
    c.pitch += (pitch - c.pitch) * k9; c.roll += (roll - c.roll) * k9; c.y += (mean - c.y) * k22;
    // the oldest of the three poses becomes the newest
    const P = c.pa, P0 = c.pc;
    c.pa = c.pb; c.pb = P0; c.pc = P; c.ta = c.tb; c.tb = c.tc;
    // a car's wheels turn by so much; a bicycle keeps the metres ridden instead (its wheels and cranks turn with them, drawn)
    let spin = c.body.bike ? (born ? c.ridden : P0[7] + c.v * dt) : P0[7] + (c.v * dt) / c.body.radius;
    if (spin > 62.83 && !c.body.bike) { spin -= 62.83; P0[7] -= 62.83; c.pa[7] -= 62.83; }
    if (c.body.bike) c.ridden = spin;
    P[0] = c.x; P[1] = c.y; P[2] = c.z; P[3] = c.heading; P[4] = c.pitch; P[5] = c.roll; P[6] = clamp(c.steer, 0.6); P[7] = born && !c.body.bike ? 0 : spin;
    if (born) { P0.set(P); c.pa.set(P); }
    // it stands still (its matrices kept) once its last three poses are the same
    const same = Math.abs(P[0] - P0[0]) + Math.abs(P[1] - P0[1]) + Math.abs(P[2] - P0[2]) + Math.abs(P[3] - P0[3]) + Math.abs(P[4] - P0[4]) + Math.abs(P[5] - P0[5]) + Math.abs(P[6] - P0[6]) + Math.abs(P[7] - P0[7]) < 1e-6;
    const rest = same && (c.same || born);
    c.same = same;
    if (!rest || !c.rest) c.drawn = false;
    c.rest = rest;
  };

  // ---- coming and going
  const sort = (): void => {
    first.fill(-1);
    for (let i = 0; i < N; i++) { const c = pool[i]; if (!c.live) continue; const k = (Math.floor(c.z / CELL) & (ROW - 1)) * ROW + (Math.floor(c.x / CELL) & (ROW - 1)); after[i] = first[k]; first[k] = i; }
  };
  /** Somewhere on a lane of a tile near the eye, where nobody sees it come (anywhere when `anyhow`), with room: a car is added there; a transit vehicle when `transit`. */
  const tryAdd = (ex: number, ez: number, anyhow: boolean, transit: boolean): boolean => {
    let c: Car | null = null;
    for (const k of pool) if (!k.live && k.gone !== frame) { c = k; break; }      // a place given up this frame stays empty for it (the picture's memory)
    if (!c || !near.length) return false;
    let lane: Path | null = null, line = -1, body: Body;
    if (transit) {
      let n = 0;
      for (const t of near) n += t.transit.length;
      if (!n) return false;
      let x = Math.floor(rnd() * n);
      for (const t of near) { if (x < t.transit.length) { [lane, line] = t.transit[x]; break; } x -= t.transit.length; }
      if (line < 0) return false;
      const list = kindOf[line], kind = routes[line].kind;
      if (!list.length || kinds[kind] >= CAP[kind]) return false;
      body = list[Math.floor(rnd() * list.length)];
    } else {
      let sum = 0;
      for (const t of near) sum += t.total;
      if (sum <= 0) return false;
      let x = rnd() * sum, t: Tile = near[0];
      for (const u of near) { t = u; if ((x -= u.total) < 0) break; }
      const y = rnd() * t.total, cum = t.cum;
      let lo = 0, hi = cum.length - 1;
      while (lo < hi) { const m = (lo + hi) >> 1; if (cum[m] <= y) lo = m + 1; else hi = m; }
      lane = t.lanes[lo];
      body = draw();
      if (vans.length && lane.lane!.lc && !lane.lane!.rc) { at(lane, lane.len / 2, o); if (rnd() < DPARK_VANS * dparkHere(o.x, o.z)) body = vans[Math.floor(rnd() * vans.length)]; }
    }
    if (!lane) return false;
    // somewhere behind its stop line and out of the box at its start, the whole body
    const l = lane.lane!, half = body.length / 2, lo = Math.max(l.box, 2, l.onto) + half, hi = Math.min(l.stop, lane.len) - half - 1;
    if (hi < lo) return false;
    let s = lo + rnd() * (hi - lo);
    at(lane, s, o);
    let d = Math.hypot(o.x - ex, o.z - ez), out = false;
    if (!anyhow && l.portal & 2 && !hidden(o.x, o.z, d)) { s = lo; at(lane, s, o); d = Math.hypot(o.x - ex, o.z - ez); out = true; }   // out of a tunnel or onto the map, seen or not
    if (d > ALIVE - 20) return false;
    if (!anyhow && !out && !hidden(o.x, o.z, d)) return false;
    if (anyhow && d > GONE && (o.x - ex) * o.dx + (o.z - ez) * o.dz > 0.3 * d && !seen(o.x, o.z, d)) return false;   // not where it would go again at once (populate)
    if (!anyhow && d > SEEN && (ex - o.x) * o.dx + (ez - o.z) * o.dz < 0.2 * d && rnd() < 0.7) return false;   // mostly cars that come this way
    for (const k of lane.on) if (Math.abs(k.s - s) < (k.length + body.length) / 2 + 4) return false;
    for (const n of l.narrow ?? []) { const e = Math.max(0, half - NARROW_HALF); if (s > n.from - e - 1 && s < n.to + e + 1) return false; }   // not in a bend that is one way at a time
    for (const k of pool) if (k.live && (k.x - o.x) ** 2 + (k.z - o.z) ** 2 < ((k.length + body.length) / 2 + 3) ** 2) return false;   // nor on anybody of another lane
    if (others) for (let k = 0; k < others.n; k++) { const g = others.list[k]; if ((g.x - o.x) ** 2 + (g.z - o.z) ** 2 < (g.length / 2 + half + 2) ** 2) return false; }   // nor on anybody of the other sim
    if (road.me.on && (o.x - road.me.x) ** 2 + (o.z - road.me.z) ** 2 < 10 * 10) return false;   // not on top of the coupe
    if (road.her.on && (o.x - road.her.x) ** 2 + (o.z - road.her.z) ** 2 < 6 * 6) return false;
    // as fast as it can still stop behind whoever is ahead on its lane, or at its stop line
    let room = l.stop - s - half;
    for (const k of lane.on) if (k.s > s) room = Math.min(room, k.s - k.length / 2 - s - half - GAP);
    for (const n of l.narrow ?? []) if (n.from > s) room = Math.min(room, n.from - Math.max(0, half - NARROW_HALF) - s - 0.5);
    add(c, lane, s, body, line, Math.sqrt(2 * DEC * 0.7 * Math.max(0, room)));
    return true;
  };
  const populate = (ex: number, ez: number): void => {
    for (const c of pool) {
      if (!c.live) continue;
      if (c.v >= 0.3) c.still = now;
      const d = Math.hypot(c.x - ex, c.z - ez);
      if (d > ALIVE) { drop(c); continue; }
      if (seen(c.x, c.z, d)) continue;                                      // never taken away where one sees it
      const off = (c.x - ex) * c.hx + (c.z - ez) * c.hz;
      if ((d > GONE && off > 0.3 * d) || (now - c.still > JAM && d > CLOSE)) drop(c);   // gone away, or part of a jam nobody sees
      else if (c.line >= 0 && c.path.lane && !c.route!.has(c.path.id)) drop(c);        // a bus off its line
      else if (live > want && d > NEAR && off > 0) drop(c);                // fewer at night: those driving off
    }
    let transit = CAP.bus + CAP.streetcar + CAP.cable - kinds.bus - kinds.streetcar - kinds.cable;
    for (let tries = live < want * 0.8 ? 24 : 6; tries > 0 && live < want; tries--) {
      const tr = transit > 0 && (tries & 3) === 0;
      if (tr) transit--;
      tryAdd(ex, ez, false, tr);
    }
  };

  // ---- one step of a quarter of the cars (of those far away, half of them: places 0-3, 8-11, ... in one step, 4-7, 12-15, ... in the next)
  let ticks = 0;
  const quarter = (k: number, ex: number, ez: number): void => {
    if (k === 0) { if (filled) populate(ex, ez); ticks++; }
    sort();
    for (let i = k; i < N; i += 4) {
      const c = pool[i];
      if (!c.live || c.hid || (c.slow && ((i >> 2) & 1) !== (ticks & 1))) continue;
      const dt = Math.min(2 * TICK, Math.max(TICK, now - c.tc));
      think(c, dt);
      move(c, dt);
      if (!c.live) continue;
      place(c);
      pose(c, dt, false);
      c.tc = now;
    }
  };
  /**
   * The first cars, and those after a jump: anywhere round the eye, over some twenty frames, FILL_UNITS of work in each (a step of a car is one, a car put
   * in three, a place tried for one half: under 2 ms without a compiler). Those the eye doesn't see are there at once; those it sees drive FILL_WARM seconds
   * first (a second where all of the group is beyond FILL_FAR; those beyond 125 m in steps twice as long, as later), FILL_GROUP at a time, the farthest
   * first, and are shown when their group has: of those nearer than FILL_NEAR (and some metres more, as the picture lags) only the ones that stand then, in a
   * queue. While a group drives its first seconds the others stand where they are.
   */
  const FILL_UNITS = 70, FILL_GROUP = 12, FILL_NEAR = 65, FILL_WARM = 3, FILL_FAR = 150;
  let filled = false, filling = false, hiding = false, warming = false, fillTries = 0, fillAt = 0, fillTick = 0;
  const fillGroups: Car[][] = [];
  const fill = (ex: number, ez: number, t: number): void => {
    if (!filling) { filling = true; warming = false; fillTries = N * 8; fillGroups.length = 0; }
    let units = FILL_UNITS;
    if (fillTries > 0) {
      hiding = true;
      while (units > 0 && fillTries > 0 && live < want) { const was = live; tryAdd(ex, ez, true, (fillTries-- & 7) === 0); units -= live > was ? 3 : 0.5; }
      hiding = false;
      if (fillTries > 0 && live < want) return;
      fillTries = 0;
      // in groups: those out of sight now, the rest by how far, the farthest first
      const shown: Car[] = [];
      for (const c of pool) {
        if (!c.live || !c.hid) continue;
        const d = Math.hypot(c.x - ex, c.z - ez);
        c.d2 = d * d;
        if (seen(c.x, c.z, d)) shown.push(c); else c.hid = false;
      }
      shown.sort((a, b) => b.d2 - a.d2);
      const nearer = shown.findIndex((c) => c.d2 < FILL_NEAR * FILL_NEAR), cut = nearer < 0 ? shown.length : nearer;
      for (let i = 0; i < cut; i += FILL_GROUP) fillGroups.push(shown.slice(i, Math.min(cut, i + FILL_GROUP)));
      if (cut < shown.length) fillGroups.push(shown.slice(cut));
    }
    while (fillGroups.length && units > 0) {
      const g = fillGroups[0];
      if (!warming) {                                                       // its first seconds begin FILL_WARM before now
        warming = true; fillAt = t - (g[g.length - 1].d2 > FILL_FAR * FILL_FAR ? 1 : FILL_WARM); fillTick = 0;
        for (const c of g) { c.still = fillAt; c.tc = fillAt; c.tb = fillAt - TICK; c.ta = fillAt - 2 * TICK; }
      }
      while (units > 0 && fillAt + TICK <= t) {
        fillAt += TICK; now = fillAt; T = data.start + now; fillTick++;
        sort(); units--;
        for (const c of g) {
          if (!c.live || (c.far && (fillTick & 1))) continue;
          const dt = c.far ? 2 * TICK : TICK;
          think(c, dt); move(c, dt);
          if (!c.live) continue;
          place(c); pose(c, dt, false); c.tc = now; units--;
        }
      }
      now = t; T = data.start + t;
      if (fillAt + TICK <= t) break;                                         // on in the next frame
      for (const c of g) {
        if (!c.live) continue;
        const d = Math.hypot(c.x - ex, c.z - ez);
        if (d < FILL_NEAR && c.v >= 0.3 && seen(c.x, c.z, d)) drop(c); else c.hid = false;
      }
      fillGroups.shift(); warming = false;
    }
    if (!fillGroups.length && fillTries === 0) { filled = true; filling = false; }
  };

  // ---- lenses: the heads nearest the eye, a place each for as long as they are near
  const cand: Head[] = [];
  let lensAt = -1;
  const aim = (ex: number, ez: number): void => {
    for (let s = 0; s < LENSES; s++) {
      const h = lensOf[s];
      if (!h) continue;
      h.d2 = (h.x - ex) ** 2 + (h.z - ez) ** 2;
      if (h.d2 > (LENS_NEAR + 20) ** 2) { lensOf[s] = null; h.slot = -1; lensFreed[s] = frame; }
    }
    cand.length = 0;
    for (const t of near) {
      if (t.d > LENS_NEAR) break;
      for (const h of t.heads) { if (h.slot >= 0) continue; h.d2 = (h.x - ex) ** 2 + (h.z - ez) ** 2; if (h.d2 < LENS_NEAR * LENS_NEAR) cand.push(h); }
    }
    cand.sort((a, b) => a.d2 - b.d2);
    let s = 0;
    for (const h of cand) {
      while (s < LENSES && (lensOf[s] || lensFreed[s] === frame)) s++;
      if (s < LENSES) { lensOf[s] = h; h.slot = s; continue; }
      // none free: the farthest gives its place up if this one is much nearer (taken the next time: a place given up stays empty for a frame)
      let far = -1;
      for (let k = 0; k < LENSES; k++) { const g = lensOf[k]; if (g && (far < 0 || g.d2 > lensOf[far]!.d2)) far = k; }
      if (far >= 0 && lensOf[far]!.d2 > h.d2 * 2.5) { lensOf[far]!.slot = -1; lensOf[far] = null; lensFreed[far] = frame; }
      break;
    }
  };

  const bk1 = data.bike ?? null;
  const driving = bodies.some((b) => b.driver), lensBase = N * PER + (driving ? DRIVERS : 0), sparkAt = lensBase + (data.forms && Object.keys(data.forms).length ? LENSES : 0), own = sparkAt + (data.spark ? SPARKS : 0);
  // the riders: a sim of their own after this one's places; each sees the other's near the eye (cars: what the riders see of the cars; riders: what this one sees of them)
  const bk = data.bikes, cars: Others = { n: 0, list: [], first: new Int16Array(ROW * ROW).fill(-1), after: new Int16Array(N) }, riderView: Others = { n: 0, list: [], first: new Int16Array(ROW * ROW).fill(-1), after: new Int16Array(128) };
  const riders = !inner && bk && bk.bodies?.length && bk.tiles?.length
    ? start({ bodies: bk.bodies, paints: data.paints, clear: data.clear, start: data.start, cars: Math.min(MOST_RIDING, bk.cars ?? MOST_RIDING), night: bk.night, tiles: bk.tiles, drivers: [], bike: bk.bike } satisfies Data, clock, `${files}.bikes`, cars, true)
    : null;
  if (riders) others = riderView;
  const slots = own + (riders ? riders.slots : 0);
  const putRider = ((slot: number, mesh: string, m: ArrayLike<number>, x?: number, tint?: number) => outer!(own + slot, mesh, m, x, tint)) as Put;
  let outer: Put | null = null;
  /** the sparks' own chance (not the cars': what they do doesn't hang on how many frames there are); scratch for a spark's matrix; the cars whose spark is lit */
  let sparkSeed = 3;
  const sparkRnd = (): number => { sparkSeed = (sparkSeed * 1664525 + 1013904223) >>> 0; return sparkSeed / 4294967296; };
  const sparkM = new Float32Array(12), sparking: Car[] = [], flashes = Array.from({ length: SPARKS }, () => ({ pos: [0, 0, 0], dir: [0, -1, 0], lumens: SPARK.lumens, color: SPARK.color, angle: SPARK.angle }));
  /** who sits in which driver's place */
  const seats: (Car | null)[] = new Array(DRIVERS).fill(null), freed = new Int32Array(DRIVERS).fill(-1);
  let lamps = false, hour = 12, lastHour = -1, next = 0, k = 0, lastX = 0, lastZ = 0, any = false, lastT = 0;
  const beams = Array.from({ length: LAMPS * 2 }, () => ({ pos: [0, 0, 0], dir: [0, 0, 1], lumens: LAMP.lumens, color: LAMP.color, angle: LAMP.angle })), best: Car[] = [];
  T = data.start;

  const mover = {
    slots,
    /** for tests: lane changes so far */
    stats,
    /** for tests: what the car in each place is doing */
    look: (i: number) => { const c = pool[i]; return c && c.live ? { id: c.id, kind: c.body.kind, path: c.path.id, lane: !!c.path.lane, s: +c.s.toFixed(2), len: +c.path.len.toFixed(2), stop: c.path.lane ? c.path.lane.stop : -1, next: c.next ? c.next.id : -1, go: c.go, v: +c.v.toFixed(2), line: c.line, halt: c.halt, prev: c.prev ? c.prev.id : -1, from: c.lcFrom ? c.lcFrom.id : -1, want: c.lcWant, park: +c.dpark.toFixed(1), shy: +c.shy.toFixed(2), x: +c.x.toFixed(2), z: +c.z.toFixed(2) } : null; },
    riders,
    share(into: Others, r: number) {
      let n = 0;
      into.first.fill(-1);
      for (const c of pool) {
        if (!c.live || c.hid || (c.x - EX) * (c.x - EX) + (c.z - EZ) * (c.z - EZ) > r * r) continue;
        const k = (Math.floor(c.z / CELL) & (ROW - 1)) * ROW + (Math.floor(c.x / CELL) & (ROW - 1));
        into.list[n] = c; into.after[n] = into.first[k]; into.first[k] = n; n++;
      }
      into.n = n;
    },
    step(time: number, _dt: number, eye: [number, number, number], put: Put) {
      const t = time, ex = eye[0], ez = eye[2];
      outer = put;
      frame++;
      EX = ex; EZ = ez;
      if (any && Math.hypot(ex - lastX, ez - lastZ) > JUMP) { for (const c of pool) if (c.live) drop(c); filled = false; filling = false; }   // a jump: start anew
      lastX = ex; lastZ = ez; any = true;
      // tiles: a few paths of one that came, and every so often which should be here
      if (building) { if (build(building, BUDGET)) building = null; }
      else if (came.length) {
        const [key, d] = came.shift()!, [i, j] = key.split('_').map(Number);
        if (!tiles.has(key) && boxD(i, j, ex, ez) < FORGET) { building = newTile(key, i, j, d); if (build(building, BUDGET)) building = null; }
        else asked.delete(key);
      }
      if (frame % 8 === 1 || !filled) tend(ex, ez);
      if (!filled && !filling && ready) next = t;
      if (t - next > 1) next = t;                                         // after a long pause no catching up
      while (next <= t) { next += TICK / 4; now = next; T = data.start + now; if (filled || filling) quarter(k, ex, ez); k = (k + 1) & 3; }
      now = t; T = data.start + t;
      if (!filled && (filling || ready)) fill(ex, ez, t);
      if (Math.abs(time - lastHour) > 1) { hour = clock(); lastHour = time; lamps = hour > 16.9 || hour < 7.2; want = crowd(hour); }
      if (time - lensAt > 0.5 || time < lensAt) { lensAt = time; aim(ex, ez); }
      // cars: one step behind, between their last two
      const flash = (time * 1.6) % 1, fdt = Math.max(0, Math.min(0.1, t - lastT)), catchUp = CATCH * fdt;
      lastT = t;
      sparking.length = 0;
      let shown = inner ? road.count : 0;                              // the riders after the cars
      for (let i = 0; i < N; i++) {
        const c = pool[i];
        if (!c.live || c.hid) continue;
        // half the rate far away, once it is drawn two steps behind; the full rate at once when it comes near, its lag shrinking after
        if (c.d2 > FAR_AT) c.far = true; else if (c.d2 < NEARER_AT) c.far = false;
        if (c.far) { c.lag = Math.min(2 * TICK, c.lag + catchUp); c.slow = c.lag >= 2 * TICK - 1e-9; }
        else { c.lag = Math.max(TICK, c.lag - catchUp); c.slow = false; }
        // drawn at R: between the two poses on either side of it
        const R = t - c.lag, late = R >= c.tb, P0 = late ? c.pb : c.pa, P1 = late ? c.pc : c.pb, t0 = late ? c.tb : c.ta, t1 = late ? c.tc : c.tb, b = c.body, slot = i * PER, M = c.m[0], nearAt = b.bike ? PARTS_AT : WHEELS_AT;
        // a car that stood still over its last steps keeps the matrices it has, unless it came near or went far meanwhile
        const still = c.rest && c.drawn;
        if (still) c.d2 = (P1[0] - ex) * (P1[0] - ex) + (P1[2] - ez) * (P1[2] - ez);
        if (!still || c.near !== c.d2 < nearAt) {
          const A = still ? 1 : Math.max(0, Math.min(1, (R - t0) / (t1 - t0 || TICK)));
          let dh = P1[3] - P0[3];
          if (dh > Math.PI) dh -= 2 * Math.PI; else if (dh < -Math.PI) dh += 2 * Math.PI;
          const x = P0[0] + (P1[0] - P0[0]) * A, y = P0[1] + (P1[1] - P0[1]) * A, z = P0[2] + (P1[2] - P0[2]) * A, h = P0[3] + dh * A, pi = P0[4] + (P1[4] - P0[4]) * A, ro = P0[5] + (P1[5] - P0[5]) * A;
          c.d2 = (x - ex) * (x - ex) + (z - ez) * (z - ez);
          const sh = Math.sin(h), ch = Math.cos(h), sp = Math.sin(pi), cp = Math.cos(pi), sr = Math.sin(ro), cr = Math.cos(ro);
          const X0 = cr * ch + sr * sp * sh, X1 = sr * cp, X2 = -cr * sh + sr * sp * ch, Y0 = -sr * ch + cr * sp * sh, Y1 = cr * cp, Y2 = sr * sh + cr * sp * ch, Z0 = cp * sh, Z1 = -sp, Z2 = cp * ch;
          M[0] = X0; M[1] = Y0; M[2] = Z0; M[3] = x; M[4] = X1; M[5] = Y1; M[6] = Z1; M[7] = y; M[8] = X2; M[9] = Y2; M[10] = Z2; M[11] = z;
          const near = c.d2 < nearAt;
          c.near = near; c.drawn = c.rest;
          if (b.bike) { c.dLean = -ro; c.dPitch = pi; c.dRidden = P0[7] + (P1[7] - P0[7]) * A; if (bk1) cycle(c, near || !b.whole, bk1); }
          else if (b.wheel && b.hubs && (near || !b.whole)) {
            // wheels: spin about the axle; the front ones steer about their hub
            const st = P0[6] + (P1[6] - P0[6]) * A, sp0 = P0[7] + (P1[7] - P0[7]) * A;
            const cs = near ? Math.cos(sp0) : 1, ss = near ? Math.sin(sp0) : 0, ct = near ? Math.cos(st) : 1, sn = near ? Math.sin(st) : 0;
            for (let w = 0; w < 2; w++) {
              const hub = b.hubs[w], fl = hub[0] < 0 ? -1 : 1, W = c.m[1 + w];
              const a = ct * fl, cc = -sn * fl, d = ss * sn, e = ss * ct, g = cs * sn * fl, hh = -ss * fl, kk = cs * ct * fl;
              W[0] = a * X0 + cc * Z0; W[4] = a * X1 + cc * Z1; W[8] = a * X2 + cc * Z2;
              W[1] = d * X0 + cs * Y0 + e * Z0; W[5] = d * X1 + cs * Y1 + e * Z1; W[9] = d * X2 + cs * Y2 + e * Z2;
              W[2] = g * X0 + hh * Y0 + kk * Z0; W[6] = g * X1 + hh * Y1 + kk * Z1; W[10] = g * X2 + hh * Y2 + kk * Z2;
              W[3] = hub[0] * X0 + hub[1] * Y0 + hub[2] * Z0 + x; W[7] = hub[0] * X1 + hub[1] * Y1 + hub[2] * Z1 + y; W[11] = hub[0] * X2 + hub[1] * Y2 + hub[2] * Z2 + z;
            }
            const hub = b.hubs[2], W = c.m[3];
            W[0] = X0; W[4] = X1; W[8] = X2;
            W[1] = cs * Y0 + ss * Z0; W[5] = cs * Y1 + ss * Z1; W[9] = cs * Y2 + ss * Z2;
            W[2] = -ss * Y0 + cs * Z0; W[6] = -ss * Y1 + cs * Z1; W[10] = -ss * Y2 + cs * Z2;
            W[3] = hub[1] * Y0 + hub[2] * Z0 + x; W[7] = hub[1] * Y1 + hub[2] * Z1 + y; W[11] = hub[1] * Y2 + hub[2] * Z2 + z;
          }
        }
        // the driver, where a window lets one see in
        const at = b.driver;
        if (at && c.d2 < SEATED * 1.2) {
          const D = c.m[4];
          D[0] = M[0]; D[1] = M[1]; D[2] = M[2]; D[4] = M[4]; D[5] = M[5]; D[6] = M[6]; D[8] = M[8]; D[9] = M[9]; D[10] = M[10];
          D[3] = at[0] * M[0] + at[1] * M[1] + at[2] * M[2] + M[3]; D[7] = at[0] * M[4] + at[1] * M[5] + at[2] * M[6] + M[7]; D[11] = at[0] * M[8] + at[1] * M[9] + at[2] * M[10] + M[11];
        }
        // for the coupe to run into: where it is drawn
        if (shown < MOST_CARS && (road.me.on && (M[3] - road.me.x) * (M[3] - road.me.x) + (M[11] - road.me.z) * (M[11] - road.me.z) < 60 * 60 || road.her.on && (M[3] - road.her.x) * (M[3] - road.her.x) + (M[11] - road.her.z) * (M[11] - road.her.z) < 40 * 40)) {
          road.carY[shown] = M[7];
          const o = shown++ * 8, C = road.cars, hl = Math.sqrt(M[2] * M[2] + M[10] * M[10]) || 1, fx = M[2] / hl, fz = M[10] / hl;
          C[o] = M[3] + fx * b.mid; C[o + 1] = M[11] + fz * b.mid; C[o + 2] = b.length / 2; C[o + 3] = b.width / 2;
          C[o + 4] = fz; C[o + 5] = fx; C[o + 6] = c.hx * c.v; C[o + 7] = c.hz * c.v;
        }
        const lit = lamps && hour > 16.9 + c.dusk || lamps && hour < 7.2 - c.dusk, blinkOn = c.blink !== 0 && (flash + c.beat) % 1 < 0.5;
        // a rider: the lamp in front with the lamps, the one behind (as the left blinker) steady or flashing, as the rider has it
        const word = b.bike ? ((lit ? 1 << 31 : 0) | (lit && (c.id & 1 || (time * 2.6 + c.beat) % 1 < 0.45) ? 1 << 29 : 0)) >>> 0
          : (c.word | (c.brake ? 1 << 28 : 0) | (blinkOn && (c.blink < 0 || c.blink === 2) ? 1 << 29 : 0) | (blinkOn && c.blink > 0 ? 1 << 30 : 0) | (lit ? 1 << 31 : 0)) >>> 0;
        if (b.bike) {
          // a bicycle in its parts, the cranks and pedals going round (else as it stands, far away)
          if (bk1 && b.wheel && b.cranks && b.pedal && (c.near || !b.whole)) {
            put(slot, b.mesh, M, word); put(slot + 1, b.wheel, c.m[1], word); put(slot + 2, b.cranks, c.m[4], word); put(slot + 3, b.wheel, c.m[3], word);
            put(slot + 4, b.pedal, c.m[5], word); put(slot + 5, b.pedal, c.m[6], word);
          } else put(slot, bk1 && b.whole ? b.whole : b.mesh, M, word);
        }
        else if (!b.wheel || !b.rear) put(slot, b.mesh, M, word);
        else if (c.near || !b.whole) {
          put(slot, b.mesh, M, word);
          put(slot + 1, b.wheel, c.m[1], word);
          put(slot + 2, b.wheel, c.m[2], word);
          put(slot + 3, b.rear, c.m[3], word);
        } else put(slot, b.whole, M, word);
        // its spark: at night, more often in a junction and pulling away; flickering while it lasts
        if (b.pole) {
          c.sparkOn = false;
          if (lamps && c.d2 < SPARK_FAR * SPARK_FAR) {
            if (t >= c.sparkEnd && sparkRnd() < fdt * (!c.path.lane ? SPARK_TURN : c.a > 0.3 && c.v > 0.5 ? SPARK_PULL : SPARK_RUN)) { c.sparkEnd = t + SPARK_MIN + sparkRnd() * SPARK_MORE; c.sparkTurn = sparkRnd() * Math.PI * 2; }
            if (t < c.sparkEnd && sparkRnd() < 0.75 && sparking.length < SPARKS) { c.sparkOn = true; sparking.push(c); }
          }
        }
      }
      road.count = shown;
      // the riders on their bicycles, for moves/walkers.ts
      if (inner) {
        const R = road.riders;
        let n = 0;
        for (let i = 0; i < N && n < MOST_RIDERS; i++) {
          const c = pool[i];
          if (!c.live || c.hid || !c.body.bike) continue;
          const r = R.list[n++], M = c.m[0], hl = Math.hypot(M[2], M[10]) || 1;
          r.id = c.id; r.x = M[3]; r.y = M[7]; r.z = M[11]; r.hx = M[2] / hl; r.hz = M[10] / hl; r.lean = c.dLean; r.ridden = c.dRidden; r.size = c.size; r.pitch = c.dPitch;
        }
        R.n = n;
      }
      // sparks: at the shoe, turned about the car's upright by the spark's own angle
      for (let n = 0; n < sparking.length; n++) {
        const c = sparking[n], M = c.m[0], p = c.body.pole!, S = sparkM, co = Math.cos(c.sparkTurn), si = Math.sin(c.sparkTurn);
        for (let r = 0; r < 3; r++) { const o = r * 4; S[o] = M[o] * co - M[o + 2] * si; S[o + 1] = M[o + 1]; S[o + 2] = M[o] * si + M[o + 2] * co; S[o + 3] = M[o] * p[0] + M[o + 1] * p[1] + M[o + 2] * p[2] + M[o + 3]; }
        put(sparkAt + n, data.spark!, S);
      }
      // drivers: a car keeps its place while it is near; a newcomer gets a free one, or the one of the farthest if it is much nearer. A place given up this frame stays empty for it.
      for (let j = 0; j < DRIVERS; j++) { const c = seats[j]; if (c && (!c.live || c.d2 > SEATED * 1.2)) { c.seat = -1; seats[j] = null; freed[j] = frame; } }
      for (let i = 0; i < N; i++) {
        const c = pool[i];
        if (!c.live || c.hid || c.seat >= 0 || !c.body.driver || c.d2 >= SEATED) continue;
        let j = seats.indexOf(null);
        while (j >= 0 && freed[j] === frame) { const k = seats.indexOf(null, j + 1); j = k; }
        if (j < 0) {
          let far = -1;
          for (let k = 0; k < DRIVERS; k++) { const o2 = seats[k]; if (o2 && (far < 0 || o2.d2 > seats[far]!.d2)) far = k; }
          if (far < 0 || seats[far]!.d2 < c.d2 * 2) continue;
          seats[far]!.seat = -1; seats[far] = null; freed[far] = frame; continue;   // given up now, taken next frame
        }
        seats[j] = c; c.seat = j;
      }
      for (let j = 0; j < DRIVERS; j++) { const c = seats[j]; if (c && c.d2 < SEATED * 1.2) put(N * PER + j, c.who, c.m[4]); }
      // lenses: a car head as its plan says, a head for people on foot as its group's green: walk, then the count with the hand flashing, else the hand
      const base = lensBase, blink = Math.floor(T * 2) % 2;
      for (let s = 0; s < LENSES; s++) {
        const h = lensOf[s];
        if (!h) continue;
        const c = light(h.group), F = h.form, mesh = !h.ped ? F[c === GREEN ? 2 : c === YELLOW ? 1 : 0] : c !== GREEN ? F[4] : left > data.clear ? F[3] : blink ? F[5] : F[6];
        if (mesh) put(base + s, mesh, h.m);
      }
      // the riders: they see the cars as they are now; the cars see them in the next step
      if (riders) { mover.share(cars, SHARE); riders.step(time, _dt, eye, putRider); riders.share(riderView, SHARE); }
    },
    lights(add: Parameters<NonNullable<Mover["lights"]>>[0]) {
      if (!lamps) return;
      // the sparks first: they are few and brief, and light the street round them
      for (let n = 0; n < sparking.length; n++) {
        const c = sparking[n], M = c.m[0], q = c.body.pole!, p = flashes[n].pos;
        p[0] = M[0] * q[0] + M[1] * (q[1] - 0.12) + M[2] * q[2] + M[3]; p[1] = M[4] * q[0] + M[5] * (q[1] - 0.12) + M[6] * q[2] + M[7]; p[2] = M[8] * q[0] + M[9] * (q[1] - 0.12) + M[10] * q[2] + M[11];
        add(flashes[n]);
      }
      // the nearest cars with their lamps on, two beams each, a little down the road
      best.length = 0;
      for (const c of pool) {
        if (!c.live || c.hid || !(hour > 16.9 + c.dusk || hour < 7.2 - c.dusk)) continue;
        if (best.length < LAMPS) best.push(c);
        else if (c.d2 < best[LAMPS - 1].d2) best[LAMPS - 1] = c;
        else continue;
        for (let i = best.length - 1; i > 0 && best[i].d2 < best[i - 1].d2; i--) { const t = best[i]; best[i] = best[i - 1]; best[i - 1] = t; }
      }
      let n = 0;
      for (const c of best) {
        const M = c.m[0], fx = c.body.lamp[0], fy = c.body.lamp[1], fz = c.body.lamp[2];
        for (let side = -1; side <= 1; side += 2) {
          const l = beams[n++], sx = side * fx, p = l.pos, d = l.dir;
          p[0] = M[0] * sx + M[1] * fy + M[2] * fz + M[3]; p[1] = M[4] * sx + M[5] * fy + M[6] * fz + M[7]; p[2] = M[8] * sx + M[9] * fy + M[10] * fz + M[11];
          d[0] = M[2]; d[1] = M[6] - 0.03; d[2] = M[10];
          add(l);
        }
      }
    },
  };
  return mover satisfies Mover;
}
