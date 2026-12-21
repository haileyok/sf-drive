import { X0, X1, Z0, Z1 } from "./extent";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Observable } from "@babylonjs/core/Misc/observable";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";

const LAT = (37.775 * Math.PI) / 180;
const smooth = (a: number, b: number, v: number) => {
  const t = Math.min(1, Math.max(0, (v - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** How much light falls out of the shops at 17, 18, ... 31 o'clock, 1 being the mean from 19 to 23 h that the lamp map holds (pipeline/nightlight.py). */
const SHOPS = [2.29, 2.29, 1.81, 1.3, 0.93, 0.75, 0.34, 0.07, 0.07, 0.02, 0.01, 0.01, 0.01, 0.01, 0.4];

/**
 * Time of day and weather, the one place where day and night are computed.
 * Materials read the fields; subscribe to `onChange` for per-frame updates.
 */
/** how wet the streets get, evening after evening */
const WET = [0.62, 0.35, 0.9, 0.5];
/** how far the fog from the ocean comes in on the same evenings: 0.4 pours over Twin Peaks, 0.6 reaches the middle of the city, 0.8 covers it */
const MARINE = [0.42, 0.3, 0.64, 0.38];

export class Env {
  /** Solar time in hours, 0..24. */
  hours = 16.5;
  /** Day of the year; decides how high the sun gets. 265 = late September, the clearest weeks in SF. */
  day = 265;
  /** Real seconds for a full 24 h. */
  cycleSeconds = 720;
  paused = false;

  /** Unit vector towards the sun / the moon. */
  readonly sunDir = new Vector3(0, 1, 0);
  readonly moonDir = new Vector3(0, -1, 0);
  /** Linear colour of direct sunlight at ground level, already dimmed near the horizon. */
  readonly sunColor = new Color3(1, 1, 1);
  /** 0 by day, 1 at night. Street lights and windows follow it. */
  night = 0;
  /** Light from the shops at this hour, times what the lamp map has of it; and whether the map tells shops from porches (nightlight.py; older ones don't). */
  shops = 1;
  shopMap = false;
  /** its brightest colours stand for up to 192 lux instead of 32 (nightlight.py) */
  lampBent = false;
  /** 0 dry .. 1 soaked. */
  wetness = 0;
  /** The evenings bring damp air from the sea and some of them drizzle: the streets get wet after sunset and dry in the morning. Off when a wetness is asked for. */
  weather = true;
  /** The fog comes and goes by itself. Off when some amount of it is asked for. */
  tide = true;
  private evening = 0;
  /** Dust and salt in the air near the ground: 0 clear .. 1 thick. */
  fog = 0.15;
  /** How far the bank of fog has come in from the ocean (fog.ts): 0 none, 0.4 over the hills in the west, 1 over the whole city and the bay. */
  marine = 0.1;
  /** Baked street-light illuminance over the core (RGB, 1 m per pixel), or null until loaded. */
  lampMap: BaseTexture | null = null;
  /**
   * What the sky looks like from the street, same rectangle, half floats: R = share of the sky seen at the
   * ground, G = height in metres of the roofs around, B = ground elevation. Null until loaded.
   */
  skyMap: BaseTexture | null = null;
  /** Mean light (radiance) coming off the walls and pavement of a street: what reaches a spot from where it can't see sky. */
  readonly bounce = new Color3(0, 0, 0);
  /** The light of sky, walls and streets around the viewer (skyField.ts), or null until it's there; and where the viewer is. */
  field: BaseTexture | null = null;
  readonly eye = new Vector3();
  /** Stand-in for a block that isn't there. */
  blackBlock!: BaseTexture;
  /** Stand-in for maps that aren't loaded; set by the engine. */
  blackTexture!: BaseTexture;
  /** World rectangle covered by the lamp and sky maps: xmin, zmin, xmax, zmax. */
  readonly lampRect: [number, number, number, number] = [X0, Z0, X1, Z1];

  readonly onChange = new Observable<Env>();

  constructor() {
    this.update(0);
  }

  update(dt: number): void {
    if (!this.paused) {
      this.hours += (dt * 24) / this.cycleSeconds;
      if (this.hours >= 24) { this.hours -= 24; this.evening++; }
    }
    if (this.weather) {
      const h = this.hours, before = h < 12, k = (this.evening + (before ? WET.length - 1 : 0)) % WET.length;
      this.wetness = WET[k] * (before ? 1 - smooth(6, 9.5, h) : smooth(18.2, 20.5, h));
    }
    if (this.tide) {
      const h = this.hours, before = h < 12, k = (this.evening + (before ? MARINE.length - 1 : 0)) % MARINE.length;
      this.marine = 0.1 + (MARINE[k] - 0.1) * (before ? 1 - smooth(7.5, 11, h) : smooth(15.8, 19.5, h));
    }
    const decl = -0.4093 * Math.cos((2 * Math.PI * (this.day + 10)) / 365);
    this.dirAt(this.hours, decl, this.sunDir);
    this.dirAt((this.hours + 12.8) % 24, 0.25, this.moonDir);
    const el = this.sunDir.y; // sine of the elevation
    this.night = 1 - smooth(-0.1, 0.05, el);
    const o = Math.min(Math.max((this.hours < 12 ? this.hours + 24 : this.hours) - 17, 0), SHOPS.length - 1.001), i = Math.floor(o);
    this.shops = SHOPS[i] + (SHOPS[i + 1] - SHOPS[i]) * (o - i);
    // Cheap Rayleigh/Mie extinction along the slant path: white at noon, amber, then red at the horizon.
    const path = 1 / Math.max(0.035, el + 0.03);
    const vis = smooth(-0.02, 0.03, el);
    this.sunColor.set(Math.exp(-0.035 * path) * vis, Math.exp(-0.085 * path) * vis, Math.exp(-0.2 * path) * vis);
    this.onChange.notifyObservers(this);
  }

  /** Direction to a body at the given hour angle and declination; x east, y up, z north. */
  private dirAt(hours: number, decl: number, out: Vector3): void {
    const h = ((hours - 12) * Math.PI) / 12;
    const up = Math.sin(LAT) * Math.sin(decl) + Math.cos(LAT) * Math.cos(decl) * Math.cos(h);
    const east = -Math.cos(decl) * Math.sin(h);
    const north = Math.cos(LAT) * Math.sin(decl) - Math.sin(LAT) * Math.cos(decl) * Math.cos(h);
    out.set(east, up, north).normalize();
  }
}
