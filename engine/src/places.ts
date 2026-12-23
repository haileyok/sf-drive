/**
 * Known places to go to at once, for trying things and for a tour: `?at=castro` in the address, or the list on key T (main.ts). Each is a spot on a pavement with a view
 * (her feet; the camera comes behind her), and a lane nearby where the coupe waits. World coordinates, compass degrees (0 north, 90 east).
 * Found on round7's lines along the kerbs (data/walks.bin: the nearest pavement wide enough to the spot asked for) and its road graph (the outer lane nearest to it);
 * the views were chosen on the map, not yet in a picture.
 */
export interface Place { key: string; title: string; x: number; z: number; yaw: number; /** where the coupe waits: x, z, compass; null: where it waits anyway */ car: [number, number, number] | null }

export const PLACES: Place[] = [
  { key: "columbus", title: "Columbus Avenue", x: 825.197, z: 2152.654, yaw: 135, car: null },                                      // the Pyramid down the avenue (the first view, start.ts)
  { key: "union", title: "Union Square", x: 805.4, z: 1041.35, yaw: 296.2, car: [806.96, 1030.45, 261.8] },                          // from Geary and Stockton over the square
  { key: "ferry", title: "Ferry Building", x: 1894.16, z: 1845.03, yaw: 46.0, car: [1909.9, 1859.0, 138.4] },                       // the clock tower at the end of Market
  { key: "cityhall", title: "City Hall", x: -192.84, z: 102.31, yaw: 273.7, car: [-201.76, 100.82, 350.5] },                        // its front and dome from Polk Street
  { key: "alamo", title: "Alamo Square", x: -1531.55, z: -270.88, yaw: 72.9, car: [-1524.36, -313.94, 80.5] },                      // the row on Steiner from the park
  { key: "castro", title: "Castro", x: -1675.92, z: -1849.28, yaw: 29.3, car: [-1661.58, -1847.99, 354.9] },                        // the theatre up Castro Street
  { key: "corona", title: "Corona Heights", x: -2210.67, z: -1445.27, yaw: 54.9, car: [-2202.56, -1453.49, 45.4] },                 // downtown far off
  { key: "twinpeaks", title: "Twin Peaks", x: -2771.44, z: -2507.73, yaw: 49.6, car: [-2696.24, -2445.61, 318.7] },                // over the whole city
  { key: "dolores", title: "Mission Dolores", x: -882.53, z: -1562.34, yaw: 258.5, car: [-890.15, -1563.0, 355.0] },                // the basilica and the mission across Dolores; the coupe beside the parked row
];

export const placeOf = (key: string | null | undefined): Place | null => PLACES.find((p) => p.key === key) ?? null;
/** the place `?at=` names in the address, if any */
export const startPlace = (): Place | null => (typeof location === "undefined" ? null : placeOf(new URLSearchParams(location.search).get("at")));

/** Where the camera stands so that she, put 3 m ahead and 0.6 m to its right (main.ts), stands on the place: world x, z, compass. */
export function eyeFor(p: Place): { x: number; z: number; yaw: number } {
  const a = (p.yaw * Math.PI) / 180;
  return { x: p.x - Math.sin(a) * 3 - Math.cos(a) * 0.6, z: p.z - Math.cos(a) * 3 + Math.sin(a) * 0.6, yaw: p.yaw };
}

/** The list on key T: a small panel; a number or a click goes there, T or Escape closes it. `go` is called with the place. */
export class Menu {
  private readonly el: HTMLDivElement;
  open = false;
  constructor(private readonly go: (p: Place) => void) {
    const el = (this.el = document.createElement("div"));
    el.style.cssText = "position:fixed;left:16px;top:16px;z-index:20;padding:10px 14px;background:rgba(12,14,18,0.78);color:#eee;font:14px/1.7 system-ui,sans-serif;border-radius:6px;display:none;user-select:none";
    el.innerHTML = `<div style="opacity:.7;margin-bottom:4px">Go to (T closes)</div>` + PLACES.map((p, i) => `<div data-k="${p.key}" style="cursor:pointer"><b style="display:inline-block;width:1.4em">${i + 1}</b>${p.title}</div>`).join("");
    el.addEventListener("click", (e) => { const k = (e.target as HTMLElement).closest("[data-k]")?.getAttribute("data-k"); const p = placeOf(k); if (p) { this.toggle(false); this.go(p); } });
    document.body.appendChild(el);
    addEventListener("keydown", (e) => {
      if (e.code === "KeyT" && !e.repeat) { this.toggle(); e.preventDefault(); return; }
      if (!this.open) return;
      if (e.code === "Escape") { this.toggle(false); return; }
      const d = /^Digit([1-9])$/.exec(e.code)?.[1];
      if (d && PLACES[+d - 1]) { e.preventDefault(); e.stopImmediatePropagation(); this.toggle(false); this.go(PLACES[+d - 1]); }
    }, true);
  }
  toggle(on = !this.open): void { this.open = on; this.el.style.display = on ? "block" : "none"; if (on) document.exitPointerLock?.(); }
}
