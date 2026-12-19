export interface RoadNode { id: number | string; x: number; z: number; control: "signal" | "stop" | "none" }
export interface Lane { dir: 1 | -1; offset: number; width: number; kind: string }
export interface RoadEdge {
  id: number | string; a: number | string; b: number | string; name: string; oneway: boolean; lanes: Lane[]; speed: number; points: [number, number][];
}

/** The street network: which street is this, and later where traffic drives. */
export class Roads {
  readonly nodes = new Map<string, RoadNode>();
  edges: RoadEdge[] = [];
  private readonly grid = new Map<number, [number, number][]>();

  async init(): Promise<void> {
    const r = await fetch("data/roadgraph.json");
    if (!r.ok || !r.headers.get("content-type")?.includes("json")) return;
    const d = (await r.json()) as { nodes: RoadNode[]; edges: RoadEdge[] };
    for (const n of d.nodes) this.nodes.set(String(n.id), n);
    this.edges = d.edges;
    this.edges.forEach((e, i) => {
      for (let k = 0; k + 1 < e.points.length; k++) {
        const [ax, az] = e.points[k], [bx, bz] = e.points[k + 1];
        const n = Math.max(1, Math.ceil(Math.hypot(bx - ax, bz - az) / 25));
        for (let s = 0; s <= n; s++) {
          const key = this.key(ax + ((bx - ax) * s) / n, az + ((bz - az) * s) / n);
          const c = this.grid.get(key) ?? [];
          if (!c.some((q) => q[0] === i && q[1] === k)) c.push([i, k]);
          this.grid.set(key, c);
        }
      }
    });
  }

  private key(x: number, z: number): number {
    return Math.floor((x + 8192) / 40) * 1000 + Math.floor((z + 8192) / 40);
  }

  /** Nearest named street within about 40 m, with the point on its centre line. */
  nearest(x: number, z: number, named = true): { edge: RoadEdge; dist: number; heading: number; along: number } | null {
    let best = null as { edge: RoadEdge; dist: number; heading: number; along: number } | null;
    for (let a = -1; a <= 1; a++)
      for (let b = -1; b <= 1; b++)
        for (const [i, k] of this.grid.get(this.key(x + a * 40, z + b * 40)) ?? []) {
          const e = this.edges[i];
          if (named && !e.name) continue;
          const [ax, az] = e.points[k], [bx, bz] = e.points[k + 1];
          const dx = bx - ax, dz = bz - az, t = Math.min(1, Math.max(0, ((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz || 1)));
          const d = Math.hypot(ax + dx * t - x, az + dz * t - z);
          if (!best || d < best.dist) best = { edge: e, dist: d, heading: Math.atan2(dx, dz), along: t };
        }
    return best;
  }
}
