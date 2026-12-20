import { MeshoptDecoder } from "meshoptimizer/decoder";

export type Meshopt = Pick<typeof MeshoptDecoder, "decodeGltfBuffer">;
let plain: Promise<Meshopt> | null = null;

/** Unpacks meshopt. Where a browser has no WebAssembly (Chrome leaves it out when its just-in-time compiler is switched off, by a setting or a company's policy) the same in plain JavaScript. */
export async function meshopt(): Promise<Meshopt> {
  if (MeshoptDecoder.supported) { await MeshoptDecoder.ready; return MeshoptDecoder; }
  return (plain ??= import("../vendor/meshoptPlain.js").then((m) => ({ ...m.MeshoptDecoder, useWorkers: () => {} }))); // Babylon calls that one too
}
