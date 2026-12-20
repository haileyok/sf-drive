import type { MeshoptDecoder as Decoder } from "meshoptimizer/decoder";
export const MeshoptDecoder: Pick<typeof Decoder, "ready" | "decodeGltfBuffer" | "decodeVertexBuffer" | "decodeIndexBuffer" | "decodeIndexSequence">;
