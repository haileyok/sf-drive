import type { IncomingMessage, ServerResponse } from "node:http";
export function files(root: string, o?: { prefixes?: string[] | null; spa?: boolean }): (q: IncomingMessage, s: ServerResponse, next: (e?: unknown) => void) => Promise<void>;
