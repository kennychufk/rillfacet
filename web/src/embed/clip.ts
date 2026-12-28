// A clip file (python/rillfacet/web/clip.py): one gzipped message of the wire
// protocol holding a `replay` message and all of its pose chunks.
import { decode } from "../protocol";
import { type ChunkMsg, Replay } from "../replay";

export async function loadClip(url: string): Promise<Replay> {
  const r = await fetch(url);
  if (!r.ok || !r.body) throw new Error(`${url}: HTTP ${r.status}`);
  const bytes = await new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  const msg = decode(bytes);
  if (msg.type !== "clip" || msg.version !== 1) throw new Error(`${url}: not a version 1 clip`);
  const replay = new Replay(msg.replay);
  for (const c of msg.chunks as ChunkMsg[]) await replay.addChunk(c);
  return replay;
}
