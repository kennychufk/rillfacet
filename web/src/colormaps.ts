// The native viewer's colormaps (src/rillfacet/colormap_data.inc), as every
// third of their 256 entries (vite.config.ts); off by at most 3 / 255 between.
import { names, nodes } from "virtual:colormaps";

export const COLORMAPS: readonly string[] = names;
const NODES = 86; // per map: entries 0, 3, ..., 255

// All maps as rows of 256 RGBA8 texels (shaders/common/scene.wgsl colormaps).
export function colormapTexture(): { data: Uint8Array<ArrayBuffer>; width: number; height: number } {
  const src = Uint8Array.from(atob(nodes), (c) => c.charCodeAt(0));
  const data = new Uint8Array(256 * 4 * names.length).fill(255);
  for (let m = 0; m < names.length; m++)
    for (let i = 0; i < 256; i++) {
      const j = Math.min(Math.floor(i / 3), NODES - 2), f = i / 3 - j, at = 3 * (m * NODES + j);
      for (let k = 0; k < 3; k++) data[4 * (256 * m + i) + k] = Math.round(src[at + k] * (1 - f) + src[at + 3 + k] * f);
    }
  return { data, width: 256, height: names.length };
}

export const colormapIndex = (name: string) => Math.max(0, COLORMAPS.indexOf(name));

let table: Uint8Array | null = null;

// The map as a CSS gradient, left to right.
export function colormapGradient(name: string): string {
  table ??= colormapTexture().data;
  const row = 1024 * colormapIndex(name);
  const stops = Array.from({ length: 18 }, (_, i) => `rgb(${table!.slice(row + 60 * i, row + 60 * i + 3).join(" ")})`);
  return `linear-gradient(90deg, ${stops.join(", ")})`;
}
