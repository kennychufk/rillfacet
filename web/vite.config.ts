// Vite build of the rillfacet web client into the Python package, where the
// training process's server (rillfacet.web.server) serves it.
//
// WGSL: `import src from "./shaders/rigid.wgsl"` yields the shader source with
// the repo's `#include "common/..."` resolved exactly like
// src/rillfacet/shader_library.cpp does, so the browser shades with the same
// code as the native viewer. `#include STYLE` stays: the WebGPU renderer puts
// one of shaders/styles there. The WebGL2 renderer's GLSL ports
// (src/gl/shaders/*.glsl) resolve the same way; their comments are stripped.
// `virtual:colormaps` holds the native colormaps (src/colormaps.ts).
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { build, defineConfig, type Plugin } from "vite";

const here = dirname(fileURLToPath(import.meta.url));
const SHADERS = resolve(here, "../shaders");
const GLSL = resolve(here, "src/gl/shaders");
const COLORMAPS = resolve(here, "../src/rillfacet/colormap_data.inc");

function resolveIncludes(path: string, depth = 0, deps: string[] = []): string {
  if (depth > 16) throw new Error(`include depth exceeded at ${path}`);
  deps.push(path);
  return readFileSync(path, "utf8")
    .split("\n")
    .map((line) => {
      const m = line.match(/^\s*#include\s+"([^"]+)"\s*$/);
      if (!m) return line;
      // Next to the including file first, then the shared shaders/.
      const local = resolve(dirname(path), m[1]);
      return resolveIncludes(existsSync(local) ? local : resolve(path.endsWith(".glsl") ? GLSL : SHADERS, m[1]), depth + 1, deps);
    })
    .join("\n");
}

// Names and every third entry (0, 3, ..., 255) of the native colormaps.
function colormaps(): string {
  const src = readFileSync(COLORMAPS, "utf8");
  const names = [...src.match(/kColormapNames\[\w+\] = \{([^}]*)\}/)![1].matchAll(/"([^"]+)"/g)].map((m) => m[1]);
  const rgb = [...src.slice(src.indexOf("kColormapTable")).matchAll(/\{(\d+),(\d+),(\d+)\}/g)].map((m) => m.slice(1).map(Number));
  if (rgb.length !== 256 * names.length) throw new Error(`${COLORMAPS}: ${rgb.length} colors for ${names.length} colormaps`);
  const nodes = Buffer.from(rgb.filter((_, i) => (i % 256) % 3 === 0).flat()).toString("base64");
  return `export const names = ${JSON.stringify(names)};\nexport const nodes = "${nodes}";`;
}

function shaders(): Plugin {
  return {
    name: "rillfacet-shaders",
    enforce: "pre",
    resolveId: (id) => (id === "virtual:colormaps" ? `\0${id}` : null),
    load(id) {
      if (id === "\0virtual:colormaps") {
        this.addWatchFile(COLORMAPS);
        return colormaps();
      }
      const file = id.split("?")[0];
      const glsl = file.endsWith(".glsl");
      if (!glsl && !file.endsWith(".wgsl")) return null;
      const deps: string[] = [];
      let code = resolveIncludes(file, 0, deps);
      if (glsl) code = code.split("\n").map((l) => l.replace(/\/\/.*/, "").trim()).filter(Boolean).join("\n") + "\n";
      for (const d of deps) this.addWatchFile(d);
      return `export default ${JSON.stringify(code)};`;
    },
  };
}

// The embedded viewer (src/embed) after every client build, into <outDir>/embed:
// rillfacet-embed.js, one ES module, and the label font (public/) next to it.
function embed(): Plugin {
  let outDir = "";
  return {
    name: "rillfacet-embed",
    apply: "build",
    configResolved(c) { outDir = resolve(c.root, c.build.outDir, "embed"); },
    async closeBundle(error) {
      if (error) return;
      await build({
        configFile: false,
        root: here,
        plugins: [shaders()],
        build: {
          outDir, emptyOutDir: true, target: "es2022",
          lib: { entry: resolve(here, "src/embed/element.ts"), formats: ["es"], fileName: () => "rillfacet-embed.js" },
          rolldownOptions: { output: { minify: true } },
        },
      });
    },
  };
}

export default defineConfig({
  root: here,
  base: "./",
  plugins: [shaders(), embed()],
  build: {
    outDir: resolve(here, "../python/rillfacet/web/static"),
    emptyOutDir: true,
    target: "es2022",
  },
  server: {
    // `npm run dev` against a running training process's server.
    proxy: { "/ws": { target: "ws://127.0.0.1:8080", ws: true } },
  },
});
