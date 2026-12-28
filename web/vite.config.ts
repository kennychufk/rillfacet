// Vite build of the rillfacet web client into the Python package, where the
// training process's server (rillfacet.web.server) serves it.
//
// WGSL: `import src from "./shaders/rigid.wgsl?style=matcap"` yields the
// shader source with the repo's `#include "common/..."` / `#include STYLE`
// resolved exactly like src/rillfacet/shader_library.cpp does (STYLE =
// shaders/styles/<style>.wgsl, default studio), so the browser shades with
// the same code as the native viewer. The WebGL2 renderer's GLSL ports
// (src/gl/shaders/*.glsl) resolve the same way; their comments are stripped.
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { build, defineConfig, type Plugin } from "vite";

const here = dirname(fileURLToPath(import.meta.url));
const SHADERS = resolve(here, "../shaders");
const GLSL = resolve(here, "src/gl/shaders");

function resolveIncludes(path: string, style: string, depth = 0, deps: string[] = []): string {
  if (depth > 16) throw new Error(`include depth exceeded at ${path}`);
  deps.push(path);
  return readFileSync(path, "utf8")
    .split("\n")
    .map((line) => {
      const m = line.match(/^\s*#include\s+(?:"([^"]+)"|(STYLE))\s*$/);
      if (!m) return line;
      // Quoted: next to the including file first, then the shared shaders/.
      const local = m[1] ? resolve(dirname(path), m[1]) : "";
      const shared = path.endsWith(".glsl") ? resolve(GLSL, m[1] ?? `styles/${style}.glsl`) : resolve(SHADERS, m[1] ?? `styles/${style}.wgsl`);
      const target = local && existsSync(local) ? local : shared;
      return resolveIncludes(target, style, depth + 1, deps);
    })
    .join("\n");
}

function shaders(): Plugin {
  return {
    name: "rillfacet-shaders",
    enforce: "pre",
    load(id) {
      const [file, query = ""] = id.split("?");
      const glsl = file.endsWith(".glsl");
      if (!glsl && !file.endsWith(".wgsl")) return null;
      const style = new URLSearchParams(query).get("style") ?? "studio";
      const deps: string[] = [];
      let code = resolveIncludes(file, style, 0, deps);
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
