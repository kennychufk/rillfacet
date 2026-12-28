// The client's renderer: WebGPU, the reference, or WebGL2 where the browser
// or the page's origin does not allow it. `?renderer=webgpu` / `webgl` forces
// one. Only the chosen one is downloaded.
import { type SceneRenderer } from "./scene";
import { loadFont } from "./text";

// `why` WebGL2 was taken (null: it was not, or was asked for).
export async function createRenderer(canvas: HTMLCanvasElement): Promise<{ renderer: SceneRenderer; why: string | null }> {
  const asked = new URLSearchParams(location.search).get("renderer");
  let why: string | null = null;
  if (asked !== "webgl") {
    try {
      const { Renderer } = await import("./renderer");
      return { renderer: await Renderer.create(canvas), why };
    } catch (e) {
      if (asked === "webgpu") throw e;
      why = (e as Error).message;
    }
  }
  try {
    const [{ GLRenderer }, { Looks }, font] = await Promise.all([
      import("./gl/renderer"), import("./gl/looks"), loadFont(new URL(".", location.href).href)]);
    const r = await GLRenderer.create(canvas);
    r.looks = new Looks(r.ctx);
    r.setFont(font.info, font.image);
    r.warm();
    return { renderer: r, why };
  } catch (e) {
    throw new Error(why ? `${why} WebGL2 instead: ${(e as Error).message}` : (e as Error).message);
  }
}
