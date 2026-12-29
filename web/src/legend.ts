// The color scales of the quantities shown (ui::colorbar of the native
// viewer), in the client and the embedded viewer: a title, the colormap and
// its range.
import { colormapGradient } from "./colormaps";
import { type Legend } from "./scene";
import { formatG } from "./text";

export class LegendView {
  private key = "";

  constructor(private root: HTMLElement) { root.hidden = true; }

  update(items: Legend[]) {
    const key = JSON.stringify(items);
    if (key === this.key) return;
    this.key = key;
    this.root.hidden = !items.length;
    this.root.replaceChildren(...items.map(({ title, colormap, range: [lo, hi] }) => {
      const el = document.createElement("div");
      const name = Object.assign(document.createElement("div"), { textContent: title });
      const bar = Object.assign(document.createElement("div"), { className: "ramp" });
      bar.style.background = colormapGradient(colormap);
      const ticks = Object.assign(document.createElement("div"), { className: "ticks" });
      for (const x of [lo, (lo + hi) / 2, hi]) { // rounding errors around 0 read as 0
        const textContent = formatG(Math.abs(x) < 1e-4 * (hi - lo) ? 0 : x, 3);
        ticks.append(Object.assign(document.createElement("span"), { textContent }));
      }
      el.append(name, bar, ticks);
      return el;
    }));
  }
}
