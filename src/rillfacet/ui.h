#pragma once
// Built-in ImGui panels and viewport decorations.

#include "rillfacet/camera.h"
#include "rillfacet/renderer.h"
#include "rillfacet/scene.h"
#include "rillfacet/selection.h"

#include <string>
#include <vector>

struct ImFont;

namespace rillfacet::ui {

// UI scale: window units per 100%-scale pixel (2 at a 200% desktop scale on
// X11 and Windows; 1 on macOS, where window units are already points). Every
// hard-coded size in the panels is multiplied by it.
void set_scale(float scale);
float scale();

// Resets the style for `theme` and scales its sizes and fonts by scale().
void apply_theme(Theme theme);

// The part of the window not covered by docked panels, in window units. The
// scene still renders under the whole window; overlays stay inside this area.
struct ViewArea {
  glm::vec2 min{0.0f}, max{0.0f};
  glm::vec2 center() const { return 0.5f * (min + max); }
};

// Dockspace over the whole window whose empty center passes input through to
// the 3D view. On first use it docks "Display" over "Inspect" on the right.
// Call it each frame before the panels.
ViewArea dockspace();

// "Display": shading mode and style, lighting toggles, per-structure
// appearance and a body list with visibility checkboxes.
void display_panel(Scene& scene, RenderSettings& settings, Selection& selection);

// "Inspect": pick mode, selected element properties, measurements.
void inspector_panel(Scene& scene, Selection& selection, std::vector<Measurement>& measurements,
                     MeasureTool& tool, bool& xray, ImFont* mono);

// Blender-like axis gizmo in the top-right corner of `area` (click an axis to
// align the view, drag to orbit), with zoom and pan drag buttons and projection
// and shading toggles under it. `viewport` is the whole window's size.
// Returns true while one of its drags is under way: the caller then hides the
// cursor and frees it from the window edges.
bool nav_gizmo(Camera& camera, RenderSettings& settings, const glm::vec2& viewport, const ViewArea& area);

// View name, grid spacing, frame rate (top-left of `area`) and a length scale
// bar (bottom-left). `viewport` is the whole window's size.
void hud(const Camera& camera, const RenderSettings& settings, const glm::vec2& viewport, const ViewArea& area,
         float dt, const std::string& status, MeasureTool tool);

// Legend for the first mesh colored by a quantity, at the bottom of `area`.
void colorbar(const Scene& scene, const ViewArea& area);

void shader_error_toast(const std::string& error, const ViewArea& area);

// 1-2-5 sequence step >= x, and a length formatted with sensible units.
double nice_step(double x);
std::string format_length(double value, double step);

}  // namespace rillfacet::ui
