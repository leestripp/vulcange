#pragma once

// vge::ui — 2D HUD text & batching (Plan §15.2/§15.3).
//
// FontAtlas: runtime MSDF glyph atlas generation from a TTF via msdfgen
// (32x32 cells for ASCII 32..126, shelf-packed, RGBA8 for upload). The
// fragment shader evaluates coverage as median(r,g,b) with screen-space
// derivative antialiasing (§15.2). layout_text() produces screen-space
// quads for the 2D batcher; kerning pairs, line wrapping, justification,
// outlines (§15.2) and the flexbox solver (§15.3) are roadmap items.

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace vulcanGE::ui {

inline constexpr std::uint32_t glyph_first = 32; // ASCII space
inline constexpr std::uint32_t glyph_count = 95; // ..126
inline constexpr std::uint32_t glyph_cell = 32;  // atlas cell edge (texels)
inline constexpr std::uint32_t atlas_cols = 16;

struct GlyphInfo {
    float uv0[2]{}; // atlas rect (normalized)
    float uv1[2]{};
    float plane_l = 0, plane_b = 0, plane_r = 0, plane_t = 0; // em units
    float advance = 0;                                        // em units
};

struct FontAtlas {
    std::vector<std::byte> pixels; // RGBA8, top-down rows
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::array<GlyphInfo, glyph_count> glyphs{};
};

// Rasterizes ASCII 32..126 of the given TTF into an MSDF atlas.
[[nodiscard]] std::expected<FontAtlas, std::string>
build_font_atlas(const std::filesystem::path& ttf_path);

// One batched 2D primitive (§15.3): screen pixels, y down.
struct UiQuad {
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0; // pixel rect
    float uv0[2]{};
    float uv1[2]{};
    float color[4]{1, 1, 1, 1};
};

// Appends one quad per glyph (space emits none) with the text baseline at
// pixel (x, y) and em size `size` in pixels.
void layout_text(const FontAtlas& atlas, std::string_view text, float x, float y, float size,
                 std::vector<UiQuad>& out);

} // namespace vulcanGE::ui
