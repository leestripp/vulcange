#include <vge/ui/ui.hpp>

#include <algorithm>
#include <cmath>

#include <msdfgen.h>
#include <msdfgen-ext.h>

namespace vulcanGE::ui {

std::expected<FontAtlas, std::string> build_font_atlas(const std::filesystem::path& ttf_path) {
    msdfgen::FreetypeHandle* ft = msdfgen::initializeFreetype();
    if (ft == nullptr) {
        return std::unexpected("ui: freetype init failed");
    }
    msdfgen::FontHandle* font = msdfgen::loadFont(ft, ttf_path.string().c_str());
    if (font == nullptr) {
        msdfgen::deinitializeFreetype(ft);
        return std::unexpected("ui: cannot load font " + ttf_path.string());
    }

    FontAtlas atlas;
    const std::uint32_t rows = (glyph_count + atlas_cols - 1) / atlas_cols;
    atlas.width = atlas_cols * glyph_cell;
    atlas.height = rows * glyph_cell;
    atlas.pixels.assign(static_cast<std::size_t>(atlas.width) * atlas.height * 4,
                        std::byte{0});

    constexpr double range_em = 0.1; // distance field extent around the glyph
    for (std::uint32_t g = 0; g < glyph_count; ++g) {
        const msdfgen::unicode_t unicode = glyph_first + g;
        GlyphInfo& info = atlas.glyphs[g];
        const std::uint32_t cell_x = (g % atlas_cols) * glyph_cell;
        const std::uint32_t cell_y = (g / atlas_cols) * glyph_cell;
        info.uv0[0] = static_cast<float>(cell_x) / static_cast<float>(atlas.width);
        info.uv0[1] = static_cast<float>(cell_y) / static_cast<float>(atlas.height);
        info.uv1[0] = static_cast<float>(cell_x + glyph_cell) / static_cast<float>(atlas.width);
        info.uv1[1] =
            static_cast<float>(cell_y + glyph_cell) / static_cast<float>(atlas.height);

        msdfgen::Shape shape;
        double advance = 0.0;
        if (!msdfgen::loadGlyph(shape, font, unicode, msdfgen::FONT_SCALING_EM_NORMALIZED,
                                &advance)) {
            continue; // missing glyph: stays transparent, zero advance
        }
        info.advance = static_cast<float>(advance);
        if (shape.contours.empty()) {
            continue; // space et al.
        }
        shape.normalize(); // required: resolves contour orientation (inverseYAxis)
        const msdfgen::Shape::Bounds bounds = shape.getBounds();
        info.plane_l = static_cast<float>(bounds.l);
        info.plane_b = static_cast<float>(bounds.b);
        info.plane_r = static_cast<float>(bounds.r);
        info.plane_t = static_cast<float>(bounds.t);

        msdfgen::edgeColoringSimple(shape, 3.0);
        const double w = bounds.r - bounds.l + 2.0 * range_em;
        const double h = bounds.t - bounds.b + 2.0 * range_em;
        const double scale = (glyph_cell - 2.0) / std::max(w, h); // texels per em
        // generateMSDF_legacy evaluates p = texel/scale - translate: both
        // translate and the range are in SHAPE units (ems), not texels.
        // This maps the padded bounds corner (l - range_em, b - range_em)
        // to texel (1, 1).
        const msdfgen::Vector2 translate(range_em + 1.0 / scale - bounds.l,
                                         range_em + 1.0 / scale - bounds.b);
        msdfgen::Bitmap<float, 3> msdf(static_cast<int>(glyph_cell),
                                       static_cast<int>(glyph_cell));
        msdfgen::generateMSDF_legacy(msdf, shape, 2.0 * range_em, {scale, scale}, translate);

        // Bitmap rows are bottom-up in msdfgen; the atlas is top-down.
        for (int y = 0; y < static_cast<int>(glyph_cell); ++y) {
            for (int x = 0; x < static_cast<int>(glyph_cell); ++x) {
                const float* px = msdf(x, static_cast<int>(glyph_cell) - 1 - y);
                std::byte* dst =
                    atlas.pixels.data() +
                    (static_cast<std::size_t>(cell_y + static_cast<std::uint32_t>(y)) *
                         atlas.width + cell_x + static_cast<std::uint32_t>(x)) * 4;
                for (int c = 0; c < 3; ++c) {
                    // DistanceMapping output: [0,1], 0.5 at the edge,
                    // higher = inside — the field the shader expects.
                    const float v = std::clamp(px[c], 0.0F, 1.0F);
                    dst[c] = static_cast<std::byte>(static_cast<int>(v * 255.0F + 0.5F));
                }
                dst[3] = std::byte{255};
            }
        }
    }

    // Cell 0 (the space glyph slot — no visible shape) is the batcher's
    // solid-rect cell: fully inside the field (median 1.0 -> opaque).
    for (std::uint32_t y = 0; y < glyph_cell; ++y) {
        for (std::uint32_t x = 0; x < glyph_cell; ++x) {
            std::byte* dst =
                atlas.pixels.data() + (static_cast<std::size_t>(y) * atlas.width + x) * 4;
            dst[0] = std::byte{255};
            dst[1] = std::byte{255};
            dst[2] = std::byte{255};
        }
    }

    msdfgen::destroyFont(font);
    msdfgen::deinitializeFreetype(ft);
    return atlas;
}

void layout_text(const FontAtlas& atlas, std::string_view text, float x, float y, float size,
                 std::vector<UiQuad>& out) {
    float pen_x = x;
    for (const char ch : text) {
        const auto code = static_cast<std::uint32_t>(static_cast<unsigned char>(ch));
        if (code < glyph_first || code >= glyph_first + glyph_count) {
            continue;
        }
        const GlyphInfo& g = atlas.glyphs[code - glyph_first];
        if (g.plane_r > g.plane_l) { // visible glyph
            UiQuad q;
            q.x0 = pen_x + g.plane_l * size;
            q.x1 = pen_x + g.plane_r * size;
            q.y0 = y - g.plane_t * size; // screen y down, glyph space y up
            q.y1 = y - g.plane_b * size;
            q.uv0[0] = g.uv0[0]; q.uv0[1] = g.uv0[1];
            q.uv1[0] = g.uv1[0]; q.uv1[1] = g.uv1[1];
            out.push_back(q);
        }
        pen_x += g.advance * size;
    }
}

} // namespace vulcanGE::ui
