#version 460
#extension GL_EXT_nonuniform_qualifier : require

// MSDF text / 2D batch fragment (Plan §15.2): coverage = median(r, g, b)
// with screen-space derivative antialiasing. Solid rects sample the
// atlas's reserved all-inside cell (median 1.0) so a single shader covers
// panels and text.

layout(set = 0, binding = 2) uniform sampler2D textures[];

layout(push_constant) uniform Push {
    uint quad_buf;
    uint full_w;
    uint full_h;
    uint atlas_tex;
} push;

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_color;

layout(location = 0) out vec4 out_color;

float median3(vec3 v) {
    return max(min(v.r, v.g), min(max(v.r, v.g), v.b));
}

void main() {
    const vec3 s = texture(textures[nonuniformEXT(push.atlas_tex)], v_uv).rgb;
    const float d = median3(s);
    const float w = max(fwidth(d), 1e-4);
    const float alpha = clamp((d - 0.5) / w + 0.5, 0.0, 1.0);
    out_color = vec4(v_color.rgb, v_color.a * alpha);
}
