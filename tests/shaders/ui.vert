#version 460
#extension GL_EXT_nonuniform_qualifier : require

// 2D HUD batch vertex shader (Plan §15.3): vertex-pulled quads from the
// dynamic batch buffer (6 vertices per quad), screen pixels -> ndc.

layout(set = 0, binding = 1) readonly buffer DataBuf { uint data[]; } buffers[];

layout(push_constant) uniform Push {
    uint quad_buf;  // 12 uints per quad: rect(4f), uv(4f), color(4f bits)
    uint full_w;
    uint full_h;
    uint pad0;
} push;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_color;

float read_float(uint i) {
    return uintBitsToFloat(buffers[nonuniformEXT(push.quad_buf)].data[i]);
}

void main() {
    const uint qi = uint(gl_VertexIndex) / 6u;
    const uint corner = uint(gl_VertexIndex) % 6u;
    const uint base = qi * 12;
    const float x0 = read_float(base + 0);
    const float y0 = read_float(base + 1);
    const float x1 = read_float(base + 2);
    const float y1 = read_float(base + 3);

    const vec2 corners[6] = {vec2(0, 0), vec2(1, 0), vec2(1, 1),
                             vec2(0, 0), vec2(1, 1), vec2(0, 1)};
    const vec2 c = corners[corner];
    const vec2 px = vec2(mix(x0, x1, c.x), mix(y0, y1, c.y));
    v_uv = vec2(mix(read_float(base + 4), read_float(base + 6), c.x),
                mix(read_float(base + 5), read_float(base + 7), c.y));
    v_color = vec4(read_float(base + 8), read_float(base + 9), read_float(base + 10),
                   read_float(base + 11));
    gl_Position = vec4(px.x / float(push.full_w) * 2.0 - 1.0,
                       px.y / float(push.full_h) * 2.0 - 1.0, 0.5, 1.0);
}
