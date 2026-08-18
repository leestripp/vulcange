#version 460
#extension GL_EXT_nonuniform_qualifier : require

// Fog-lit rain (Plan §5.7 weather extension: lit particles through the
// froxel volume, §6.4): each streak fragment looks up its froxel in the
// volumetric fog grid (same 16x9x24 log-z layout as fog_volume.comp) and
// takes the fog's in-scattered light as its own illumination — drops inside
// the dense fog band glow, drops above it stay dark.

layout(set = 0, binding = 1) readonly buffer DataBuf { uint data[]; } buffers[];

layout(push_constant) uniform Push {
    uint particle_buf;  // vertex stage
    float width;        // vertex stage
    float streak_len;   // vertex stage
    uint pad0;
    uint volume_buf;
    uint stats_buf;
    float z_near;
    float z_far;
    float fog_y;
    float intensity;
    uint full_w;
    uint full_h;
} push;

layout(location = 0) in vec3 v_world;
layout(location = 1) in float v_dist;
layout(location = 2) in vec2 v_quad;

layout(location = 0) out vec4 out_color;

const ivec3 kGrid = ivec3(16, 9, 24);

void main() {
    // Froxel lookup (mirror of fog_volume.comp's parameterization).
    const ivec2 tile = clamp(ivec2(gl_FragCoord.xy / vec2(push.full_w, push.full_h) *
                                   vec2(kGrid.xy)),
                             ivec2(0), kGrid.xy - 1);
    const int slice = clamp(int(floor(log(max(v_dist, push.z_near) / push.z_near) /
                                      log(push.z_far / push.z_near) * float(kGrid.z))),
                            0, kGrid.z - 1);
    const uint cell = (uint(slice) * uint(kGrid.y) + uint(tile.y)) * uint(kGrid.x) + uint(tile.x);
    const uint vb = nonuniformEXT(push.volume_buf);
    const vec3 in_scatter = vec3(uintBitsToFloat(buffers[vb].data[cell * 4 + 0]),
                                 uintBitsToFloat(buffers[vb].data[cell * 4 + 1]),
                                 uintBitsToFloat(buffers[vb].data[cell * 4 + 2]));

    // Soft streak edges; bluish rain tint lit purely by the fog volume.
    const float edge = (1.0 - v_quad.x * v_quad.x) * (1.0 - v_quad.y * v_quad.y);
    const vec3 col = in_scatter * vec3(0.75, 0.85, 1.0) * push.intensity * edge;
    out_color = vec4(col, 1.0); // additive blend
}
