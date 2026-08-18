#version 460
#extension GL_EXT_nonuniform_qualifier : require

// Grass blade vertex shader (Plan §9.2): procedural 3-vertex blade per
// instance — a tapered triangle leaning by a per-instance hash and bent by
// a directional wind sine field (2D Perlin wind noise is the roadmap
// upgrade). Color variance per instance feeds the G-Buffer fragment.

layout(set = 0, binding = 0) uniform FrameUBO {
    mat4 view;
    mat4 proj;
    vec3 light_dir;
    float pad0;
    vec3 camera_pos;
    float pad1;
    vec4 frustum_planes[6];
} ubo;

layout(set = 0, binding = 1) readonly buffer DataBuf { uint data[]; } buffers[];

layout(push_constant) uniform Push {
    uint instance_buf;
    float time;
} push;

layout(location = 0) out vec3 v_normal;
layout(location = 1) out vec3 v_color;

float read_float(uint i) {
    return uintBitsToFloat(buffers[nonuniformEXT(push.instance_buf)].data[i]);
}

void main() {
    const uint inst = uint(gl_InstanceIndex);
    const vec3 base = vec3(read_float(inst * 4 + 0), read_float(inst * 4 + 1),
                           read_float(inst * 4 + 2));
    const float h = read_float(inst * 4 + 3);

    const float blade_h = 0.45 + 0.35 * fract(h * 0.913);
    const float angle = h * 6.2831853;
    const vec2 right = vec2(cos(angle), sin(angle)) * 0.08;
    const vec2 lean = vec2(right.y, -right.x) * 3.0; // outward lean

    // Wind: directional field + per-instance phase (fixed time in tests).
    const float sway = sin(push.time * 1.7 + h * 39.0 + (base.x + base.z) * 0.35);
    const vec2 wind = vec2(0.8, 0.45) * (0.10 + 0.08 * sway);

    vec3 local;
    if (gl_VertexIndex == 0) {
        local = vec3(-right.x, 0.0, -right.y);
    } else if (gl_VertexIndex == 1) {
        local = vec3(right.x, 0.0, right.y);
    } else {
        local = vec3(lean.x * 0.15 + wind.x, blade_h, lean.y * 0.15 + wind.y);
    }
    const vec3 world = base + local;

    // Mostly-up blade normal, tilted by the lean for shading variety.
    v_normal = normalize(vec3(lean.x * 0.2, 1.0, lean.y * 0.2));
    v_color = mix(vec3(0.14, 0.34, 0.07), vec3(0.36, 0.50, 0.12), fract(h * 0.377));
    gl_Position = ubo.proj * ubo.view * vec4(world, 1.0);
}
