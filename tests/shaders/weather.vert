#version 460
#extension GL_EXT_nonuniform_qualifier : require

// Rain streak billboards (Plan §5.7 weather extension): vertex-pulled quads
// stretched along the drop velocity (streaks), 6 vertices per drop. Dead
// drops collapse outside the clip volume.

layout(set = 0, binding = 0) uniform Frame {
    mat4 view;
    mat4 proj;
    vec4 light_dir;
    vec4 camera_pos;
    vec4 frustum_planes[6];
    mat4 inv_view_proj;
} ubo;

layout(set = 0, binding = 1) readonly buffer DataBuf { uint data[]; } buffers[];

layout(push_constant) uniform Push {
    uint particle_buf;
    float width;      // streak half-width (m)
    float streak_len; // streak length (m)
    uint pad0;
    uint volume_buf;  // fragment stage
    uint stats_buf;   // {low_count, low_lum, high_count, high_lum}
    float z_near;     // fragment stage
    float z_far;      // fragment stage
    float fog_y;
    float intensity;  // fragment stage
    uint full_w;      // fragment stage
    uint full_h;      // fragment stage
} push;

layout(location = 0) out vec3 v_world;
layout(location = 1) out float v_dist;
layout(location = 2) out vec2 v_quad;

float read_float(uint buf, uint i) {
    return uintBitsToFloat(buffers[nonuniformEXT(buf)].data[i]);
}

void main() {
    const uint pi = uint(gl_VertexIndex) / 6u;
    const uint corner = uint(gl_VertexIndex) % 6u;
    const uint base = pi * 8;
    const vec3 center = vec3(read_float(push.particle_buf, base + 0),
                             read_float(push.particle_buf, base + 1),
                             read_float(push.particle_buf, base + 2));
    const float life = read_float(push.particle_buf, base + 3);
    const vec3 vel = vec3(read_float(push.particle_buf, base + 4),
                          read_float(push.particle_buf, base + 5),
                          read_float(push.particle_buf, base + 6));

    if (life <= 0.0) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0); // outside the clip volume
        v_world = vec3(0.0);
        v_dist = 1.0;
        v_quad = vec2(0.0);
        return;
    }

    const vec2 quad[6] = {vec2(-1, -1), vec2(1, -1), vec2(1, 1),
                          vec2(-1, -1), vec2(1, 1),  vec2(-1, 1)};
    const vec2 q = quad[corner];

    // Streak: long axis along the velocity, width axis perpendicular to the
    // view ray and the fall direction.
    const vec3 vel_dir = normalize(vel);
    const vec3 view_dir = normalize(center - ubo.camera_pos.xyz);
    const vec3 width_axis = normalize(cross(view_dir, vel_dir)) * push.width;
    const vec3 world = center + width_axis * q.x + vel_dir * (q.y * push.streak_len * 0.5);

    const vec4 view_pos = ubo.view * vec4(center, 1.0);
    v_world = center;
    v_dist = max(-view_pos.z, 0.0);
    v_quad = q;
    gl_Position = ubo.proj * ubo.view * vec4(world, 1.0);

}
