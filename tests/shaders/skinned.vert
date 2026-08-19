#version 460
#extension GL_EXT_nonuniform_qualifier : require

// Skinned character vertex shader (Plan §10.1): pulls skinned vertices
// (compute-skinning output) through the index buffer and feeds the stock
// gbuffer.frag. The push block is shared with the fragment stage (model +
// texture_index for the G-Buffer writer, vert/index buffers here).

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
    mat4 model;
    uint texture_index; // fragment stage
    uint vert_buf;      // skinned vertices, 8 floats each
    uint index_buf;     // triangle indices
    uint pad0;
} push;

layout(location = 0) out vec3 v_normal;
layout(location = 1) out vec2 v_uv;

float read_float(uint buf, uint i) {
    return uintBitsToFloat(buffers[nonuniformEXT(buf)].data[i]);
}

void main() {
    const uint idx = buffers[nonuniformEXT(push.index_buf)].data[uint(gl_VertexIndex)];
    const uint base = idx * 8;
    const vec3 pos = vec3(read_float(push.vert_buf, base + 0),
                          read_float(push.vert_buf, base + 1),
                          read_float(push.vert_buf, base + 2));
    v_normal = vec3(read_float(push.vert_buf, base + 3),
                    read_float(push.vert_buf, base + 4),
                    read_float(push.vert_buf, base + 5));
    v_uv = vec2(read_float(push.vert_buf, base + 6), read_float(push.vert_buf, base + 7));
    gl_Position = ubo.proj * ubo.view * push.model * vec4(pos, 1.0);
}
