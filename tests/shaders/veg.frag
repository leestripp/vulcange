#version 460

// Vegetation G-Buffer fragment (Plan §9.2): same RT layout as gbuffer.frag.

layout(location = 0) in vec3 v_normal;
layout(location = 1) in vec3 v_color;

layout(location = 0) out vec4 out_normal;
layout(location = 1) out vec4 out_albedo_rough;
layout(location = 2) out vec4 out_metallic_ao;

void main() {
    out_normal = vec4(normalize(v_normal) * 0.5 + 0.5, 1.0);
    out_albedo_rough = vec4(v_color, 0.9);
    out_metallic_ao = vec4(0.0, 1.0, 0.0, 1.0);
}
