#version 460
#extension GL_EXT_nonuniform_qualifier : require

// Terrain G-Buffer fragment (Plan §9.1 RVT-lite): surface layer blending by
// slope, altitude and normal orientation — grass on low flats, rock on
// steep slopes, snow on high gentle ground. The full 16-layer runtime
// virtual texture physical cache is a roadmap item; the layer rules here
// run procedurally in the fragment stage.
//
//   RT0 RGB10A2_UNORM — world normal * 0.5 + 0.5
//   RT1 RGBA8_UNORM   — albedo + roughness
//   RT2 RGBA8_UNORM   — metallic + AO

layout(location = 0) in vec3 v_normal;
layout(location = 1) in vec2 v_uv;
layout(location = 2) in float v_height;

layout(location = 0) out vec4 out_normal;
layout(location = 1) out vec4 out_albedo_rough;
layout(location = 2) out vec4 out_metallic_ao;

void main() {
    const vec3 n = normalize(v_normal);
    const float slope = 1.0 - n.y; // 0 = flat, 1 = vertical

    const vec3 grass = vec3(0.22, 0.42, 0.14);
    const vec3 rock = vec3(0.42, 0.38, 0.34);
    const vec3 snow = vec3(0.85, 0.88, 0.92);
    const float rock_w = smoothstep(0.15, 0.35, slope);
    const float snow_w =
        smoothstep(330.0, 430.0, v_height) * (1.0 - smoothstep(0.25, 0.45, slope));
    vec3 albedo = mix(grass, rock, rock_w);
    albedo = mix(albedo, snow, snow_w);

    out_normal = vec4(n * 0.5 + 0.5, 1.0);
    out_albedo_rough = vec4(albedo, 0.9);
    out_metallic_ao = vec4(0.0, 1.0, 0.0, 1.0);
}
