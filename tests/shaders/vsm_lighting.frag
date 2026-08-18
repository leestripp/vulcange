#version 460
#extension GL_EXT_nonuniform_qualifier : require

// Deferred lighting with Virtual Shadow Map sampling (Plan §6.1): the world
// position is reconstructed from the depth buffer, projected through the
// light's base view-proj and looked up in the 128x128-entry page table; the
// entry's physical page inside the 4096x4096 depth cache is then PCF sampled
// (3x3, taps snapped to texel centers and clamped to the page interior so
// neighbouring physical pages never leak). Reverse-Z: the occluder is in
// front when its stored depth is LARGER than the receiver's depth.

layout(set = 0, binding = 0) uniform FrameUBO {
    mat4 view;
    mat4 proj;
    vec3 light_dir;
    float pad0;
    vec3 camera_pos;
    float pad1;
    vec4 frustum_planes[6];
    mat4 inv_view_proj;
} ubo;

layout(set = 0, binding = 1) readonly buffer DataBuf { uint data[]; } buffers[];
layout(set = 0, binding = 2) uniform sampler2D textures[];

layout(push_constant) uniform Push {
    uint normal_idx;
    uint albedo_idx;
    uint depth_idx;
    uint shadow_idx; // 4096x4096 physical depth cache (D32, sampled)
    uint base_buf;   // base light view-proj, 16 uints at offset 0
    uint table_buf;  // page table, 128*128 uints
} push;

layout(location = 0) out vec4 out_color;

float buf_float(uint buf, uint i) {
    return uintBitsToFloat(buffers[nonuniformEXT(buf)].data[i]);
}

void main() {
    const ivec2 px = ivec2(gl_FragCoord.xy);
    const vec4 packed_n = texelFetch(textures[nonuniformEXT(push.normal_idx)], px, 0);
    const vec3 n = packed_n.xyz * 2.0 - 1.0;
    const vec4 albedo_rough = texelFetch(textures[nonuniformEXT(push.albedo_idx)], px, 0);

    // Background (cleared G-Buffer): no geometry written.
    if (dot(n, n) < 0.25) {
        out_color = vec4(0.0);
        return;
    }

    const vec3 N = normalize(n);
    const vec3 L = normalize(-ubo.light_dir);
    const float ndl = max(dot(N, L), 0.0);

    // World position from depth (infinite reverse-Z: ndc z = near / d).
    const vec2 screen = vec2(textureSize(textures[nonuniformEXT(push.depth_idx)], 0));
    const float depth = texelFetch(textures[nonuniformEXT(push.depth_idx)], px, 0).r;
    const vec2 ndc_xy = (gl_FragCoord.xy / screen) * 2.0 - 1.0;
    const vec4 wp = ubo.inv_view_proj * vec4(ndc_xy, depth, 1.0);
    const vec3 world = wp.xyz / wp.w;

    mat4 base_vp;
    for (uint i = 0; i < 16; ++i) {
        base_vp[i / 4][i % 4] = buf_float(push.base_buf, i);
    }
    const vec4 lp = base_vp * vec4(world, 1.0);
    const vec3 lndc = lp.xyz / lp.w;
    const vec2 luv = lndc.xy * 0.5 + 0.5;

    float shadow = 1.0;
    if (all(greaterThanEqual(luv, vec2(0.0))) && all(lessThan(luv, vec2(1.0)))) {
        const vec2 vtex = luv * 16384.0;               // virtual texel position
        const ivec2 page = ivec2(floor(vtex / 128.0)); // 128 pages/axis
        const uint entry = buffers[nonuniformEXT(push.table_buf)].data[page.y * 128 + page.x];
        if ((entry & 0x40000000u) != 0u) { // mapped to a physical page
            const uint phys = entry & 0x3FFu;
            const vec2 page_origin = vec2(float(phys % 32u), float(phys / 32u)) * 128.0;
            const vec2 local = vtex - vec2(page) * 128.0; // [0,128) inside the page

            // Slope-scaled bias in light-ndc units; texel world size derives
            // from the ortho width (2/vp[0][0]) at 16384 virtual texels.
            const float texel_world = 2.0 / (base_vp[0][0] * 16384.0);
            const float bias = texel_world * (1.5 + 3.0 * (1.0 - ndl)) * base_vp[2][2];

            float lit = 0.0;
            for (int y = -1; y <= 1; ++y) {
                for (int x = -1; x <= 1; ++x) {
                    const vec2 t = clamp(floor(local) + 0.5 + vec2(x, y), vec2(0.5),
                                         vec2(127.5));
                    const float occ = texture(textures[nonuniformEXT(push.shadow_idx)],
                                              (page_origin + t) / 4096.0).r;
                    lit += (occ > lndc.z + bias) ? 0.0 : 1.0;
                }
            }
            shadow = lit / 9.0;
        }
        // Unmapped pages fall back to lit (allocation retries next frame).
    }

    const vec3 ambient = vec3(0.08);
    out_color = vec4(albedo_rough.rgb * (ambient + vec3(ndl * shadow)), 1.0);
}
