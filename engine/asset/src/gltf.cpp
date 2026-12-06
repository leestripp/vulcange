#include <vge/asset/gltf.hpp>

#include <algorithm>
#include <cstring>
#include <numeric>

#include <fastgltf/core.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>

namespace vulcanGE::asset {

namespace {

template <typename T>
void read_accessor(const fastgltf::Asset& asset, std::size_t index, std::vector<T>& out) {
    const auto& accessor = asset.accessors[index];
    out.resize(accessor.count);
    fastgltf::copyFromAccessor<T>(asset, accessor, out.data());
}

// Resamples one source channel onto a bone's merged timeline. glTF permits
// translation and rotation samplers to have different key counts/times.
template <typename T, typename Blend>
void resample_keys(const std::vector<float>& source_times, const std::vector<T>& source_values,
                   const std::vector<float>& target_times, std::vector<T>& out,
                   Blend blend) {
    out.resize(target_times.size());
    for (std::size_t i = 0; i < target_times.size(); ++i) {
        const float t = target_times[i];
        const auto it = std::lower_bound(source_times.begin(), source_times.end(), t);
        const std::size_t next = static_cast<std::size_t>(it - source_times.begin());
        if (next == 0) {
            out[i] = source_values.front();
            continue;
        }
        if (next >= source_times.size()) {
            out[i] = source_values.back();
            continue;
        }
        const std::size_t prev = next - 1;
        const float span = source_times[next] - source_times[prev];
        const float alpha = span > 1e-6F ? (t - source_times[prev]) / span : 0.0F;
        out[i] = blend(source_values[prev], source_values[next], alpha);
    }
}

[[nodiscard]] math::Matrix4x4 to_matrix(const fastgltf::math::fmat4x4& m) noexcept {
    math::Matrix4x4 out;
    // Element-wise copy (Vector4 is non-trivial; both layouts column-major).
    const float* src = m.data();
    float* dst = &out.cols[0].x;
    for (std::size_t i = 0; i < 16; ++i) {
        dst[i] = src[i];
    }
    return out;
}

struct RigidBinding {
    math::Matrix4x4 bind_world;
    std::uint32_t joint = 0;
};

// Merges one primitive into the scene mesh. A rigid binding bakes the node's
// bind-pose world transform and assigns one full-weight parent joint; a null
// binding preserves the primitive's smooth skin attributes. Returns false +
// sets `err` on unsupported content. Generates sequential indices for
// non-indexed primitives; missing normals/uvs are filled later / with 0.
[[nodiscard]] bool merge_primitive(const fastgltf::Asset& asset, const fastgltf::Primitive& prim,
                                   SkinnedMesh& mesh, bool& normals_missing, std::string& err,
                                   const RigidBinding* rigid_binding = nullptr) {
    if (prim.type != fastgltf::PrimitiveType::Triangles) {
        err = "gltf: only triangle primitives are supported";
        return false;
    }
    auto find = [&](const char* name) -> const fastgltf::Attribute* {
        const auto* it = prim.findAttribute(name);
        return it != prim.attributes.end() ? &(*it) : nullptr;
    };
    const fastgltf::Attribute* pos_attr = find("POSITION");
    if (pos_attr == nullptr) {
        err = "gltf: primitive without POSITION";
        return false;
    }

    std::vector<fastgltf::math::f32vec3> positions;
    read_accessor(asset, pos_attr->accessorIndex, positions);
    const std::size_t vertex_count = positions.size();

    std::vector<fastgltf::math::f32vec3> normals;
    bool primitive_has_normals = false;
    if (const fastgltf::Attribute* a = find("NORMAL")) {
        primitive_has_normals = true;
        read_accessor(asset, a->accessorIndex, normals);
    } else {
        normals.assign(vertex_count, fastgltf::math::f32vec3{0.0F, 0.0F, 0.0F});
        normals_missing = true;
    }
    std::vector<fastgltf::math::f32vec2> uvs;
    if (const fastgltf::Attribute* a = find("TEXCOORD_0")) {
        read_accessor(asset, a->accessorIndex, uvs);
    } else {
        uvs.assign(vertex_count, fastgltf::math::f32vec2{0.0F, 0.0F});
    }

    // JOINTS_0: unsigned byte or unsigned short.
    std::vector<std::uint32_t> joints(vertex_count * 4, 0);
    if (const fastgltf::Attribute* a = find("JOINTS_0")) {
        const auto& acc = asset.accessors[a->accessorIndex];
        if (acc.componentType == fastgltf::ComponentType::UnsignedByte) {
            std::vector<fastgltf::math::u8vec4> tmp;
            read_accessor(asset, a->accessorIndex, tmp);
            for (std::size_t i = 0; i < vertex_count; ++i) {
                for (std::size_t k = 0; k < 4; ++k) {
                    joints[i * 4 + k] = tmp[i][k];
                }
            }
        } else if (acc.componentType == fastgltf::ComponentType::UnsignedShort) {
            std::vector<fastgltf::math::u16vec4> tmp;
            read_accessor(asset, a->accessorIndex, tmp);
            for (std::size_t i = 0; i < vertex_count; ++i) {
                for (std::size_t k = 0; k < 4; ++k) {
                    joints[i * 4 + k] = tmp[i][k];
                }
            }
        } else {
            err = "gltf: JOINTS_0 must be u8 or u16";
            return false;
        }
    }

    // WEIGHTS_0: float (normalized integer encodings are not yet decoded).
    std::vector<fastgltf::math::f32vec4> weights;
    if (const fastgltf::Attribute* a = find("WEIGHTS_0")) {
        const auto& acc = asset.accessors[a->accessorIndex];
        if (acc.componentType != fastgltf::ComponentType::Float) {
            err = "gltf: WEIGHTS_0 must be float";
            return false;
        }
        read_accessor(asset, a->accessorIndex, weights);
    } else {
        weights.assign(vertex_count, fastgltf::math::f32vec4{1.0F, 0.0F, 0.0F, 0.0F});
    }

    if (rigid_binding != nullptr) {
        // At bind time world_joint * inverse_bind is identity in the same
        // coordinate convention as the smooth-skinned primitives. Baking the
        // rigid node's bind-world transform therefore makes the parent joint
        // carry it correctly for every subsequent animated joint transform.
        const math::Matrix4x4 normal_matrix = rigid_binding->bind_world.inverse();
        for (std::size_t i = 0; i < vertex_count; ++i) {
            const math::Vector4 p = rigid_binding->bind_world.transform_point(
                {positions[i][0], positions[i][1], positions[i][2], 1.0F});
            positions[i] = fastgltf::math::f32vec3{p.x, p.y, p.z};
            if (primitive_has_normals) {
                const math::Vector4 n{normals[i][0], normals[i][1], normals[i][2], 0.0F};
                math::Vector4 transformed{normal_matrix.cols[0].dot3(n),
                                          normal_matrix.cols[1].dot3(n),
                                          normal_matrix.cols[2].dot3(n), 0.0F};
                if (transformed.length3() > 1e-12F) {
                    transformed = transformed.normalized3();
                    normals[i] = fastgltf::math::f32vec3{transformed.x, transformed.y,
                                                         transformed.z};
                }
            }
            for (std::size_t k = 0; k < 4; ++k) {
                joints[i * 4 + k] = k == 0 ? rigid_binding->joint : 0;
            }
            weights[i] = fastgltf::math::f32vec4{1.0F, 0.0F, 0.0F, 0.0F};
        }
    }

    const std::uint32_t base = static_cast<std::uint32_t>(mesh.vertices.size() / 8);
    mesh.vertices.reserve(mesh.vertices.size() + vertex_count * 8);
    mesh.skin.reserve(mesh.skin.size() + vertex_count * 8);
    for (std::size_t i = 0; i < vertex_count; ++i) {
        mesh.vertices.insert(mesh.vertices.end(),
                             {positions[i][0], positions[i][1], positions[i][2],
                              normals[i][0], normals[i][1], normals[i][2],
                              uvs[i][0], uvs[i][1]});
        for (std::size_t k = 0; k < 4; ++k) {
            mesh.skin.push_back(joints[i * 4 + k]);
        }
        for (std::size_t k = 0; k < 4; ++k) {
            std::uint32_t bits;
            const float w = weights[i][k];
            std::memcpy(&bits, &w, 4);
            mesh.skin.push_back(bits);
        }
    }

    if (prim.indicesAccessor.has_value()) {
        const auto& acc = asset.accessors[*prim.indicesAccessor];
        std::vector<std::uint32_t> idx(acc.count);
        switch (acc.componentType) {
        case fastgltf::ComponentType::UnsignedByte: {
            std::vector<std::uint8_t> tmp;
            read_accessor(asset, *prim.indicesAccessor, tmp);
            std::ranges::copy(tmp, idx.begin());
            break;
        }
        case fastgltf::ComponentType::UnsignedShort: {
            std::vector<std::uint16_t> tmp;
            read_accessor(asset, *prim.indicesAccessor, tmp);
            std::ranges::copy(tmp, idx.begin());
            break;
        }
        case fastgltf::ComponentType::UnsignedInt:
            read_accessor(asset, *prim.indicesAccessor, idx);
            break;
        default:
            err = "gltf: unsupported index component type";
            return false;
        }
        for (const std::uint32_t i : idx) {
            mesh.indices.push_back(base + i);
        }
    } else {
        for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(vertex_count); ++i) {
            mesh.indices.push_back(base + i);
        }
    }
    return true;
}

// Recomputes smooth vertex normals over the merged mesh (area-weighted).
void compute_normals(SkinnedMesh& mesh) {
    const std::size_t vertex_count = mesh.vertices.size() / 8;
    for (std::size_t i = 0; i < vertex_count; ++i) {
        mesh.vertices[i * 8 + 3] = 0.0F;
        mesh.vertices[i * 8 + 4] = 0.0F;
        mesh.vertices[i * 8 + 5] = 0.0F;
    }
    auto pos = [&](std::uint32_t i) {
        return math::Vector4{mesh.vertices[i * 8 + 0], mesh.vertices[i * 8 + 1],
                             mesh.vertices[i * 8 + 2], 0.0F};
    };
    for (std::size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
        const math::Vector4 a = pos(mesh.indices[t]);
        const math::Vector4 ab = pos(mesh.indices[t + 1]) - a;
        const math::Vector4 ac = pos(mesh.indices[t + 2]) - a;
        const math::Vector4 n = ab.cross3(ac);
        for (std::size_t k = 0; k < 3; ++k) {
            float* dst = &mesh.vertices[mesh.indices[t + k] * 8 + 3];
            dst[0] += n.x;
            dst[1] += n.y;
            dst[2] += n.z;
        }
    }
    for (std::size_t i = 0; i < vertex_count; ++i) {
        float* dst = &mesh.vertices[i * 8 + 3];
        const math::Vector4 n{dst[0], dst[1], dst[2], 0.0F};
        const float len = n.length3();
        if (len > 1e-12F) {
            dst[0] = n.x / len;
            dst[1] = n.y / len;
            dst[2] = n.z / len;
        } else {
            dst[1] = 1.0F;
        }
    }
}

} // namespace

const anim::AnimationClip* SkinnedScene::active_clip() const noexcept {
    return clip_index < clips.size() ? &clips[clip_index] : nullptr;
}

const anim::AnimationClip* SkinnedScene::find_clip(std::string_view name) const noexcept {
    for (const anim::AnimationClip& clip : clips) {
        if (clip.name == name) return &clip;
    }
    return nullptr;
}

bool SkinnedScene::select_clip(std::string_view name) noexcept {
    for (std::size_t i = 0; i < clips.size(); ++i) {
        if (clips[i].name == name) {
            clip_index = i;
            return true;
        }
    }
    return false;
}

std::expected<SkinnedScene, std::string>
load_gltf_skinned(const std::filesystem::path& path, std::size_t animation_index,
                  std::span<const std::string_view> excluded_rigid_nodes) {
    fastgltf::Parser parser;
    auto data = fastgltf::GltfDataBuffer::FromPath(path);
    if (data.error() != fastgltf::Error::None) {
        return std::unexpected("gltf: cannot read " + path.string());
    }
    // DecomposeNodeMatrices: joints are always TRS after this.
    auto asset_result = parser.loadGltf(data.get(), path.parent_path(),
                                        fastgltf::Options::DecomposeNodeMatrices);
    if (asset_result.error() != fastgltf::Error::None) {
        return std::unexpected("gltf: parse error in " + path.string());
    }
    const fastgltf::Asset& asset = asset_result.get();
    if (asset.skins.empty()) {
        return std::unexpected("gltf: no skin in " + path.string());
    }

    SkinnedScene scene;

    // ---- Mesh: merge primitives using the first skin into one vertex set.
    // Rigid bone-parented nodes are appended after joint remapping below.
    bool normals_missing = false;
    bool any = false;
    for (const fastgltf::Node& node : asset.nodes) {
        if (!node.meshIndex.has_value() || !node.skinIndex.has_value() ||
            *node.skinIndex != 0) {
            continue;
        }
        for (const auto& p : asset.meshes[*node.meshIndex].primitives) {
            if (p.findAttribute("JOINTS_0") == p.attributes.end()) {
                continue;
            }
            std::string err;
            if (!merge_primitive(asset, p, scene.mesh, normals_missing, err)) {
                return std::unexpected(err + " in " + path.string());
            }
            any = true;
        }
    }

    // ---- Skeleton: joint order from the skin; parents from the node tree --
    const fastgltf::Skin& skin = asset.skins.front();
    const std::size_t bone_count = skin.joints.size();

    std::vector<std::int32_t> node_parent(asset.nodes.size(), -1);
    for (std::size_t i = 0; i < asset.nodes.size(); ++i) {
        for (const std::size_t child : asset.nodes[i].children) {
            node_parent[child] = static_cast<std::int32_t>(i);
        }
    }
    auto bone_of_node = [&](std::size_t node) -> std::int32_t {
        for (std::size_t b = 0; b < bone_count; ++b) {
            if (skin.joints[b] == node) {
                return static_cast<std::int32_t>(b);
            }
        }
        return -1;
    };

    std::vector<std::int32_t> parents(bone_count, -1);
    std::vector<math::Matrix4x4> bind_local(bone_count);
    std::vector<math::Matrix4x4> inverse_bind(bone_count);
    std::vector<math::Vector4> rest_translation(bone_count);
    std::vector<math::Quaternion> rest_rotation(bone_count);
    for (std::size_t b = 0; b < bone_count; ++b) {
        const std::size_t node_index = skin.joints[b];
        const fastgltf::Node& node = asset.nodes[node_index];
        const std::int32_t np = node_parent[node_index];
        parents[b] = np >= 0 ? bone_of_node(static_cast<std::size_t>(np)) : -1;

        const auto* trs = std::get_if<fastgltf::TRS>(&node.transform);
        if (trs == nullptr) {
            return std::unexpected("gltf: matrix node transforms unsupported");
        }
        rest_translation[b] = math::Vector4{trs->translation[0], trs->translation[1],
                                             trs->translation[2], 0.0F};
        rest_rotation[b] = math::Quaternion{trs->rotation[0], trs->rotation[1],
                                            trs->rotation[2], trs->rotation[3]};
        math::Matrix4x4 local = rest_rotation[b].normalized().to_matrix();
        // Apply the TRS scale to the rotation basis, then set translation.
        for (std::size_t c = 0; c < 3; ++c) {
            const float s = trs->scale[c];
            local.cols[c].x *= s;
            local.cols[c].y *= s;
            local.cols[c].z *= s;
        }
        local.cols[3].x = trs->translation[0];
        local.cols[3].y = trs->translation[1];
        local.cols[3].z = trs->translation[2];
        bind_local[b] = local;
    }
    if (skin.inverseBindMatrices.has_value()) {
        std::vector<fastgltf::math::fmat4x4> ibms;
        read_accessor(asset, *skin.inverseBindMatrices, ibms);
        for (std::size_t b = 0; b < bone_count && b < ibms.size(); ++b) {
            inverse_bind[b] = to_matrix(ibms[b]);
        }
    } else {
        // Derive from the bind-pose hierarchy when the file omits IBMs.
        std::vector<math::Matrix4x4> world(bone_count);
        for (std::size_t b = 0; b < bone_count; ++b) {
            world[b] = parents[b] >= 0
                           ? world[static_cast<std::size_t>(parents[b])] * bind_local[b]
                           : bind_local[b];
            inverse_bind[b] = world[b].inverse();
        }
    }

    // ---- Topologically reorder bones (parents precede children) ----
    // glTF skin.joints order is arbitrary; evaluate_pose() composes world
    // transforms linearly, so reorder and remap joint indices in the mesh.
    std::vector<std::uint32_t> order;
    order.reserve(bone_count);
    std::vector<bool> done(bone_count, false);
    while (order.size() < bone_count) {
        bool progress = false;
        for (std::size_t b = 0; b < bone_count; ++b) {
            if (!done[b] && (parents[b] < 0 || done[static_cast<std::size_t>(parents[b])])) {
                done[b] = true;
                order.push_back(static_cast<std::uint32_t>(b));
                progress = true;
            }
        }
        if (!progress) {
            return std::unexpected("gltf: joint hierarchy cycle in " + path.string());
        }
    }
    std::vector<std::uint32_t> remap(bone_count);
    for (std::size_t i = 0; i < bone_count; ++i) {
        remap[order[i]] = static_cast<std::uint32_t>(i);
    }
    {
        std::vector<std::int32_t> p2(bone_count);
        std::vector<math::Matrix4x4> bl2(bone_count), ib2(bone_count);
        std::vector<math::Vector4> rt2(bone_count);
        std::vector<math::Quaternion> rr2(bone_count);
        for (std::size_t i = 0; i < bone_count; ++i) {
            const std::size_t old = order[i];
            p2[i] = parents[old] >= 0
                        ? static_cast<std::int32_t>(remap[static_cast<std::size_t>(parents[old])])
                        : -1;
            bl2[i] = bind_local[old];
            ib2[i] = inverse_bind[old];
            rt2[i] = rest_translation[old];
            rr2[i] = rest_rotation[old];
        }
        parents = std::move(p2);
        bind_local = std::move(bl2);
        inverse_bind = std::move(ib2);
        rest_translation = std::move(rt2);
        rest_rotation = std::move(rr2);
        // Remap JOINTS_0 references (first 4 uints per vertex) to new order.
        for (std::size_t v = 0; v * 8 < scene.mesh.skin.size(); ++v) {
            for (std::size_t k = 0; k < 4; ++k) {
                scene.mesh.skin[v * 8 + k] = remap[scene.mesh.skin[v * 8 + k]];
            }
        }
    }
    scene.skeleton.parents = std::move(parents);
    scene.skeleton.bind_local = std::move(bind_local);
    scene.skeleton.inverse_bind = std::move(inverse_bind);

    // ---- Root transform: world transform of the skeleton's ancestors ----
    // Skinned vertices are defined by the joint globals alone; anything
    // above the topmost joint (Armature scale, Z-up fix rotations) must be
    // applied by the caller as a model-space transform.
    {
        std::vector<math::Matrix4x4> node_world(asset.nodes.size());
        std::vector<bool> world_done(asset.nodes.size(), false);
        auto local_of = [&](std::size_t ni) {
            math::Matrix4x4 local = math::Matrix4x4::identity();
            if (const auto* trs = std::get_if<fastgltf::TRS>(&asset.nodes[ni].transform)) {
                local = math::Quaternion{trs->rotation[0], trs->rotation[1], trs->rotation[2],
                                         trs->rotation[3]}
                            .normalized()
                            .to_matrix();
                for (std::size_t c = 0; c < 3; ++c) {
                    const float s = trs->scale[c];
                    local.cols[c].x *= s;
                    local.cols[c].y *= s;
                    local.cols[c].z *= s;
                }
                local.cols[3].x = trs->translation[0];
                local.cols[3].y = trs->translation[1];
                local.cols[3].z = trs->translation[2];
            }
            return local;
        };
        // Nodes form a forest; parents always resolve before children here.
        for (std::size_t remaining = asset.nodes.size(); remaining > 0;) {
            bool progress = false;
            for (std::size_t ni = 0; ni < asset.nodes.size(); ++ni) {
                if (world_done[ni]) {
                    continue;
                }
                const std::int32_t np = node_parent[ni];
                if (np >= 0 && !world_done[static_cast<std::size_t>(np)]) {
                    continue;
                }
                node_world[ni] = np >= 0
                                     ? node_world[static_cast<std::size_t>(np)] * local_of(ni)
                                     : local_of(ni);
                world_done[ni] = true;
                --remaining;
                progress = true;
            }
            if (!progress) {
                break; // cycle; leave identity
            }
        }
        scene.root_transform = math::Matrix4x4::identity();
        for (std::size_t b = 0; b < bone_count; ++b) {
            if (scene.skeleton.parents[b] != -1) {
                continue;
            }
            const std::int32_t np = node_parent[skin.joints[b]];
            if (np >= 0) {
                scene.root_transform = node_world[static_cast<std::size_t>(np)];
            }
            break;
        }

        // Many low-poly characters mix a smooth-skinned body with rigid mesh
        // nodes parented to joints (Robot torso/head/limbs, Mage hat/cape).
        // They have no JOINTS_0/WEIGHTS_0 attributes, but must still follow
        // the animated skeleton rather than disappearing from the model.
        for (std::size_t ni = 0; ni < asset.nodes.size(); ++ni) {
            const fastgltf::Node& node = asset.nodes[ni];
            if (!node.meshIndex.has_value() || node.skinIndex.has_value()) {
                continue;
            }
            if (std::ranges::find(excluded_rigid_nodes, std::string_view{node.name}) !=
                excluded_rigid_nodes.end()) {
                continue;
            }
            std::int32_t bone_old = bone_of_node(ni);
            std::int32_t ancestor = node_parent[ni];
            while (bone_old < 0 && ancestor >= 0) {
                bone_old = bone_of_node(static_cast<std::size_t>(ancestor));
                if (bone_old < 0) {
                    ancestor = node_parent[static_cast<std::size_t>(ancestor)];
                }
            }
            if (bone_old < 0) {
                continue; // Unrelated static scene geometry is out of scope.
            }
            const RigidBinding binding{node_world[ni],
                                       remap[static_cast<std::size_t>(bone_old)]};
            for (const auto& p : asset.meshes[*node.meshIndex].primitives) {
                std::string err;
                if (!merge_primitive(asset, p, scene.mesh, normals_missing, err, &binding)) {
                    return std::unexpected(err + " in " + path.string());
                }
                any = true;
            }
        }
    }
    if (!any) {
        return std::unexpected("gltf: no skinned or joint-attached primitive in " +
                               path.string());
    }
    if (normals_missing) {
        compute_normals(scene.mesh);
    }

    // ---- Animation: every named animation -> per-bone tracks ----
    if (!asset.animations.empty()) {
        if (animation_index >= asset.animations.size()) {
            return std::unexpected("gltf: animation index out of range in " + path.string());
        }
        scene.clips.reserve(asset.animations.size());
        for (std::size_t animation = 0; animation < asset.animations.size(); ++animation) {
            const fastgltf::Animation& source = asset.animations[animation];
            const std::string name = source.name.empty()
                                         ? "animation_" + std::to_string(animation)
                                         : std::string(source.name);
            if (scene.find_clip(name) != nullptr) {
                return std::unexpected("gltf: duplicate animation name '" + name + "' in " +
                                       path.string());
            }
            anim::AnimationClip& clip = scene.clips.emplace_back();
            clip.name = name;
            clip.tracks.resize(bone_count);

            // Keep independent source timelines until all channels are read.
            // A single BoneTrack timeline is the union, with each channel
            // resampled onto it below (e.g. KayKit: 33 rotations, 2 translations).
            std::vector<std::vector<float>> translation_times(bone_count);
            std::vector<std::vector<float>> rotation_times(bone_count);
            std::vector<std::vector<math::Vector4>> translation_values(bone_count);
            std::vector<std::vector<math::Quaternion>> rotation_values(bone_count);
            for (std::size_t b = 0; b < bone_count; ++b) {
                translation_times[b] = {0.0F};
                rotation_times[b] = {0.0F};
                translation_values[b] = {rest_translation[b]};
                rotation_values[b] = {rest_rotation[b]};
            }
            for (const fastgltf::AnimationChannel& channel : source.channels) {
                if (!channel.nodeIndex.has_value()) {
                    continue;
                }
                const std::size_t node = *channel.nodeIndex;
                const std::int32_t bone_old = bone_of_node(node);
                if (bone_old < 0) {
                    continue;
                }
                const std::size_t bone = remap[static_cast<std::size_t>(bone_old)];
                const fastgltf::AnimationSampler& sampler = source.samplers[channel.samplerIndex];
                std::vector<float> times;
                read_accessor(asset, sampler.inputAccessor, times);
                if (times.empty()) {
                    continue;
                }
                for (const float t : times) {
                    clip.duration = std::max(clip.duration, t);
                }
                if (channel.path == fastgltf::AnimationPath::Rotation) {
                    std::vector<fastgltf::math::f32vec4> quats;
                    read_accessor(asset, sampler.outputAccessor, quats);
                    if (times.size() != quats.size()) {
                        return std::unexpected("gltf: rotation key count mismatch in clip '" +
                                               name + "'");
                    }
                    rotation_times[bone] = std::move(times);
                    rotation_values[bone].clear();
                    rotation_values[bone].reserve(quats.size());
                    for (const auto& q : quats) {
                        rotation_values[bone].emplace_back(q[0], q[1], q[2], q[3]);
                    }
                } else if (channel.path == fastgltf::AnimationPath::Translation) {
                    std::vector<fastgltf::math::f32vec3> tsl;
                    read_accessor(asset, sampler.outputAccessor, tsl);
                    if (times.size() != tsl.size()) {
                        return std::unexpected("gltf: translation key count mismatch in clip '" +
                                               name + "'");
                    }
                    translation_times[bone] = std::move(times);
                    translation_values[bone].clear();
                    translation_values[bone].reserve(tsl.size());
                    for (const auto& v : tsl) {
                        translation_values[bone].emplace_back(v[0], v[1], v[2], 0.0F);
                    }
                }
                // Scale channels: §10.3 roadmap; ignored.
            }

            for (std::size_t b = 0; b < bone_count; ++b) {
                anim::BoneTrack& track = clip.tracks[b];
                track.times = translation_times[b];
                track.times.insert(track.times.end(), rotation_times[b].begin(),
                                   rotation_times[b].end());
                std::ranges::sort(track.times);
                const auto unique_end = std::ranges::unique(track.times);
                track.times.erase(unique_end.begin(), unique_end.end());
                resample_keys(translation_times[b], translation_values[b], track.times,
                              track.translations,
                              [](const math::Vector4& a, const math::Vector4& b_value, float t) {
                                  return a + (b_value - a) * t;
                              });
                resample_keys(rotation_times[b], rotation_values[b], track.times, track.rotations,
                              [](const math::Quaternion& a, const math::Quaternion& b_value,
                                 float t) { return a.nlerp(b_value, t); });
            }
        }
        scene.clip_index = animation_index;
    }

    return scene;
}

} // namespace vulcanGE::asset
