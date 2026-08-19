#include <vge/asset/gltf.hpp>

#include <cstring>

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

} // namespace

std::expected<SkinnedScene, std::string>
load_gltf_skinned(const std::filesystem::path& path) {
    fastgltf::Parser parser;
    auto data = fastgltf::GltfDataBuffer::FromPath(path);
    if (data.error() != fastgltf::Error::None) {
        return std::unexpected("gltf: cannot read " + path.string());
    }
    auto asset_result = parser.loadGltf(data.get(), path.parent_path());
    if (asset_result.error() != fastgltf::Error::None) {
        return std::unexpected("gltf: parse error in " + path.string());
    }
    const fastgltf::Asset& asset = asset_result.get();
    if (asset.skins.empty()) {
        return std::unexpected("gltf: no skin in " + path.string());
    }

    SkinnedScene scene;

    // ---- Mesh: first primitive with JOINTS_0/WEIGHTS_0 ----
    const fastgltf::Primitive* prim = nullptr;
    for (const auto& mesh : asset.meshes) {
        for (const auto& p : mesh.primitives) {
            if (prim == nullptr && p.findAttribute("JOINTS_0") != p.attributes.end()) {
                prim = &p;
            }
        }
    }
    if (prim == nullptr) {
        return std::unexpected("gltf: no skinned primitive in " + path.string());
    }

    std::vector<fastgltf::math::f32vec3> positions;
    std::vector<fastgltf::math::f32vec3> normals;
    std::vector<fastgltf::math::f32vec2> uvs;
    std::vector<fastgltf::math::u8vec4> joints;
    std::vector<fastgltf::math::f32vec4> weights;
    read_accessor(asset, prim->findAttribute("POSITION")->accessorIndex, positions);
    read_accessor(asset, prim->findAttribute("NORMAL")->accessorIndex, normals);
    read_accessor(asset, prim->findAttribute("TEXCOORD_0")->accessorIndex, uvs);
    read_accessor(asset, prim->findAttribute("JOINTS_0")->accessorIndex, joints);
    read_accessor(asset, prim->findAttribute("WEIGHTS_0")->accessorIndex, weights);

    const std::size_t vertex_count = positions.size();
    scene.mesh.vertices.reserve(vertex_count * 8);
    scene.mesh.skin.reserve(vertex_count * 8);
    for (std::size_t i = 0; i < vertex_count; ++i) {
        scene.mesh.vertices.insert(scene.mesh.vertices.end(),
                                   {positions[i][0], positions[i][1], positions[i][2],
                                    normals[i][0], normals[i][1], normals[i][2],
                                    uvs[i][0], uvs[i][1]});
        for (std::size_t k = 0; k < 4; ++k) {
            scene.mesh.skin.push_back(joints[i][k]);
        }
        for (std::size_t k = 0; k < 4; ++k) {
            std::uint32_t bits;
            const float w = weights[i][k];
            std::memcpy(&bits, &w, 4);
            scene.mesh.skin.push_back(bits);
        }
    }
    if (prim->indicesAccessor.has_value()) {
        const auto& acc = asset.accessors[*prim->indicesAccessor];
        scene.mesh.indices.resize(acc.count);
        switch (acc.componentType) {
        case fastgltf::ComponentType::UnsignedShort: {
            std::vector<std::uint16_t> tmp;
            read_accessor(asset, *prim->indicesAccessor, tmp);
            for (std::size_t i = 0; i < tmp.size(); ++i) {
                scene.mesh.indices[i] = tmp[i];
            }
            break;
        }
        case fastgltf::ComponentType::UnsignedInt: {
            read_accessor(asset, *prim->indicesAccessor, scene.mesh.indices);
            break;
        }
        default:
            return std::unexpected("gltf: unsupported index component type");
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
    scene.skeleton.parents = std::move(parents);
    scene.skeleton.bind_local = std::move(bind_local);
    scene.skeleton.inverse_bind = std::move(inverse_bind);

    // ---- Animation: first animation -> per-bone tracks ----
    if (!asset.animations.empty()) {
        const fastgltf::Animation& anim = asset.animations.front();
        scene.clip.tracks.resize(bone_count);
        for (std::size_t b = 0; b < bone_count; ++b) {
            // Rest pose as the default key content.
            scene.clip.tracks[b].times = {0.0F};
            scene.clip.tracks[b].translations = {rest_translation[b]};
            scene.clip.tracks[b].rotations = {rest_rotation[b]};
        }
        for (const fastgltf::AnimationChannel& channel : anim.channels) {
            if (!channel.nodeIndex.has_value()) {
                continue;
            }
            const std::int32_t bone = bone_of_node(*channel.nodeIndex);
            if (bone < 0) {
                continue;
            }
            const fastgltf::AnimationSampler& sampler = anim.samplers[channel.samplerIndex];
            std::vector<float> times;
            read_accessor(asset, sampler.inputAccessor, times);
            anim::BoneTrack& track = scene.clip.tracks[static_cast<std::size_t>(bone)];
            if (channel.path == fastgltf::AnimationPath::Rotation) {
                std::vector<fastgltf::math::f32vec4> quats;
                read_accessor(asset, sampler.outputAccessor, quats);
                track.times = times;
                track.rotations.clear();
                for (const auto& q : quats) {
                    track.rotations.emplace_back(q[0], q[1], q[2], q[3]);
                }
                // Translation holds the rest pose over the rotation keys.
                track.translations.assign(times.size(), rest_translation[static_cast<std::size_t>(bone)]);
            } else if (channel.path == fastgltf::AnimationPath::Translation) {
                std::vector<fastgltf::math::f32vec3> tsl;
                read_accessor(asset, sampler.outputAccessor, tsl);
                track.times = times;
                track.translations.clear();
                for (const auto& v : tsl) {
                    track.translations.emplace_back(v[0], v[1], v[2], 0.0F);
                }
            }
            for (const float t : times) {
                scene.clip.duration = std::max(scene.clip.duration, t);
            }
        }
    }

    return scene;
}

} // namespace vulcanGE::asset
