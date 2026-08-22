#pragma once

// vge::core::SceneGraph — Plan §4.2.
// Data-oriented flat transform hierarchy: parent indices + local/world
// matrices live in contiguous arrays, topologically sorted by construction
// (a parent must exist before its children, so array order IS topological
// order). World matrices update in a single cache-friendly pass:
//
//     W_i = W_parent[i] * L_i
//
// with dirty-mask propagation — set_local() marks a node dirty, and
// update_world() recomputes only dirty nodes and their descendants.
// Removal and reparenting arrive with the ECS sync (§4.3); the loose-octree
// / BVH spatial layer (§4.2) builds on this in a later phase.

#include <cstdint>
#include <vector>

#include <vge/math/math.hpp>

namespace vulcanGE::core {

using NodeId = std::uint32_t;
constexpr NodeId invalid_node = ~0u;

class SceneGraph {
public:
    // Create a node. parent must be invalid_node (root) or an existing node —
    // this is what keeps the flat arrays topologically sorted.
    [[nodiscard]] NodeId create_node(NodeId parent, const math::Matrix4x4& local);
    [[nodiscard]] NodeId create_node(NodeId parent = invalid_node) {
        return create_node(parent, math::Matrix4x4::identity());
    }

    // Replace the local transform and mark the subtree dirty.
    void set_local(NodeId node, const math::Matrix4x4& local);

    [[nodiscard]] const math::Matrix4x4& local(NodeId node) const;
    // Valid after update_world(); before the first update it equals local.
    [[nodiscard]] const math::Matrix4x4& world(NodeId node) const;
    [[nodiscard]] NodeId parent(NodeId node) const;
    [[nodiscard]] std::uint32_t size() const noexcept {
        return static_cast<std::uint32_t>(parents_.size());
    }
    [[nodiscard]] bool is_dirty(NodeId node) const;

    // Single-pass world update over the flat arrays; recomputes only dirty
    // nodes and their descendants. Returns the number of nodes recomputed.
    std::uint32_t update_world();

private:
    [[nodiscard]] bool dirty_bit(NodeId node) const;
    void set_dirty_bit(NodeId node, bool v);
    void grow_dirty(NodeId node);

    std::vector<NodeId> parents_;          // invalid_node for roots
    std::vector<math::Matrix4x4> locals_;
    std::vector<math::Matrix4x4> worlds_;
    std::vector<std::uint64_t> dirty_;     // bitmask over nodes
    std::vector<std::uint8_t> recomputed_; // scratch for update_world()
};

} // namespace vulcanGE::core
