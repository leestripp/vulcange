#include <vge/core/scene.hpp>

#include <cassert>

namespace vulcanGE::core {

bool SceneGraph::dirty_bit(NodeId node) const {
    return (dirty_[node >> 6] >> (node & 63u)) & 1u;
}

void SceneGraph::set_dirty_bit(NodeId node, bool v) {
    const std::uint64_t mask = 1ull << (node & 63u);
    if (v) {
        dirty_[node >> 6] |= mask;
    } else {
        dirty_[node >> 6] &= ~mask;
    }
}

void SceneGraph::grow_dirty(NodeId node) {
    const std::size_t words = (node >> 6) + 1;
    if (dirty_.size() < words) dirty_.resize(words, 0);
}

NodeId SceneGraph::create_node(NodeId parent, const math::Matrix4x4& local) {
    assert((parent == invalid_node || parent < size()) &&
           "parent must exist: array order is the topological order");
    const NodeId id = size();
    parents_.push_back(parent);
    locals_.push_back(local);
    worlds_.push_back(local); // sane before the first update_world()
    recomputed_.push_back(0);
    grow_dirty(id);
    set_dirty_bit(id, true);
    return id;
}

void SceneGraph::set_local(NodeId node, const math::Matrix4x4& local) {
    assert(node < size());
    locals_[node] = local;
    set_dirty_bit(node, true);
}

const math::Matrix4x4& SceneGraph::local(NodeId node) const {
    assert(node < size());
    return locals_[node];
}

const math::Matrix4x4& SceneGraph::world(NodeId node) const {
    assert(node < size());
    return worlds_[node];
}

NodeId SceneGraph::parent(NodeId node) const {
    assert(node < size());
    return parents_[node];
}

bool SceneGraph::is_dirty(NodeId node) const {
    assert(node < size());
    return dirty_bit(node);
}

std::uint32_t SceneGraph::update_world() {
    // Single pass over the flat arrays. Parents precede children, so the
    // parent's world matrix (and its recomputed flag) is final before the
    // child is visited — dirty propagation needs no tree traversal.
    std::uint32_t count = 0;
    for (NodeId i = 0; i < size(); ++i) {
        const NodeId p = parents_[i];
        const bool parent_recomputed = p != invalid_node && recomputed_[p] != 0;
        if (!dirty_bit(i) && !parent_recomputed) {
            recomputed_[i] = 0;
            continue;
        }
        worlds_[i] = p != invalid_node ? worlds_[p] * locals_[i] : locals_[i];
        set_dirty_bit(i, false);
        recomputed_[i] = 1;
        ++count;
    }
    return count;
}

} // namespace vulcanGE::core
