// Scene graph (Plan §4.2): flat topologically-sorted transform hierarchy,
// single-pass world matrix update, dirty-mask propagation to descendants.

#include <doctest/doctest.h>

#include <vge/core/scene.hpp>

using namespace vulcanGE;

namespace {

[[nodiscard]] math::Matrix4x4 translate(float x, float y, float z) {
    math::Matrix4x4 m = math::Matrix4x4::identity();
    m.cols[3] = {x, y, z, 1.0F};
    return m;
}

void check_world_eq(const math::Matrix4x4& m, const math::Matrix4x4& ref) {
    for (std::size_t c = 0; c < 4; ++c) {
        CHECK(m.cols[c].x == doctest::Approx(ref.cols[c].x).epsilon(1e-5));
        CHECK(m.cols[c].y == doctest::Approx(ref.cols[c].y).epsilon(1e-5));
        CHECK(m.cols[c].z == doctest::Approx(ref.cols[c].z).epsilon(1e-5));
        CHECK(m.cols[c].w == doctest::Approx(ref.cols[c].w).epsilon(1e-5));
    }
}

} // namespace

TEST_CASE("SceneGraph: world matrices compose down the hierarchy in one pass") {
    core::SceneGraph sg;
    const core::NodeId root = sg.create_node(); // identity root
    const core::NodeId a = sg.create_node(root, translate(1, 0, 0));
    const core::NodeId b = sg.create_node(a, translate(0, 2, 0));
    const core::NodeId other = sg.create_node(); // second root, translated
    sg.set_local(other, translate(5, 5, 5));

    CHECK(sg.size() == 4);
    CHECK(sg.parent(a) == root);
    CHECK(sg.parent(root) == core::invalid_node);

    const std::uint32_t n = sg.update_world();
    CHECK(n == 4); // everything dirty on the first pass
    check_world_eq(sg.world(a), translate(1, 0, 0));
    check_world_eq(sg.world(b), translate(1, 2, 0)); // composed root*a*b
    check_world_eq(sg.world(other), translate(5, 5, 5));
}

TEST_CASE("SceneGraph: dirty mask limits the update to the moved subtree") {
    core::SceneGraph sg;
    const core::NodeId root = sg.create_node();
    const core::NodeId a = sg.create_node(root, translate(1, 0, 0));
    const core::NodeId b = sg.create_node(a, translate(0, 1, 0));
    const core::NodeId sibling = sg.create_node(root, translate(9, 0, 0));
    (void)sg.update_world();

    // Nothing moved: zero work.
    CHECK(sg.update_world() == 0);

    // Move `a`: a and its child b recompute; root and sibling do not.
    sg.set_local(a, translate(2, 0, 0));
    CHECK(sg.is_dirty(a));
    CHECK(sg.update_world() == 2);
    check_world_eq(sg.world(a), translate(2, 0, 0));
    check_world_eq(sg.world(b), translate(2, 1, 0));
    check_world_eq(sg.world(sibling), translate(9, 0, 0));
    CHECK_FALSE(sg.is_dirty(a));

    // New nodes join dirty; existing clean nodes stay untouched.
    const core::NodeId c = sg.create_node(sibling, translate(0, 0, 7));
    CHECK(sg.update_world() == 1);
    check_world_eq(sg.world(c), translate(9, 0, 7));
}

TEST_CASE("SceneGraph: deep chains stay correct and scale-rotate compose") {
    core::SceneGraph sg;
    core::NodeId prev = sg.create_node();
    for (int i = 0; i < 100; ++i) {
        prev = sg.create_node(prev, translate(0, 1, 0)); // +1 Y per level
    }
    (void)sg.update_world();
    CHECK(sg.world(prev).cols[3].y == doctest::Approx(100.0).epsilon(1e-3));

    // Rotation on a parent carries through to the child (local +X offset
    // rotated 90° about Y lands on -Z... verify composed matrix directly).
    core::SceneGraph sg2;
    const core::NodeId r = sg2.create_node(
        core::invalid_node,
        math::Quaternion::from_axis_angle({0, 1, 0, 0}, 1.5707963F).to_matrix());
    const core::NodeId child = sg2.create_node(r, translate(1, 0, 0));
    (void)sg2.update_world();
    const math::Matrix4x4 ref = math::Quaternion::from_axis_angle({0, 1, 0, 0}, 1.5707963F)
                                    .to_matrix() *
                                translate(1, 0, 0);
    check_world_eq(sg2.world(child), ref);
}
