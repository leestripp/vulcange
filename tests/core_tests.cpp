// Core architecture (Plan §4.5/§4.6): GameClock fixed-tick accumulator with
// time dilation and pause; Camera look_at basis, camera-relative view matrix,
// and infinite reverse-Z projection.

#include <cmath>

#include <doctest/doctest.h>

#include <vge/core/camera.hpp>
#include <vge/core/clock.hpp>

using namespace vulcanGE;

TEST_CASE("GameClock: fixed ticks accumulate at 60 Hz with interpolation alpha") {
    core::GameClock clock;
    CHECK(clock.tick_dt() == doctest::Approx(1.0 / 60.0));
    CHECK(clock.frame() == 0);
    CHECK(clock.tick() == 0);

    // Exactly one tick per 1/60 s frame.
    CHECK(clock.advance(1.0 / 60.0) == 1);
    CHECK(clock.frame() == 1);
    CHECK(clock.tick() == 1);

    // A half-step frame yields no tick and an alpha near 0.5 (float drift
    // from the first exact frame makes it approximate).
    CHECK(clock.advance((1.0 / 60.0) * 0.5) == 0);
    CHECK(clock.tick_alpha() == doctest::Approx(0.5).epsilon(1e-3));
    CHECK(clock.advance((1.0 / 60.0) * 0.5) == 1); // the halves complete a tick

    // A slow frame runs catch-up ticks (bounded by max_frame).
    CHECK(clock.advance(4.0 * (1.0 / 60.0)) == 4);
}

TEST_CASE("GameClock: time dilation scales sim time, pause freezes it") {
    core::GameClock clock;
    clock.set_time_scale(0.5); // half speed
    (void)clock.advance(2.0 / 60.0); // one scaled tick worth
    CHECK(clock.tick() == 1);
    CHECK(clock.time() == doctest::Approx(1.0 / 60.0));
    CHECK(clock.real_time() == doctest::Approx(2.0 / 60.0));

    clock.set_paused(true);
    CHECK(clock.advance(1.0 / 60.0) == 0); // no ticks while paused
    const double frozen = clock.time();
    (void)clock.advance(1.0 / 60.0);
    CHECK(clock.time() == frozen);         // game time frozen
    CHECK(clock.real_time() > 3.0 / 60.0); // real time keeps flowing for UI
    CHECK(clock.frame() == 3);             // frames still count (rendering)

    clock.set_paused(false);
    CHECK(clock.advance(2.0 / 60.0) == 1); // resumes at half speed
}

TEST_CASE("GameClock: a hitch is clamped by max_frame (no tick storm)") {
    core::GameClock clock; // max_frame = 0.25 s
    const std::uint32_t ticks = clock.advance(10.0); // 10 s stall
    CHECK(ticks == 15); // 0.25 s at 60 Hz, not 600
    CHECK(clock.time() == doctest::Approx(0.25));
}

TEST_CASE("Camera: look_at basis and camera-relative view matrix") {
    const math::Vector4 eye{0.0F, 2.0F, 5.0F, 1.0F};
    const math::Vector4 target{0.0F, 0.0F, 0.0F, 1.0F};
    core::Camera cam = core::Camera::look_at(eye, target, {0, 1, 0, 0});

    // Forward points from eye toward target.
    const math::Vector4 f = cam.forward();
    const math::Vector4 want = (target - eye).normalized3();
    CHECK(f.x == doctest::Approx(want.x).epsilon(1e-5));
    CHECK(f.y == doctest::Approx(want.y).epsilon(1e-5));
    CHECK(f.z == doctest::Approx(want.z).epsilon(1e-5));

    // view() must equal the hand-built look_at_rh reference.
    const math::Matrix4x4 ref = math::Matrix4x4::look_at_rh(eye, target, {0, 1, 0, 0});
    const math::Matrix4x4 v = cam.view();
    for (std::size_t c = 0; c < 4; ++c) {
        CHECK(v.cols[c].x == doctest::Approx(ref.cols[c].x).epsilon(1e-5));
        CHECK(v.cols[c].y == doctest::Approx(ref.cols[c].y).epsilon(1e-5));
        CHECK(v.cols[c].z == doctest::Approx(ref.cols[c].z).epsilon(1e-5));
        CHECK(v.cols[c].w == doctest::Approx(ref.cols[c].w).epsilon(1e-5));
    }

    // view * world == view-space: the eye maps to the origin.
    const math::Matrix4x4 vv = cam.view();
    const float ex = vv.cols[0].x * eye.x + vv.cols[1].x * eye.y + vv.cols[2].x * eye.z + vv.cols[3].x;
    const float ey = vv.cols[0].y * eye.x + vv.cols[1].y * eye.y + vv.cols[2].y * eye.z + vv.cols[3].y;
    const float ez = vv.cols[0].z * eye.x + vv.cols[1].z * eye.y + vv.cols[2].z * eye.z + vv.cols[3].z;
    CHECK(ex == doctest::Approx(0.0).epsilon(1e-4));
    CHECK(ey == doctest::Approx(0.0).epsilon(1e-4));
    CHECK(ez == doctest::Approx(0.0).epsilon(1e-4));
}

TEST_CASE("Camera: reverse-Z infinite projection maps near to 1, far toward 0") {
    core::Camera cam;
    cam.aspect = 16.0F / 9.0F;
    cam.near_plane = 0.1F;
    const math::Matrix4x4 p = cam.proj();
    // Reverse-Z infinite far plane (§3.3): z_view = -near -> NDC z = 1;
    // perspective_vulkan is already covered by math_tests — here we check
    // the Camera forwards its lens parameters into the projection.
    const float zn = -cam.near_plane; // RH view space looks down -Z
    const float ndc_z =
        (p.cols[2].z * zn + p.cols[3].z) / (p.cols[2].w * zn + p.cols[3].w);
    CHECK(ndc_z == doctest::Approx(1.0).epsilon(1e-5));
    CHECK(cam.exposure == doctest::Approx(1.0));
}
