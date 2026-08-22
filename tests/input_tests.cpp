// Input system (Plan §4.7): action mapping with rebindable, context-stacked
// maps; per-frame pressed/held/released edges; deterministic recording and
// replay for the §16.4 test harness. All headless via inject()/replay.

#include <cstdio>

#include <doctest/doctest.h>

#include <vge/platform/input.hpp>

using namespace vulcanGE;

constexpr platform::Binding key(int code) { return {platform::InputSource::key, code}; }
constexpr platform::Binding btn(int code) { return {platform::InputSource::mouse_button, code}; }

TEST_CASE("Input: actions report pressed/held/released edges") {
    platform::InputSystem in;
    const platform::ActionId jump =
        in.define_action("Gameplay", "Jump", {key(32)}); // GLFW_KEY_SPACE

    in.begin_frame();
    CHECK_FALSE(in.down(jump));
    CHECK_FALSE(in.pressed(jump));

    in.inject(key(32), true);
    CHECK(in.pressed(jump));
    CHECK(in.down(jump));
    CHECK_FALSE(in.released(jump));

    in.begin_frame(); // next frame: held, no edge
    CHECK(in.down(jump));
    CHECK_FALSE(in.pressed(jump));

    in.inject(key(32), false);
    CHECK(in.released(jump));
    CHECK_FALSE(in.down(jump));

    in.begin_frame();
    CHECK_FALSE(in.released(jump)); // edges last exactly one frame
}

TEST_CASE("Input: context stack shadows by priority, rebind works live") {
    platform::InputSystem in;
    const platform::ActionId fire = in.define_action("Gameplay", "Fire", {btn(0)});
    (void)in.define_action("Menu", "Fire", {key(13)}); // Enter in Menu

    in.push_context("Gameplay");
    CHECK(in.resolve("Fire") == fire);

    // Menu on top shadows Gameplay's Fire.
    in.push_context("Menu");
    CHECK(in.active_context() == "Menu");
    const platform::ActionId menu_fire = in.resolve("Fire");
    CHECK_FALSE(menu_fire == fire);

    in.begin_frame();
    in.inject(btn(0), true); // Gameplay binding — shadowed, no Menu edge
    CHECK_FALSE(in.pressed("Fire"));
    in.inject(key(13), true);
    CHECK(in.pressed("Fire")); // the Menu binding fires

    in.pop_context();
    CHECK(in.active_context() == "Gameplay");
    CHECK(in.resolve("Fire") == fire);
    CHECK(in.down("Fire")); // mouse still held underneath

    // Live rebind: Fire moves to mouse button 2.
    in.rebind(fire, {btn(2)});
    in.begin_frame();
    in.inject(btn(0), false);
    in.inject(btn(2), true);
    CHECK(in.pressed(fire));
}

TEST_CASE("Input: recordings replay deterministically (§16.4)") {
    const char* path = "input_recording_test.vgeir";
    {
        platform::InputSystem in;
        const platform::ActionId jump = in.define_action("Gameplay", "Jump", {key(32)});
        in.begin_frame();                    // frame 1
        in.inject(key(32), true);
        in.begin_frame();                    // frame 2 (held)
        in.begin_frame();                    // frame 3
        in.inject(key(32), false);
        CHECK(in.recording().size() == 2);   // edges only
        CHECK(in.recording()[0].frame == 1);
        CHECK(in.recording()[1].frame == 3);
        REQUIRE(in.save_recording(path));
        (void)jump;
    }
    platform::InputSystem replay;
    const platform::ActionId jump = replay.define_action("Gameplay", "Jump", {key(32)});
    REQUIRE(replay.load_recording(path));
    CHECK(replay.recording().size() == 2);

    replay.begin_frame(); // frame 1
    replay.replay_frame(1);
    CHECK(replay.pressed(jump));
    CHECK(replay.down(jump));
    replay.begin_frame(); // frame 2: held, no edge
    replay.replay_frame(2);
    CHECK(replay.down(jump));
    CHECK_FALSE(replay.pressed(jump));
    replay.begin_frame(); // frame 3
    replay.replay_frame(3);
    CHECK(replay.released(jump));
    CHECK_FALSE(replay.down(jump));

    // Replay did not re-record: the stream is unchanged.
    CHECK(replay.recording().size() == 2);

    std::remove(path);
}

TEST_CASE("Input: unknown actions resolve invalid and read false") {
    platform::InputSystem in;
    CHECK_FALSE(platform::valid(in.resolve("Nope")));
    CHECK_FALSE(in.pressed("Nope"));
    CHECK_FALSE(in.down("Nope"));
    CHECK(in.active_context().empty());
    in.pop_context(); // no-op on an empty stack
    CHECK(in.active_context().empty());
}
