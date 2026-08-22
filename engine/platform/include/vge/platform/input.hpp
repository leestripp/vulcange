#pragma once

// vge::platform::InputSystem — Plan §4.7.
// Action-mapping layer on top of GLFW (the locked windowing/input backend):
// raw device state maps to named gameplay actions through rebindable,
// context-sensitive maps with priority stacking (Menu over Gameplay, ...).
// Every edge event is captured with a frame timestamp into a deterministic
// recording stream that feeds the replay/test harness (§16.4) — tests and
// headless runs drive the system through inject()/replay_frame() instead
// of a real window.

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace vulcanGE::platform {

class Window;

enum class InputSource : std::uint8_t { key, mouse_button };

// A physical control bound to an action. Codes are raw GLFW constants
// (GLFW_KEY_*, GLFW_MOUSE_BUTTON_*) — GLFW is the exclusive backend (§4.7).
struct Binding {
    InputSource source = InputSource::key;
    int code = 0;
};
[[nodiscard]] constexpr bool operator==(Binding a, Binding b) noexcept {
    return a.source == b.source && a.code == b.code;
}

struct ActionId {
    std::uint32_t value = ~0u;
};
[[nodiscard]] constexpr bool operator==(ActionId a, ActionId b) noexcept {
    return a.value == b.value;
}
[[nodiscard]] constexpr bool valid(ActionId a) noexcept { return a.value != ~0u; }

// Frame-stamped edge event — the deterministic replay stream (§16.4).
struct InputEvent {
    std::uint64_t frame = 0;
    Binding binding{};
    bool down = false;
};

class InputSystem {
public:
    // ---- Context stack (priority: top of stack shadows everything below) ----
    void push_context(std::string name);
    void pop_context(); // no-op when the stack is empty
    [[nodiscard]] std::string_view active_context() const;

    // ---- Action maps (rebindable, §4.7) ----
    [[nodiscard]] ActionId define_action(std::string_view context, std::string_view action,
                                         std::vector<Binding> bindings = {});
    void rebind(ActionId action, std::vector<Binding> bindings);
    // Resolve an action by name, walking the context stack top-down.
    [[nodiscard]] ActionId resolve(std::string_view action) const;

    // ---- Per-frame driver ----
    // begin_frame() latches a new frame: edges from the previous frame clear,
    // the frame counter advances. Then feed events — poll() for a live
    // window, inject() for tests, replay_frame() for recordings — and query.
    void begin_frame();
    void poll(const Window& window);
    void inject(Binding binding, bool down);

    // Replaying suppresses re-recording so a replayed stream stays identical.
    void set_recording_enabled(bool on) noexcept { recording_enabled_ = on; }
    [[nodiscard]] bool recording_enabled() const noexcept { return recording_enabled_; }

    [[nodiscard]] bool down(ActionId action) const;     // held
    [[nodiscard]] bool pressed(ActionId action) const;  // went down this frame
    [[nodiscard]] bool released(ActionId action) const; // went up this frame
    // Name-based convenience (resolves through the context stack).
    [[nodiscard]] bool down(std::string_view action) const { return down(resolve(action)); }
    [[nodiscard]] bool pressed(std::string_view action) const { return pressed(resolve(action)); }
    [[nodiscard]] bool released(std::string_view action) const {
        return released(resolve(action));
    }

    [[nodiscard]] std::uint64_t frame() const noexcept { return frame_; }

    // ---- Recording & deterministic replay (§16.4) ----
    [[nodiscard]] const std::vector<InputEvent>& recording() const { return recording_; }
    [[nodiscard]] bool save_recording(const std::string& path) const;
    bool load_recording(const std::string& path); // replaces the current stream
    // Inject every recorded event stamped `frame` (call after begin_frame()).
    void replay_frame(std::uint64_t frame);

private:
    struct Action {
        std::string name;
        std::vector<Binding> bindings;
    };
    struct Context {
        std::string name;
        std::vector<std::uint32_t> actions; // indices into actions_
    };

    [[nodiscard]] static std::uint64_t binding_key(Binding b) noexcept;
    [[nodiscard]] Context* find_context(std::string_view name);
    [[nodiscard]] const Action* action(ActionId id) const;
    [[nodiscard]] bool physically_down(Binding b) const;

    std::vector<Context> contexts_;
    std::vector<Action> actions_;
    std::unordered_map<std::uint64_t, bool> physical_; // binding_key -> held
    std::vector<Binding> watched_;                     // union of all bindings
    std::vector<Binding> pressed_;
    std::vector<Binding> released_;
    std::vector<InputEvent> recording_;
    std::uint64_t frame_ = 0;
    bool recording_enabled_ = true;
};

} // namespace vulcanGE::platform
