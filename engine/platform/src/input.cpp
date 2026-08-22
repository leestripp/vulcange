#include <vge/platform/input.hpp>

#include <vge/platform/window.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

namespace vulcanGE::platform {

std::uint64_t InputSystem::binding_key(Binding b) noexcept {
    return (static_cast<std::uint64_t>(b.source) << 40) |
           static_cast<std::uint32_t>(b.code);
}

InputSystem::Context* InputSystem::find_context(std::string_view name) {
    for (auto& c : contexts_) {
        if (c.name == name) return &c;
    }
    return nullptr;
}

const InputSystem::Action* InputSystem::action(ActionId id) const {
    return id.value < actions_.size() ? &actions_[id.value] : nullptr;
}

bool InputSystem::physically_down(Binding b) const {
    const auto it = physical_.find(binding_key(b));
    return it != physical_.end() && it->second;
}

void InputSystem::push_context(std::string name) {
    // Re-pushing a live context just re-raises it to the top. Find first:
    // moving the element out empties its name before any name comparison.
    const auto it = std::find_if(contexts_.begin(), contexts_.end(),
                                 [&](const Context& x) { return x.name == name; });
    if (it != contexts_.end()) {
        Context moved = std::move(*it);
        contexts_.erase(it);
        contexts_.push_back(std::move(moved));
        return;
    }
    contexts_.push_back(Context{.name = std::move(name), .actions = {}});
}

void InputSystem::pop_context() {
    if (!contexts_.empty()) contexts_.pop_back();
}

std::string_view InputSystem::active_context() const {
    return contexts_.empty() ? std::string_view{} : std::string_view{contexts_.back().name};
}

ActionId InputSystem::define_action(std::string_view context, std::string_view action,
                                    std::vector<Binding> bindings) {
    Context* ctx = find_context(context);
    if (ctx == nullptr) {
        contexts_.push_back(Context{.name = std::string(context), .actions = {}});
        ctx = &contexts_.back();
    }
    // Redefining an existing action replaces its bindings in place.
    for (const std::uint32_t idx : ctx->actions) {
        if (actions_[idx].name == action) {
            actions_[idx].bindings = std::move(bindings);
            return ActionId{idx};
        }
    }
    const auto id = static_cast<std::uint32_t>(actions_.size());
    // Register new physical controls in the watched set for polling.
    for (const Binding b : bindings) {
        if (std::find(watched_.begin(), watched_.end(), b) == watched_.end()) {
            watched_.push_back(b);
        }
    }
    actions_.push_back(Action{.name = std::string(action), .bindings = std::move(bindings)});
    ctx->actions.push_back(id);
    return ActionId{id};
}

void InputSystem::rebind(ActionId id, std::vector<Binding> bindings) {
    if (id.value >= actions_.size()) return;
    for (const Binding b : bindings) {
        if (std::find(watched_.begin(), watched_.end(), b) == watched_.end()) {
            watched_.push_back(b);
        }
    }
    actions_[id.value].bindings = std::move(bindings);
}

ActionId InputSystem::resolve(std::string_view name) const {
    for (auto it = contexts_.rbegin(); it != contexts_.rend(); ++it) {
        for (const std::uint32_t idx : it->actions) {
            if (actions_[idx].name == name) return ActionId{idx};
        }
    }
    return ActionId{};
}

void InputSystem::begin_frame() {
    ++frame_;
    pressed_.clear();
    released_.clear();
}

void InputSystem::poll(const Window& window) {
    GLFWwindow* w = window.handle();
    if (w == nullptr) return;
    for (const Binding b : watched_) {
        const int state = b.source == InputSource::key
                              ? glfwGetKey(w, b.code)
                              : glfwGetMouseButton(w, b.code);
        inject(b, state == GLFW_PRESS);
    }
}

void InputSystem::inject(Binding binding, bool down) {
    // Injected controls join the watched set so a replayed recording is
    // indistinguishable from live polling.
    if (std::find(watched_.begin(), watched_.end(), binding) == watched_.end()) {
        watched_.push_back(binding);
    }
    const std::uint64_t key = binding_key(binding);
    const bool was = physically_down(binding);
    physical_[key] = down;
    if (down == was) return; // no edge
    (down ? pressed_ : released_).push_back(binding);
    if (recording_enabled_) {
        recording_.push_back(InputEvent{.frame = frame_, .binding = binding, .down = down});
    }
}

bool InputSystem::down(ActionId id) const {
    const Action* a = action(id);
    if (a == nullptr) return false;
    return std::any_of(a->bindings.begin(), a->bindings.end(),
                       [&](Binding b) { return physically_down(b); });
}

bool InputSystem::pressed(ActionId id) const {
    const Action* a = action(id);
    if (a == nullptr) return false;
    return std::any_of(a->bindings.begin(), a->bindings.end(), [&](Binding b) {
        return std::find(pressed_.begin(), pressed_.end(), b) != pressed_.end();
    });
}

bool InputSystem::released(ActionId id) const {
    const Action* a = action(id);
    if (a == nullptr) return false;
    return std::any_of(a->bindings.begin(), a->bindings.end(), [&](Binding b) {
        return std::find(released_.begin(), released_.end(), b) != released_.end();
    });
}

// Binary stream: magic + count, then {frame u64, source u8, code i32, down u8}
// per event. Deterministic across runs/platforms (fixed widths, LE host).
bool InputSystem::save_recording(const std::string& path) const {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    const std::array<char, 8> magic{'V', 'G', 'E', 'I', 'R', 'P', 'L', 'Y'};
    f.write(magic.data(), magic.size());
    const std::uint64_t count = recording_.size();
    f.write(reinterpret_cast<const char*>(&count), sizeof(count));
    for (const InputEvent& e : recording_) {
        f.write(reinterpret_cast<const char*>(&e.frame), sizeof(e.frame));
        const auto src = static_cast<std::uint8_t>(e.binding.source);
        f.write(reinterpret_cast<const char*>(&src), sizeof(src));
        f.write(reinterpret_cast<const char*>(&e.binding.code), sizeof(e.binding.code));
        const auto dn = static_cast<std::uint8_t>(e.down ? 1 : 0);
        f.write(reinterpret_cast<const char*>(&dn), sizeof(dn));
    }
    return f.good();
}

bool InputSystem::load_recording(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::array<char, 8> magic{};
    f.read(magic.data(), magic.size());
    if (!f || magic != std::array<char, 8>{'V', 'G', 'E', 'I', 'R', 'P', 'L', 'Y'}) return false;
    std::uint64_t count = 0;
    f.read(reinterpret_cast<char*>(&count), sizeof(count));
    std::vector<InputEvent> events;
    events.reserve(count);
    for (std::uint64_t i = 0; i < count; ++i) {
        InputEvent e{};
        std::uint8_t src = 0, dn = 0;
        f.read(reinterpret_cast<char*>(&e.frame), sizeof(e.frame));
        f.read(reinterpret_cast<char*>(&src), sizeof(src));
        f.read(reinterpret_cast<char*>(&e.binding.code), sizeof(e.binding.code));
        f.read(reinterpret_cast<char*>(&dn), sizeof(dn));
        if (!f) return false;
        e.binding.source = static_cast<InputSource>(src);
        e.down = dn != 0;
        events.push_back(e);
    }
    recording_ = std::move(events);
    return true;
}

void InputSystem::replay_frame(std::uint64_t frame) {
    // Snapshot first: inject() mutates watched_ and must not run while we
    // iterate recording_, and replayed edges are never re-recorded.
    std::vector<InputEvent> due;
    for (const InputEvent& e : recording_) {
        if (e.frame == frame) due.push_back(e);
    }
    const bool was_recording = recording_enabled_;
    recording_enabled_ = false;
    for (const InputEvent& e : due) inject(e.binding, e.down);
    recording_enabled_ = was_recording;
}

} // namespace vulcanGE::platform
