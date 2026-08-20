#pragma once

// vge::plugin SDK — author-side helpers (Plan §17.1/§17.4).
//
// Gameplay is native C++23 compiled into .so plugins. Derive from
// vge::plugin::PluginBase, then instantiate the entry point with one line:
//
//     class MyGame : public vge::plugin::PluginBase { ... };
//     VGE_PLUGIN_ENTRY(MyGame, "my_game")
//
// The macro emits the C trampolines + the exported vge_plugin_entry symbol.
// State that must survive hot reload goes through serialize/deserialize
// (keep it POD or your own versioned blob).

#include <vge/plugin/abi.h>

#include <cstring>
#include <memory>
#include <new>
#include <type_traits>

namespace vulcanGE::plugin {

class PluginBase {
public:
    virtual ~PluginBase() = default;
    virtual void init(const VgePluginHostV1* host) { host_ = host; }
    virtual void shutdown() {}
    virtual void update(float dt) = 0;
    // Default: stateless (nothing survives reload).
    virtual std::uint64_t state_size() const { return 0; }
    virtual std::uint64_t serialize(void* /*buffer*/, std::uint64_t /*cap*/) const { return 0; }
    virtual bool deserialize(const void* /*buffer*/, std::uint64_t /*size*/) { return false; }

    void log(int level, const char* message) const {
        if (host_ != nullptr && host_->log != nullptr) host_->log(host_->user, level, message);
    }

private:
    const VgePluginHostV1* host_ = nullptr; // borrowed from engine
};

} // namespace vulcanGE::plugin

#define VGE_PLUGIN_ENTRY(ClassName, PluginName)                                              \
    static_assert(std::is_base_of_v<::vulcanGE::plugin::PluginBase, ClassName>);             \
    extern "C" {                                                                             \
    static int vge_entry_init(void** state_out, const VgePluginHostV1* host) {               \
        auto* p = new (std::nothrow) ClassName();                                            \
        if (p == nullptr) return 1;                                                          \
        p->init(host);                                                                       \
        *state_out = p;                                                                      \
        return 0;                                                                            \
    }                                                                                        \
    static void vge_entry_shutdown(void* state) {                                            \
        auto* p = static_cast<ClassName*>(state);                                            \
        if (p != nullptr) { p->shutdown(); delete p; }                                       \
    }                                                                                        \
    static void vge_entry_update(void* state, float dt) {                                    \
        static_cast<ClassName*>(state)->update(dt);                                          \
    }                                                                                        \
    static uint64_t vge_entry_state_size(void* state) {                                      \
        return static_cast<ClassName*>(state)->state_size();                                 \
    }                                                                                        \
    static uint64_t vge_entry_serialize(void* state, void* buffer, uint64_t cap) {           \
        return static_cast<ClassName*>(state)->serialize(buffer, cap);                       \
    }                                                                                        \
    static int vge_entry_deserialize(void* state, const void* buffer, uint64_t size) {       \
        return static_cast<ClassName*>(state)->deserialize(buffer, size) ? 0 : 1;            \
    }                                                                                        \
    static const char* vge_entry_name(void) { return PluginName; }                           \
    static const VgePluginV1 vge_entry_table = {                                             \
        VGE_PLUGIN_API_VERSION, vge_entry_name,     vge_entry_init,                          \
        vge_entry_shutdown,     vge_entry_update,   vge_entry_state_size,                    \
        vge_entry_serialize,    vge_entry_deserialize};                                      \
    const VgePluginV1* vge_plugin_entry(void) { return &vge_entry_table; }                   \
    }
