// vge::plugin — versioned C ABI boundary (Plan §17.3).
//
// Every engine<->plugin call crosses this struct of function pointers; no
// C++ types ever cross. Plugins export exactly one symbol:
//
//     extern "C" const VgePluginV1* vge_plugin_entry(void);
//
// Bump VGE_PLUGIN_API_VERSION and append a new struct when the ABI changes;
// the host refuses plugins whose api_version it does not understand.
//
// dlclose is only issued by the host after a full task-graph quiesce
// (caller responsibility, §17.3) so no fiber can dangle into plugin code.

#ifndef VGE_PLUGIN_ABI_H
#define VGE_PLUGIN_ABI_H

#include <stdint.h>

#define VGE_PLUGIN_API_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif

// Services the engine hands to the plugin at init. All pointers borrow.
typedef struct VgePluginHostV1 {
    uint32_t api_version; // host side of the handshake
    void* user;           // opaque engine context for the callbacks
    void (*log)(void* user, int level, const char* message); // 0=info 1=warn 2=err
} VgePluginHostV1;

typedef struct VgePluginV1 {
    uint32_t api_version; // must equal VGE_PLUGIN_API_VERSION

    const char* (*name)(void); // static string, never null

    // Lifecycle. init returns 0 on success and owns *state_out.
    int (*init)(void** state_out, const VgePluginHostV1* host);
    void (*shutdown)(void* state);

    // Per-frame tick (game thread, after task-graph quiesce on reload).
    void (*update)(void* state, float dt);

    // State handoff across hot reload. serialize writes up to cap bytes and
    // returns the count written (0 = stateless). deserialize returns 0 on
    // success; a version-mismatched blob should return nonzero and leave the
    // plugin in a default state.
    uint64_t (*state_size)(void* state);
    uint64_t (*serialize)(void* state, void* buffer, uint64_t cap);
    int (*deserialize)(void* state, const void* buffer, uint64_t size);
} VgePluginV1;

#ifdef __cplusplus
} // extern "C"
#endif

#endif // VGE_PLUGIN_ABI_H
