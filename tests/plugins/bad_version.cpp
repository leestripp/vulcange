// Test plugin with a bogus ABI version — the host must reject it.
#include <vge/plugin/abi.h>

#include <cstring>

static const char* bad_name(void) { return "bad_version"; }
static int bad_init(void** state_out, const VgePluginHostV1*) {
    *state_out = nullptr;
    return 0;
}
static void bad_shutdown(void*) {}
static void bad_update(void*, float) {}
static uint64_t bad_state_size(void*) { return 0; }
static uint64_t bad_serialize(void*, void*, uint64_t) { return 0; }
static int bad_deserialize(void*, const void*, uint64_t) { return 0; }

static const VgePluginV1 bad_table = {999u, // wrong on purpose
                                      bad_name,   bad_init,      bad_shutdown,
                                      bad_update, bad_state_size, bad_serialize,
                                      bad_deserialize};

extern "C" const VgePluginV1* vge_plugin_entry(void) { return &bad_table; }
