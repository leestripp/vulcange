// Hot-reloadable plugin system end-to-end (Plan §17.1/§17.3): dlopen via the
// versioned C ABI, lifecycle, state handoff across reload, code swap at the
// same path (simulating a rebuild), ABI rejection, and rollback on a broken
// rebuild. Test plugins log their counter at shutdown so state flow is
// observable through the host log service.

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include <vge/plugin/host.hpp>

using namespace vulcanGE;

namespace {

const std::filesystem::path kPluginDir = VGE_TEST_PLUGIN_DIR;

struct LogCapture {
    std::vector<std::string> messages;
    [[nodiscard]] std::size_t count(const std::string& needle) const {
        std::size_t n = 0;
        for (const auto& m : messages) {
            if (m.find(needle) != std::string::npos) ++n;
        }
        return n;
    }
};

void copy_over(const std::filesystem::path& from, const std::filesystem::path& to) {
    std::filesystem::copy_file(from, to, std::filesystem::copy_options::overwrite_existing);
}

} // namespace

TEST_CASE("Plugin: load, tick, unload through the C ABI") {
    plugin::PluginHost host;
    LogCapture logs;
    host.set_log_fn([&](int, std::string_view m) { logs.messages.emplace_back(m); });

    auto p = host.load(kPluginDir / "echo_v1.so");
    REQUIRE(p.has_value());
    CHECK(p->name() == "echo_v1");
    CHECK(static_cast<bool>(*p));

    for (int i = 0; i < 3; ++i) p->update(1.0F / 60.0F);

    p = plugin::Plugin{}; // unload
    CHECK(logs.count("echo_v1 shutdown counter=3") == 1);
}

TEST_CASE("Plugin: host rejects missing file, bad ABI, non-plugin") {
    plugin::PluginHost host;
    host.set_log_fn([](int, std::string_view) {});

    CHECK(!host.load(kPluginDir / "does_not_exist.so").has_value());
    CHECK(!host.load(kPluginDir / "bad_version.so").has_value()); // ABI 999 vs host 1

    // A valid .so without the entry symbol (the test plugin build artifact
    // of a different name is fine — use the audio lib archive path instead).
    const auto not_a_plugin = std::filesystem::temp_directory_path() / "vge_not_a_plugin.so";
    {
        std::ofstream f(not_a_plugin, std::ios::binary);
        f << "not an elf at all";
    }
    CHECK(!host.load(not_a_plugin).has_value());
    std::filesystem::remove(not_a_plugin);
}

TEST_CASE("Plugin: hot reload swaps code and preserves state (§17.1/§17.3)") {
    plugin::PluginHost host;
    LogCapture logs;
    host.set_log_fn([&](int, std::string_view m) { logs.messages.emplace_back(m); });

    // Simulate a live build output path: start at v1.
    const auto live = host.cache_dir() / "live_echo.so";
    copy_over(kPluginDir / "echo_v1.so", live);

    auto p = host.load(live);
    REQUIRE(p.has_value());
    CHECK(p->name() == "echo_v1");
    for (int i = 0; i < 5; ++i) p->update(0.016F); // counter = 5

    // "Rebuild": v2 code lands at the same path.
    copy_over(kPluginDir / "echo_v2.so", live);
    const auto r1 = p->reload();
    REQUIRE(r1.has_value());
    CHECK(p->name() == "echo_v2");                       // new code live
    CHECK(logs.count("echo_v1 shutdown counter=5") == 1); // old state saved

    p->update(0.016F);
    p->update(0.016F); // v2 ticks by tens: 5 + 10 + 10 = 25

    // Rebuild back to v1.
    copy_over(kPluginDir / "echo_v1.so", live);
    const auto r2 = p->reload();
    REQUIRE(r2.has_value());
    CHECK(p->name() == "echo_v1");
    CHECK(logs.count("echo_v2 shutdown counter=25") == 1); // state crossed the swap

    p->update(0.016F); // 25 + 1 = 26
    p = plugin::Plugin{};
    CHECK(logs.count("echo_v1 shutdown counter=26") == 1);

    std::filesystem::remove(live);
}

TEST_CASE("Plugin: broken rebuild rolls back to the previous image") {
    plugin::PluginHost host;
    LogCapture logs;
    host.set_log_fn([&](int, std::string_view m) { logs.messages.emplace_back(m); });

    const auto live = host.cache_dir() / "live_rollback.so";
    copy_over(kPluginDir / "echo_v1.so", live);

    auto p = host.load(live);
    REQUIRE(p.has_value());
    p->update(0.016F); // counter = 1

    // Broken "rebuild": garbage at the same path.
    {
        std::ofstream f(live, std::ios::binary | std::ios::trunc);
        f << "definitely not a shared library";
    }
    const auto r = p->reload();
    CHECK(!r.has_value());          // reload reports failure...
    CHECK(static_cast<bool>(*p));   // ...but the old build is still live
    CHECK(p->name() == "echo_v1");
    p->update(0.016F);              // counter = 2 (state restored on rollback)
    p = plugin::Plugin{};
    CHECK(logs.count("echo_v1 shutdown counter=2") == 1);

    std::filesystem::remove(live);
}
