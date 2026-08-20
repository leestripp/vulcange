#pragma once

// vge::plugin host — dynamic .so loading + hot reload (Plan §17.1/§17.3).
//
// PluginHost loads plugin shared libraries through the versioned C ABI
// (abi.h). Loading copies the .so to a unique cache path first, so a
// plugin can be rebuilt on disk and reloaded without the OS serving the
// stale in-memory image (dlopen caches by inode).
//
// Hot reload (§17.3): Plugin::reload() serializes plugin state, shuts the
// plugin down, dlcloses the image, dlopens the new build and deserializes
// the state into it. The CALLER must quiesce the task graph before reload
// or unload so no fiber is executing plugin code when dlclose runs.

#include <vge/plugin/abi.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vulcanGE::plugin {

struct Error {
    std::string message;
};

using LogFn = std::function<void(int level, std::string_view message)>;

class PluginHost;

// One loaded plugin image. Move-only; destruction unloads (shutdown+dlclose).
class Plugin {
public:
    Plugin();
    ~Plugin();
    Plugin(const Plugin&) = delete;
    Plugin& operator=(const Plugin&) = delete;
    Plugin(Plugin&&) noexcept;
    Plugin& operator=(Plugin&&) noexcept;

    [[nodiscard]] std::string_view name() const;
    [[nodiscard]] const std::filesystem::path& source_path() const;

    void update(float dt);

    // Hot reload from source_path (which must have been rebuilt on disk).
    // State is serialized across the swap; deserialize failure leaves the
    // new instance in its default state (plugin-defined).
    [[nodiscard]] std::expected<void, Error> reload();

    [[nodiscard]] explicit operator bool() const noexcept;

private:
    friend class PluginHost;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class PluginHost {
public:
    PluginHost();
    ~PluginHost();
    PluginHost(const PluginHost&) = delete;
    PluginHost& operator=(const PluginHost&) = delete;

    // Forwarded to plugins as the host log service. Default: stderr.
    void set_log_fn(LogFn fn);

    [[nodiscard]] std::expected<Plugin, Error> load(const std::filesystem::path& so_path);

    // Directory where plugin images are copied before dlopen (unique per load).
    [[nodiscard]] const std::filesystem::path& cache_dir() const;

private:
    LogFn log_fn_;
    std::filesystem::path cache_dir_;
    std::uint64_t copy_counter_ = 0;

    friend class Plugin;
    static std::expected<void, Error> open_image(Plugin::Impl& impl,
                                                 const std::filesystem::path& source,
                                                 const std::filesystem::path& image,
                                                 const VgePluginHostV1& host);
};

} // namespace vulcanGE::plugin
