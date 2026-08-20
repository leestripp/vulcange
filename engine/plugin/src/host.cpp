#include <vge/plugin/host.hpp>

#include <dlfcn.h>

#include <cstdio>
#include <system_error>
#include <unistd.h>

namespace vulcanGE::plugin {

struct Plugin::Impl {
    void* handle = nullptr;
    const VgePluginV1* table = nullptr;
    void* state = nullptr;
    std::filesystem::path source;   // where reload() reads the fresh build
    std::filesystem::path image;    // cache copy actually dlopened
    VgePluginHostV1 host{};
    LogFn log_fn;
    std::uint64_t reload_serial_ = 0;

    void close() {
        if (table != nullptr && state != nullptr) table->shutdown(state);
        state = nullptr;
        table = nullptr;
        if (handle != nullptr) {
            (void)dlclose(handle);
            handle = nullptr;
        }
    }

    ~Impl() {
        close();
        if (!image.empty()) {
            std::error_code ec;
            std::filesystem::remove(image, ec);
        }
    }
};

namespace {

// Copy first: dlopen caches by inode, so loading a rebuilt .so in place
// would serve the stale mapping. A unique cache path sidesteps it.
[[nodiscard]] std::expected<void, Error> copy_image(const std::filesystem::path& source,
                                                    const std::filesystem::path& image) {
    std::error_code ec;
    std::filesystem::copy_file(source, image, std::filesystem::copy_options::overwrite_existing,
                               ec);
    if (ec) return std::unexpected(Error{"copy failed: " + ec.message()});
    return {};
}

} // namespace

Plugin::Plugin() = default;
Plugin::~Plugin() = default;
Plugin::Plugin(Plugin&&) noexcept = default;
Plugin& Plugin::operator=(Plugin&&) noexcept = default;

std::string_view Plugin::name() const {
    return (impl_ && impl_->table) ? impl_->table->name() : std::string_view{};
}

const std::filesystem::path& Plugin::source_path() const {
    static const std::filesystem::path empty;
    return impl_ ? impl_->source : empty;
}

void Plugin::update(float dt) {
    if (impl_ && impl_->table && impl_->state) impl_->table->update(impl_->state, dt);
}

Plugin::operator bool() const noexcept { return impl_ && impl_->handle != nullptr; }

std::expected<void, Error> Plugin::reload() {
    if (!impl_ || impl_->handle == nullptr) {
        return std::unexpected(Error{"reload on empty plugin"});
    }
    if (!std::filesystem::exists(impl_->source)) {
        return std::unexpected(Error{"plugin source missing: " + impl_->source.string()});
    }

    // 1. Serialize state out of the live image.
    std::vector<std::byte> blob;
    if (impl_->table->state_size != nullptr) {
        blob.resize(impl_->table->state_size(impl_->state));
    }
    std::uint64_t written = 0;
    if (!blob.empty() && impl_->table->serialize != nullptr) {
        written = impl_->table->serialize(impl_->state, blob.data(), blob.size());
    }
    blob.resize(written);

    // 2. Quiesce is the caller's job (§17.3). Close the old image but keep
    //    its cache file so a failed reload can roll back to it.
    const std::filesystem::path old_image = impl_->image;
    impl_->close();

    // 3. Open the fresh build.
    const auto fresh_image =
        old_image.parent_path() /
        (impl_->source.stem().string() + "_r" + std::to_string(++impl_->reload_serial_) + ".so");
    if (auto ok = copy_image(impl_->source, fresh_image); !ok) {
        impl_->image = old_image;
        (void)PluginHost::open_image(*impl_, impl_->source, old_image, impl_->host);
        if (!blob.empty() && impl_->handle != nullptr && impl_->table->deserialize != nullptr) {
            (void)impl_->table->deserialize(impl_->state, blob.data(), blob.size());
        }
        return std::unexpected(Error{"reload failed (rolled back): " + ok.error().message});
    }
    impl_->image = fresh_image;

    if (auto ok = PluginHost::open_image(*impl_, impl_->source, fresh_image, impl_->host); !ok) {
        // Roll back to the previous image (still on disk) and restore state.
        impl_->image = old_image;
        if (auto rb = PluginHost::open_image(*impl_, impl_->source, old_image, impl_->host);
            rb.has_value() && !blob.empty() && impl_->table->deserialize != nullptr) {
            (void)impl_->table->deserialize(impl_->state, blob.data(), blob.size());
        }
        if (impl_->handle == nullptr) {
            return std::unexpected(Error{"reload failed and rollback failed: " + ok.error().message});
        }
        return std::unexpected(Error{"reload failed (rolled back to previous build): " +
                                     ok.error().message});
    }

    // 4. Hand state to the new instance.
    if (!blob.empty() && impl_->table->deserialize != nullptr) {
        (void)impl_->table->deserialize(impl_->state, blob.data(), blob.size());
    }
    std::error_code ec;
    std::filesystem::remove(old_image, ec);
    return {};
}

PluginHost::PluginHost() {
    set_log_fn([](int level, std::string_view msg) {
        std::fprintf(stderr, "[plugin %d] %.*s\n", level, static_cast<int>(msg.size()),
                     msg.data());
    });
    cache_dir_ = std::filesystem::temp_directory_path() /
                 ("vulcanGE_plugins_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::create_directories(cache_dir_, ec);
}

PluginHost::~PluginHost() {
    // Plugins must be unloaded before the host; leftover cache files are
    // still removed (dlclosed images are safe to delete).
    std::error_code ec;
    std::filesystem::remove_all(cache_dir_, ec);
}

void PluginHost::set_log_fn(LogFn fn) { log_fn_ = std::move(fn); }

const std::filesystem::path& PluginHost::cache_dir() const { return cache_dir_; }

std::expected<void, Error> PluginHost::open_image(Plugin::Impl& impl,
                                                  const std::filesystem::path& source,
                                                  const std::filesystem::path& image,
                                                  const VgePluginHostV1& host) {
    void* handle = dlopen(image.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        return std::unexpected(Error{std::string{"dlopen failed: "} + dlerror()});
    }

    dlerror(); // clear
    using EntryFn = const VgePluginV1* (*)();
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) dlsym idiom
    const auto entry = reinterpret_cast<EntryFn>(dlsym(handle, "vge_plugin_entry"));
    const char* sym_err = dlerror();
    if (sym_err != nullptr || entry == nullptr) {
        (void)dlclose(handle);
        return std::unexpected(Error{"no vge_plugin_entry symbol (not a vulcanGE plugin?)"});
    }
    const VgePluginV1* table = entry();
    if (table == nullptr || table->api_version != VGE_PLUGIN_API_VERSION) {
        (void)dlclose(handle);
        return std::unexpected(Error{"plugin ABI version mismatch (host " +
                                     std::to_string(VGE_PLUGIN_API_VERSION) + ")"});
    }

    void* state = nullptr;
    if (table->init == nullptr || table->shutdown == nullptr || table->update == nullptr ||
        table->name == nullptr) {
        (void)dlclose(handle);
        return std::unexpected(Error{"plugin exports an incomplete ABI table"});
    }
    // The plugin keeps the host pointer for its whole lifetime — it must be
    // the persistent Impl copy, never a stack local.
    impl.host = host;
    if (table->init(&state, &impl.host) != 0) {
        (void)dlclose(handle);
        return std::unexpected(Error{"plugin init failed"});
    }

    impl.handle = handle;
    impl.table = table;
    impl.state = state;
    impl.source = source;
    impl.image = image;
    return {};
}

std::expected<Plugin, Error> PluginHost::load(const std::filesystem::path& so_path) {
    if (!std::filesystem::exists(so_path)) {
        return std::unexpected(Error{"plugin not found: " + so_path.string()});
    }

    Plugin p;
    p.impl_ = std::make_unique<Plugin::Impl>();
    p.impl_->log_fn = log_fn_;

    VgePluginHostV1 host_api{};
    host_api.api_version = VGE_PLUGIN_API_VERSION;
    host_api.user = p.impl_.get();
    host_api.log = [](void* user, int level, const char* message) {
        auto* impl = static_cast<Plugin::Impl*>(user);
        if (impl->log_fn) impl->log_fn(level, message != nullptr ? message : "");
    };

    const auto image = cache_dir_ / (so_path.stem().string() + "_" +
                                     std::to_string(copy_counter_++) + ".so");
    if (auto ok = copy_image(so_path, image); !ok) return std::unexpected(ok.error());
    if (auto ok = open_image(*p.impl_, so_path, image, host_api); !ok) {
        return std::unexpected(ok.error());
    }
    return p;
}

} // namespace vulcanGE::plugin
