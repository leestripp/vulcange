#pragma once

// vge::config — console variables & developer console core (Plan §17.5).
//
// CvarRegistry owns every tunable (r_* render, t_* terrain, log_* ...) as a
// typed cvar settable at runtime from the dev console, config files, or the
// command line. Config persistence is a flat TOML-subset file
// ("name = value" lines) holding archive-flagged cvars.
//
// Console is a headless command processor: register_command() handlers,
// Quake-style cvar passthrough ("r_exposure 1.4" sets, "r_exposure" reads),
// history, an output log ring for the UI overlay (§15), and prefix
// autocomplete across commands + cvars. The console never touches
// platform/input code; the overlay feeds it key events and pulls the log.

#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vulcanGE::config {

struct Error {
    std::string message;
};

enum class CvarFlag : std::uint8_t {
    none = 0,
    read_only = 1 << 0, // set at registration only
    archive = 1 << 1,   // persisted by save()
};

[[nodiscard]] constexpr CvarFlag operator|(CvarFlag a, CvarFlag b) noexcept {
    return static_cast<CvarFlag>(static_cast<std::uint8_t>(a) | static_cast<std::uint8_t>(b));
}
[[nodiscard]] constexpr bool has_flag(CvarFlag v, CvarFlag f) noexcept {
    return (static_cast<std::uint8_t>(v) & static_cast<std::uint8_t>(f)) != 0;
}

enum class CvarType : std::uint8_t { integer, number, boolean, string };

struct Cvar {
    std::string name;
    std::string description;
    CvarType type = CvarType::string;
    CvarFlag flags = CvarFlag::none;
    std::int64_t int_value = 0;
    double float_value = 0.0;
    bool bool_value = false;
    std::string string_value;
    std::string default_string; // restart value
    double min = 0.0, max = 0.0; // numeric clamp range (min < max enables)
};

using ChangeFn = std::function<void(const Cvar&)>;

class CvarRegistry {
public:
    [[nodiscard]] std::expected<Cvar*, Error> register_int(std::string name, std::int64_t def,
                                                           std::string desc,
                                                           CvarFlag flags = CvarFlag::none,
                                                           std::int64_t min = 0,
                                                           std::int64_t max = -1);
    [[nodiscard]] std::expected<Cvar*, Error> register_float(std::string name, double def,
                                                             std::string desc,
                                                             CvarFlag flags = CvarFlag::none,
                                                             double min = 0.0, double max = -1.0);
    [[nodiscard]] std::expected<Cvar*, Error> register_bool(std::string name, bool def,
                                                            std::string desc,
                                                            CvarFlag flags = CvarFlag::none);
    [[nodiscard]] std::expected<Cvar*, Error> register_string(std::string name, const std::string& def,
                                                              std::string desc,
                                                              CvarFlag flags = CvarFlag::none);

    [[nodiscard]] Cvar* find(std::string_view name);
    [[nodiscard]] const Cvar* find(std::string_view name) const;

    // Stringly set with type coercion + range clamping (console/config path).
    [[nodiscard]] std::expected<void, Error> set(std::string_view name, std::string_view value);
    [[nodiscard]] std::string value_string(std::string_view name) const;

    [[nodiscard]] std::int64_t get_int(std::string_view name, std::int64_t fallback = 0) const;
    [[nodiscard]] double get_float(std::string_view name, double fallback = 0.0) const;
    [[nodiscard]] bool get_bool(std::string_view name, bool fallback = false) const;
    [[nodiscard]] std::string get_string(std::string_view name, std::string fallback = {}) const;

    void on_change(std::string_view name, ChangeFn fn);

    [[nodiscard]] std::vector<const Cvar*> list() const; // sorted by name
    [[nodiscard]] std::vector<std::string> complete(std::string_view prefix) const;

    // Flat TOML subset: archive-flagged cvars only. load() applies known
    // names, counts applied, and collects warnings for the rest.
    [[nodiscard]] std::expected<void, Error> save(const std::filesystem::path& path) const;
    struct LoadResult {
        std::size_t applied = 0;
        std::vector<std::string> warnings;
    };
    [[nodiscard]] std::expected<LoadResult, Error> load(const std::filesystem::path& path);

private:
    std::vector<std::unique_ptr<Cvar>> cvars_; // stable Cvar* across growth
    std::vector<std::pair<std::string, ChangeFn>> change_fns_;
    void fire_change(const Cvar& c);
};

// Quake-style headless dev console.
class Console {
public:
    explicit Console(CvarRegistry& cvars, std::size_t log_capacity = 256);

    using CommandFn = std::function<void(std::span<const std::string> args, Console& console)>;
    [[nodiscard]] std::expected<void, Error> register_command(std::string name, std::string help,
                                                              CommandFn fn);

    // Executes one line: "cmd arg1 arg2", "cvar value", or "cvar" (print).
    void exec(std::string_view line);

    void print(std::string_view line); // appends to the UI log ring
    [[nodiscard]] std::vector<std::string> log_lines() const; // snapshot (deque ring)

    void push_history(std::string_view line);
    [[nodiscard]] std::span<const std::string> history() const;

    [[nodiscard]] std::vector<std::string> complete(std::string_view prefix) const;

    // Tokenizer: whitespace-separated, double quotes group, \" escape.
    [[nodiscard]] static std::vector<std::string> tokenize(std::string_view line);

private:
    CvarRegistry& cvars_;
    struct Command {
        std::string name, help;
        CommandFn fn;
    };
    std::vector<Command> commands_;
    std::deque<std::string> log_;
    std::size_t log_capacity_;
    std::vector<std::string> history_;
};

} // namespace vulcanGE::config
