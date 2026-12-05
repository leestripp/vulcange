#include <vge/config/config.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace vulcanGE::config {

namespace {

[[nodiscard]] bool valid_name(std::string_view name) noexcept {
    if (name.empty()) return false;
    return std::ranges::all_of(name, [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '_' || c == '.' || c == '-';
    });
}

[[nodiscard]] std::string trim(std::string_view s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string_view::npos) return {};
    const auto e = s.find_last_not_of(" \t\r\n");
    return std::string{s.substr(b, e - b + 1)};
}

[[nodiscard]] std::string unquote(std::string_view s) {
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        s = s.substr(1, s.size() - 2);
    }
    return std::string{s};
}

[[nodiscard]] std::string quote_if_needed(std::string_view s) {
    if (s.find_first_of(" \t\"#") == std::string_view::npos) return std::string{s};
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    out += '"';
    return out;
}

[[nodiscard]] bool parse_bool(std::string_view v, bool& out) noexcept {
    if (v == "1" || v == "true" || v == "on" || v == "yes") {
        out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "off" || v == "no") {
        out = false;
        return true;
    }
    return false;
}

} // namespace

// ---- CvarRegistry ----

std::expected<Cvar*, Error> CvarRegistry::register_int(std::string name, std::int64_t def,
                                                       std::string desc, CvarFlag flags,
                                                       std::int64_t min, std::int64_t max) {
    if (!valid_name(name)) return std::unexpected(Error{"invalid cvar name: " + name});
    if (find(name) != nullptr) return std::unexpected(Error{"duplicate cvar: " + name});
    auto c = std::make_unique<Cvar>();
    c->name = std::move(name);
    c->description = std::move(desc);
    c->type = CvarType::integer;
    c->flags = flags;
    c->int_value = (min < max) ? std::clamp(def, min, max) : def;
    c->min = static_cast<double>(min);
    c->max = static_cast<double>(max);
    c->default_string = std::to_string(c->int_value);
    cvars_.push_back(std::move(c));
    return cvars_.back().get();
}

std::expected<Cvar*, Error> CvarRegistry::register_float(std::string name, double def,
                                                         std::string desc, CvarFlag flags,
                                                         double min, double max) {
    if (!valid_name(name)) return std::unexpected(Error{"invalid cvar name: " + name});
    if (find(name) != nullptr) return std::unexpected(Error{"duplicate cvar: " + name});
    auto c = std::make_unique<Cvar>();
    c->name = std::move(name);
    c->description = std::move(desc);
    c->type = CvarType::number;
    c->flags = flags;
    c->float_value = (min < max) ? std::clamp(def, min, max) : def;
    c->min = min;
    c->max = max;
    c->default_string = std::to_string(c->float_value);
    cvars_.push_back(std::move(c));
    return cvars_.back().get();
}

std::expected<Cvar*, Error> CvarRegistry::register_bool(std::string name, bool def,
                                                        std::string desc, CvarFlag flags) {
    if (!valid_name(name)) return std::unexpected(Error{"invalid cvar name: " + name});
    if (find(name) != nullptr) return std::unexpected(Error{"duplicate cvar: " + name});
    auto c = std::make_unique<Cvar>();
    c->name = std::move(name);
    c->description = std::move(desc);
    c->type = CvarType::boolean;
    c->flags = flags;
    c->bool_value = def;
    c->default_string = def ? "true" : "false";
    cvars_.push_back(std::move(c));
    return cvars_.back().get();
}

std::expected<Cvar*, Error> CvarRegistry::register_string(std::string name, const std::string& def,
                                                          std::string desc, CvarFlag flags) {
    if (!valid_name(name)) return std::unexpected(Error{"invalid cvar name: " + name});
    if (find(name) != nullptr) return std::unexpected(Error{"duplicate cvar: " + name});
    auto c = std::make_unique<Cvar>();
    c->name = std::move(name);
    c->description = std::move(desc);
    c->type = CvarType::string;
    c->flags = flags;
    c->string_value = def;
    c->default_string = def;
    cvars_.push_back(std::move(c));
    return cvars_.back().get();
}

Cvar* CvarRegistry::find(std::string_view name) {
    for (auto& c : cvars_) {
        if (c->name == name) return c.get();
    }
    return nullptr;
}
const Cvar* CvarRegistry::find(std::string_view name) const {
    for (const auto& c : cvars_) {
        if (c->name == name) return c.get();
    }
    return nullptr;
}

std::expected<void, Error> CvarRegistry::set(std::string_view name, std::string_view value) {
    Cvar* c = find(name);
    if (c == nullptr) return std::unexpected(Error{"unknown cvar: " + std::string{name}});
    if (has_flag(c->flags, CvarFlag::read_only)) {
        return std::unexpected(Error{"cvar is read-only: " + c->name});
    }
    const std::string v = unquote(trim(value));
    switch (c->type) {
    case CvarType::integer: {
        std::int64_t parsed = 0;
        const auto [ptr, ec] = std::from_chars(v.data(), v.data() + v.size(), parsed);
        if (ec != std::errc{} || ptr != v.data() + v.size()) {
            return std::unexpected(Error{"not an integer: " + v});
        }
        if (c->min < c->max) {
            parsed = std::clamp(parsed, static_cast<std::int64_t>(c->min),
                                static_cast<std::int64_t>(c->max));
        }
        c->int_value = parsed;
        break;
    }
    case CvarType::number: {
        char* end = nullptr;
        const double parsed = std::strtod(v.c_str(), &end);
        if (end != v.c_str() + v.size() || !std::isfinite(parsed)) {
            return std::unexpected(Error{"not a number: " + v});
        }
        c->float_value = (c->min < c->max) ? std::clamp(parsed, c->min, c->max) : parsed;
        break;
    }
    case CvarType::boolean: {
        bool parsed = false;
        if (!parse_bool(v, parsed)) return std::unexpected(Error{"not a boolean: " + v});
        c->bool_value = parsed;
        break;
    }
    case CvarType::string:
        c->string_value = v;
        break;
    }
    fire_change(*c);
    return {};
}

std::string CvarRegistry::value_string(std::string_view name) const {
    const Cvar* c = find(name);
    if (c == nullptr) return {};
    switch (c->type) {
    case CvarType::integer: return std::to_string(c->int_value);
    case CvarType::number: {
        char buf[64];
        (void)std::snprintf(buf, sizeof(buf), "%.6g", c->float_value);
        return buf;
    }
    case CvarType::boolean: return c->bool_value ? "true" : "false";
    case CvarType::string: return c->string_value;
    }
    return {};
}

std::int64_t CvarRegistry::get_int(std::string_view name, std::int64_t fallback) const {
    const Cvar* c = find(name);
    return (c != nullptr && c->type == CvarType::integer) ? c->int_value : fallback;
}
double CvarRegistry::get_float(std::string_view name, double fallback) const {
    const Cvar* c = find(name);
    return (c != nullptr && c->type == CvarType::number) ? c->float_value : fallback;
}
bool CvarRegistry::get_bool(std::string_view name, bool fallback) const {
    const Cvar* c = find(name);
    return (c != nullptr && c->type == CvarType::boolean) ? c->bool_value : fallback;
}
std::string CvarRegistry::get_string(std::string_view name, std::string fallback) const {
    const Cvar* c = find(name);
    return (c != nullptr && c->type == CvarType::string) ? c->string_value : std::move(fallback);
}

void CvarRegistry::on_change(std::string_view name, ChangeFn fn) {
    change_fns_.emplace_back(name, std::move(fn));
}

void CvarRegistry::fire_change(const Cvar& c) {
    for (const auto& [name, fn] : change_fns_) {
        if (name == c.name) fn(c);
    }
}

std::vector<const Cvar*> CvarRegistry::list() const {
    std::vector<const Cvar*> out;
    out.reserve(cvars_.size());
    for (const auto& c : cvars_) out.push_back(c.get());
    std::ranges::sort(out, {}, [](const Cvar* c) { return c->name; });
    return out;
}

std::vector<std::string> CvarRegistry::complete(std::string_view prefix) const {
    std::vector<std::string> out;
    for (const auto& c : cvars_) {
        if (c->name.starts_with(prefix)) out.push_back(c->name);
    }
    std::ranges::sort(out);
    return out;
}

std::expected<void, Error> CvarRegistry::save(const std::filesystem::path& path) const {
    std::ofstream f(path);
    if (!f) return std::unexpected(Error{"cannot write " + path.string()});
    f << "# vulcanGE configuration (Plan §17.5) — flat TOML subset\n";
    for (const Cvar* c : list()) {
        if (!has_flag(c->flags, CvarFlag::archive)) continue;
        f << c->name << " = " << quote_if_needed(value_string(c->name)) << '\n';
    }
    return {};
}

std::expected<CvarRegistry::LoadResult, Error>
CvarRegistry::load(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) return std::unexpected(Error{"cannot read " + path.string()});
    LoadResult result;
    std::string line;
    std::size_t lineno = 0;
    while (std::getline(f, line)) {
        ++lineno;
        const auto hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        line = trim(line);
        if (line.empty()) continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos) {
            result.warnings.push_back("line " + std::to_string(lineno) + ": no '='");
            continue;
        }
        const std::string name = trim(std::string_view{line}.substr(0, eq));
        const std::string value = trim(std::string_view{line}.substr(eq + 1));
        if (find(name) == nullptr) {
            result.warnings.push_back("unknown cvar: " + name);
            continue;
        }
        if (auto ok = set(name, value); ok.has_value()) {
            ++result.applied;
        } else {
            result.warnings.push_back(name + ": " + ok.error().message);
        }
    }
    return result;
}

// ---- Console ----

Console::Console(CvarRegistry& cvars, std::size_t log_capacity)
    : cvars_(cvars), log_capacity_(std::max<std::size_t>(log_capacity, 8)) {
    (void)register_command("help", "list commands and cvars",
                           [](std::span<const std::string>, Console& con) {
                               con.print("commands:");
                               for (const auto& cmd : con.commands_) {
                                   con.print("  " + cmd.name + " - " + cmd.help);
                               }
                               con.print("cvars: " +
                                         std::to_string(con.cvars_.list().size()) +
                                         " registered (see cvarlist)");
                           });
    (void)register_command("cvarlist", "list all cvars with values",
                           [](std::span<const std::string>, Console& con) {
                               for (const Cvar* c : con.cvars_.list()) {
                                   con.print("  " + c->name + " = " +
                                             con.cvars_.value_string(c->name) + "  (" +
                                             c->description + ")");
                               }
                           });
    (void)register_command("set", "set <cvar> <value>",
                           [](std::span<const std::string> args, Console& con) {
                               if (args.size() < 2) {
                                   con.print("usage: set <cvar> <value>");
                                   return;
                               }
                               if (auto ok = con.cvars_.set(args[0], args[1]); !ok) {
                                   con.print("error: " + ok.error().message);
                               }
                           });
    (void)register_command("get", "get <cvar>",
                           [](std::span<const std::string> args, Console& con) {
                               if (args.empty()) {
                                   con.print("usage: get <cvar>");
                                   return;
                               }
                               const Cvar* c = con.cvars_.find(args[0]);
                               if (c == nullptr) {
                                   con.print("unknown cvar: " + args[0]);
                                   return;
                               }
                               con.print(c->name + " = " + con.cvars_.value_string(c->name) +
                                         "  (default " + c->default_string + ")");
                           });
    (void)register_command("echo", "echo <text...>",
                           [](std::span<const std::string> args, Console& con) {
                               std::string line;
                               for (const auto& a : args) {
                                   if (!line.empty()) line += ' ';
                                   line += a;
                               }
                               con.print(line);
                           });
    (void)register_command("history", "show command history",
                           [](std::span<const std::string>, Console& con) {
                               for (const auto& h : con.history_) con.print("  " + h);
                           });
    (void)register_command("clear", "clear the console log",
                           [](std::span<const std::string>, Console& con) { con.log_.clear(); });
}

std::expected<void, Error> Console::register_command(std::string name, std::string help,
                                                     CommandFn fn) {
    if (!valid_name(name)) return std::unexpected(Error{"invalid command name: " + name});
    for (const auto& c : commands_) {
        if (c.name == name) return std::unexpected(Error{"duplicate command: " + name});
    }
    commands_.push_back({std::move(name), std::move(help), std::move(fn)});
    return {};
}

std::vector<std::string> Console::tokenize(std::string_view line) {
    std::vector<std::string> out;
    std::string cur;
    bool quoted = false;
    bool escaped = false;
    bool has_token = false;
    for (const char c : line) {
        if (escaped) {
            cur += c;
            escaped = false;
            continue;
        }
        if (c == '\\' && quoted) {
            escaped = true;
            continue;
        }
        if (c == '"') {
            quoted = !quoted;
            has_token = true;
            continue;
        }
        if ((c == ' ' || c == '\t') && !quoted) {
            if (has_token || !cur.empty()) {
                out.push_back(std::move(cur));
                cur.clear();
                has_token = false;
            }
            continue;
        }
        cur += c;
    }
    if (has_token || !cur.empty()) out.push_back(std::move(cur));
    return out;
}

void Console::exec(std::string_view line) {
    print("] " + std::string{line});
    push_history(line);
    const auto tokens = tokenize(line);
    if (tokens.empty()) return;

    for (const auto& cmd : commands_) {
        if (cmd.name == tokens[0]) {
            cmd.fn(std::span<const std::string>{tokens}.subspan(1), *this);
            return;
        }
    }
    // Cvar passthrough: "name" prints, "name value..." sets.
    if (cvars_.find(tokens[0]) != nullptr) {
        if (tokens.size() == 1) {
            const Cvar* c = cvars_.find(tokens[0]);
            print(c->name + " = " + cvars_.value_string(c->name) + "  (" + c->description +
                  ", default " + c->default_string + ")");
        } else {
            std::string joined;
            for (std::size_t i = 1; i < tokens.size(); ++i) {
                if (i > 1) joined += ' ';
                joined += tokens[i];
            }
            if (auto ok = cvars_.set(tokens[0], joined); !ok) {
                print("error: " + ok.error().message);
            } else {
                print(tokens[0] + " = " + cvars_.value_string(tokens[0]));
            }
        }
        return;
    }
    print("unknown command or cvar: " + tokens[0]);
}

void Console::print(std::string_view line) {
    log_.emplace_back(line);
    while (log_.size() > log_capacity_) log_.pop_front();
}

std::vector<std::string> Console::log_lines() const {
    return {log_.begin(), log_.end()};
}

void Console::push_history(std::string_view line) {
    const std::string s{trim(line)};
    if (s.empty()) return;
    if (!history_.empty() && history_.back() == s) return;
    history_.push_back(s);
    if (history_.size() > 64) history_.erase(history_.begin());
}

std::span<const std::string> Console::history() const { return history_; }

std::vector<std::string> Console::complete(std::string_view prefix) const {
    auto out = cvars_.complete(prefix);
    for (const auto& cmd : commands_) {
        if (cmd.name.starts_with(prefix)) out.push_back(cmd.name);
    }
    std::ranges::sort(out);
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

} // namespace vulcanGE::config
