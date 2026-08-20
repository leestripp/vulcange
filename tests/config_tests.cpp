// Cvars + dev console core (Plan §17.5): typed registration, stringly
// coercion with clamping, read-only/archive flags, change callbacks,
// flat-TOML save/load roundtrip, prefix autocomplete, and the headless
// console (commands, cvar passthrough, quoting tokenizer, history, log).

#include <filesystem>
#include <fstream>
#include <string>

#include <doctest/doctest.h>

#include <vge/config/config.hpp>

using namespace vulcanGE;

namespace {

config::CvarRegistry make_registry() {
    config::CvarRegistry r;
    (void)r.register_float("r_exposure", 1.0, "tone-map exposure", config::CvarFlag::archive,
                           0.1, 8.0);
    (void)r.register_int("r_max_lights", 64, "clustered light cap", config::CvarFlag::archive, 1,
                         4096);
    (void)r.register_bool("r_vsYNC", true, "vsync");
    (void)r.register_string("log_level", "info", "log verbosity",
                            config::CvarFlag::archive);
    (void)r.register_int("engine_build", 5, "build number", config::CvarFlag::read_only);
    return r;
}

} // namespace

TEST_CASE("Cvars: typed registration, coercion, clamping, read-only") {
    auto reg = make_registry();

    CHECK(reg.get_float("r_exposure") == doctest::Approx(1.0));
    CHECK(reg.get_int("r_max_lights") == 64);
    CHECK(reg.get_bool("r_vsYNC"));
    CHECK(reg.get_string("log_level") == "info");

    // Coercion + clamp to range.
    REQUIRE(reg.set("r_exposure", "42").has_value()); // clamps to 8.0
    CHECK(reg.get_float("r_exposure") == doctest::Approx(8.0));
    REQUIRE(reg.set("r_exposure", "1.5").has_value());
    CHECK(reg.get_float("r_exposure") == doctest::Approx(1.5));

    // Bool spellings.
    REQUIRE(reg.set("r_vsYNC", "off").has_value());
    CHECK(!reg.get_bool("r_vsYNC"));

    // Rejections.
    CHECK(!reg.set("r_exposure", "banana").has_value());
    CHECK(!reg.set("nope", "1").has_value());
    CHECK(!reg.set("engine_build", "6").has_value()); // read-only

    // Duplicates and bad names rejected.
    CHECK(!reg.register_int("r_max_lights", 1, "dup").has_value());
    CHECK(!reg.register_int("has space", 1, "bad").has_value());

    CHECK(reg.value_string("r_max_lights") == "64");
}

TEST_CASE("Cvars: change callbacks fire on set") {
    auto reg = make_registry();
    int calls = 0;
    double seen = 0.0;
    reg.on_change("r_exposure", [&](const config::Cvar& c) {
        ++calls;
        seen = c.float_value;
    });
    REQUIRE(reg.set("r_exposure", "2.5").has_value());
    CHECK(calls == 1);
    CHECK(seen == doctest::Approx(2.5));
    REQUIRE(reg.set("r_max_lights", "128").has_value());
    CHECK(calls == 1); // not fired for other cvars
}

TEST_CASE("Cvars: archive save -> load roundtrip") {
    const auto path = std::filesystem::temp_directory_path() / "vge_cvars_test.toml";
    {
        auto reg = make_registry();
        REQUIRE(reg.set("r_exposure", "2.25").has_value());
        REQUIRE(reg.set("log_level", "debug mode").has_value());
        REQUIRE(reg.save(path).has_value());
    }
    std::ifstream f(path);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    CHECK(text.find("r_exposure = 2.25") != std::string::npos);
    CHECK(text.find("log_level = \"debug mode\"") != std::string::npos);
    CHECK(text.find("r_vsYNC") == std::string::npos); // not archived

    auto reg2 = make_registry();
    REQUIRE(reg2.set("r_exposure", "0.5").has_value()); // will be overwritten
    const auto result = reg2.load(path);
    REQUIRE(result.has_value());
    CHECK(result->applied == 3);
    CHECK(reg2.get_float("r_exposure") == doctest::Approx(2.25));
    CHECK(reg2.get_string("log_level") == "debug mode");
    CHECK(reg2.get_bool("r_vsYNC")); // untouched default

    std::filesystem::remove(path);
}

TEST_CASE("Cvars: load warns on unknown names and bad values") {
    const auto path = std::filesystem::temp_directory_path() / "vge_cvars_bad.toml";
    {
        std::ofstream f(path);
        f << "# comment\n\nr_exposure = 3.0\nunknown_thing = 7\nr_max_lights = xx\nno equals\n";
    }
    auto reg = make_registry();
    const auto result = reg.load(path);
    REQUIRE(result.has_value());
    CHECK(result->applied == 1);
    CHECK(result->warnings.size() == 3);
    CHECK(reg.get_float("r_exposure") == doctest::Approx(3.0));
    std::filesystem::remove(path);
}

TEST_CASE("Console: commands, cvar passthrough, autocomplete, history") {
    auto reg = make_registry();
    config::Console con(reg);

    bool spawned = false;
    REQUIRE(con.register_command("spawn", "spawn <thing>",
                                 [&](std::span<const std::string> args, config::Console& c) {
                                     spawned = true;
                                     c.print("spawned " + (args.empty() ? "?" : args[0]));
                                 })
                .has_value());
    CHECK(!con.register_command("spawn", "dup", {}).has_value());

    con.exec("spawn fox");
    CHECK(spawned);

    con.exec("r_exposure");         // read
    con.exec("r_exposure 3.0");     // write via passthrough
    CHECK(reg.get_float("r_exposure") == doctest::Approx(3.0));
    con.exec("engine_build 9");     // read-only via console
    con.exec("nonexistent_cmd arg"); // unknown

    const auto lines = con.log_lines();
    auto has = [&](const std::string& needle) {
        for (const auto& l : lines) {
            if (l.find(needle) != std::string::npos) return true;
        }
        return false;
    };
    CHECK(has("spawned fox"));
    CHECK(has("r_exposure = 3"));
    CHECK(has("read-only"));
    CHECK(has("unknown command or cvar: nonexistent_cmd"));

    // Autocomplete covers commands + cvars.
    const auto c1 = con.complete("r_");
    CHECK(std::ranges::find(c1, "r_exposure") != c1.end());
    CHECK(std::ranges::find(c1, "r_max_lights") != c1.end());
    const auto c2 = con.complete("sp");
    CHECK(c2.size() == 1);
    CHECK(c2[0] == "spawn");

    // History recorded, dedupes repeats.
    CHECK(con.history().size() >= 5);
    con.exec("spawn fox");
    CHECK(con.history().back() == "spawn fox");

    // help + cvarlist don't crash and print something.
    con.exec("help");
    con.exec("cvarlist");
    CHECK(con.log_lines().size() > 10);
}

TEST_CASE("Console: tokenizer quoting and escapes") {
    const auto t1 = config::Console::tokenize(R"(set log_level "debug mode")");
    REQUIRE(t1.size() == 3);
    CHECK(t1[2] == "debug mode");

    const auto t2 = config::Console::tokenize(R"(echo "say \"hi\"" ok)");
    REQUIRE(t2.size() == 3);
    CHECK(t2[1] == R"(say "hi")");
    CHECK(t2[2] == "ok");

    const auto t3 = config::Console::tokenize("   ");
    CHECK(t3.empty());

    // Quoted string with spaces through the whole exec path.
    auto reg = make_registry();
    config::Console con(reg);
    con.exec(R"(log_level "very loud")");
    CHECK(reg.get_string("log_level") == "very loud");
}
