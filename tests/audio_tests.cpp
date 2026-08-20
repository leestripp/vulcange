// Spatial audio subsystem end-to-end (Plan §14): headless (device-less)
// engine mixed deterministically via Engine::process(). Covers clip decode
// (in-memory WAV), procedural generation, the Master->{Music,SFX,Voice,UI}
// bus graph, occlusion low-pass filtering (§14.2), distance attenuation,
// and voice ducking (§14.3).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <doctest/doctest.h>

#include <vge/audio/audio.hpp>

using namespace vulcanGE;

namespace {

// Builds a minimal PCM16 WAV in memory.
std::vector<std::byte> make_wav_pcm16(const std::vector<std::int16_t>& samples,
                                      std::uint32_t rate, std::uint16_t channels) {
    const std::uint32_t data_size = static_cast<std::uint32_t>(samples.size() * 2);
    std::vector<std::byte> out(44 + data_size);
    auto w32 = [&](std::size_t off, std::uint32_t v) {
        std::memcpy(out.data() + off, &v, 4);
    };
    auto w16 = [&](std::size_t off, std::uint16_t v) {
        std::memcpy(out.data() + off, &v, 2);
    };
    std::memcpy(out.data() + 0, "RIFF", 4);
    w32(4, 36 + data_size);
    std::memcpy(out.data() + 8, "WAVEfmt ", 8);
    w32(16, 16);       // fmt chunk size
    w16(20, 1);        // PCM
    w16(22, channels);
    w32(24, rate);
    w32(28, rate * channels * 2); // byte rate
    w16(32, static_cast<std::uint16_t>(channels * 2));
    w16(34, 16);       // bits
    std::memcpy(out.data() + 36, "data", 4);
    w32(40, data_size);
    std::memcpy(out.data() + 44, samples.data(), data_size);
    return out;
}

float rms(std::span<const float> v) {
    double acc = 0.0;
    for (const float f : v) acc += static_cast<double>(f) * f;
    return v.empty() ? 0.0F : static_cast<float>(std::sqrt(acc / static_cast<double>(v.size())));
}

} // namespace

TEST_CASE("Audio: procedural sine clip has exact shape") {
    const auto clip = audio::Clip::sine(440.0F, 0.5F, 48000);
    CHECK(clip.frames() == 24000);
    CHECK(clip.channels() == 1);
    CHECK(clip.sample_rate() == 48000);
    CHECK(clip.duration() == doctest::Approx(0.5F));
    float peak = 0.0F;
    for (const float f : clip.samples()) peak = std::max(peak, std::fabs(f));
    CHECK(peak <= 0.5F);
    CHECK(peak > 0.49F);
}

TEST_CASE("Audio: WAV decodes from memory to f32") {
    std::vector<std::int16_t> pcm(800);
    for (std::size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = static_cast<std::int16_t>((static_cast<int>(i) % 100 - 50) * 500);
    }
    const auto wav = make_wav_pcm16(pcm, 8000, 1);
    const auto clip = audio::Clip::decode(wav);
    REQUIRE(clip.has_value());
    CHECK(clip->channels() == 1);
    CHECK(clip->sample_rate() == 8000);
    CHECK(clip->frames() == 800);
    // pcm[i] = ((i % 100) - 50) * 500 -> i=100: -25000, i=125: -12500.
    CHECK(clip->samples()[100] == doctest::Approx(-25000.0 / 32768.0).epsilon(1e-3));
    CHECK(clip->samples()[125] == doctest::Approx(-12500.0 / 32768.0).epsilon(1e-3));

    CHECK(!audio::Clip::decode({}).has_value());
    const std::vector<std::byte> junk(64, std::byte{0xAB});
    CHECK(!audio::Clip::decode(junk).has_value());
}

TEST_CASE("Audio: occlusion mapping curves (§14.2)") {
    CHECK(audio::occlusion_lowpass_hz(0.0F) == doctest::Approx(20000.0F));
    CHECK(audio::occlusion_lowpass_hz(1.0F) == doctest::Approx(400.0F));
    // Monotonic decrease + clamps out-of-range input.
    float prev = 1e9F;
    for (float o = 0.0F; o <= 1.0F; o += 0.05F) {
        const float hz = audio::occlusion_lowpass_hz(o);
        CHECK(hz < prev);
        prev = hz;
    }
    CHECK(audio::occlusion_lowpass_hz(-1.0F) == doctest::Approx(20000.0F));
    CHECK(audio::occlusion_lowpass_hz(2.0F) == doctest::Approx(400.0F));
    CHECK(audio::occlusion_gain(0.0F) == doctest::Approx(1.0F));
    CHECK(audio::occlusion_gain(1.0F) == doctest::Approx(0.25F));
}

TEST_CASE("Audio: ducking smoothing attacks fast, releases slow (§14.3)") {
    float g = 1.0F;
    for (int i = 0; i < 60; ++i) g = audio::smooth_gain(g, 0.35F, 1.0F / 60.0F);
    CHECK(g < 0.42F); // ~1s of ducking gets near target
    for (int i = 0; i < 300; ++i) g = audio::smooth_gain(g, 1.0F, 1.0F / 60.0F);
    CHECK(g > 0.99F);
}

TEST_CASE("Audio: headless engine bus graph + ducking (§14.3)") {
    auto eng = audio::Engine::create({.headless = true, .sample_rate = 48000, .channels = 2});
    REQUIRE(eng.has_value());
    CHECK(eng->headless());
    CHECK(eng->sample_rate() == 48000);
    CHECK(eng->channels() == 2);

    eng->set_bus_gain(audio::Bus::music, 0.8F);
    CHECK(eng->bus_gain(audio::Bus::music) == doctest::Approx(0.8F));
    CHECK(eng->effective_bus_gain(audio::Bus::music) == doctest::Approx(0.8F));

    // Voice activity ducks music/sfx, not voice/ui.
    for (int i = 0; i < 240; ++i) eng->update(1.0F / 60.0F, true);
    CHECK(eng->duck_gain() < 0.40F);
    CHECK(eng->effective_bus_gain(audio::Bus::music) == doctest::Approx(0.8F * eng->duck_gain()));
    CHECK(eng->effective_bus_gain(audio::Bus::voice) == doctest::Approx(1.0F));
    for (int i = 0; i < 600; ++i) eng->update(1.0F / 60.0F, false);
    CHECK(eng->duck_gain() > 0.98F);
}

TEST_CASE("Audio: voice lifecycle and occlusion filter (§14.2)") {
    auto eng = audio::Engine::create({.headless = true});
    REQUIRE(eng.has_value());
    const auto clip = audio::Clip::sine(440.0F, 1.0F);

    auto voice = eng->play(clip, {.bus = audio::Bus::sfx, .looping = true});
    REQUIRE(voice.has_value());
    CHECK(voice->playing());
    CHECK(voice->bus() == audio::Bus::sfx);
    CHECK(voice->spatial());
    CHECK(voice->lowpass_hz() == doctest::Approx(20000.0F));

    voice->set_occlusion(1.0F);
    CHECK(voice->occlusion() == doctest::Approx(1.0F));
    CHECK(voice->lowpass_hz() == doctest::Approx(400.0F).epsilon(0.02));

    voice->set_position({.x = 1, .y = 2, .z = 3});
    CHECK(voice->position().z == doctest::Approx(3.0F));

    voice->stop();
    CHECK(!voice->playing());

    // Playing an empty clip fails cleanly.
    audio::Clip empty;
    CHECK(!eng->play(empty, {}).has_value());
}

TEST_CASE("Audio: occlusion query hook drives voice filters") {
    auto eng = audio::Engine::create({.headless = true});
    REQUIRE(eng.has_value());
    const auto clip = audio::Clip::sine(440.0F, 1.0F);
    auto voice = eng->play(clip, {.bus = audio::Bus::sfx, .looping = true});
    REQUIRE(voice.has_value());

    bool queried = false;
    eng->set_occlusion_query([&](audio::Vec3 from, audio::Vec3 to) {
        queried = true;
        (void)from;
        (void)to;
        return 0.5F;
    });
    std::vector<audio::Voice*> voices{&*voice};
    eng->update_occlusions(voices);
    CHECK(queried);
    CHECK(voice->occlusion() == doctest::Approx(0.5F));
    CHECK(voice->lowpass_hz() < 5000.0F);
}

TEST_CASE("Audio: headless mix — signal, bus mute, occlusion damping") {
    auto eng = audio::Engine::create({.headless = true, .sample_rate = 48000, .channels = 2});
    REQUIRE(eng.has_value());
    // 8 kHz sine: above the 400 Hz blocked cutoff, well below 20 kHz open.
    const auto clip = audio::Clip::sine(8000.0F, 1.0F);
    std::vector<float> out(4800 * 2);

    auto play_and_mix = [&](audio::VoiceOptions opts) {
        auto v = eng->play(clip, opts);
        REQUIRE(v.has_value());
        std::ranges::fill(out, 0.0F);
        const auto frames = eng->process(out, 4800);
        REQUIRE(frames == 4800);
        return rms(out);
    };

    const float open = play_and_mix({.bus = audio::Bus::sfx, .spatial = false});
    CHECK(open > 0.2F); // clearly audible

    const float blocked = play_and_mix(
        {.bus = audio::Bus::sfx, .spatial = false, .gain = 1.0F, .occlusion = 1.0F});
    CHECK(blocked < open * 0.05F); // 8 kHz crushed by the 400 Hz low-pass

    eng->set_bus_gain(audio::Bus::sfx, 0.0F);
    const float muted = play_and_mix({.bus = audio::Bus::sfx, .spatial = false});
    CHECK(muted < 1e-4F);
}

TEST_CASE("Audio: distance attenuates spatial voices (§14.2)") {
    auto eng = audio::Engine::create({.headless = true, .sample_rate = 48000, .channels = 2});
    REQUIRE(eng.has_value());
    eng->set_listener({0, 0, 0}, {0, 0, 1}, {0, 1, 0});
    CHECK(eng->listener_position().x == doctest::Approx(0.0F));

    const auto clip = audio::Clip::sine(440.0F, 1.0F);
    std::vector<float> out(4800 * 2);

    auto mix_at = [&](audio::Vec3 pos) {
        auto v = eng->play(clip, {.position = pos, .bus = audio::Bus::sfx});
        REQUIRE(v.has_value());
        std::ranges::fill(out, 0.0F);
        (void)eng->process(out, 4800);
        return rms(out);
    };

    const float near_rms = mix_at({.x = 0, .y = 0, .z = 1});
    const float far_rms = mix_at({.x = 0, .y = 0, .z = 60});
    CHECK(near_rms > 0.1F);
    CHECK(far_rms < near_rms * 0.3F);
}
