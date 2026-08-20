#pragma once

// vge::audio — spatial audio subsystem (Plan §14) built on Miniaudio.
//
// Engine owns the device (or a deterministic device-less graph in headless
// mode), the node graph, and the fixed sub-mix bus graph of §14.3:
// Master -> {Music, SFX, Voice, UI}. Clip is fully-decoded f32 PCM (memory
// decode via miniaudio: wav/mp3/flac, or procedural generation). Voice is a
// playing instance of a Clip on a bus with 3D position and an occlusion
// low-pass node (§14.2); the occlusion fraction comes from a user-supplied
// query (wire it to a Jolt raycast) or is set manually.
//
// Lifetime: Engine outlives all Voices and the Clips they play (the voice's
// audio buffer references the Clip's PCM).
//
// Headless mode (EngineDesc::headless) creates no device: output is pulled
// deterministically with Engine::process(), which is how the test suite
// verifies mixing without audio hardware.

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vulcanGE::audio {

struct Error {
    std::string message;
};

struct Vec3 {
    float x = 0, y = 0, z = 0;
};

// Sub-mix buses (Plan §14.3). All feed the engine master.
enum class Bus : std::uint8_t { music = 0, sfx, voice, ui, count };

// ---- Pure mix math (unit-tested) ----

// §14.2: occlusion fraction 0 (open) .. 1 (blocked) -> low-pass cutoff Hz.
// Log sweep from 20 kHz down to 400 Hz.
[[nodiscard]] float occlusion_lowpass_hz(float occlusion) noexcept;

// §14.2: occlusion -> extra attenuation multiplier (1.0 open, 0.25 blocked).
[[nodiscard]] float occlusion_gain(float occlusion) noexcept;

// §14.3: exponential gain smoothing toward a target (fast attack, slow release).
[[nodiscard]] float smooth_gain(float current, float target, float dt, float attack = 8.0F,
                                float release = 2.5F) noexcept;

struct EngineDesc {
    bool headless = false; // no device; pull output via Engine::process()
    std::uint32_t sample_rate = 48000;
    std::uint32_t channels = 2;
};

// Fully-decoded interleaved f32 PCM.
class Clip {
public:
    // Decodes wav/mp3/flac (anything miniaudio supports) from memory.
    [[nodiscard]] static std::expected<Clip, Error> decode(std::span<const std::byte> bytes);
    [[nodiscard]] static std::expected<Clip, Error> load(const std::filesystem::path& path);
    // Procedural sine (test assets, placeholder game audio).
    [[nodiscard]] static Clip sine(float hz, float seconds, std::uint32_t sample_rate = 48000);

    [[nodiscard]] std::span<const float> samples() const noexcept { return samples_; }
    [[nodiscard]] std::uint64_t frames() const noexcept { return frames_; }
    [[nodiscard]] std::uint32_t channels() const noexcept { return channels_; }
    [[nodiscard]] std::uint32_t sample_rate() const noexcept { return sample_rate_; }
    [[nodiscard]] float duration() const noexcept {
        return sample_rate_ != 0 ? static_cast<float>(frames_) / static_cast<float>(sample_rate_)
                                 : 0.0F;
    }

private:
    std::vector<float> samples_;
    std::uint64_t frames_ = 0;
    std::uint32_t channels_ = 0;
    std::uint32_t sample_rate_ = 0;
};

struct VoiceOptions {
    Vec3 position{};
    Bus bus = Bus::sfx;
    bool looping = false;
    bool spatial = true; // false -> 2D (UI, music beds)
    float gain = 1.0F;
    float occlusion = 0.0F; // 0..1; updated by Engine::update_occlusions
};

class Engine;

// A playing sound instance. Move-only; destroying stops playback.
class Voice {
public:
    Voice() = default;
    ~Voice();
    Voice(const Voice&) = delete;
    Voice& operator=(const Voice&) = delete;
    Voice(Voice&&) noexcept;
    Voice& operator=(Voice&&) noexcept;

    void set_position(Vec3 pos);
    [[nodiscard]] Vec3 position() const;
    void set_gain(float gain);
    // 0..1: drives the low-pass cutoff (§14.2) and a gain trim.
    void set_occlusion(float occlusion);
    [[nodiscard]] float occlusion() const;
    [[nodiscard]] float lowpass_hz() const; // current filter cutoff
    [[nodiscard]] bool spatial() const;
    [[nodiscard]] Bus bus() const;
    [[nodiscard]] bool playing() const;
    void stop();
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    friend class Engine;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class Engine {
public:
    Engine() = default;
    [[nodiscard]] static std::expected<Engine, Error> create(const EngineDesc& desc = {});
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    [[nodiscard]] bool headless() const;
    [[nodiscard]] std::uint32_t sample_rate() const;
    [[nodiscard]] std::uint32_t channels() const;

    void set_master_gain(float gain);
    [[nodiscard]] float master_gain() const;
    void set_bus_gain(Bus bus, float gain);
    [[nodiscard]] float bus_gain(Bus bus) const; // base gain (pre-duck)
    // Effective gain after ducking — what the bus currently applies.
    [[nodiscard]] float effective_bus_gain(Bus bus) const;

    void set_listener(Vec3 pos, Vec3 forward, Vec3 up);
    [[nodiscard]] Vec3 listener_position() const;

    [[nodiscard]] std::expected<Voice, Error> play(const Clip& clip,
                                                   const VoiceOptions& opts = {});

    // §14.2: occlusion query between two world points, 0 = open .. 1 = blocked.
    // Wire to a Jolt raycast; called from update_occlusions().
    using OcclusionQuery = std::function<float(Vec3 from, Vec3 to)>;
    void set_occlusion_query(OcclusionQuery query);
    void update_occlusions(std::span<Voice* const> voices);

    // §14.3: per-frame mix update. voice_active ducks music/sfx toward
    // duck_target with smooth attack/release.
    void update(float dt, bool voice_active);
    [[nodiscard]] float duck_gain() const; // 1 = no duck

    static constexpr float duck_target = 0.35F; // §14.3 sidechain depth

    // Headless only: mix `frames` into out (frames*channels floats). Returns
    // frames actually produced. No-op returning 0 when a real device drives.
    std::uint64_t process(std::span<float> out, std::uint64_t frames);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vulcanGE::audio
