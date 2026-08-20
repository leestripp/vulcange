#include <vge/audio/audio.hpp>

#include <miniaudio.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace vulcanGE::audio {

namespace {

constexpr float kCutoffOpen = 20000.0F;
constexpr float kCutoffBlocked = 400.0F;
constexpr ma_uint32 kLpfOrder = 4; // 24 dB/oct cascade

[[nodiscard]] float clamp01(float v) noexcept { return std::clamp(v, 0.0F, 1.0F); }

[[nodiscard]] const char* result_string(ma_result r) noexcept { return ma_result_description(r); }

} // namespace

// ---- Pure mix math ----

float occlusion_lowpass_hz(float occlusion) noexcept {
    const float t = clamp01(occlusion);
    const float log_lo = std::log(kCutoffOpen);
    const float log_hi = std::log(kCutoffBlocked);
    return std::exp(log_lo + (log_hi - log_lo) * t);
}

float occlusion_gain(float occlusion) noexcept {
    return 1.0F - 0.75F * clamp01(occlusion);
}

float smooth_gain(float current, float target, float dt, float attack, float release) noexcept {
    const float rate = (target < current) ? attack : release;
    const float k = 1.0F - std::exp(-rate * std::max(dt, 0.0F));
    return current + (target - current) * k;
}

// ---- Clip ----

std::expected<Clip, Error> Clip::decode(std::span<const std::byte> bytes) {
    if (bytes.empty()) return std::unexpected(Error{"empty clip data"});

    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 0, 0);
    ma_decoder dec{};
    if (ma_decoder_init_memory(bytes.data(), bytes.size(), &cfg, &dec) != MA_SUCCESS) {
        return std::unexpected(Error{"unrecognized audio data"});
    }
    ma_format fmt{};
    ma_uint32 ch = 0, rate = 0;
    ma_decoder_get_data_format(&dec, &fmt, &ch, &rate, nullptr, 0);
    ma_uint64 frames = 0;
    (void)ma_decoder_get_length_in_pcm_frames(&dec, &frames);
    if (ch == 0 || rate == 0 || frames == 0) {
        ma_decoder_uninit(&dec);
        return std::unexpected(Error{"clip has no decodable frames"});
    }

    Clip clip;
    clip.channels_ = ch;
    clip.sample_rate_ = rate;
    clip.samples_.resize(static_cast<std::size_t>(frames) * ch);
    ma_uint64 read = 0;
    const ma_result r =
        ma_decoder_read_pcm_frames(&dec, clip.samples_.data(), frames, &read);
    ma_decoder_uninit(&dec);
    if (r != MA_SUCCESS && r != MA_AT_END) {
        return std::unexpected(Error{std::string{"decode failed: "} + result_string(r)});
    }
    clip.frames_ = read;
    clip.samples_.resize(static_cast<std::size_t>(read) * ch);
    return clip;
}

std::expected<Clip, Error> Clip::load(const std::filesystem::path& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return std::unexpected(Error{"cannot open " + path.string()});
    (void)std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    (void)std::fseek(f, 0, SEEK_SET);
    std::vector<std::byte> bytes(static_cast<std::size_t>(std::max(size, 0L)));
    const std::size_t got = std::fread(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    if (got != bytes.size()) return std::unexpected(Error{"short read on " + path.string()});
    return decode(bytes);
}

Clip Clip::sine(float hz, float seconds, std::uint32_t sample_rate) {
    Clip clip;
    clip.channels_ = 1;
    clip.sample_rate_ = sample_rate;
    clip.frames_ = static_cast<std::uint64_t>(seconds * static_cast<float>(sample_rate));
    clip.samples_.resize(static_cast<std::size_t>(clip.frames_));
    const float w = 2.0F * std::numbers::pi_v<float> * hz / static_cast<float>(sample_rate);
    for (std::uint64_t i = 0; i < clip.frames_; ++i) {
        clip.samples_[static_cast<std::size_t>(i)] =
            0.5F * std::sin(w * static_cast<float>(i));
    }
    return clip;
}

// ---- Voice ----

struct Voice::Impl {
    ma_engine* engine = nullptr;
    ma_audio_buffer buffer{};
    ma_sound sound{};
    ma_lpf_node lpf{};
    Vec3 position{};
    float occlusion = 0.0F;
    float cutoff = kCutoffOpen;
    float base_gain = 1.0F;
    Bus bus = Bus::sfx;
    bool spatial = true;
    bool live = false;

    ~Impl() {
        if (!live) return;
        ma_node_detach_output_bus(&sound, 0);
        ma_lpf_node_uninit(&lpf, nullptr);
        ma_sound_uninit(&sound);
        ma_audio_buffer_uninit(&buffer);
    }

    void apply_cutoff(float hz) {
        cutoff = hz;
        ma_lpf_config cfg =
            ma_lpf_config_init(ma_format_f32, ma_engine_get_channels(engine),
                               ma_engine_get_sample_rate(engine), hz, kLpfOrder);
        (void)ma_lpf_reinit(&cfg, &lpf.lpf);
    }

    void apply_gain() { ma_sound_set_volume(&sound, base_gain * occlusion_gain(occlusion)); }
};

Voice::~Voice() = default;
Voice::Voice(Voice&&) noexcept = default;
Voice& Voice::operator=(Voice&&) noexcept = default;

void Voice::set_position(Vec3 pos) {
    if (!impl_) return;
    impl_->position = pos;
    ma_sound_set_position(&impl_->sound, pos.x, pos.y, pos.z);
}

Vec3 Voice::position() const { return impl_ ? impl_->position : Vec3{}; }

void Voice::set_gain(float gain) {
    if (!impl_) return;
    impl_->base_gain = gain;
    impl_->apply_gain();
}

void Voice::set_occlusion(float occlusion) {
    if (!impl_) return;
    impl_->occlusion = clamp01(occlusion);
    impl_->apply_cutoff(occlusion_lowpass_hz(impl_->occlusion));
    impl_->apply_gain();
}

float Voice::occlusion() const { return impl_ ? impl_->occlusion : 0.0F; }
float Voice::lowpass_hz() const { return impl_ ? impl_->cutoff : 0.0F; }
bool Voice::spatial() const { return impl_ && impl_->spatial; }
Bus Voice::bus() const { return impl_ ? impl_->bus : Bus::sfx; }
bool Voice::playing() const { return impl_ && ma_sound_is_playing(&impl_->sound) == MA_TRUE; }
void Voice::stop() {
    if (impl_) (void)ma_sound_stop(&impl_->sound);
}
Voice::operator bool() const noexcept { return impl_ != nullptr; }

// ---- Engine ----

struct Engine::Impl {
    ma_engine engine{};
    ma_sound_group buses[static_cast<std::size_t>(Bus::count)]{};
    float bus_gain[static_cast<std::size_t>(Bus::count)] = {1, 1, 1, 1};
    float master_gain = 1.0F;
    float duck = 1.0F;
    Vec3 listener_pos{};
    OcclusionQuery occlusion_query;
    bool headless = false;
    bool live = false;

    ~Impl() {
        if (!live) return;
        for (auto& g : buses) ma_sound_group_uninit(&g);
        ma_engine_uninit(&engine);
    }

    void apply_ducked_gains() {
        for (std::size_t i = 0; i < static_cast<std::size_t>(Bus::count); ++i) {
            const bool ducked = (i == static_cast<std::size_t>(Bus::music)) ||
                                (i == static_cast<std::size_t>(Bus::sfx));
            const float g = bus_gain[i] * (ducked ? duck : 1.0F);
            ma_sound_group_set_volume(&buses[i], g);
        }
    }
};

std::expected<Engine, Error> Engine::create(const EngineDesc& desc) {
    Engine out;
    out.impl_ = std::make_unique<Impl>();
    out.impl_->headless = desc.headless;

    ma_engine_config cfg = ma_engine_config_init();
    if (desc.headless) {
        cfg.noDevice = MA_TRUE;
        cfg.channels = desc.channels;
        cfg.sampleRate = desc.sample_rate;
    }
    const ma_result r = ma_engine_init(&cfg, &out.impl_->engine);
    if (r != MA_SUCCESS) {
        return std::unexpected(Error{std::string{"ma_engine_init failed: "} + result_string(r)});
    }
    out.impl_->live = true;

    for (auto& g : out.impl_->buses) {
        if (ma_sound_group_init(&out.impl_->engine, 0, nullptr, &g) != MA_SUCCESS) {
            return std::unexpected(Error{"bus group init failed"});
        }
    }
    return out;
}

Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

bool Engine::headless() const { return impl_->headless; }
std::uint32_t Engine::sample_rate() const { return ma_engine_get_sample_rate(&impl_->engine); }
std::uint32_t Engine::channels() const { return ma_engine_get_channels(&impl_->engine); }

void Engine::set_master_gain(float gain) {
    impl_->master_gain = gain;
    ma_engine_set_volume(&impl_->engine, gain);
}
float Engine::master_gain() const { return impl_->master_gain; }

void Engine::set_bus_gain(Bus bus, float gain) {
    impl_->bus_gain[static_cast<std::size_t>(bus)] = gain;
    impl_->apply_ducked_gains();
}
float Engine::bus_gain(Bus bus) const { return impl_->bus_gain[static_cast<std::size_t>(bus)]; }

float Engine::effective_bus_gain(Bus bus) const {
    const bool ducked = bus == Bus::music || bus == Bus::sfx;
    return impl_->bus_gain[static_cast<std::size_t>(bus)] * (ducked ? impl_->duck : 1.0F);
}

void Engine::set_listener(Vec3 pos, Vec3 forward, Vec3 up) {
    impl_->listener_pos = pos;
    ma_engine_listener_set_position(&impl_->engine, 0, pos.x, pos.y, pos.z);
    ma_engine_listener_set_direction(&impl_->engine, 0, forward.x, forward.y, forward.z);
    ma_engine_listener_set_world_up(&impl_->engine, 0, up.x, up.y, up.z);
}
Vec3 Engine::listener_position() const { return impl_->listener_pos; }

std::expected<Voice, Error> Engine::play(const Clip& clip, const VoiceOptions& opts) {
    if (clip.frames() == 0) return std::unexpected(Error{"cannot play empty clip"});

    Voice v;
    v.impl_ = std::make_unique<Voice::Impl>();
    auto* vi = v.impl_.get();
    vi->engine = &impl_->engine;
    vi->position = opts.position;
    vi->occlusion = clamp01(opts.occlusion);
    vi->base_gain = opts.gain;
    vi->bus = opts.bus;
    vi->spatial = opts.spatial;

    ma_audio_buffer_config bcfg =
        ma_audio_buffer_config_init(ma_format_f32, clip.channels(), clip.frames(),
                                    clip.samples().data(), nullptr);
    if (ma_audio_buffer_init(&bcfg, &vi->buffer) != MA_SUCCESS) {
        return std::unexpected(Error{"audio buffer init failed"});
    }

    ma_uint32 flags = opts.spatial ? 0u : static_cast<ma_uint32>(MA_SOUND_FLAG_NO_SPATIALIZATION);
    // Group nullptr: the sound is wired sound -> lpf -> bus manually below.
    if (ma_sound_init_from_data_source(&impl_->engine, &vi->buffer, flags, nullptr,
                                       &vi->sound) != MA_SUCCESS) {
        ma_audio_buffer_uninit(&vi->buffer);
        return std::unexpected(Error{"voice init failed"});
    }

    const float cutoff = occlusion_lowpass_hz(vi->occlusion);
    ma_lpf_node_config ncfg =
        ma_lpf_node_config_init(channels(), sample_rate(), cutoff, kLpfOrder);
    if (ma_lpf_node_init(ma_engine_get_node_graph(&impl_->engine), &ncfg, nullptr, &vi->lpf) !=
        MA_SUCCESS) {
        ma_sound_uninit(&vi->sound);
        ma_audio_buffer_uninit(&vi->buffer);
        return std::unexpected(Error{"occlusion filter init failed"});
    }
    vi->cutoff = cutoff;
    (void)ma_node_attach_output_bus(&vi->sound, 0, &vi->lpf, 0);
    (void)ma_node_attach_output_bus(&vi->lpf, 0,
                                    &impl_->buses[static_cast<std::size_t>(opts.bus)], 0);

    ma_sound_set_position(&vi->sound, opts.position.x, opts.position.y, opts.position.z);
    vi->apply_gain();
    if (opts.looping) ma_sound_set_looping(&vi->sound, MA_TRUE);
    const ma_result r = ma_sound_start(&vi->sound);
    if (r != MA_SUCCESS) {
        return std::unexpected(Error{std::string{"voice start failed: "} + result_string(r)});
    }
    vi->live = true;
    return v;
}

void Engine::set_occlusion_query(OcclusionQuery query) {
    impl_->occlusion_query = std::move(query);
}

void Engine::update_occlusions(std::span<Voice* const> voices) {
    if (!impl_->occlusion_query) return;
    for (Voice* v : voices) {
        if (v == nullptr || !v->impl_ || !v->spatial()) continue;
        v->set_occlusion(impl_->occlusion_query(impl_->listener_pos, v->position()));
    }
}

void Engine::update(float dt, bool voice_active) {
    impl_->duck = smooth_gain(impl_->duck, voice_active ? duck_target : 1.0F, dt);
    impl_->apply_ducked_gains();
}

float Engine::duck_gain() const { return impl_->duck; }

std::uint64_t Engine::process(std::span<float> out, std::uint64_t frames) {
    if (!impl_->headless) return 0;
    ma_uint64 read = 0;
    if (ma_engine_read_pcm_frames(&impl_->engine, out.data(), frames, &read) != MA_SUCCESS) {
        return 0;
    }
    return read;
}

} // namespace vulcanGE::audio
