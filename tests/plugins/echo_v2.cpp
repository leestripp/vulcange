// Test plugin v2: same state format, different name — simulates a rebuild
// with code changes for hot reload.
#include <vge/plugin/sdk.hpp>

#include <cstring>
#include <string>

class EchoPlugin2 final : public vulcanGE::plugin::PluginBase {
public:
    void shutdown() override {
        const std::string msg = "echo_v2 shutdown counter=" + std::to_string(counter_);
        log(0, msg.c_str());
    }
    void update(float dt) override {
        (void)dt;
        counter_ += 10; // v2 ticks by tens — proves new code is live
    }

    std::uint64_t state_size() const override { return sizeof(counter_); }
    std::uint64_t serialize(void* buffer, std::uint64_t cap) const override {
        if (cap < sizeof(counter_)) return 0;
        std::memcpy(buffer, &counter_, sizeof(counter_));
        return sizeof(counter_);
    }
    bool deserialize(const void* buffer, std::uint64_t size) override {
        if (size != sizeof(counter_)) return false;
        std::memcpy(&counter_, buffer, sizeof(counter_));
        return true;
    }

private:
    std::uint64_t counter_ = 0;
};

VGE_PLUGIN_ENTRY(EchoPlugin2, "echo_v2")
