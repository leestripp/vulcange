// Test plugin v1: counts updates; state blob = {uint64 counter, char tag}.
#include <vge/plugin/sdk.hpp>

#include <cstring>
#include <string>

class EchoPlugin final : public vulcanGE::plugin::PluginBase {
public:
    void update(float dt) override {
        (void)dt;
        ++counter_;
    }
    void shutdown() override {
        const std::string msg = "echo_v1 shutdown counter=" + std::to_string(counter_);
        log(0, msg.c_str());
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

VGE_PLUGIN_ENTRY(EchoPlugin, "echo_v1")
