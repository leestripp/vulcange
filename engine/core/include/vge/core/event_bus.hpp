#pragma once

// vge::core::EventBus — Plan §17.2 / §4.4 determinism hooks.
// Type-safe publish/subscribe with coroutine waiters. Delivery is
// synchronous and ordered (subscription order, then waiters in await
// order) so save + input replay stays bit-identical (§4.4). Coroutine
// consumers co_await wait_for<T>() and resume on the next publish<T>.

#include <concepts>
#include <coroutine>
#include <cstdint>
#include <functional>
#include <memory>
#include <typeindex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vulcanGE::core {

template <typename T>
concept Event = std::copy_constructible<T>;

namespace detail {

template <Event T>
struct EventChannel {
    struct Handler {
        std::uint32_t id;
        std::function<void(const T&)> fn;
    };
    struct Waiter {
        std::coroutine_handle<> handle;
        T* event_slot;
    };
    std::vector<Handler> handlers;
    std::vector<Waiter> waiters;
    std::uint32_t next_id = 0;
};

} // namespace detail

class EventBus {
public:
    // RAII subscription handle; unsubscribes on destruction. The bus must
    // outlive its tokens (engine-lifetime object by design, §4.1).
    template <Event T>
    class Token {
    public:
        Token() = default;
        ~Token() { reset(); }
        Token(const Token&) = delete;
        Token& operator=(const Token&) = delete;
        Token(Token&& o) noexcept { *this = std::move(o); }
        Token& operator=(Token&& o) noexcept {
            if (this != &o) {
                reset();
                bus_ = std::exchange(o.bus_, nullptr);
                id_ = std::exchange(o.id_, ~0u);
            }
            return *this;
        }
        void reset() {
            if (bus_ != nullptr && id_ != ~0u) bus_->unsubscribe<T>(id_);
            bus_ = nullptr;
            id_ = ~0u;
        }

    private:
        friend class EventBus;
        Token(EventBus* bus, std::uint32_t id) : bus_(bus), id_(id) {}
        EventBus* bus_ = nullptr;
        std::uint32_t id_ = ~0u;
    };

    template <Event T>
    [[nodiscard]] Token<T> subscribe(std::function<void(const T&)> fn) {
        auto& ch = channel<T>();
        const std::uint32_t id = ch.next_id++;
        ch.handlers.push_back({id, std::move(fn)});
        return Token<T>(this, id);
    }

    // Synchronous ordered delivery: handlers in subscription order, then
    // coroutine waiters in await order. Re-entrant publish of the same type
    // from a handler is safe (handlers/waiters are snapshotted first).
    template <Event T>
    void publish(const T& event) {
        auto* ch = find_channel<T>();
        if (ch == nullptr) return;
        const auto handlers = ch->handlers; // snapshot: re-entrancy safe
        for (const auto& h : handlers) {
            if (is_subscribed<T>(h.id)) h.fn(event);
        }
        const auto waiters = std::exchange(ch->waiters, {});
        for (const auto& w : waiters) {
            *w.event_slot = event;
            w.handle.resume();
        }
    }

    // Coroutine awaiter: suspends until the next publish<T>, resumes with
    // a copy of the event.
    // The awaiter lives in the coroutine frame across the suspension, so
    // &slot stays valid until the waiter is consumed by publish<T>.
    template <Event T>
    struct Awaiter {
        detail::EventChannel<T>& ch;
        T slot{};

        static bool await_ready() noexcept { return false; }
        void await_suspend(std::coroutine_handle<> h) { ch.waiters.push_back({h, &slot}); }
        T await_resume() { return slot; }
    };

    template <Event T>
    [[nodiscard]] Awaiter<T> wait_for() {
        return Awaiter<T>{channel<T>()};
    }

    template <Event T>
    void unsubscribe(std::uint32_t id) {
        if (auto* ch = find_channel<T>(); ch != nullptr) {
            std::erase_if(ch->handlers, [id](const auto& h) { return h.id == id; });
        }
    }

private:
    struct ChannelBase {
        virtual ~ChannelBase() = default;
    };
    template <Event T>
    struct ChannelHolder : ChannelBase {
        detail::EventChannel<T> channel;
    };

    template <Event T>
    detail::EventChannel<T>& channel() {
        const std::type_index key{typeid(T)};
        auto it = channels_.find(key);
        if (it == channels_.end()) {
            auto holder = std::make_unique<ChannelHolder<T>>();
            auto* ptr = &holder->channel;
            channels_.emplace(key, std::move(holder));
            return *ptr;
        }
        return static_cast<ChannelHolder<T>*>(it->second.get())->channel;
    }

    template <Event T>
    detail::EventChannel<T>* find_channel() {
        const auto it = channels_.find(std::type_index{typeid(T)});
        return it == channels_.end()
                   ? nullptr
                   : &static_cast<ChannelHolder<T>*>(it->second.get())->channel;
    }

    template <Event T>
    bool is_subscribed(std::uint32_t id) const {
        const auto it = channels_.find(std::type_index{typeid(T)});
        if (it == channels_.end()) return false;
        const auto& handlers =
            static_cast<const ChannelHolder<T>*>(it->second.get())->channel.handlers;
        for (const auto& h : handlers) {
            if (h.id == id) return true;
        }
        return false;
    }

    std::unordered_map<std::type_index, std::unique_ptr<ChannelBase>> channels_;
};

} // namespace vulcanGE::core
