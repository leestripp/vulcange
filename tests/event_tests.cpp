// Event bus (Plan §17.2/§4.4): type-safe pub/sub with ordered synchronous
// delivery, RAII unsubscription, re-entrant publish safety, and coroutine
// waiters (co_await bus.wait_for<T>()) resuming with the event payload.

#include <coroutine>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include <vge/core/event_bus.hpp>

using namespace vulcanGE;

namespace {

struct DamageEvent {
    int amount = 0;
};
struct HealEvent {
    int amount = 0;
};

// Minimal fire-and-forget coroutine task for waiter tests. final_suspend
// MUST be suspend_always: with suspend_never the frame self-destructs on
// completion and ~TestTask would destroy() it a second time.
struct TestTask {
    struct promise_type {
        TestTask get_return_object() {
            return TestTask{std::coroutine_handle<promise_type>::from_promise(*this)};
        }
        static std::suspend_never initial_suspend() noexcept { return {}; }
        static std::suspend_always final_suspend() noexcept { return {}; }
        static void return_void() noexcept {}
        static void unhandled_exception() {}
    };
    std::coroutine_handle<promise_type> handle;
    ~TestTask() {
        if (handle) handle.destroy();
    }
};

} // namespace

TEST_CASE("EventBus: typed delivery in subscription order, no cross-talk") {
    core::EventBus bus;
    std::vector<std::string> order;
    auto t1 = bus.subscribe<DamageEvent>([&](const DamageEvent& e) {
        order.push_back("dmg1:" + std::to_string(e.amount));
    });
    auto t2 = bus.subscribe<DamageEvent>([&](const DamageEvent& e) {
        order.push_back("dmg2:" + std::to_string(e.amount));
    });
    auto t3 = bus.subscribe<HealEvent>([&](const HealEvent& e) {
        order.push_back("heal:" + std::to_string(e.amount));
    });

    bus.publish(DamageEvent{7});
    bus.publish(HealEvent{3});

    REQUIRE(order.size() == 3);
    CHECK(order[0] == "dmg1:7"); // subscription order
    CHECK(order[1] == "dmg2:7");
    CHECK(order[2] == "heal:3"); // other channel unaffected

    // Publishing a type with no channel is a no-op.
    struct NeverSubscribed {
        int x = 0;
    };
    bus.publish(NeverSubscribed{1});
    CHECK(order.size() == 3);
}

TEST_CASE("EventBus: RAII token unsubscribes; mid-publish unsubscribe is safe") {
    core::EventBus bus;
    int hits = 0;
    {
        auto tok = bus.subscribe<DamageEvent>([&](const DamageEvent&) { ++hits; });
        bus.publish(DamageEvent{1});
        CHECK(hits == 1);
    } // token dies here
    bus.publish(DamageEvent{1});
    CHECK(hits == 1); // no dangling delivery

    // A handler that unsubscribes another handler mid-publish: the snapshot
    // delivers this round only to still-subscribed handlers.
    core::EventBus::Token<DamageEvent> second;
    int first_hits = 0, second_hits = 0;
    auto first = bus.subscribe<DamageEvent>([&](const DamageEvent&) {
        ++first_hits;
        second.reset();
    });
    second = bus.subscribe<DamageEvent>([&](const DamageEvent&) { ++second_hits; });
    bus.publish(DamageEvent{1});
    CHECK(first_hits == 1);
    CHECK(second_hits == 0); // unsubscribed before its turn in the snapshot
    bus.publish(DamageEvent{1});
    CHECK(first_hits == 2);
    CHECK(second_hits == 0);
}

TEST_CASE("EventBus: coroutine waiters resume with the event payload") {
    core::EventBus bus;
    int got_damage = 0;
    int got_heal = 0;
    int awaits = 0;

    auto waiter_fn = [&]() -> TestTask {
        const DamageEvent e = co_await bus.wait_for<DamageEvent>();
        got_damage = e.amount;
        // Chain: await the next event type right after resuming.
        const HealEvent h = co_await bus.wait_for<HealEvent>();
        got_heal = h.amount;
        ++awaits;
    };
    auto task = waiter_fn(); // suspends on the first wait_for immediately

    CHECK(got_damage == 0);
    bus.publish(HealEvent{5}); // no waiter yet for Heal: dropped
    CHECK(got_heal == 0);
    bus.publish(DamageEvent{42});
    CHECK(got_damage == 42); // resumed with payload
    CHECK(got_heal == 0);    // now awaiting Heal
    bus.publish(HealEvent{9});
    CHECK(got_heal == 9);
    CHECK(awaits == 1);
}

TEST_CASE("EventBus: multiple waiters resume in await order") {
    core::EventBus bus;
    std::vector<int> resumed;
    auto mk = [&](int tag) -> TestTask {
        const DamageEvent e = co_await bus.wait_for<DamageEvent>();
        resumed.push_back(tag * 100 + e.amount);
    };
    auto a = mk(1);
    auto b = mk(2);
    bus.publish(DamageEvent{7});
    REQUIRE(resumed.size() == 2);
    CHECK(resumed[0] == 107);
    CHECK(resumed[1] == 207);
}
