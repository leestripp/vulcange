#pragma once

// vge::ecs::World — Plan §4.3 ECS core.
// Archetype-based storage: entities are grouped by component signature into
// contiguous SoA columns; a sparse record array maps Entity -> (archetype,
// row) for O(1) random access. Entity IDs are generational (32-bit index +
// 32-bit generation) so stale handles fail safely. Destruction is deferred
// and flushed at frame end. Per-column modification ticks and per-row
// creation ticks feed change detection (the renderer's dirty masks and the
// §16.4 determinism checks). The task-graph system scheduler builds on
// this in a later phase.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace vulcanGE::ecs {

struct Entity {
    std::uint32_t index = ~0u;
    std::uint32_t generation = 0;
};
[[nodiscard]] constexpr bool operator==(Entity a, Entity b) noexcept {
    return a.index == b.index && a.generation == b.generation;
}

using ComponentId = std::uint32_t;

namespace detail {
[[nodiscard]] inline ComponentId next_component_id() noexcept {
    static ComponentId next = 0;
    return next++;
}
} // namespace detail

template <typename T>
[[nodiscard]] ComponentId component_id() {
    static const ComponentId id = detail::next_component_id();
    return id;
}

class World {
public:
    // ---- Entity lifecycle (§4.3: generational IDs, deferred destroy) ----
    [[nodiscard]] Entity create();
    void destroy(Entity e); // deferred; takes effect at flush()
    void flush();           // frame-end: apply deferred destruction
    [[nodiscard]] bool alive(Entity e) const;
    [[nodiscard]] std::uint32_t entity_count() const noexcept { return alive_count_; }

    // ---- Components ----
    // Attach (or replace) a component; moves the entity between archetypes.
    template <typename T>
    T& add(Entity e, T value);
    template <typename T>
    bool remove(Entity e);
    // Read-only access; nullptr when absent/dead.
    template <typename T>
    [[nodiscard]] T* get(Entity e);
    template <typename T>
    [[nodiscard]] const T* get(Entity e) const;
    // Mutable access: bumps the column's modification tick.
    template <typename T>
    [[nodiscard]] T* get_mut(Entity e);

    // ---- Queries & change detection (§4.3) ----
    // Iterate every live entity having all of Ts: fn(Ts&...).
    template <typename... Ts, typename Fn>
    void each(Fn&& fn);
    // Only entities whose T column was modified after `since_tick`.
    template <typename T, typename Fn>
    void each_modified(std::uint64_t since_tick, Fn&& fn);
    // Only entities created (into their current archetype) after `since_tick`.
    template <typename... Ts, typename Fn>
    void each_added(std::uint64_t since_tick, Fn&& fn);

    // Monotonic change tick; bumps on every structural change and write.
    [[nodiscard]] std::uint64_t tick() const noexcept { return tick_; }

private:
    // Type-erased SoA column. Raw aligned storage, NOT vector<std::byte>:
    // vector reallocation memmoves object bytes, which corrupts types with
    // internal self-pointers (SSO std::string). Growth here relocates every
    // element through move_fn, and the destructor destroys all live rows.
    struct Column {
        ComponentId id = 0;
        std::size_t elem_size = 0;
        std::size_t elem_align = 0;
        void (*destroy_fn)(void*) = nullptr;
        void (*move_fn)(void*, void*) = nullptr; // move-construct dst, destroy src
        std::byte* data = nullptr;
        std::uint32_t rows = 0;
        std::uint32_t capacity = 0; // in elements
        std::uint64_t modified_tick = 0;

        Column() = default;
        ~Column() {
            for (std::uint32_t i = 0; i < rows; ++i) destroy_fn(slot(i));
            ::operator delete(data, bytes(capacity), align_tag());
            data = nullptr;
        }
        Column(const Column&) = delete;
        Column& operator=(const Column&) = delete;
        Column(Column&& o) noexcept { *this = std::move(o); }
        Column& operator=(Column&& o) noexcept {
            if (this != &o) {
                for (std::uint32_t i = 0; i < rows; ++i) destroy_fn(slot(i));
                ::operator delete(data, bytes(capacity), align_tag());
                id = o.id;
                elem_size = o.elem_size;
                elem_align = o.elem_align;
                destroy_fn = o.destroy_fn;
                move_fn = o.move_fn;
                data = std::exchange(o.data, nullptr);
                rows = std::exchange(o.rows, 0);
                capacity = std::exchange(o.capacity, 0);
                modified_tick = o.modified_tick;
            }
            return *this;
        }

        [[nodiscard]] std::byte* slot(std::uint32_t row) const {
            return data + row * elem_size;
        }
        [[nodiscard]] std::size_t bytes(std::uint32_t elems) const {
            return static_cast<std::size_t>(elems) * elem_size;
        }
        [[nodiscard]] std::align_val_t align_tag() const {
            return std::align_val_t(elem_align);
        }
        // Fresh empty column with this column's type metadata.
        [[nodiscard]] Column clone_empty() const {
            Column c;
            c.id = id;
            c.elem_size = elem_size;
            c.elem_align = elem_align;
            c.destroy_fn = destroy_fn;
            c.move_fn = move_fn;
            return c;
        }
    };
    struct Archetype {
        std::vector<ComponentId> signature; // sorted, unique
        std::vector<Column> columns;        // parallel to signature
        std::vector<std::uint32_t> entity_indices;  // row -> entity index
        std::vector<std::uint64_t> creation_ticks;  // row -> tick the row appeared

        [[nodiscard]] std::uint32_t column_index(ComponentId id) const;
    };
    struct Record {
        std::uint32_t generation = 0;
        std::uint32_t archetype = ~0u;
        std::uint32_t row = 0;
        bool alive = false;
    };

    template <typename T>
    static Column make_column();
    template <typename... Ts, typename Fn, std::size_t... I>
    static void invoke_row(Archetype& arch, const std::uint32_t* cols, std::size_t row,
                           Fn&& fn, std::index_sequence<I...>) {
        fn(*reinterpret_cast<Ts*>(arch.columns[cols[I]].slot(
            static_cast<std::uint32_t>(row)))...);
    }
    [[nodiscard]] std::uint32_t archetype_for(const std::vector<ComponentId>& signature);
    static void reserve(Column& col, std::uint32_t min_capacity);
    static void pop_row(Column& col) { --col.rows; } // caller destroyed the tail
    void migrate(Entity e, std::uint32_t dst_archetype, ComponentId drop);
    template <typename T>
    void ensure_columns(std::uint32_t dst_id, std::uint32_t src_id, ComponentId added);
    void grow_row(std::uint32_t arch_id, Entity e);
    void erase_row(std::uint32_t arch, std::uint32_t row);
    [[nodiscard]] Record* record(Entity e);
    [[nodiscard]] const Record* record(Entity e) const;

    std::vector<Record> records_;
    std::vector<std::uint32_t> free_indices_;
    std::vector<Archetype> archetypes_;
    std::map<std::vector<ComponentId>, std::uint32_t> archetype_map_;
    std::vector<std::uint32_t> pending_destroy_;
    std::uint64_t tick_ = 1;
    std::uint32_t alive_count_ = 0;
};

// ---- implementation ----

template <typename T>
World::Column World::make_column() {
    static_assert(std::is_move_constructible_v<T>, "components must be move-constructible");
    Column c;
    c.id = component_id<T>();
    c.elem_size = sizeof(T);
    c.elem_align = alignof(T);
    c.destroy_fn = [](void* p) { static_cast<T*>(p)->~T(); };
    c.move_fn = [](void* dst, void* src) {
        ::new (dst) T(std::move(*static_cast<T*>(src)));
        static_cast<T*>(src)->~T();
    };
    return c;
}

inline std::uint32_t World::Archetype::column_index(ComponentId id) const {
    for (std::uint32_t i = 0; i < signature.size(); ++i) {
        if (signature[i] == id) return i;
    }
    return ~0u;
}

inline World::Record* World::record(Entity e) {
    if (e.index >= records_.size()) return nullptr;
    Record& r = records_[e.index];
    return (r.alive && r.generation == e.generation) ? &r : nullptr;
}

inline const World::Record* World::record(Entity e) const {
    if (e.index >= records_.size()) return nullptr;
    const Record& r = records_[e.index];
    return (r.alive && r.generation == e.generation) ? &r : nullptr;
}

inline Entity World::create() {
    ++tick_;
    std::uint32_t index;
    if (!free_indices_.empty()) {
        index = free_indices_.back();
        free_indices_.pop_back();
    } else {
        index = static_cast<std::uint32_t>(records_.size());
        records_.push_back(Record{});
    }
    Record& r = records_[index];
    r.alive = true;
    r.archetype = ~0u; // no components yet: archetype-less
    ++alive_count_;
    return Entity{.index = index, .generation = r.generation};
}

inline bool World::alive(Entity e) const { return record(e) != nullptr; }

inline void World::destroy(Entity e) {
    Record* r = record(e);
    if (r == nullptr) return;
    r->alive = false; // dead to queries immediately; storage freed at flush()
    --alive_count_;
    pending_destroy_.push_back(e.index);
    ++tick_;
}

inline void World::flush() {
    for (const std::uint32_t index : pending_destroy_) {
        Record& r = records_[index];
        if (r.archetype != ~0u) erase_row(r.archetype, r.row);
        r.archetype = ~0u;
        ++r.generation; // stale handles stop resolving (§4.3)
        free_indices_.push_back(index);
    }
    pending_destroy_.clear();
    ++tick_;
}

inline std::uint32_t World::archetype_for(const std::vector<ComponentId>& signature) {
    if (const auto it = archetype_map_.find(signature); it != archetype_map_.end()) {
        return it->second;
    }
    const auto id = static_cast<std::uint32_t>(archetypes_.size());
    archetypes_.push_back(Archetype{.signature = signature});
    archetype_map_.emplace(signature, id);
    return id;
}

inline void World::erase_row(std::uint32_t arch_id, std::uint32_t row) {
    Archetype& arch = archetypes_[arch_id];
    const std::uint32_t last = static_cast<std::uint32_t>(arch.entity_indices.size() - 1);
    for (Column& col : arch.columns) {
        if (row != last) {
            // Destroy the live object at `row` BEFORE move-constructing the
            // last row over it — placement new over a live object leaks.
            col.destroy_fn(col.slot(row));
            col.move_fn(col.slot(row), col.slot(last));
        } else {
            col.destroy_fn(col.slot(last));
        }
        pop_row(col);
        col.modified_tick = tick_;
    }
    if (row != last) {
        // The swapped entity now lives at `row`.
        const std::uint32_t moved = arch.entity_indices[last];
        records_[moved].row = row;
        arch.entity_indices[row] = moved;
        arch.creation_ticks[row] = arch.creation_ticks[last];
    }
    arch.entity_indices.pop_back();
    arch.creation_ticks.pop_back();
}

// Unified migration: moves `e` from its current archetype to `dst_id`.
// The caller has already grown dst by one raw row + bookkeeping entry.
// `drop` names a component to destroy instead of migrate (remove<T>).
inline void World::migrate(Entity e, std::uint32_t dst_id, ComponentId drop) {
    Record* r = record(e);
    Archetype& dst = archetypes_[dst_id];
    const std::uint32_t dst_row = static_cast<std::uint32_t>(dst.entity_indices.size()) - 1;
    if (r->archetype != ~0u) {
        Archetype& src = archetypes_[r->archetype];
        const std::uint32_t src_row = r->row;
        const std::uint32_t last = static_cast<std::uint32_t>(src.entity_indices.size() - 1);
        for (std::uint32_t sc = 0; sc < src.signature.size(); ++sc) {
            Column& s = src.columns[sc];
            std::byte* srow = s.slot(src_row);
            const std::uint32_t dc = dst.column_index(src.signature[sc]);
            if (dc != ~0u) {
                // Move the value into the matching dst column's new row
                // (move_fn destroys the source, leaving dead memory).
                dst.columns[dc].move_fn(dst.columns[dc].slot(dst_row), srow);
                dst.columns[dc].modified_tick = tick_;
            } else if (src.signature[sc] == drop) {
                s.destroy_fn(srow); // dropped component: destroy, don't move
            }
            // srow is now dead memory. Compact: construct the last row over
            // it (move_fn placement-news + destroys the last row's source),
            // then pop the tail.
            if (src_row != last) {
                s.move_fn(srow, s.slot(last));
            }
            pop_row(s);
            s.modified_tick = tick_;
        }
        if (src_row != last) {
            const std::uint32_t moved = src.entity_indices[last];
            records_[moved].row = src_row;
            src.entity_indices[src_row] = moved;
            src.creation_ticks[src_row] = src.creation_ticks[last];
        }
        src.entity_indices.pop_back();
        src.creation_ticks.pop_back();
    }
    r->archetype = dst_id;
    r->row = dst_row;
}

// Ensure dst has typed columns for its whole signature. Types come from the
// source archetype's columns, plus make_column<T>() for the added one.
template <typename T>
void World::ensure_columns(std::uint32_t dst_id, std::uint32_t src_id, ComponentId added) {
    Archetype& dst = archetypes_[dst_id];
    if (!dst.columns.empty()) return;
    for (const ComponentId c : dst.signature) {
        if (c == added) {
            dst.columns.push_back(make_column<T>());
        } else {
            const Archetype& src = archetypes_[src_id];
            dst.columns.push_back(src.columns[src.column_index(c)].clone_empty());
        }
    }
}

inline void World::reserve(Column& col, std::uint32_t min_capacity) {
    if (col.capacity >= min_capacity) return;
    std::uint32_t cap = col.capacity == 0 ? 4 : col.capacity;
    while (cap < min_capacity) cap *= 2;
    auto* fresh =
        static_cast<std::byte*>(::operator new(col.bytes(cap), col.align_tag()));
    for (std::uint32_t i = 0; i < col.rows; ++i) {
        col.move_fn(fresh + i * col.elem_size, col.slot(i)); // destroys old slots
    }
    ::operator delete(col.data, col.bytes(col.capacity), col.align_tag());
    col.data = fresh;
    col.capacity = cap;
}

inline void World::grow_row(std::uint32_t arch_id, Entity e) {
    Archetype& arch = archetypes_[arch_id];
    for (Column& col : arch.columns) {
        reserve(col, col.rows + 1);
        ++col.rows; // raw, unconstructed slot
    }
    arch.entity_indices.push_back(e.index);
    arch.creation_ticks.push_back(tick_);
}

template <typename T>
T& World::add(Entity e, T value) {
    Record* r = record(e);
    const ComponentId cid = component_id<T>();
    if (r->archetype != ~0u &&
        archetypes_[r->archetype].column_index(cid) != ~0u) {
        // Replace in place (bumps modified tick). Destroy + placement new:
        // components must be move-CONSTRUCTIBLE but not move-assignable.
        T* slot = get_mut<T>(e);
        slot->~T();
        ::new (slot) T(std::move(value));
        return *slot;
    }
    std::vector<ComponentId> sig;
    if (r->archetype != ~0u) sig = archetypes_[r->archetype].signature;
    auto pos = sig.begin();
    while (pos != sig.end() && *pos < cid) ++pos;
    sig.insert(pos, cid);

    const std::uint32_t dst_id = archetype_for(sig);
    ensure_columns<T>(dst_id, r->archetype, cid);
    grow_row(dst_id, e);
    migrate(e, dst_id, /*drop=*/~0u);
    // Placement-construct the new component into its column's new row.
    Archetype& dst = archetypes_[dst_id];
    Column& col = dst.columns[dst.column_index(cid)];
    T* slot = reinterpret_cast<T*>(col.slot(r->row));
    ::new (slot) T(std::move(value));
    col.modified_tick = tick_;
    ++tick_;
    return *slot;
}

template <typename T>
bool World::remove(Entity e) {
    Record* r = record(e);
    if (r == nullptr || r->archetype == ~0u) return false;
    Archetype& src = archetypes_[r->archetype];
    const ComponentId cid = component_id<T>();
    const std::uint32_t sc = src.column_index(cid);
    if (sc == ~0u) return false;

    std::vector<ComponentId> sig = src.signature;
    sig.erase(sig.begin() + static_cast<std::ptrdiff_t>(sc));
    if (sig.empty()) {
        // Removing the last component: destroy it and detach entirely.
        Column& col = src.columns[sc];
        col.destroy_fn(col.slot(r->row));
        const std::uint32_t last =
            static_cast<std::uint32_t>(src.entity_indices.size() - 1);
        if (r->row != last) { // slot already destroyed above; compact over it
            col.move_fn(col.slot(r->row), col.slot(last));
            const std::uint32_t moved = src.entity_indices[last];
            records_[moved].row = r->row;
            src.entity_indices[r->row] = moved;
            src.creation_ticks[r->row] = src.creation_ticks[last];
        }
        pop_row(col);
        src.entity_indices.pop_back();
        src.creation_ticks.pop_back();
        r->archetype = ~0u;
        r->row = 0;
        ++tick_;
        return true;
    }
    const std::uint32_t dst_id = archetype_for(sig);
    ensure_columns<T>(dst_id, r->archetype, /*added=*/~0u);
    grow_row(dst_id, e);
    migrate(e, dst_id, /*drop=*/cid);
    ++tick_;
    return true;
}

template <typename T>
T* World::get(Entity e) {
    const Record* r = record(e);
    if (r == nullptr || r->archetype == ~0u) return nullptr;
    Archetype& arch = archetypes_[r->archetype];
    const std::uint32_t c = arch.column_index(component_id<T>());
    if (c == ~0u) return nullptr;
    return reinterpret_cast<T*>(arch.columns[c].slot(r->row));
}

template <typename T>
const T* World::get(Entity e) const {
    const Record* r = record(e);
    if (r == nullptr || r->archetype == ~0u) return nullptr;
    const Archetype& arch = archetypes_[r->archetype];
    const std::uint32_t c = arch.column_index(component_id<T>());
    if (c == ~0u) return nullptr;
    return reinterpret_cast<const T*>(arch.columns[c].slot(r->row));
}

template <typename T>
T* World::get_mut(Entity e) {
    const Record* r = record(e);
    if (r == nullptr || r->archetype == ~0u) return nullptr;
    Archetype& arch = archetypes_[r->archetype];
    const std::uint32_t c = arch.column_index(component_id<T>());
    if (c == ~0u) return nullptr;
    // Pre-increment: the change happens AT the next tick so a
    // modified_tick > since_tick query right after sees it.
    arch.columns[c].modified_tick = ++tick_;
    return reinterpret_cast<T*>(arch.columns[c].slot(r->row));
}

template <typename... Ts, typename Fn>
void World::each(Fn&& fn) {
    const std::vector<ComponentId> need{component_id<Ts>()...};
    for (Archetype& arch : archetypes_) {
        bool match = !need.empty();
        for (const ComponentId c : need) match = match && arch.column_index(c) != ~0u;
        if (!match) continue;
        const std::uint32_t cols[] = {arch.column_index(component_id<Ts>())...};
        const std::size_t rows = arch.entity_indices.size();
        for (std::size_t row = 0; row < rows; ++row) {
            invoke_row<Ts...>(arch, cols, row, fn, std::index_sequence_for<Ts...>{});
        }
    }
}

template <typename T, typename Fn>
void World::each_modified(std::uint64_t since_tick, Fn&& fn) {
    for (Archetype& arch : archetypes_) {
        const std::uint32_t c = arch.column_index(component_id<T>());
        if (c == ~0u || arch.columns[c].modified_tick <= since_tick) continue;
        Column& col = arch.columns[c];
        for (std::uint32_t row = 0; row < col.rows; ++row) {
            fn(*reinterpret_cast<T*>(col.slot(row)));
        }
    }
}

template <typename... Ts, typename Fn>
void World::each_added(std::uint64_t since_tick, Fn&& fn) {
    const std::vector<ComponentId> need{component_id<Ts>()...};
    for (Archetype& arch : archetypes_) {
        bool match = !need.empty();
        for (const ComponentId c : need) match = match && arch.column_index(c) != ~0u;
        if (!match) continue;
        const std::uint32_t cols[] = {arch.column_index(component_id<Ts>())...};
        const std::size_t rows = arch.entity_indices.size();
        for (std::size_t row = 0; row < rows; ++row) {
            if (arch.creation_ticks[row] <= since_tick) continue;
            invoke_row<Ts...>(arch, cols, row, fn, std::index_sequence_for<Ts...>{});
        }
    }
}

} // namespace vulcanGE::ecs
