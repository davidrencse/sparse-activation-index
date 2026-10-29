#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(_WIN32)
#define SAI_EXPORT extern "C" __declspec(dllexport)
#else
#define SAI_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr std::uint32_t kAbiVersion = 1;
constexpr std::int64_t kCorruptSegment = -1;
constexpr std::int64_t kCapacityExceeded = -2;
constexpr std::int64_t kOutOfMemory = -3;
constexpr std::int64_t kOutOfRange = -4;

struct SegmentView {
    const void* keys;
    const std::uint32_t* offsets;
    const float* scores;
    const void* positions;
    const float* peaks;
    const void* tokens;
    std::int64_t base;
    std::uint64_t event_count;
    std::uint64_t token_count;
    std::uint32_t key_count;
    std::uint32_t key_width;
    std::uint32_t position_width;
    std::uint32_t token_width;
};

static_assert(sizeof(SegmentView) == 88);

struct Slice {
    std::uint32_t begin;
    std::uint32_t end;
    std::uint32_t slot;
};

struct Hit {
    float score;
    std::int64_t position;
};

struct RankedBefore {
    bool operator()(const Hit& left, const Hit& right) const noexcept {
        return left.score != right.score ? left.score > right.score
                                         : left.position < right.position;
    }
};

template <typename Key>
bool find_key(const void* raw, std::uint32_t count, std::uint32_t feature,
              std::uint32_t& slot) noexcept {
    if (feature > std::numeric_limits<Key>::max()) return false;
    const auto* keys = static_cast<const Key*>(raw);
    const auto* found = std::lower_bound(keys, keys + count, static_cast<Key>(feature));
    if (found == keys + count || *found != feature) return false;
    slot = static_cast<std::uint32_t>(found - keys);
    return true;
}

bool locate(const SegmentView& view, std::uint32_t feature, Slice& slice) noexcept {
    slice = {0, 0, 0};
    std::uint32_t slot = feature;
    if (view.keys != nullptr) {
        const bool found = view.key_width == 2
                               ? find_key<std::uint16_t>(view.keys, view.key_count, feature, slot)
                               : find_key<std::uint32_t>(view.keys, view.key_count, feature, slot);
        if (!found) return true;
    } else if (feature >= view.key_count) {
        return true;
    }
    slice = {view.offsets[slot], view.offsets[slot + 1], slot};
    return slice.begin <= slice.end && slice.end <= view.event_count;
}

template <typename Visitor>
void visit_positions(const SegmentView& view, Visitor&& visitor) {
    if (view.position_width == 2) {
        visitor(static_cast<const std::uint16_t*>(view.positions));
    } else {
        visitor(static_cast<const std::uint32_t*>(view.positions));
    }
}

}

SAI_EXPORT std::uint32_t sai_abi_version() noexcept { return kAbiVersion; }

SAI_EXPORT std::int64_t sai_count(const SegmentView* views, std::size_t view_count,
                                  std::uint32_t feature, std::int64_t* counts) noexcept {
    std::int64_t total = 0;
    for (std::size_t i = 0; i < view_count; ++i) {
        Slice slice;
        if (!locate(views[i], feature, slice)) return kCorruptSegment;
        counts[i] = slice.end - slice.begin;
        total += counts[i];
    }
    return total;
}

SAI_EXPORT std::int64_t sai_gather(const SegmentView* views, std::size_t view_count,
                                   std::uint32_t feature, std::int64_t* positions,
                                   float* scores, std::int64_t capacity) noexcept {
    std::int64_t written = 0;
    for (std::size_t i = 0; i < view_count; ++i) {
        const SegmentView& view = views[i];
        Slice slice;
        if (!locate(view, feature, slice)) return kCorruptSegment;
        const std::int64_t length = slice.end - slice.begin;
        if (length == 0) continue;
        if (written + length > capacity) return kCapacityExceeded;
        std::memcpy(scores + written, view.scores + slice.begin, length * sizeof(float));
        visit_positions(view, [&](const auto* local) {
            std::transform(local + slice.begin, local + slice.end, positions + written,
                           [base = view.base](auto value) { return base + value; });
        });
        written += length;
    }
    return written;
}

SAI_EXPORT std::int64_t sai_top_k(const SegmentView* views, std::size_t view_count,
                                  std::uint32_t feature, std::int64_t k,
                                  std::int64_t* positions, float* scores) noexcept try {
    if (k <= 0) return 0;
    struct Candidate {
        float peak;
        std::size_t view;
        Slice slice;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(view_count);
    std::int64_t total = 0;
    for (std::size_t i = 0; i < view_count; ++i) {
        Slice slice;
        if (!locate(views[i], feature, slice)) return kCorruptSegment;
        if (slice.begin == slice.end) continue;
        total += slice.end - slice.begin;
        const float peak = views[i].peaks != nullptr ? views[i].peaks[slice.slot]
                                                     : std::numeric_limits<float>::infinity();
        candidates.push_back({peak, i, slice});
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const Candidate& a, const Candidate& b) { return a.peak > b.peak; });

    const RankedBefore ranked_before;
    const auto limit = static_cast<std::size_t>(std::min(k, total));
    std::vector<Hit> heap;
    heap.reserve(limit);
    for (const Candidate& candidate : candidates) {
        if (heap.size() == limit && candidate.peak < heap.front().score) break;
        const SegmentView& view = views[candidate.view];
        visit_positions(view, [&](const auto* local) {
            for (std::uint32_t i = candidate.slice.begin; i < candidate.slice.end; ++i) {
                const float score = view.scores[i];
                if (heap.size() == limit && score < heap.front().score) continue;
                const Hit hit{score, view.base + local[i]};
                if (heap.size() < limit) {
                    heap.push_back(hit);
                    std::push_heap(heap.begin(), heap.end(), ranked_before);
                } else if (ranked_before(hit, heap.front())) {
                    std::pop_heap(heap.begin(), heap.end(), ranked_before);
                    heap.back() = hit;
                    std::push_heap(heap.begin(), heap.end(), ranked_before);
                }
            }
        });
    }
    std::sort_heap(heap.begin(), heap.end(), ranked_before);
    for (std::size_t i = 0; i < heap.size(); ++i) {
        positions[i] = heap[i].position;
        scores[i] = heap[i].score;
    }
    return static_cast<std::int64_t>(heap.size());
} catch (...) {
    return kOutOfMemory;
}

SAI_EXPORT std::int64_t sai_select(const SegmentView* views, std::size_t view_count,
                                   std::uint32_t feature, const std::int64_t* ranks,
                                   std::int64_t rank_count, std::int64_t* positions,
                                   float* scores) noexcept {
    std::int64_t cumulative = 0;
    std::int64_t cursor = 0;
    for (std::size_t i = 0; i < view_count && cursor < rank_count; ++i) {
        const SegmentView& view = views[i];
        Slice slice;
        if (!locate(view, feature, slice)) return kCorruptSegment;
        const std::int64_t next = cumulative + (slice.end - slice.begin);
        visit_positions(view, [&](const auto* local) {
            for (; cursor < rank_count && ranks[cursor] < next; ++cursor) {
                const std::int64_t event = slice.begin + (ranks[cursor] - cumulative);
                positions[cursor] = view.base + local[event];
                scores[cursor] = view.scores[event];
            }
        });
        cumulative = next;
    }
    return cursor;
}

SAI_EXPORT std::int64_t sai_windows(const SegmentView* views, std::size_t view_count,
                                    std::uint32_t feature, const std::int64_t* centers,
                                    const std::int64_t* lows, const std::int64_t* highs,
                                    std::int64_t window_count, std::int64_t radius,
                                    std::int64_t* tokens, float* overlay) noexcept {
    const std::int64_t width = 2 * radius + 1;
    for (std::int64_t row = 0; row < window_count; ++row) {
        const std::int64_t low = lows[row];
        const std::int64_t high = highs[row];
        const SegmentView* found =
            std::upper_bound(views, views + view_count, low,
                             [](std::int64_t value, const SegmentView& view) {
                                 return value < view.base;
                             });
        if (found == views) return kOutOfRange;
        const SegmentView& view = *(found - 1);
        const std::int64_t begin = low - view.base;
        const std::int64_t end = high - view.base;
        const std::int64_t shift = row * width + low - centers[row] + radius;
        if (begin > end || end > static_cast<std::int64_t>(view.token_count) ||
            centers[row] - low > radius || high - centers[row] > radius + 1) {
            return kOutOfRange;
        }
        if (view.token_width == 2) {
            const auto* source = static_cast<const std::uint16_t*>(view.tokens);
            std::copy(source + begin, source + end, tokens + shift);
        } else {
            const auto* source = static_cast<const std::uint32_t*>(view.tokens);
            std::copy(source + begin, source + end, tokens + shift);
        }
        Slice slice;
        if (!locate(view, feature, slice)) return kCorruptSegment;
        visit_positions(view, [&](const auto* local) {
            const auto* last = local + slice.end;
            const auto* cursor = std::lower_bound(local + slice.begin, last, begin);
            for (; cursor != last && *cursor < end; ++cursor) {
                overlay[shift + *cursor - begin] = view.scores[cursor - local];
            }
        });
    }
    return window_count;
}
