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
