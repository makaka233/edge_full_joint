#pragma once

#include <cmath>
#include <cstdint>

// External changes only. No mutable RNG, frame history, placement or queue
// inputs. A fork or replay at the same time sees exactly the same marks.
namespace change181 {
namespace detail {

inline std::uint64_t mix(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline double fraction(std::uint64_t key) {
    return static_cast<double>(key >> 11) * 0x1p-53;
}

// A uniform, fixed offset for each person spreads a cohort transition over
// the entire interval. At phase k+p a fraction p have made transition k+1.
inline int step(double time, int hours, std::uint64_t wave, std::uint64_t person) {
    return static_cast<int>(time / (3600.0 * hours) + fraction(wave) + fraction(person));
}

// Periodic background occupancy, concentrated near the migrating peak.
inline double occupancy(double phase) {
    const double triangle = 1.0 - std::abs(2.0 * (phase - std::floor(phase)) - 1.0);
    return triangle * triangle;
}

} // namespace detail

// Apply once to an original arrival. Human IDs start at 460. The five human
// service marks share each person's location, even across changes of service.
inline void remap(std::uint64_t seed, double time, int user, int& access, int& service) {
    if (user < 460 || service < 0 || service >= 5) return;
    const auto person = detail::mix(detail::mix(seed ^ 0xd43fca1e8832567bULL)
                                    ^ static_cast<std::uint64_t>(user));
    const int group = static_cast<int>(person % 10);
    if (group >= 6) return; // 40% retain their original regions and preferences.
    const int cohort = group < 3 ? 0 : (group < 5 ? 1 : 2);

    // Cohorts of 30%, 20%, 10%. The middle cohort travels against the other
    // two, which stay two regions apart. Keep each user's local AP slot.
    const auto geo = detail::mix(seed ^ 0xc49f4e82d79d603bULL);
    const int hours = 4 + static_cast<int>((geo >> 3) % 3);
    const int movement = detail::step(time, hours, geo, detail::mix(person ^ 0xc13963c9ULL));
    const int stride = ((geo & 4) != 0) != (cohort == 1) ? 3 : 1;
    const int region = (static_cast<int>(geo & 3) + cohort + stride * movement) % 4;
    access = 8 * region + access % 8;

    // For each mobile user, three of the five original marks follow the
    // cohort's changing preference. The other marks retain the base mix.
    // The preference clock and individual offsets differ from the AP clock.
    const int start = static_cast<int>(detail::mix(person ^ 0x563f2b11ULL) % 5);
    if ((service + start) % 5 >= 3) return;
    const auto mix = detail::mix(seed ^ 0x78ef0a6c1025fb93ULL);
    const int duration = 6 + static_cast<int>((mix >> 3) % 3);
    const int trend = detail::step(time, duration, mix, detail::mix(person ^ 0x78a59603ULL));
    const int order = 1 + static_cast<int>(mix & 3);
    service = (static_cast<int>((mix >> 7) % 5) + order * (trend + 2 * cohort)) % 5;
}

// Input must be the undiminished physical frame. Each region has a separate
// local wave with all eight node phases represented exactly once. A larger
// regional wave shifts its peak by one region every 4 to 6 frames.
inline double cpu(std::uint64_t seed, int frame, int node, double capacity) {
    const int region = node / 8;
    const auto wide = detail::mix(seed ^ 0x2192c389a5e743fbULL);
    const auto local = detail::mix((seed ^ 0xb834f2e4ae146099ULL)
                                   + static_cast<std::uint64_t>(region));
    const int dwell = 4 + static_cast<int>((wide >> 1) % 3);
    const int cycle = 10 + static_cast<int>((local >> 2) % 5);
    const int slot = ((node % 8) * (1 + 2 * static_cast<int>(local & 3))) % 8;
    const double area = detail::fraction(wide) + frame / (4.0 * dwell)
                        + ((wide & 1) ? 0.25 : -0.25) * region;
    const double site = detail::fraction(local) + frame / static_cast<double>(cycle)
                        + 0.125 * slot;
    return capacity * (1.0 - (0.32 * detail::occupancy(area)
                              + 0.13 * detail::occupancy(site)));
}

} // namespace change181
