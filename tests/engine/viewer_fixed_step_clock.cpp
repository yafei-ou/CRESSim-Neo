#include "viewer/fixed_step_clock.h"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>

using cressim::neo::viewer::FixedStepClock;

int main()
{
    const double dt = static_cast<double>(1.0f / 60.0f);
    FixedStepClock clock(dt);
    const auto advance = [&](double seconds)
    {
        clock.addElapsedTime(seconds);
        unsigned steps = 0;
        while (clock.takeStep()) ++steps;
        return steps;
    };
    // Fast rendering does not accelerate simulation; slow rendering catches up.
    if (advance(dt * 0.4) != 0 || advance(dt * 0.6) != 1 ||
        advance(dt * 3.0) != 3 || advance(0.0) != 0)
        return 1;
    if (advance(-dt) != 0 || advance(std::numeric_limits<double>::quiet_NaN()) != 0 ||
        advance(std::numeric_limits<double>::infinity()) != 0)
        return 2;

    // These include short and long frames from the actual oscillating scene.
    const std::array<double, 8> elapsed{
        0.00960944127, 0.0251533724, 0.0185751244, 0.0181835648,
        0.0174066816, 0.0169101413, 0.0168116651, 0.016693227};
    double total = clock.simulatedSeconds();
    for (unsigned repeat = 0; repeat < 1000; ++repeat)
        for (const double seconds : elapsed)
        {
            total += seconds;
            advance(seconds);
            if (clock.pendingSeconds() < 0.0 || clock.pendingSeconds() >= dt ||
                std::abs(total - clock.simulatedSeconds() - clock.pendingSeconds()) > 1.0e-9)
                return 3;
        }

    // Splitting the same elapsed time into more render frames must not change
    // the number of physics steps or silently discard the leftover time.
    FixedStepClock split(dt);
    split.addElapsedTime(total * 0.37);
    while (split.takeStep()) {}
    split.addElapsedTime(total * 0.63);
    while (split.takeStep()) {}
    if (std::abs(split.simulatedSeconds() - clock.simulatedSeconds()) > 1.0e-9 ||
        std::abs(split.pendingSeconds() - clock.pendingSeconds()) > 1.0e-9)
        return 4;

    bool rejected = false;
    try { FixedStepClock invalid(0.0); }
    catch (const std::invalid_argument &) { rejected = true; }
    if (!rejected) return 5;
    std::cout << "Fixed-step clock preserves elapsed time under uneven rendering.\n";
    return 0;
}
