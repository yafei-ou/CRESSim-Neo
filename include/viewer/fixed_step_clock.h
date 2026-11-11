#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cressim::neo::viewer
{
/// Accumulates elapsed time instead of changing the physics step to match a
/// rendered frame. The caller bounds elapsed input to its catch-up budget.
class FixedStepClock
{
public:
    explicit FixedStepClock(double stepSeconds) : mStepSeconds(stepSeconds)
    {
        if (!std::isfinite(stepSeconds) || stepSeconds <= 0.0)
            throw std::invalid_argument("Fixed physics step must be finite and positive");
    }

    void addElapsedTime(double seconds)
    {
        if (std::isfinite(seconds) && seconds > 0.0)
            mPendingSeconds += seconds;
    }

    bool takeStep()
    {
        // Only tolerate floating-point roundoff, not a partial physics step.
        if (mPendingSeconds + mStepSeconds * 1.0e-9 < mStepSeconds)
            return false;
        mPendingSeconds = std::max(0.0, mPendingSeconds - mStepSeconds);
        mSimulatedSeconds += mStepSeconds;
        return true;
    }

    double simulatedSeconds() const { return mSimulatedSeconds; }
    double pendingSeconds() const { return mPendingSeconds; }

private:
    double mStepSeconds;
    double mPendingSeconds = 0.0;
    double mSimulatedSeconds = 0.0;
};
} // namespace cressim::neo::viewer
