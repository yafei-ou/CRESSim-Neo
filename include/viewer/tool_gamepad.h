#pragma once

#include <algorithm>
#include <cmath>

namespace cressim::neo::viewer
{
// Standard Xbox layout, independent of GLFW identifiers. Triggers are [0,1].
struct ToolGamepadState
{
    int device = -1;
    bool connected = false;
    float leftX = 0, leftY = 0, rightX = 0, rightY = 0;
    float leftTrigger = 0, rightTrigger = 0;
    bool close = false, open = false, precision = false;
};

struct ToolMotion
{
    float x = 0, y = 0, z = 0, pitch = 0, yaw = 0, jaw = 0;
    float speedScale = 1;
};

// Returning focus or reconnecting requires neutral controls before movement.
// No target is accumulated while disconnected, deflected at startup, or idle.
class ToolGamepadFilter
{
public:
    ToolMotion update(const ToolGamepadState &s)
    {
        if (!s.connected || !finite(s)) { device = -1; armed = false; return {}; }
        if (device != s.device) { device = s.device; armed = false; }
        float lx = s.leftX, ly = s.leftY, rx = s.rightX, ry = s.rightY;
        deadZone(lx, ly); deadZone(rx, ry);
        const float lt = trigger(s.leftTrigger), rt = trigger(s.rightTrigger);
        if (!armed)
        {
            armed = lx == 0 && ly == 0 && rx == 0 && ry == 0 && lt == 0 && rt == 0 && !s.close && !s.open;
            return {};
        }
        return {lx, -ly, rt-lt, -ry, rx, float(s.open)-float(s.close), s.precision ? .2f : 1.f};
    }
private:
    int device = -1;
    bool armed = false;
    static bool finite(const ToolGamepadState &s)
    {
        return std::isfinite(s.leftX) && std::isfinite(s.leftY) && std::isfinite(s.rightX) &&
               std::isfinite(s.rightY) && std::isfinite(s.leftTrigger) && std::isfinite(s.rightTrigger);
    }
    static float trigger(float x) { return std::clamp((x-.05f)/.95f, 0.f, 1.f); }
    static void deadZone(float &x, float &y)
    {
        const float length = std::sqrt(x*x+y*y);
        if (length <= .15f) { x = y = 0; return; }
        const float scale = std::min((length-.15f)/.85f, 1.f)/length;
        x *= scale; y *= scale;
    }
};
}
