#pragma once

namespace cressim::neo::examples::helpers
{
// Start fully open so the vein can be placed between both blades.
// Jaw control: 0 closed, 1 maximum opening.
inline constexpr double kScissorInitialOpening = 1.0;
// Robot metres, before the scene's 40x display scale. Use nearly the whole
// blade, including its .0094 m tip. The inner cutting edge of the installed
// gripper_rts_5mm mesh lies at local x=-.0008, on the two blades' z=0 faces.
inline constexpr double kScissorSharpEdgeStart = .0010;
inline constexpr double kScissorSharpEdgeEnd = .0094;
inline constexpr double kScissorSharpEdgeLocalX = -.0008;
// 1 = the full sharp edge; decrease to leave more of the heel inactive.
inline constexpr double kScissorActiveEdgeFraction = 1.0;
// Scene units. Refinement changes resolution, never the tissue's shape.
inline constexpr float kScissorPreparedEdgeLength = .12f;
// Separate small spheres at the actual blade tips, not the maximum-open jaws.
inline constexpr float kScissorTipPreparationRadius = .075f;
inline constexpr float kScissorPreparationTravel = .04f;
inline constexpr float kScissorEdgeContactTolerance = .03f;
// Resolved wound recoil for this example, rather than measured tissue data.
// Only cut copies repel below this soft target; they never pull each other
// back together and remain movable under tool contact. Zero disables recoil.
inline constexpr float kVeinWoundOpeningInBloodDiameters = 1.6f;
inline constexpr float kVeinWoundOpeningCompliance = .00001f;
// Batch nearby edits rather than rebuilding the GPU scene at every input tick.
inline constexpr double kScissorEditInterval = .10;
inline constexpr unsigned kScissorMaxPreparedPoints = 2200;
inline constexpr unsigned kScissorMaxPreparedTets = 10000;
inline constexpr unsigned kScissorMaxCutPoints = 5000;
inline constexpr unsigned kScissorMaxCutTets = 24000;
}
