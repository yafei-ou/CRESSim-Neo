#pragma once

namespace cressim::neo::examples::helpers
{
// Higher compliance means easier deformation, not more stiffness. These are
// scene presets, not measured material properties of a particular organ.
inline constexpr float kTissueStretchCompliance = 0.00002f;
inline constexpr float kTissueBendCompliance = 0.0002f;
inline constexpr float kTissueEdgeAttachmentCompliance = 0.0000001f;
// Flexible backing, representing the organ underneath a superficial tissue
// sheet. Unlike its perimeter, the interior can move away from its rest shape.
// Set to a negative value to restore an unsupported cloth interior.
inline constexpr float kTissueInteriorAttachmentCompliance = 0.0005f;
// Controller limits, in scene units before the surgical scene's scale. The
// first is the total displacement of the touched surface from its backing;
// the second is the small contact overlap permitted while the cloth yields.
inline constexpr float kTissueMaxIndentation = 0.65f;
inline constexpr float kTissueToolContactAllowance = 0.006f;
// Rear vein strip and background exchange movement. Smaller values keep their
// attachment points closer together; both bodies remain deformable.
inline constexpr float kVeinTissueAttachmentCompliance = 0.0000005f;
// The background needs to yield with the attached vein. Its perimeter stays
// firmly supported; the foreground keeps kTissueInteriorAttachmentCompliance.
inline constexpr float kVeinBackgroundInteriorAttachmentCompliance = 0.01f;
inline constexpr float kVeinBackgroundStretchCompliance = 0.0002f;
// Shorter tube sections let a blade make a smaller local dent. The original
// tissue/support grid and material reference stay at 16 sections. A multiplier
// of 1 restores the coarse tube; 2 halves its axial section length.
inline constexpr unsigned kVeinSupportAxialSegments = 16u;
inline constexpr unsigned kVeinAxialResolutionMultiplier = 1u;
// Vein wall material, separate from the controller's contact/stop limits below.
// Lower stretch compliance makes the wall retain its dimensions more firmly;
// bending and indentation still come from the same hollow tetrahedral mesh.
inline constexpr float kVeinWallStretchComplianceScale = 0.30f;
inline constexpr float kVeinWallVolumeComplianceScale = 0.0f;
// Higher values dissipate rebound velocity faster after a push. They do not
// change the wall's rest shape, stretch compliance, or controller stop limits.
inline constexpr float kVeinWallVelocityDamping = 2.0f;
// Bounded overlap while an intact tube yields to tool contact. Existing deep
// overlap at a cut is handled as recovery rather than trapping the tool.
inline constexpr float kTubeToolContactAllowance = 0.080f;
// Stop a push that would stretch a longitudinal material span past twice its
// rest length. Short connections across the wall thickness are not tube length.
// This is an interaction limit for this example, not a tissue failure model.
inline constexpr float kTubeMaxStretchRatio = 2.0f;
}
