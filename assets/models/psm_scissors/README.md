# Classic PSM with Large Needle Driver wrist and scissor blades

The generated `psm_scissors.urdf` uses the unmodified mesh files in
`extern/dvrk_description`. No ROS installation is needed to load it.
This directory and the external submodule must both be present; the meshes are not
bundled in the Python wheel. Pass `package_root` to the builder if the clone moves.

Initialize the pinned mesh checkout from the repository root:

```bash
git submodule update --init extern/dvrk_description
```

This hybrid keeps the Classic PSM arm, uses a matching 8 mm shaft and the Si Large
Needle Driver's 8 mm compact wrist and jaw support, and retains the 5 mm Round Tip
Scissors blade meshes at their original size. The shaft length is unchanged;
this is a simulation assembly, not a claim of physical interchangeability.
The four-segment bending wrist is no longer part of the scene or controller.

## Preview

From the repository root, with the existing CRESSim-Neo Python environment:

```bash
conda activate cressim-neo
python examples/python/psm_scissors_viewer.py --animate
python examples/python/psm_scissors_viewer.py --whole-arm --animate
```

The first command opens a close-up of the scissors. The second shows the full arm.
`--jaw 0` closes the blades; `--jaw 0.6` opens them. `--animate` overrides the jaw
setting with a slow opening/closing cycle. `--joint insertion_joint=0.12` sets a
named joint; repeat `--joint` for more joints. Translation is in metres and angles
in radians. `--scale` changes the displayed size, not these command units.

This is an isolated **position-controlled model preview**, not a dynamics model.
It loads the actual joint tree and moves the linked parts together. The isolated
Python preview does not author collision shapes or cut tissue. Both that preview
and the C++ surgical pocket now accept a mapped Xbox controller.

## Surgical pocket and Xbox control

```bash
cmake --build --preset linux-release --target example_physics_fluid_surgical_pocket -j4
./build/linux-release/bin/example_physics_fluid_surgical_pocket --with-tube --with-scissors
```

Omit `--with-tube` to use the open blood pool and two cloth tissues. Add
`--tube-transparent` to see inside the vein. Space releases blood. With both
`--with-tube` and `--with-scissors`, close the blades beside the vein after
pressing Space to extend an incision along the closing blade edges. Without `--with-scissors`, no robot
objects are created.

| Xbox control | Effect |
| --- | --- |
| Left stick | Move tip left/right/up/down in the camera view |
| LT / RT | Move toward / away from camera |
| Right stick | Change pointing direction |
| LB / RB | Close / open blades |
| Hold A | Five times slower precision movement |

Use a controller recognized by GLFW's standard gamepad mapping. The first mapped
controller is selected. Focus the viewer and release sticks, triggers, and bumpers
once after connecting. Small stick movements near the centre are ignored to
prevent drift. Releasing controls holds position; loss of focus/disconnection
stops new commands and requires neutral controls again. No physical Xbox device
was available during development; the filtering logic has automated tests.

The C++ scene also supports arrows, Page Up/Down, I/K and J/L, Z/X, and Ctrl.
The same Xbox layout works in the Python preview with `--tip-control` after
rebuilding its bindings as described below.

The C++ surgical scene requests 20 mm/s translation and 0.60 rad/s aiming;
precision mode uses one fifth of those speeds. Adjust
`kTranslationSpeedMetersPerSecond` and `kRotationSpeedRadiansPerSecond` in
`examples/helpers/psm_scene_tool.h`. Contact protection and joint limits may
reduce the achieved speed; they are not bypassed by these settings.

Both surrounding cloth tissues have firmly supported edges and flexible
interior attachments representing underlying tissue. A local push can indent
the sheet without dragging the whole sheet with it. The scene presets live in
`examples/helpers/surgical_cloth_response.h`: higher stretch/bend compliance
makes deformation easier, and higher interior attachment compliance makes the
backing looser. A negative interior attachment compliance disables that backing.
This is a supported-surface approximation, not a calibrated organ model. The
vein remains volumetric, and blood still cannot deform either cloth tissue.

`kTissueMaxIndentation` limits the displacement of the tool's cloth contact
point from the supported rest surface (default 0.65 scene units, multiplied by
the scene scale). Continuing to command a push stops the tool at this limit;
it is not a measured force threshold. Actual travel also depends on surface
shape and contact with other tool parts. `kTissueToolContactAllowance` (0.006
before scene scaling, additionally capped by tool radius) allows the cloth to
yield during each guarded movement. The support remains flexible, edges stay
firm, and neither setting changes vein contact. The support reference follows
the attached rigid support if it moves. No extra physics pass is added.

The surgical example evaluates the full PSM joint tree but only draws the shaft,
wrist and blades in the surgical field. The fixed robot base and joint limits
remain active. Joint-controlled rigid bodies carry seven cheap rounded collision
shapes. Both cloths allow robot contact, as does the volumetric vein. Robot parts
ignore each other and the blood-containment walls.

Tool/tissue contact checks the full area of each nearby tissue triangle against
those rounded shapes, including the space between the triangle's corners. The
push is shared among the corners; the old point-only contact is disabled for
these pairs. Bodies without a triangle surface retain their existing point
contacts. This does not change blood collision or its settings.

Before accepting a controller step, the GPU checks the proposed movement of all
seven tool shapes. Movable tissue can yield slightly, but the controller stops
advancing if the tissue cannot move aside. Fixed tissue blocks the tool. The
whole joint movement is shortened together, so the wrist and blades stay
connected. The controller reads a four-byte answer asynchronously and holds
position while it waits; releasing controls cancels a pending command.

**Contact limitations:** the tool shapes are still rounded approximations, not
the exact blade meshes. Small, bounded controller steps and surface checks are
not a general guarantee against arbitrary teleports or rapidly moving tissue.
This contact model does not provide grasping or physical force feedback.

Cutting follows both complete sharp blade edges as they close. Only intersected
wall elements are split and disconnected; new render and collision faces share
the same material-point IDs. Approaching the vein does not subdivide its mesh.
Each accepted edit briefly reads the current particle state and restores the
live state of all bodies after updating topology. The scene permits several
local edits during closure and retains tool collision through the opening.
Wound-opening constraints keep cut sides separated; this remains an example
approximation rather than a calibrated tissue-cutting material model. Blood
must be released with Space before cutting. The surgical scene turns the PSM
base 90 degrees toward the vein; other users of `SceneTool` retain the original
base direction.

The example's scale and initial pose live in `examples/helpers/psm_scene_tool.h`.
The default scale is 40 simulation units/metre, multiplied by the scene scale;
the 8 mm shaft is therefore 0.32 scene units wide in tube mode. This is a visual
scene-size choice, not a change to the robot's joint units.

## Isolated preview tip control

Build the updated Python viewer bindings once (held-key polling is new):

```bash
cmake --preset linux-release -DCRESSIM_NEO_BUILD_PYTHON=ON -DPython3_EXECUTABLE="$(which python)"
cmake --build --preset linux-release --target cressim_neo_python cressim_neo_python_package_files -j4
python examples/python/psm_scissors_viewer.py --tip-control
```

The preview prefers `build/linux-release/bin` bindings when available; it does
not require replacing the installed wheel. Add `--whole-arm` to see the full arm.

| Keys | Effect |
| --- | --- |
| Arrow keys | Move the tip left/right/up/down relative to the camera |
| Page Up / Page Down | Move toward / away from the camera |
| I / K | Rotate around the camera's horizontal axis |
| J / L | Rotate around the camera's vertical axis |
| O / P | Rotate around the viewing direction |
| Z / X | Close / open the blades independently |
| Left Ctrl | Move five times more slowly |

The existing WASD, Q/E, and right-mouse camera controls remain available.
Release the keys to hold the current pose. The controller does no inverse-
kinematics work while idle. When a request cannot be achieved within joint travel
or speed limits, it takes only an improving bounded step and reports the limit.
It does not queue unreachable goals or continue moving after key release.

`--control-demo --headless --frames 360` runs a repeatable moving-tip test and
reports its worst position error. Do not combine tip control with `--animate`,
which belongs to the original independent-joint preview.

The controlled point is the centre of the **closed blade tips**, 9.4 mm down the
blades from their pivot, measured from this STL. It stays independent of blade
opening. The original URDF `tool_ee_link` is still available, but its 5 mm sideways
offset is not at the visible blade tips. This geometric estimate is not a
calibrated cutting point.

`ScissorsTipController` in `psm_scissors_control.py` accepts a 4x4 engine-space
target pose and timestep via `update(target, dt, jaw=...)`. Its `pose` reports the
achieved blade-tip reference pose. It translates the request into six arm/wrist
controls using bounded inverse kinematics (finding joint angles for a desired
tip pose). Requests keep the robot base fixed and preserve the original arm tree.

## Loader API

```python
from cressim_neo_envs.psm_builder import author_psm_scissors

robot = author_psm_scissors(world, resources, repo_root)
robot.set_joint_positions({"insertion_joint": 0.1, "tool_jaw_joint": 0.5})
tip_transform = robot.tip_pose
```

Rebuild/reinstall the Python package to use the installed API. The preview reads
the authoring modules directly from this checkout, so it needs no C++ rebuild.
The adapter supports `base_pose` (a 4x4 position/orientation matrix in engine
coordinates), `scale`, `env_index`, `urdf_path`, and `package_root`.
Allow at least 32 renderable objects for a single PSM preview.

Independent joints in the assembled hybrid:

- `roll_joint`, `pitch_joint`, `insertion_joint`
- `tool_roll_joint`
- `tool_pitch_joint`, `tool_yaw_joint`
- `tool_jaw_joint`

The arm's follower joints and second blade follow the URDF's `mimic` rules
(a follower's angle is computed from another joint's angle). There are six
arm/wrist controls plus blade opening. Pitch and yaw now each drive one joint
directly; the old half-angle pairing is removed. Old `tool_pitch1_joint` and
similar multi-segment commands are rejected rather than silently ignored.

The assembly follows the upstream `12_psm_classic_lnd.urdf.xacro` approach but
uses the matching 8 mm shaft and replaces the LND jaws with the RTS blade macro.
A fixed 90-degree rotation aligns the scissors' forward direction with the LND
mount; their hinge centres coincide. Blade meshes and their opening mechanism
are unchanged.

Arrow-key movement still preserves blade orientation, so the compact wrist may
bend to compensate for arm motion. Replacing the wrist does not lock its joints.

## Regenerate

Only regeneration requires Xacro:

```bash
python -m pip install xacro==2.1.1
python scripts/convert_dvrk_scissors.py
```

The converter expands temporary copies, leaving the upstream clone unchanged.
Generated mesh paths remain `package://dvrk_description/...`; the adapter resolves
them using the package directory. Xacro is not needed at runtime.

The C++ example uses a generated table from this same URDF, avoiding an extra
runtime XML dependency. After changing the URDF, regenerate the table with
`scripts/export_psm_cpp.py` (it prints the replacement contents for
`examples/helpers/psm_model_data.h`). The C++ control test checks its transforms
against an independent reference calculated by the Python URDF loader.

## Source and limitations

Source: https://github.com/zixingjiang/dvrk_description
Revision used: `2a29763` (MIT; see `LICENSE.dvrk_description`).
The author warns that kinematic and dynamic measurements are approximate,
especially masses and inertias. This is not a calibrated surgical robot model.
Robot physics/rendering is only added to the surgical pocket with `--with-scissors`.
