"""Preview the dVRK Classic PSM/scissors; no tissue contact or cutting yet."""
import argparse
import importlib.machinery
import math
from pathlib import Path
import sys

import numpy as np

# Use this checkout's Python authoring code with the installed engine bindings.
REPO = Path(__file__).resolve().parents[2]
BUILD_BIN = REPO / "build/linux-release/bin"
if (BUILD_BIN / "cressim_neo/__init__.py").is_file():
    # Keyboard polling needs the newly built viewer bindings, not an older wheel.
    # An editable installation can intercept imports before sys.path is searched.
    # Override only this engine namespace, within this standalone preview process.
    class _CheckoutEngineFinder:
        @staticmethod
        def find_spec(fullname, path=None, target=None):
            if fullname == "cressim_neo":
                return importlib.machinery.PathFinder.find_spec(fullname, [str(BUILD_BIN)])
            if fullname.startswith("cressim_neo."):
                return importlib.machinery.PathFinder.find_spec(fullname, path)
            return None

    sys.meta_path.insert(0, _CheckoutEngineFinder)
import cressim_neo as neo

sys.path.insert(0, str(REPO / "python/package"))
from envs.psm_builder import author_psm_scissors, _look_rotation, _quaternion_rotate
from envs.psm_scissors_control import ScissorsTipController, rotation_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whole-arm", action="store_true", help="Frame the complete PSM instead of the scissors.")
    parser.add_argument("--animate", action="store_true", help="Slowly open and close both blades.")
    parser.add_argument("--jaw", type=float, default=0.35, help="Blade joint angle, 0 (closed) to 1 radian.")
    parser.add_argument("--joint", action="append", default=[], metavar="NAME=VALUE", help="Set a named joint in metres/radians; repeatable.")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--tip-control", action="store_true", help="Move/rotate the scissors tip with the keyboard or Xbox controller.")
    parser.add_argument("--control-demo", action="store_true", help="Exercise tip control along a small repeatable path.")
    args = parser.parse_args()
    if args.headless and args.frames <= 0:
        parser.error("--headless requires --frames greater than zero")
    if args.animate and (args.tip_control or args.control_demo):
        parser.error("Use --animate for the original joint preview, or --tip-control/--control-demo, not both")
    if args.tip_control and (not hasattr(neo.DebugViewerApp, "is_key_held") or not hasattr(neo, "ToolGamepadFilter")):
        parser.error("Rebuild the Python viewer bindings: cmake --build --preset linux-release --target cressim_neo_python cressim_neo_python_package_files -j4")
    commands = {"insertion_joint": 0.10, "tool_jaw_joint": args.jaw}
    for argument in args.joint:
        try:
            name, value = argument.split("=", 1)
            commands[name] = float(value)
        except ValueError:
            parser.error(f"Expected --joint NAME=NUMBER, got {argument!r}")
    config = neo.RuntimeConfig()
    config.scene_layout.max_renderable_objects_per_env = 32
    config.scene_layout.max_lights_per_env = 2
    config.scene_layout.max_cameras_per_env = 1
    desc = neo.DebugViewerAppDesc()
    desc.window_title = "Classic PSM — LND wrist + scissor blades"
    desc.width, desc.height = 1280, 720
    desc.window_enabled = not args.headless
    desc.max_frames = args.frames
    desc.step_simulation = False
    if args.control_demo:
        desc.use_fixed_timestep = True
        desc.fixed_delta_seconds = 1/60
    desc.move_speed = (0.3 if args.whole_arm else 0.02)*args.scale
    viewer, runtime = neo.DebugViewerApp(), neo.Runtime()
    if not viewer.initialize(desc, config):
        raise RuntimeError("Failed to initialize viewer")
    started = False
    try:
        if not runtime.initialize(config):
            raise RuntimeError("Failed to initialize runtime")
        world = runtime.world()
        robot = author_psm_scissors(world, runtime.resources(), REPO, scale=args.scale)
        robot.set_joint_positions(commands)
        controller = ScissorsTipController(robot) if args.tip_control or args.control_demo else None
        home_pose = controller.pose.copy() if controller else robot.tip_pose
        home_joints = controller.joints.copy() if controller else None
        print("Loaded hybrid: Large Needle Driver wrist + scissor blades. No tissue contact or cutting yet.")
        if controller:
            print("Xbox: left stick = across view; LT/RT = toward/away; right stick = aim; LB/RB = close/open; A = precision.")
            print("Tip controls: arrows = across/up/down the view; PageUp/PageDown = toward/away.")
            print("I/K, J/L, O/P = rotate; Z/X = close/open blades; Left Ctrl = fine motion.")
            print("WASD + Q/E and right mouse still move the camera. No keys = robot holds position.")
        else:
            print("Independent joint controls:", ", ".join(robot.model.command_names))
        tip = home_pose[:3, 3]
        if args.whole_arm:
            target = np.array((0.0, 0.25, 0.0))*args.scale
            position = target + np.array((0.9, 0.5, -1.0))*args.scale
        else:
            # View the blades from their hinge axis side so opening is easy to see.
            root = robot.link_pose("tool_gripper_root_link")
            target = tip
            # Source joint Z (hinge axis) is local engine Y after basis conversion.
            position = target + root[:3, :3] @ (np.array((0.008, 0.045, 0.008))*args.scale)
        camera_entity = world.create_entity(0)
        transform = neo.TransformComponent()
        transform.world_transform.position = neo.Float3(*map(float, position))
        transform.world_transform.rotation = _look_rotation(position, target)
        world.set_transform(camera_entity, transform)
        camera = neo.CameraComponent()
        camera.near_clip = 0.0002*args.scale
        camera.far_clip = 10.0*args.scale
        camera.clear_color_value = neo.Float4(0.12, 0.14, 0.17, 1.0)
        world.set_camera(camera_entity, camera)
        light = neo.DirectionalLightComponent()
        direction = target - position
        direction /= np.linalg.norm(direction)
        light.direction = neo.Float3(*map(float, direction))
        light.intensity = 5.0
        world.set_directional_light(world.create_entity(0), light)
        binding = neo.DebugViewerCameraBinding()
        binding.camera_entity = camera_entity
        callbacks = neo.DebugViewerCallbacks()
        demo_max_error = 0.0
        last_warning_time = -10.0
        gamepad = neo.ToolGamepadFilter() if args.tip_control else None

        def before_tick(frame, _runtime):
            nonlocal demo_max_error, last_warning_time
            if args.animate:
                robot.set_joint_positions({"tool_jaw_joint": 0.4*(1-math.cos(float(frame.time_seconds)*1.5))})
            if controller is None:
                return
            dt = min(max(float(frame.delta_seconds), 1e-5), 0.05)
            if args.control_demo:
                # Generate a reachable reference pose, then solve for it from tip space.
                phase = math.sin(float(frame.time_seconds)*0.7)
                reference = home_joints + phase*np.array((0.025, 0.02, 0.003, 0.04, 0.08, -0.06))
                from envs.dvrk_psm_builder import engine_pose
                goal = engine_pose(controller.kinematics.forward(reference), robot.scale, robot.base_pose)
                result = controller.update(goal, dt, jaw=0.4+0.3*phase)
                demo_max_error = max(demo_max_error, result.position_error)
            else:
                held = viewer.is_key_held
                axis = lambda positive, negative: float(held(positive))-float(held(negative))
                move = np.array((axis(262, 263), axis(265, 264), axis(267, 266)))
                turn = np.array((axis(ord('I'), ord('K')), axis(ord('J'), ord('L')), axis(ord('O'), ord('P'))))
                jaw_move = axis(ord('X'), ord('Z'))
                pad = gamepad.read(viewer)
                move += np.array(pad[:3])
                turn += np.array((pad[3], pad[4], 0.))
                jaw_move += pad[5]
                if not np.any(move) and not np.any(turn) and not jaw_move:
                    return  # No solver work while idle; no queued motion after key release.
                fine = 0.2 if held(341) else pad[6]
                view = world.try_get_transform(camera_entity).world_transform.rotation
                basis = np.column_stack([_quaternion_rotate(view, direction) for direction in np.eye(3)])
                goal = controller.pose.copy()
                move /= max(1., np.linalg.norm(move))
                turn /= max(1., np.linalg.norm(turn))
                goal[:3, 3] += basis @ move * (0.008*args.scale*dt*fine)
                goal[:3, :3] = rotation_matrix(basis @ turn * (0.35*dt*fine)) @ goal[:3, :3]
                result = controller.update(goal, dt, jaw=controller.jaw+jaw_move*dt*fine)
                if not result.reached and float(frame.time_seconds)-last_warning_time > 1:
                    print("Tip movement limited by joint travel, speed, or available wrist motion.")
                    last_warning_time = float(frame.time_seconds)

        callbacks.before_tick = before_tick
        started = True
        if not viewer.run(runtime, binding, callbacks):
            raise RuntimeError("Scissors preview failed")
        if args.control_demo:
            print(f"Tip-control demo maximum position error: {demo_max_error*1000:.4f} mm (unscaled model)")
            if demo_max_error > 0.0001:
                raise RuntimeError("Tip-control demo exceeded 0.1 mm tracking tolerance")
    finally:
        if not started:
            viewer.shutdown()
        runtime.shutdown()


if __name__ == "__main__":
    main()
