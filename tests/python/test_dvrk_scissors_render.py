"""Optional GPU test: CRESSIM_TEST_GPU=1 python -m unittest discover -s tests/python -p test_dvrk_scissors_render.py

Set CRESSIM_TEST_SCREENSHOT_DIR to save the closed/open reference images.
"""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python/package"))


@unittest.skipUnless(os.environ.get("CRESSIM_TEST_GPU") == "1", "Opt-in GPU rendering test")
class ScissorsRenderTests(unittest.TestCase):
    def test_open_close_meshes_and_scaled_poses(self):
        import cressim_neo as neo
        from envs.psm_builder import author_psm_scissors, _look_rotation
        from envs.dvrk_psm_builder import URDF_TO_ENGINE

        config = neo.RuntimeConfig()
        config.scene_layout.max_renderable_objects_per_env = 32
        config.scene_layout.max_lights_per_env = 2
        config.scene_layout.max_cameras_per_env = 1
        runtime = neo.Runtime()
        self.assertTrue(runtime.initialize(config))
        try:
            world = runtime.world()
            scale = 2.0
            base = np.eye(4)
            base[:3, 3] = (0.1, 0.2, 0.3)
            robot = author_psm_scissors(world, runtime.resources(), REPO, scale=scale, base_pose=base)
            robot.set_joint_positions({"insertion_joint": 0.10, "tool_jaw_joint": 0.6})
            raw = robot.model.forward(robot.commands)["tool_ee_link"]
            expected = base[:3, 3] + scale*(URDF_TO_ENGINE @ raw)[:3, 3]
            np.testing.assert_allclose(robot.tip_pose[:3, 3], expected)
            stored_tip = world.try_get_transform(robot.link_entities["tool_ee_link"]).world_transform.position
            np.testing.assert_allclose((stored_tip.x, stored_tip.y, stored_tip.z), expected, atol=1e-6)
            for name in ("tool_gripper1_link", "tool_gripper2_link"):
                transform = world.try_get_transform(robot.link_entities[name]).world_transform
                q = transform.rotation
                np.testing.assert_allclose(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w, 1, atol=1e-6)
            self.assertEqual(len(robot.visual_entities), 16)
            target = robot.tip_pose[:3, 3]
            gripper = robot.link_pose("tool_gripper_root_link")
            position = target + gripper[:3, :3] @ (np.array((0.008, 0.045, 0.008))*scale)
            camera_entity = world.create_entity(0)
            transform = neo.TransformComponent()
            transform.world_transform.position = neo.Float3(*map(float, position))
            transform.world_transform.rotation = _look_rotation(position, target)
            world.set_transform(camera_entity, transform)
            target_desc = neo.GpuRenderTargetDesc()
            target_desc.width, target_desc.height = 800, 600
            target_desc.color, target_desc.depth = True, True
            target_desc.color_format = neo.TextureFormat.RGBA8UnormSrgb
            target_handle = runtime.create_render_target(target_desc)
            self.assertTrue(runtime.is_valid_render_target(target_handle))
            camera = neo.CameraComponent()
            camera.product = neo.CameraProduct.ColorDepth
            camera.near_clip, camera.far_clip = 0.0002*scale, 10*scale
            camera.clear_color_value = neo.Float4(0.12, 0.14, 0.17, 1)
            camera.output.mode = neo.RenderOutputMode.ExplicitSurface
            camera.output.binding = neo.GpuRenderTargetBinding()
            camera.output.binding.target = target_handle
            camera.output.binding.layer_count = 1
            camera.output_width, camera.output_height = 800, 600
            world.set_camera(camera_entity, camera)
            light = neo.DirectionalLightComponent()
            direction = target-position
            direction /= np.linalg.norm(direction)
            light.direction = neo.Float3(*map(float, direction))
            light.intensity = 5.0
            world.set_directional_light(world.create_entity(0), light)
            frame = neo.FrameContext()
            frame.delta_seconds = 1/60
            images = []
            for label, angle in (("closed", 0.0), ("open", 0.6)):
                robot.set_joint_positions({"tool_jaw_joint": angle})
                for _ in range(4):
                    runtime.prepare()
                    self.assertTrue(runtime.upload_world())
                    ticket = runtime.request_render_target_readback(camera.output.binding)
                    self.assertNotEqual(ticket.id, 0)
                    runtime.step_visual_sensors(frame)
                    runtime.end_frame(frame)
                    frame.frame_index += 1
                    frame.time_seconds += frame.delta_seconds
                event = runtime.try_get_render_target_readback(ticket)
                self.assertIsNotNone(event)
                data = bytes(event.color_bytes)
                self.assertEqual(len(data), 800*600*4)
                images.append(np.frombuffer(data, dtype=np.uint8).astype(float))
                if directory := os.environ.get("CRESSIM_TEST_SCREENSHOT_DIR"):
                    sys.path.insert(0, str(REPO / "examples/python"))
                    from psm_tool_type_screenshot import _write_rgba_png
                    path = Path(directory)
                    path.mkdir(parents=True, exist_ok=True)
                    _write_rgba_png(path / f"psm_scissors_{label}.png", 800, 600, data)
            self.assertGreater(np.mean(np.abs(images[0]-images[1])), 0.2)
        finally:
            runtime.shutdown()


if __name__ == "__main__":
    unittest.main()
