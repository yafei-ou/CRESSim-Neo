from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python/package"))
from envs.urdf_kinematics import UrdfKinematicTree
from envs.psm_scissors_control import ScissorsKinematics, rotation_matrix, rotation_vector


class ScissorsControlTests(unittest.TestCase):
    def setUp(self):
        tree = UrdfKinematicTree(REPO / "assets/models/psm_scissors/psm_scissors.urdf")
        self.model = ScissorsKinematics(tree)
        self.q = np.array((0.1, 0.1, 0.12, 0.2, 0.3, -0.25))

    def test_compact_wrist_controls_and_round_trip(self):
        commands = self.model.commands(self.q, 0.5)
        self.assertEqual(commands["tool_pitch_joint"], 0.3)
        self.assertEqual(commands["tool_yaw_joint"], -0.25)
        self.assertNotIn("tool_pitch1_joint", commands)
        np.testing.assert_allclose(self.model.from_commands(commands), self.q)

    def test_obsolete_wrist_commands_rejected(self):
        commands = self.model.commands(self.q)
        commands["tool_pitch2_joint"] = 0.1
        with self.assertRaisesRegex(ValueError, "no longer supported"):
            self.model.from_commands(commands)

    def test_closed_tip_follows_mesh_axis_not_original_ee_offset(self):
        poses = self.model.tree.forward(self.model.commands(self.q))
        local = np.linalg.inv(poses["tool_gripper_root_link"]) @ self.model.forward(self.q)
        np.testing.assert_allclose(local[:3, 3], (0, -0.0094, 0), atol=1e-12)
        self.assertGreater(np.linalg.norm(self.model.forward(self.q)[:3, 3]-poses["tool_ee_link"][:3, 3]), 0.009)

    def test_jacobian_against_central_differences(self):
        for q in (self.q, np.array((0, 0, 0.1, 0, 0, 0))):
            _, analytic = self.model.pose_and_jacobian(q)
            numeric = np.zeros((6, 6))
            for i in range(6):
                offset = np.eye(6)[i]*1e-6
                positive, negative = self.model.forward(q+offset), self.model.forward(q-offset)
                numeric[:3, i] = (positive[:3, 3]-negative[:3, 3])/2e-6
                numeric[3:, i] = rotation_vector(positive[:3, :3] @ negative[:3, :3].T)/2e-6
            np.testing.assert_allclose(analytic, numeric, atol=1e-7)

    def test_reachable_pose_round_trips(self):
        rng = np.random.default_rng(12)
        for _ in range(20):
            target_q = self.q + rng.uniform(-1, 1, 6)*np.array((0.08, 0.08, 0.01, 0.15, 0.15, 0.15))
            result = self.model.solve(self.model.forward(target_q), self.q)
            self.assertTrue(result.reached, result)
            self.assertLess(result.position_error, 2e-5)
            self.assertLess(result.angle_error, 2e-4)

    def test_straight_wrist_can_move_in_three_dimensions(self):
        initial = np.array((0, 0, 0.10, 0, 0, 0))
        for direction in np.eye(3):
            goal = self.model.forward(initial)
            goal[:3, 3] += direction*0.001
            result = self.model.solve(goal, initial)
            self.assertTrue(result.reached, result)

    def test_rotation_at_fixed_tip_position(self):
        for axis in np.eye(3):
            goal = self.model.forward(self.q)
            goal[:3, :3] = rotation_matrix(axis*0.02) @ goal[:3, :3]
            result = self.model.solve(goal, self.q)
            self.assertTrue(result.reached, result)

    def test_unreachable_target_is_finite_bounded_and_not_success(self):
        goal = self.model.forward(self.q)
        goal[:3, 3] += (10, 10, 10)
        result = self.model.solve(goal, self.q)
        self.assertFalse(result.reached)
        self.assertTrue(np.all(np.isfinite(result.joints)))
        self.assertTrue(np.all(result.joints >= self.model.lower))
        self.assertTrue(np.all(result.joints <= self.model.upper))
        self.assertLessEqual(result.iterations, 30)

    def test_per_update_speed_bounds(self):
        goal = self.model.forward(self.q + (0.1, 0.1, 0.02, 0.1, 0.1, 0.1))
        limit = np.array((0.001, 0.001, 0.0001, 0.001, 0.001, 0.001))
        result = self.model.solve(goal, self.q, lower=self.q-limit, upper=self.q+limit)
        self.assertTrue(np.all(np.abs(result.joints-self.q) <= limit+1e-12))

    def test_limits_apply_to_compact_wrist(self):
        commands = self.model.commands(np.full(6, 100))
        resolved = self.model.tree.resolve_positions(commands)
        for name in ("tool_pitch_joint", "tool_yaw_joint"):
            self.assertAlmostEqual(resolved[name], np.pi/2)

    def test_invalid_targets_and_commands(self):
        for bad in (np.full((4, 4), np.nan), np.eye(3), np.diag((2, 1, 1, 1)), np.diag((-1, 1, 1, 1))):
            with self.assertRaises(ValueError):
                self.model.solve(bad, self.q)
        with self.assertRaises(ValueError):
            self.model.commands(np.full(6, np.nan))

    def test_rotation_log_small_and_near_pi(self):
        axis = np.array((1., 2., -3.))
        axis /= np.linalg.norm(axis)
        for angle in (1e-9, 0.4, np.pi-1e-7, np.pi):
            rotation = rotation_matrix(axis*angle)
            np.testing.assert_allclose(rotation_matrix(rotation_vector(rotation)), rotation, atol=1e-7)

    def test_controller_scaled_rotated_base_and_jaw_independence(self):
        from envs.psm_scissors_control import ScissorsTipController
        from envs.urdf_kinematics import engine_pose
        base = np.eye(4)
        base[:3, :3] = rotation_matrix(np.array((0.2, -0.1, 0.3)))
        base[:3, 3] = (1, 2, -1)
        robot = SimpleNamespace(model=self.model.tree, commands=self.model.commands(self.q, 0.3),
                                scale=3., base_pose=base)
        robot.set_joint_positions = lambda commands: setattr(robot, "commands", commands)
        controller = ScissorsTipController(robot)
        goal = engine_pose(self.model.forward(self.q + (0.01, 0.01, 0.001, 0.01, 0.02, 0.02)), 3, base)
        for _ in range(30):
            result = controller.update(goal, 1/60, jaw=0.6)
        self.assertTrue(result.reached)
        np.testing.assert_allclose(controller.pose[:3, 3], goal[:3, 3], atol=6e-5)
        self.assertAlmostEqual(controller.jaw, 0.6)
        np.testing.assert_allclose(controller.target, controller.pose)
        self.assertAlmostEqual(robot.commands["tool_pitch_joint"], controller.joints[4])

    def test_controller_stall_limit_and_no_unreachable_target_queue(self):
        from envs.psm_scissors_control import ScissorsTipController
        robot = SimpleNamespace(model=self.model.tree, commands=self.model.commands(self.q, 0.3),
                                scale=1., base_pose=np.eye(4))
        robot.set_joint_positions = lambda commands: setattr(robot, "commands", commands)
        controller = ScissorsTipController(robot)
        initial = controller.joints.copy()
        goal = controller.pose.copy()
        goal[:3, 3] += (10, 10, 10)
        result = controller.update(goal, 5.0, jaw=1)
        self.assertFalse(result.reached)
        self.assertTrue(np.all(np.abs(controller.joints-initial) <= controller.speed_limits*0.05+1e-12))
        self.assertAlmostEqual(controller.jaw, 0.35)
        np.testing.assert_allclose(controller.target, controller.pose)
        stopped = controller.joints.copy()
        controller.update(controller.pose, 1/60)
        np.testing.assert_allclose(controller.joints, stopped)
        for dt in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                controller.update(goal, dt)


if __name__ == "__main__":
    unittest.main()
