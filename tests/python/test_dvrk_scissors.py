"""Run with: python -m unittest discover -s tests/python -p test_dvrk_scissors.py"""
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python/package"))
from envs.urdf_kinematics import UrdfKinematicTree, origin_matrix

URDF = REPO / "assets/models/psm_scissors/psm_scissors.urdf"
PACKAGE = REPO / "extern/dvrk_description"


class ScissorsTreeTests(unittest.TestCase):
    def setUp(self):
        self.tree = UrdfKinematicTree(URDF, {"dvrk_description": PACKAGE})

    def altered_tree(self, change):
        root = ET.parse(URDF).getroot()
        change(root)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.urdf"
            ET.ElementTree(root).write(path)
            return UrdfKinematicTree(path)

    def test_complete_tree_and_independent_controls(self):
        self.assertEqual(len(self.tree.links), 22)
        self.assertEqual(len(self.tree.joints), 21)
        self.assertEqual(len(self.tree.command_names), 7)
        self.assertIn("tool_pitch_joint", self.tree.command_names)
        self.assertNotIn("tool_pitch2_joint", self.tree.joints)
        self.assertNotIn("tool_jaw_mimic_joint", self.tree.command_names)
        self.assertEqual(set(self.tree.forward()), set(self.tree.links))

    def test_hybrid_meshes_and_straight_blade_alignment(self):
        meshes = [mesh.attrib["filename"] for link in self.tree.links.values() for mesh in link.iter("mesh")]
        self.assertTrue(any("si/tool/wrist_8mm/pitch.stl" in name for name in meshes))
        self.assertTrue(any("si/tool/wrist_8mm/yaw.stl" in name for name in meshes))
        self.assertTrue(any("classic/tool/shaft_8mm.stl" in name for name in meshes))
        self.assertFalse(any("shaft_5mm.stl" in name for name in meshes))
        self.assertTrue(any("gripper_rts_5mm.stl" in name for name in meshes))
        self.assertFalse(any("gripper_lnd" in name or "wrist_5mm" in name for name in meshes))
        poses = self.tree.forward()
        blades = poses["tool_gripper_root_link"][:3, :3] @ np.array((0, -1, 0))
        shaft = poses["tool_wrist_mount_link"][:3, 2]
        np.testing.assert_allclose(blades, shaft, atol=1e-12)
        # Scissor root and LND support share the same pivot, not a floating mount.
        np.testing.assert_allclose(poses["tool_gripper_root_link"][:3, 3],
                                   poses["tool_wrist_yaw_link"][:3, 3])

    @unittest.skipUnless(PACKAGE.is_dir(), "Clone dvrk_description to validate meshes")
    def test_all_visual_and_collision_meshes_exist(self):
        for link in self.tree.links.values():
            for mesh in link.iter("mesh"):
                self.assertTrue(self.tree.resolve_mesh(mesh.attrib["filename"]).is_file())

    def test_limits_and_mimic_signs(self):
        values = self.tree.resolve_positions({"tool_jaw_joint": 5, "pitch_joint": 0.4, "insertion_joint": -2})
        self.assertEqual(values["tool_jaw_joint"], 1)
        self.assertEqual(values["tool_jaw_mimic_joint"], 1)
        self.assertEqual(values["pitch_top_mimic_joint"], -0.4)
        self.assertEqual(values["pitch_end_mimic_joint"], 0.4)
        self.assertEqual(values["insertion_joint"], 0)

    def test_open_blades_are_mirrored_and_tip_does_not_move(self):
        closed = self.tree.forward()
        opened = self.tree.forward({"tool_jaw_joint": 0.5})
        root_inverse = np.linalg.inv(opened["tool_gripper_root_link"])
        # The model mirrors X/Z between blades, preserving their local Y direction.
        # A point along local Y therefore moves to opposite sides along root X.
        marker = np.array((0, 0.01, 0, 1))
        first = root_inverse @ opened["tool_gripper1_link"] @ marker
        second = root_inverse @ opened["tool_gripper2_link"] @ marker
        self.assertAlmostEqual(first[0], -second[0])
        self.assertAlmostEqual(first[1], second[1])
        self.assertGreater(abs(first[0]), 0.004)
        np.testing.assert_allclose(closed["tool_ee_link"], opened["tool_ee_link"])

    def test_insertion_moves_tip_along_joint_axis(self):
        initial = self.tree.forward()
        moved = self.tree.forward({"insertion_joint": 0.1})
        joint = self.tree.joints["insertion_joint"]
        expected = (initial[joint.parent] @ joint.origin)[:3, :3] @ joint.axis * 0.1
        np.testing.assert_allclose(moved["tool_ee_link"][:3, 3]-initial["tool_ee_link"][:3, 3], expected)

    def test_all_link_rotations_remain_rigid(self):
        commands = {name: 0.2 for name in self.tree.command_names}
        for pose in self.tree.forward(commands).values():
            np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1)

    def test_reject_unknown_follower_and_nonfinite_commands(self):
        for commands in ({"typo": 0}, {"tool_jaw_mimic_joint": 0}, {"tool_jaw_joint": float("nan")}):
            with self.assertRaises(ValueError):
                self.tree.forward(commands)

    def test_joint_xml_order_does_not_matter(self):
        def reverse(root):
            joints = root.findall("joint")
            for joint in joints:
                root.remove(joint)
            root.extend(reversed(joints))
        shuffled = self.altered_tree(reverse)
        for name, pose in self.tree.forward({"pitch_joint": 0.3}).items():
            np.testing.assert_allclose(pose, shuffled.forward({"pitch_joint": 0.3})[name])

    def test_reject_missing_mimic_and_cycles(self):
        for source in ("missing", "tool_jaw_mimic_joint"):
            def alter(root):
                root.find("joint[@name='tool_jaw_mimic_joint']/mimic").set("joint", source)
            with self.assertRaises(ValueError):
                self.altered_tree(alter)

    def test_reject_disconnected_cycle(self):
        def alter(root):
            root.find("joint[@name='roll_joint']/parent").set("link", "pitch_parallel_back_link")
        with self.assertRaises(ValueError):
            self.altered_tree(alter)

    def test_mimic_multiplier_and_offset(self):
        def alter(root):
            node = root.find("joint[@name='tool_jaw_mimic_joint']/mimic")
            node.set("multiplier", "0.5")
            node.set("offset", "0.1")
        changed = self.altered_tree(alter)
        self.assertAlmostEqual(changed.resolve_positions({"tool_jaw_joint": 0.6})["tool_jaw_mimic_joint"], 0.4)

    def test_missing_packages_and_path_escape(self):
        for path in ("package://unknown/mesh.stl", "package://dvrk_description/../../outside.stl"):
            with self.assertRaises(ValueError):
                self.tree.resolve_mesh(path)

    def test_origin_rotation_order(self):
        node = ET.fromstring('<origin xyz="1 2 3" rpy="0 0 1.5707963267948966"/>')
        np.testing.assert_allclose(origin_matrix(node) @ (1, 0, 0, 1), (1, 3, 3, 1), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
