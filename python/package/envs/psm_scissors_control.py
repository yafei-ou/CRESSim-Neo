"""Six-axis hybrid PSM tip control, in metres/radians; no dynamics or cutting.

The compact Large Needle Driver wrist has one pitch and one yaw joint. Scissor
blades replace its gripping jaws. This is an approximate hybrid simulation model,
not a controller for a physical surgical robot.
"""
from dataclasses import dataclass
import math

import numpy as np

from .urdf_kinematics import URDF_TO_ENGINE, engine_pose


def rotation_vector(rotation):
    """Shortest axis-angle vector for a rotation, including near 180 degrees."""
    cosine = np.clip((np.trace(rotation)-1)*0.5, -1.0, 1.0)
    angle = math.acos(cosine)
    skew = np.array((rotation[2, 1]-rotation[1, 2], rotation[0, 2]-rotation[2, 0],
                     rotation[1, 0]-rotation[0, 1]))
    if angle < 1e-7:
        return 0.5*skew
    if math.pi-angle < 1e-5:
        _, vectors = np.linalg.eigh((rotation+rotation.T)*0.5)
        axis = vectors[:, -1]
        if np.dot(axis, skew) < 0:
            axis = -axis
        return angle*axis
    return angle/(2*math.sin(angle))*skew


def rotation_matrix(vector):
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = np.asarray(vector)/angle
    skew = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    return np.eye(3) + math.sin(angle)*skew + (1-math.cos(angle))*(skew @ skew)


def validate_pose(pose):
    pose = np.asarray(pose, dtype=float)
    if (pose.shape != (4, 4) or not np.all(np.isfinite(pose))
            or not np.allclose(pose[3], (0, 0, 0, 1))
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1)):
        raise ValueError("Expected a finite rigid 4x4 target pose")
    return pose


@dataclass
class TipSolveResult:
    joints: np.ndarray
    reached: bool
    position_error: float
    angle_error: float
    iterations: int


class ScissorsKinematics:
    """Six controls: arm roll, arm pitch, insertion, tool roll, wrist pitch/yaw.

    The controlled point is the midpoint of the CLOSED blade tips, 9.4 mm down
    the blades from their pivot (measured from this mesh). It stays independent
    of jaw opening. The upstream tool_ee_link is retained by the loader but its
    5 mm X offset does not lie at these mesh tips.
    """
    joint_names = ("roll_joint", "pitch_joint", "insertion_joint", "tool_roll_joint",
                   "wrist_pitch", "wrist_yaw")

    def __init__(self, tree):
        self.tree = tree
        self.tip_link = "tool_gripper_root_link"
        self.tip_offset = np.eye(4)
        self.tip_offset[:3, 3] = (0, -0.0094, 0)
        self._coefficients = {}
        for i, name in enumerate(self.joint_names[:4]):
            self._coefficients[name] = np.eye(6)[i]
        self._coefficients["tool_pitch_joint"] = np.eye(6)[4]
        self._coefficients["tool_yaw_joint"] = np.eye(6)[5]
        self.lower, self.upper = np.full(6, -np.inf), np.full(6, np.inf)
        for name, coefficient in self._coefficients.items():
            joint = tree.joints[name]
            index = np.flatnonzero(coefficient)[0]
            self.lower[index] = max(self.lower[index], joint.lower/coefficient[index])
            self.upper[index] = min(self.upper[index], joint.upper/coefficient[index])
        # Follow actual parentage, including the arm's parallel-linkage mimic rules.
        by_child = {joint.child: joint for joint in tree.ordered_joints}
        self.chain = []
        link = self.tip_link
        while link != tree.root:
            joint = by_child[link]
            self.chain.append(joint)
            link = joint.parent
        self.chain.reverse()
        self.chain_coefficients = [self._coefficient(joint.name) for joint in self.chain]

    def _coefficient(self, name):
        if name in self._coefficients:
            return self._coefficients[name]
        joint = self.tree.joints[name]
        if joint.mimic is not None:
            return joint.mimic[1]*self._coefficient(joint.mimic[0])
        return np.zeros(6)

    def clamp(self, joints):
        joints = np.asarray(joints, dtype=float)
        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            raise ValueError("Expected six finite joint values")
        return np.clip(joints, self.lower, self.upper)

    def commands(self, joints, jaw=0.0):
        joints = self.clamp(joints)
        if not math.isfinite(jaw):
            raise ValueError("Jaw must be finite")
        return {**{name: float(coefficient @ joints) for name, coefficient in self._coefficients.items()},
                "tool_jaw_joint": float(np.clip(jaw, 0, 1))}

    def from_commands(self, commands):
        obsolete = {"tool_pitch1_joint", "tool_pitch2_joint", "tool_yaw1_joint", "tool_yaw2_joint"} & commands.keys()
        if obsolete:
            raise ValueError(f"Old multi-segment wrist commands are no longer supported: {sorted(obsolete)}")
        return self.clamp([commands.get(name, 0) for name in self.joint_names[:4]] +
                          [commands.get("tool_pitch_joint", 0), commands.get("tool_yaw_joint", 0)])

    def forward(self, joints):
        return self.tree.forward(self.commands(joints))[self.tip_link] @ self.tip_offset

    def pose_and_jacobian(self, joints):
        """Tip pose plus how each of the six controls moves/rotates it."""
        poses = self.tree.forward(self.commands(joints))
        tip = poses[self.tip_link] @ self.tip_offset
        jacobian = np.zeros((6, 6))
        for joint, coefficient in zip(self.chain, self.chain_coefficients):
            if not np.any(coefficient):
                continue
            frame = poses[joint.parent] @ joint.origin
            axis = frame[:3, :3] @ joint.axis
            if joint.kind == "prismatic":
                contribution = np.r_[axis, np.zeros(3)]
            else:
                contribution = np.r_[np.cross(axis, tip[:3, 3]-frame[:3, 3]), axis]
            jacobian += np.outer(contribution, coefficient)
        return tip, jacobian

    @staticmethod
    def error(target, current):
        return np.r_[target[:3, 3]-current[:3, 3], rotation_vector(target[:3, :3] @ current[:3, :3].T)]

    def solve(self, target, initial, *, max_iterations=30, position_tolerance=2e-5,
              angle_tolerance=2e-4, lower=None, upper=None):
        """Bounded local inverse kinematics; returns failure rather than a fake success.

        Damped least squares avoids huge joint jumps near straight-wrist poses.
        A short backtracking check accepts only steps which reduce target error.
        Optional bounds restrict movement per update, not just total joint travel.
        """
        target = validate_pose(target)
        lo = self.lower if lower is None else np.maximum(self.lower, lower)
        hi = self.upper if upper is None else np.minimum(self.upper, upper)
        if np.any(lo > hi):
            raise ValueError("Empty joint bounds")
        q = np.clip(self.clamp(initial), lo, hi)
        weights = np.array((10., 10., 10., 1., 1., 1.))
        joint_scale = np.array((1., 1., 0.1, 1., 1., 1.))
        completed = 0
        for completed in range(max_iterations):
            current, jacobian = self.pose_and_jacobian(q)
            error = self.error(target, current)
            if np.linalg.norm(error[:3]) <= position_tolerance and np.linalg.norm(error[3:]) <= angle_tolerance:
                break
            weighted_error = weights*error
            jacobian = weights[:, None]*jacobian*joint_scale[None, :]
            step = joint_scale*(jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-6*np.eye(6), weighted_error))
            # A large request takes several short steps, never one enormous rotation.
            limits = np.array((0.15, 0.15, 0.015, 0.15, 0.15, 0.15))
            step /= max(1.0, float(np.max(np.abs(step)/limits)))
            old_cost = np.dot(weighted_error, weighted_error)
            accepted = False
            for factor in (1., 0.5, 0.25, 0.125, 0.0625):
                candidate = np.clip(q + factor*step, lo, hi)
                residual = weights*self.error(target, self.forward(candidate))
                if np.dot(residual, residual) < old_cost-1e-15:
                    q, accepted = candidate, True
                    break
            if not accepted:
                break
        residual = self.error(target, self.forward(q))
        position_error, angle_error = np.linalg.norm(residual[:3]), np.linalg.norm(residual[3:])
        return TipSolveResult(q, bool(position_error <= position_tolerance and angle_error <= angle_tolerance),
                              float(position_error), float(angle_error), completed+1)


class ScissorsTipController:
    """Engine-space pose requests, with speed limits and no queued unreachable goals."""
    def __init__(self, robot):
        self.robot = robot
        self.kinematics = ScissorsKinematics(robot.model)
        self.joints = self.kinematics.from_commands(robot.commands)
        self.jaw = robot.commands.get("tool_jaw_joint", 0.0)
        self.speed_limits = np.array((0.6, 0.6, 0.04, 0.8, 0.8, 0.8))
        self.target = self.pose.copy()
        self.last_result = None

    @property
    def pose(self):
        return engine_pose(self.kinematics.forward(self.joints), self.robot.scale, self.robot.base_pose)

    def update(self, target, dt, jaw=None):
        target = validate_pose(target)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Control timestep must be positive and finite")
        dt = min(dt, 0.05)  # A stalled window must not cause a giant catch-up step.
        if jaw is not None and not math.isfinite(jaw):
            raise ValueError("Jaw must be finite")
        source = np.linalg.inv(self.robot.base_pose) @ target
        source[:3, 3] /= self.robot.scale
        source = URDF_TO_ENGINE.T @ source @ URDF_TO_ENGINE
        self.last_result = self.kinematics.solve(source, self.joints, max_iterations=12,
            lower=self.joints-self.speed_limits*dt, upper=self.joints+self.speed_limits*dt)
        self.joints = self.last_result.joints
        if jaw is not None:
            self.jaw += float(np.clip(jaw-self.jaw, -dt, dt))
            self.jaw = float(np.clip(self.jaw, 0, 1))
        self.robot.set_joint_positions(self.kinematics.commands(self.joints, self.jaw))
        # Rebase incremental input on the achieved pose. Holding against a limit
        # must not accumulate an invisible distant target and delay reversal.
        self.target = self.pose.copy()
        return self.last_result
