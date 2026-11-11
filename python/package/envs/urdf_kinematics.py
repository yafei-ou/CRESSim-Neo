"""Small URDF joint-tree reader, independent of the engine and ROS.

Transforms and commands use URDF coordinates, metres and radians. This evaluates
positions from joint values; it does not simulate motors or solve inverse kinematics.
"""
from dataclasses import dataclass
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import numpy as np


# URDF X forward/Y left/Z up -> engine Y up, left-handed rendering.
URDF_TO_ENGINE = np.array(((1., 0., 0., 0.), (0., 0., 1., 0.),
                           (0., 1., 0., 0.), (0., 0., 0., 1.)))


def engine_pose(source_pose: np.ndarray, scale: float, base_pose: np.ndarray) -> np.ndarray:
    pose = URDF_TO_ENGINE @ source_pose @ URDF_TO_ENGINE.T
    pose[:3, 3] *= scale
    return base_pose @ pose


def vector(text: str, count: int = 3) -> np.ndarray:
    result = np.array([float(value) for value in text.split()])
    if result.shape != (count,) or not np.all(np.isfinite(result)):
        raise ValueError(f"Expected {count} finite values: {text}")
    return result


def origin_matrix(node: ET.Element | None) -> np.ndarray:
    result = np.eye(4)
    if node is None:
        return result
    roll, pitch, yaw = vector(node.get("rpy", "0 0 0"))
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    result[:3, :3] = (
        (cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr),
        (sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr),
        (-sp, cp*sr, cp*cr),
    )
    result[:3, 3] = vector(node.get("xyz", "0 0 0"))
    return result


@dataclass
class UrdfJoint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    mimic: tuple[str, float, float] | None

    def motion(self, value: float) -> np.ndarray:
        result = np.eye(4)
        if self.kind == "prismatic":
            result[:3, 3] = value * self.axis
        elif self.kind in ("revolute", "continuous"):
            x, y, z = self.axis
            skew = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
            result[:3, :3] += math.sin(value)*skew + (1-math.cos(value))*(skew @ skew)
        return result


class UrdfKinematicTree:
    def __init__(self, path: Path, packages: dict[str, Path] | None = None):
        self.path = Path(path).resolve()
        self.packages = {name: Path(root).resolve() for name, root in (packages or {}).items()}
        root = ET.parse(self.path).getroot()
        self.links = {link.attrib["name"]: link for link in root.findall("link")}
        if not self.links or len(self.links) != len(root.findall("link")):
            raise ValueError("URDF must have uniquely named links")
        self.materials = {}
        for material in root.findall("material"):
            color = material.find("color")
            if color is not None:
                self.materials[material.attrib["name"]] = vector(color.attrib["rgba"], 4)
        self.joints: dict[str, UrdfJoint] = {}
        children = set()
        for element in root.findall("joint"):
            name, kind = element.attrib["name"], element.attrib["type"]
            if kind not in ("fixed", "revolute", "continuous", "prismatic"):
                raise ValueError(f"Unsupported joint type {kind}: {name}")
            parent = element.find("parent").attrib["link"]
            child = element.find("child").attrib["link"]
            if name in self.joints or child in children or parent not in self.links or child not in self.links:
                raise ValueError(f"Invalid or duplicate joint connection: {name}")
            children.add(child)
            axis_node = element.find("axis")
            axis = vector(axis_node.get("xyz", "1 0 0") if axis_node is not None else "1 0 0")
            length = np.linalg.norm(axis)
            if length <= 1e-12:
                raise ValueError(f"Zero joint axis: {name}")
            limit = element.find("limit")
            lower, upper = -math.inf, math.inf
            if kind in ("revolute", "prismatic"):
                if limit is None:
                    raise ValueError(f"Missing joint limits: {name}")
                lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
                if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
                    raise ValueError(f"Invalid joint limits: {name}")
            mimic_node = element.find("mimic")
            mimic = None
            if mimic_node is not None:
                mimic = (mimic_node.attrib["joint"], float(mimic_node.get("multiplier", "1")),
                         float(mimic_node.get("offset", "0")))
                if not all(math.isfinite(value) for value in mimic[1:]):
                    raise ValueError(f"Invalid mimic rule: {name}")
            self.joints[name] = UrdfJoint(name, kind, parent, child, origin_matrix(element.find("origin")),
                                          axis/length, lower, upper, mimic)
        roots = self.links.keys() - children
        if len(roots) != 1:
            raise ValueError("URDF must be one connected tree with one root")
        self.root = next(iter(roots))
        known, pending, self.ordered_joints = {self.root}, list(self.joints.values()), []
        while pending:
            ready = [joint for joint in pending if joint.parent in known]
            if not ready:
                raise ValueError("URDF contains a disconnected or cyclic joint tree")
            for joint in ready:
                known.add(joint.child)
                self.ordered_joints.append(joint)
                pending.remove(joint)
        self.command_names = tuple(j.name for j in self.ordered_joints if j.kind != "fixed" and j.mimic is None)
        self.resolve_positions({})  # Validate mimic references and cycles immediately.

    def resolve_mesh(self, filename: str) -> Path:
        if filename.startswith("package://"):
            package, relative = filename[len("package://"):].split("/", 1)
            if package not in self.packages:
                raise ValueError(f"No directory supplied for URDF package {package!r}")
            root = self.packages[package]
            path = (root / relative).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Mesh escapes its package: {filename}")
        elif "://" in filename:
            raise ValueError(f"Unsupported mesh URI: {filename}")
        else:
            path = (self.path.parent / filename).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"URDF mesh not found: {path}")
        return path

    def resolve_positions(self, commands: dict[str, float]) -> dict[str, float]:
        unknown = commands.keys() - set(self.command_names)
        if unknown:
            raise ValueError(f"Not independently controllable joints: {sorted(unknown)}")
        values, visiting = {}, set()

        def resolve(name):
            if name in values:
                return values[name]
            if name in visiting or name not in self.joints:
                raise ValueError(f"Cyclic or missing mimic source: {name}")
            visiting.add(name)
            joint = self.joints[name]
            if joint.mimic is not None:
                source, multiplier, offset = joint.mimic
                value = resolve(source)*multiplier + offset
                # Do not silently break the mechanical relationship by clamping a follower.
                if value < joint.lower-1e-9 or value > joint.upper+1e-9:
                    raise ValueError(f"Mimic value outside limits: {name}")
            else:
                value = float(commands.get(name, 0.0))
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite joint command: {name}")
                value = min(max(value, joint.lower), joint.upper)
            values[name] = value
            visiting.remove(name)
            return value

        for name in self.joints:
            resolve(name)
        return values

    def forward(self, commands: dict[str, float] | None = None) -> dict[str, np.ndarray]:
        """Return every link pose, including the tool tip and meshless mount links."""
        values = self.resolve_positions(commands or {})
        poses = {self.root: np.eye(4)}
        for joint in self.ordered_joints:
            poses[joint.child] = poses[joint.parent] @ joint.origin @ joint.motion(values[joint.name])
        return poses
