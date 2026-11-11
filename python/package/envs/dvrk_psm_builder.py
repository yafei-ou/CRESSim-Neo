"""Kinematic Classic PSM/scissors adapter; leaves the legacy dynamic PSM intact.

No colliders or cutting are authored yet. All joint commands are in the source
URDF's metres/radians, independent of the display scale. The hybrid uses the Large
Needle Driver's compact pitch/yaw wrist with the original scissor blades.
"""
from pathlib import Path
import math

import numpy as np
import cressim_neo as neo

from .urdf_kinematics import UrdfKinematicTree, origin_matrix, vector, URDF_TO_ENGINE, engine_pose
from .psm_builder import (
    _PSM_ASSET_BASIS, _load_visual_mesh_desc, _matrix_to_quaternion,
    _srgb_rgba_to_linear,
)


class DvrkPsmScissors:
    """A commanded joint tree, not a motor/force simulation or Cartesian controller."""

    def __init__(self, world, resources, repo_root: Path, *, env_index=0,
                 scale=1.0, base_pose=None, urdf_path=None, package_root=None):
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Robot scale must be positive and finite")
        self.world, self.scale = world, float(scale)
        self.base_pose = np.eye(4) if base_pose is None else np.array(base_pose, dtype=float, copy=True)
        if (self.base_pose.shape != (4, 4) or not np.all(np.isfinite(self.base_pose))
                or not np.allclose(self.base_pose[3], (0, 0, 0, 1))
                or not np.allclose(self.base_pose[:3, :3].T @ self.base_pose[:3, :3], np.eye(3))
                or not np.isclose(np.linalg.det(self.base_pose[:3, :3]), 1)):
            raise ValueError("base_pose must be a rigid 4x4 engine-space transform; use scale for size")
        repo_root = Path(repo_root)
        path = Path(urdf_path) if urdf_path is not None else repo_root / "assets/models/psm_scissors/psm_scissors.urdf"
        package = Path(package_root) if package_root is not None else repo_root / "extern/dvrk_description"
        self.model = UrdfKinematicTree(path, {"dvrk_description": package})
        required = {"tool_gripper1_link", "tool_gripper2_link", "tool_ee_link"}
        if not required.issubset(self.model.links):
            raise ValueError("Expected the unprefixed Classic PSM scissors model")
        self.commands = {name: 0.0 for name in self.model.command_names}
        self.link_entities = {}
        self.visual_entities = []
        self._visual_links = []
        self._poses = {}
        material_cache = {}
        mesh_cache = {}
        # Validate all mesh paths before authoring any entities.
        for link in self.model.links.values():
            for visual in link.findall("visual"):
                mesh = visual.find("geometry/mesh")
                if mesh is None:
                    raise ValueError("This adapter currently accepts mesh visuals only")
                self.model.resolve_mesh(mesh.attrib["filename"])
        for name, link in self.model.links.items():
            self.link_entities[name] = world.create_entity(env_index)
            for index, visual in enumerate(link.findall("visual")):
                entity = world.create_entity(env_index)
                self.visual_entities.append(entity)
                self._visual_links.append((entity, name))
                mesh = visual.find("geometry/mesh")
                path = self.model.resolve_mesh(mesh.attrib["filename"])
                mesh_scale = vector(mesh.get("scale", "1 1 1"))*self.scale
                if np.any(mesh_scale <= 0):
                    raise ValueError(f"Expected positive mesh scale: {path}")
                # The existing STL/OBJ reader already reflects Z. Cancel that reflection
                # before applying this model's URDF-to-engine coordinate conversion.
                transform = URDF_TO_ENGINE @ origin_matrix(visual.find("origin")) @ _PSM_ASSET_BASIS
                transform[:3, 3] *= self.scale
                key = (path, tuple(transform.ravel()), tuple(mesh_scale))
                if key not in mesh_cache:
                    desc, _ = _load_visual_mesh_desc(path, transform, list(mesh_scale), f"Dvrk.{name}.{index}")
                    mesh_cache[key] = resources.register_mesh(desc)
                material = visual.find("material")
                rgba = (0.6, 0.6, 0.6, 1.0)
                if material is not None:
                    color = material.find("color")
                    rgba = (vector(color.attrib["rgba"], 4) if color is not None
                            else self.model.materials.get(material.get("name"), rgba))
                rgba = tuple(rgba)
                if rgba not in material_cache:
                    desc = neo.MaterialResourceDesc()
                    desc.debug_name = f"Dvrk.Material.{len(material_cache)}"
                    linear = _srgb_rgba_to_linear(rgba)
                    desc.base_color = neo.Float3(*linear[:3])
                    desc.opacity = float(linear[3])
                    desc.roughness = 0.35
                    material_cache[rgba] = resources.register_material(desc)
                renderer = neo.MeshRendererComponent()
                renderer.mesh = mesh_cache[key]
                renderer.material = material_cache[rgba]
                world.set_mesh_renderer(entity, renderer)
        # Meshless link entities retain mounting and tip frames for future controllers.
        # These are posed directly; no redundant rigid-joint solving is needed for a preview.
        self.set_joint_positions({})

    def set_joint_positions(self, commands: dict[str, float]) -> None:
        """Update named independent joints; retain unspecified joints, enforce limits."""
        requested = {**self.commands, **commands}
        values = self.model.resolve_positions(requested)
        poses = self.model.forward({name: values[name] for name in self.model.command_names})
        self.commands = {name: values[name] for name in self.model.command_names}
        self._poses = {name: engine_pose(pose, self.scale, self.base_pose) for name, pose in poses.items()}
        entities = [(entity, name) for name, entity in self.link_entities.items()]
        for entity, name in entities + self._visual_links:
            pose = self._poses[name]
            transform = neo.TransformComponent()
            transform.world_transform.position = neo.Float3(*map(float, pose[:3, 3]))
            transform.world_transform.rotation = _matrix_to_quaternion(pose)
            self.world.set_transform(entity, transform)

    def link_pose(self, name: str) -> np.ndarray:
        """Current engine-space transform; caller receives a copy."""
        return self._poses[name].copy()

    @property
    def tip_pose(self) -> np.ndarray:
        return self.link_pose("tool_ee_link")
