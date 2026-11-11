"""Expand the scissors Xacro without requiring ROS or modifying upstream files.

Conversion-only dependency: pip install xacro==2.1.1
The generated URDF retains package:// mesh paths, resolved by our loader.
"""
from pathlib import Path
import argparse
import tempfile
import xml.etree.ElementTree as ET


def convert(source: Path, package: Path, output: Path) -> None:
    try:
        import xacro
    except ImportError as exc:
        raise SystemExit("Conversion requires xacro: python -m pip install xacro==2.1.1") from exc
    package = package.resolve()
    if not (package / "urdf/include/classic/psm.macro.xacro").is_file():
        raise ValueError(f"Missing dvrk_description clone: {package}")
    with tempfile.TemporaryDirectory(prefix="cressim-scissors-xacro-") as directory:
        staging = Path(directory)
        # Resolve this package's ROS lookup in temporary copies, leaving the clone intact.
        for path in (package / "urdf").rglob("*.xacro"):
            destination = staging / path.relative_to(package)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(path.read_text().replace("$(find dvrk_description)", str(staging)))
        entry = staging / "psm_scissors.urdf.xacro"
        entry.write_text(source.read_text().replace("$(find dvrk_description)", str(staging)))
        document = xacro.process_file(str(entry))
        root = ET.fromstring(document.toxml())
    for mesh in root.iter("mesh"):
        name = mesh.attrib["filename"]
        prefix = "package://dvrk_description/"
        if not name.startswith(prefix) or not (package / name[len(prefix):]).is_file():
            raise ValueError(f"Unresolved mesh: {name}")
    ET.indent(root, space="  ")
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
    print(f"Generated {output}: {len(root.findall('link'))} links, {len(root.findall('joint'))} joints")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=repo / "extern/dvrk_description")
    parser.add_argument("--source", type=Path, default=repo / "assets/models/psm_scissors/psm_scissors.urdf.xacro")
    parser.add_argument("--output", type=Path, default=repo / "assets/models/psm_scissors/psm_scissors.urdf")
    args = parser.parse_args()
    convert(args.source, args.package, args.output)
