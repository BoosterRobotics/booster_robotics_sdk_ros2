#!/usr/bin/env python3
"""Check the group-control schemas against a companion C++ SDK checkout.

This checks the supported struct declarations, not general IDL or DDS discovery.
Usage: python3 check_sdk_message_contract.py --sdk-root /path/to/booster_robotics_sdk
"""

import argparse
from pathlib import Path
import re
import sys


IDL_PRIMITIVES = {
    "boolean": "bool",
    "double": "float64",
    "unsigned long long": "uint64",
    "uint8": "uint8",
    "uint32": "uint32",
    "int32": "int32",
    "string": "string",
}
STANDARD_FIELDS = {
    "builtin_interfaces/Time": [("sec", "int32", None), ("nanosec", "uint32", None)],
    "std_msgs/Header": [
        ("stamp", "builtin_interfaces/Time", None), ("frame_id", "string", None)
    ],
    "geometry_msgs/Pose": [
        ("position", "geometry_msgs/Point", None),
        ("orientation", "geometry_msgs/Quaternion", None),
    ],
    "geometry_msgs/Point": [(name, "float64", None) for name in ("x", "y", "z")],
    "geometry_msgs/Quaternion": [(name, "float64", None) for name in ("x", "y", "z", "w")],
}


def msg_fields(path):
    fields = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"(\w+(?:/\w+)?)(?:\[(\d+)\])?\s+(\w+)", line)
        if match is None:
            raise ValueError(f"Unsupported message declaration in {path}: {line}")
        type_name, count, name = match.groups()
        fields.append((name, type_name, int(count) if count else None))
    return fields


def idl_fields(path, namespace, name):
    text = path.read_text()
    text = re.sub(r'@\w+\s*\((?:"(?:\\.|[^"\\])*"|[^"\)])*\)', "", text, flags=re.S)
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
    match = re.search(r"\bstruct\s+" + re.escape(name) + r"\s*\{([^}]+)\}", text)
    if match is None:
        raise ValueError(f"Missing struct {name} in {path}")
    fields = []
    for declaration in match[1].split(";"):
        declaration = declaration.strip()
        if not declaration:
            continue
        field = re.fullmatch(r"([\w: ]+?)\s+(\w+)(?:\[(\d+)\])?", declaration)
        if field is None:
            raise ValueError(f"Unsupported IDL declaration in {path}: {declaration}")
        type_name, field_name, count = field.groups()
        type_name = " ".join(type_name.split())
        if type_name in IDL_PRIMITIVES:
            type_name = IDL_PRIMITIVES[type_name]
        elif "::msg::" in type_name:
            type_name = type_name.replace("::msg::", "/")
        else:
            type_name = f"{namespace}/{type_name}"
        fields.append((field_name, type_name, int(count) if count else None))
    return fields


def check_equal(name, actual, expected):
    if actual != expected:
        raise ValueError(f"{name} schema mismatch\nSDK:  {actual}\nROS2: {expected}")
    if len({field[0] for field in actual}) != len(actual):
        raise ValueError(f"{name} has duplicate fields")
    print(f"PASS {name}: {len(actual)} fields, including order and array lengths")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-root", required=True, type=Path)
    args = parser.parse_args()
    msg_root = Path(__file__).resolve().parents[1] / "msg"
    idl_root = args.sdk_root / "src/idl"
    for name in ("PoseTarget", "GlobalPoseWithState"):
        check_equal(name, idl_fields(idl_root / f"b1/{name}.idl", "booster_interface", name),
                    msg_fields(msg_root / f"{name}.msg"))
    for qualified_name, expected in STANDARD_FIELDS.items():
        namespace, name = qualified_name.split("/")
        check_equal(qualified_name,
                    idl_fields(idl_root / f"{qualified_name}.idl", namespace, name), expected)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
