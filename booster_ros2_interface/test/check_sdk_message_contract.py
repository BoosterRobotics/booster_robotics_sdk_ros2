#!/usr/bin/env python3
"""Check PoseTarget against a companion C++ SDK checkout.

This checks the 25-field PoseTarget declaration, not other messages or DDS discovery.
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


def idl_fields(path, name):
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
        else:
            raise ValueError(f"Unsupported PoseTarget field type in {path}: {type_name}")
        fields.append((field_name, type_name, int(count) if count else None))
    return fields


def check_equal(name, actual, expected):
    if actual != expected:
        raise ValueError(f"{name} schema mismatch\nSDK:  {actual}\nROS2: {expected}")
    if len({field[0] for field in actual}) != len(actual):
        raise ValueError(f"{name} has duplicate fields")
    if len(actual) != 25 or actual[-1] != ("motion_mode", "uint8", None):
        raise ValueError(f"{name} must have 25 fields ending with uint8 motion_mode")
    print(f"PASS {name}: {len(actual)} fields, including order and array lengths")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-root", required=True, type=Path)
    args = parser.parse_args()
    msg_root = Path(__file__).resolve().parents[1] / "msg"
    idl_root = args.sdk_root / "src/idl"
    check_equal("PoseTarget", idl_fields(idl_root / "b1/PoseTarget.idl", "PoseTarget"),
                msg_fields(msg_root / "PoseTarget.msg"))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
