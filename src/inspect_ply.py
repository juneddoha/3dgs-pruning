"""Inspect a PLY header without loading its vertex data."""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path


SCALAR_BYTES = {
    "char": 1, "int8": 1, "uchar": 1, "uint8": 1,
    "short": 2, "int16": 2, "ushort": 2, "uint16": 2,
    "int": 4, "int32": 4, "uint": 4, "uint32": 4,
    "float": 4, "float32": 4, "double": 8, "float64": 8,
}
FORMATS = {"ascii", "binary_little_endian", "binary_big_endian"}


@dataclass
class Element:
    name: str
    count: int
    header_line: int
    properties: dict  # Name -> (scalar type,) or ("list", count type, item type).


@dataclass
class Header:
    format: str
    elements: dict
    lines: list
    data_offset: int
    file_size: int


def read_header(path):
    lines = []
    elements = {}
    current = None
    with Path(path).open("rb") as source:
        while True:
            line = source.readline(65537)
            if not line:
                raise ValueError("unexpected EOF before end_header")
            if not line.endswith(b"\n") or source.tell() > 65536:
                raise ValueError("unterminated header line or header exceeds 64 KiB")
            words = line.decode("ascii").split()
            lines.append(line)

            if len(lines) == 1:
                if words != ["ply"]:
                    raise ValueError("missing PLY signature")
                continue
            if len(lines) == 2:
                if (len(words) != 3 or words[0] != "format"
                        or words[1] not in FORMATS or words[2] != "1.0"):
                    raise ValueError("invalid PLY format declaration")
                file_format = words[1]
                continue
            if words == ["end_header"]:
                break
            if words and words[0] in {"comment", "obj_info"}:
                continue
            if len(words) == 3 and words[0] == "element":
                _, name, count = words
                if name in elements or not count.isdecimal():
                    raise ValueError(f"invalid element declaration: {line!r}")
                current = Element(name, int(count), len(lines) - 1, {})
                elements[name] = current
                continue
            if words and words[0] == "property" and current is not None:
                spec = tuple(words[1:-1])
                name = words[-1]
                scalar = len(words) == 3 and spec[0] in SCALAR_BYTES
                listed = (len(words) == 5 and spec[0] == "list"
                          and spec[1] in SCALAR_BYTES
                          and spec[1] not in {"float", "float32", "double", "float64"}
                          and spec[2] in SCALAR_BYTES)
                if (scalar or listed) and name not in current.properties:
                    current.properties[name] = spec
                    continue
            raise ValueError(f"invalid PLY header line: {line!r}")

        data_offset = source.tell()
        file_size = os.fstat(source.fileno()).st_size

    if not elements or any(not element.properties for element in elements.values()):
        raise ValueError("expected elements with declared properties")
    if file_format != "ascii" and all(
        len(spec) == 1 for element in elements.values()
        for spec in element.properties.values()
    ):
        expected = data_offset + sum(
            element.count * sum(SCALAR_BYTES[spec[0]] for spec in element.properties.values())
            for element in elements.values()
        )
        if file_size != expected:
            raise ValueError(f"file size mismatch: expected {expected} bytes, found {file_size}")
    return Header(file_format, elements, lines, data_offset, file_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply", type=Path)
    args = parser.parse_args()
    try:
        header = read_header(args.ply)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.ply}: {error}\n")

    print(f"File: {args.ply}")
    print(f"Size: {header.file_size:,} bytes ({header.file_size / 2**20:.2f} MiB)")
    print(f"Format: {header.format} 1.0")
    print(f"Header size: {header.data_offset:,} bytes")
    for line in header.lines:
        if line.split()[:1] == [b"comment"]:
            print(line.decode("ascii").rstrip())
    for element in header.elements.values():
        print(f"Element {element.name}: {element.count:,} rows, {len(element.properties)} properties")
        for name, spec in element.properties.items():
            print(f"  {' '.join(spec)} {name}")
        if all(len(spec) == 1 for spec in element.properties.values()):
            width = sum(SCALAR_BYTES[spec[0]] for spec in element.properties.values())
            if header.format != "ascii":
                print(f"  Binary row width: {width} bytes")
    vertex = header.elements.get("vertex")
    properties = vertex.properties if vertex else {}
    groups = {
        "Opacity": ("opacity",),
        "Scale": tuple(f"scale_{axis}" for axis in range(3)),
        "Rotation": tuple(f"rot_{axis}" for axis in range(4)),
        "RGB": ("red", "green", "blue"),
        "SH DC": tuple(f"f_dc_{axis}" for axis in range(3)),
    }
    for label, names in groups.items():
        print(f"{label}: {', '.join(name for name in names if name in properties) or 'absent'}")
    print(f"SH rest: {sum(name.startswith('f_rest_') for name in properties)} properties")
    print(f"Non-vertex elements: {', '.join(name for name in header.elements if name != 'vertex') or 'none'}")


if __name__ == "__main__":
    main()
