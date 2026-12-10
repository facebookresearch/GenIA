# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Binary PLY files of one ``vertex`` element of scalar properties: what GenIA writes for
Gaussians (``io_utils.save_gaussian_ply``) and point clouds, and reads back. A numpy
structured array is the vertex data, one field per property, as ``plyfile``'s
``PlyData([PlyElement.describe(data, "vertex")]).write(path)`` writes it and
``PlyData.read(path)["vertex"].data`` reads it.
"""
import numpy as np

#: PLY scalar type names and their numpy types (both spellings the format allows).
_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4",
              "uint": "u4", "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1",
              "int16": "i2", "uint16": "u2", "int32": "i4", "uint32": "u4", "float32": "f4",
              "float64": "f8"}
_NUMPY_TO_PLY = {"i1": "char", "u1": "uchar", "i2": "short", "u2": "ushort", "i4": "int",
                 "u4": "uint", "f4": "float", "f8": "double"}


def write_vertex_ply(path, data: np.ndarray) -> None:
    """Write ``data`` (a structured array of scalar fields) as a binary little-endian PLY."""
    fields = [(name, data.dtype[name]) for name in data.dtype.names]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(data)}"]
    header += [f"property {_NUMPY_TO_PLY[f'{t.kind}{t.itemsize}']} {name}" for name, t in fields]
    little = np.dtype([(name, t.newbyteorder("<")) for name, t in fields])
    with open(path, "wb") as f:
        f.write(("\n".join(header + ["end_header"]) + "\n").encode("ascii"))
        f.write(np.ascontiguousarray(data, dtype=little).tobytes())


def read_vertex_ply(path) -> np.ndarray:
    """The ``vertex`` element of a binary PLY whose elements hold scalar properties only, as a
    structured array (the file's byte order, read as is)."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file")
        order, elements = None, []   # elements: [name, count, [(property, numpy type)]]
        while (line := f.readline().decode("ascii").split()) != ["end_header"]:
            if not line:
                raise ValueError(f"{path}: the header does not end")
            if line[0] == "format":
                order = {"binary_little_endian": "<", "binary_big_endian": ">"}.get(line[1])
                if order is None:
                    raise ValueError(f"{path}: {line[1]} PLY is not supported, only binary")
            elif line[0] == "element":
                elements.append([line[1], int(line[2]), []])
            elif line[0] == "property":
                if line[1] == "list":
                    raise ValueError(f"{path}: list properties are not supported")
                elements[-1][2].append((line[2], order + _PLY_TYPES[line[1]]))
        for name, count, props in elements:
            dtype = np.dtype(props)
            data = np.frombuffer(f.read(count * dtype.itemsize), dtype=dtype, count=count)
            if name == "vertex":
                return data
    raise ValueError(f"{path}: no vertex element")
