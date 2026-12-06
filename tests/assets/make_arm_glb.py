#!/usr/bin/env python3
"""Generates arm.glb: a minimal skinned + animated glTF 2.0 binary for the
vulcanGE importer test. The asset is the same 2-bone arm as anim_tests.cpp
builds procedurally (9 rings x 8 verts cylinder, elbow at y=1, 90-degree
flex clip, a half-duration flex_fast clip, and an unnamed static clip) so
multi-clip import and selection can be asserted against known values.
Y-up, meters (engine convention, Plan §13.6)."""
import json
import math
import struct
import sys


def build_glb(path: str) -> None:
    rings, rv, radius = 9, 8, 0.15
    positions, normals, uvs, joints, weights = [], [], [], [], []
    for r in range(rings):
        y = r * 0.25
        w1 = min(max((y - 0.9) / 0.2, 0.0), 1.0)
        w0 = 1.0 - w1
        for s in range(rv):
            th = 2.0 * math.pi * s / rv
            cx, sz = math.cos(th), math.sin(th)
            positions += [radius * cx, y, radius * sz]
            normals += [cx, 0.0, sz]
            uvs += [s / rv, y * 0.5]
            joints += [0, 1, 0, 0]
            weights += [w0, w1, 0.0, 0.0]

    indices = []
    for r in range(rings - 1):
        for s in range(rv):
            a = r * rv + s
            b = r * rv + (s + 1) % rv
            c, d = a + rv, b + rv
            indices += [a, c, b, b, c, d]

    # A rigid marker triangle parented to the elbow. It deliberately has no
    # JOINTS_0/WEIGHTS_0: the importer must bake this node transform and bind
    # every vertex to the elbow. Scale verifies normal/position handling.
    rigid_positions = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    rigid_normals = [0.0, 0.0, 1.0] * 3
    rigid_uvs = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    rigid_indices = [0, 1, 2]

    # Column-major mat4s: identity, translate(0, -1, 0).
    ibms = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
            1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1]
    anim_times = [0.0, 1.0]
    anim_quats = [0.0, 0.0, 0.0, 1.0,  # identity
                  0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]  # 90 deg about z
    fast_times = [0.0, 0.5]
    static_quats = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

    blobs = [
        struct.pack(f"{len(positions)}f", *positions),
        struct.pack(f"{len(normals)}f", *normals),
        struct.pack(f"{len(uvs)}f", *uvs),
        struct.pack(f"{len(joints)}B", *joints),
        struct.pack(f"{len(weights)}f", *weights),
        struct.pack(f"{len(indices)}H", *indices),
        struct.pack(f"{len(ibms)}f", *ibms),
        struct.pack(f"{len(anim_times)}f", *anim_times),
        struct.pack(f"{len(anim_quats)}f", *anim_quats),
        struct.pack(f"{len(fast_times)}f", *fast_times),
        struct.pack(f"{len(static_quats)}f", *static_quats),
        struct.pack(f"{len(rigid_positions)}f", *rigid_positions),
        struct.pack(f"{len(rigid_normals)}f", *rigid_normals),
        struct.pack(f"{len(rigid_uvs)}f", *rigid_uvs),
        struct.pack(f"{len(rigid_indices)}H", *rigid_indices),
    ]

    bin_blob = b""
    buffer_views = []
    for blob in blobs:
        pad = (4 - len(bin_blob) % 4) % 4
        bin_blob += b"\0" * pad
        buffer_views.append({"buffer": 0, "byteOffset": len(bin_blob),
                             "byteLength": len(blob)})
        bin_blob += blob
    bin_blob += b"\0" * ((4 - len(bin_blob) % 4) % 4)

    n_vert = rings * rv
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": n_vert, "type": "VEC3",
         "min": [-radius, 0.0, -radius], "max": [radius, 2.0, radius]},
        {"bufferView": 1, "componentType": 5126, "count": n_vert, "type": "VEC3"},
        {"bufferView": 2, "componentType": 5126, "count": n_vert, "type": "VEC2"},
        {"bufferView": 3, "componentType": 5121, "count": n_vert, "type": "VEC4"},
        {"bufferView": 4, "componentType": 5126, "count": n_vert, "type": "VEC4"},
        {"bufferView": 5, "componentType": 5123, "count": len(indices), "type": "SCALAR"},
        {"bufferView": 6, "componentType": 5126, "count": 2, "type": "MAT4"},
        {"bufferView": 7, "componentType": 5126, "count": 2, "type": "SCALAR",
         "min": [0.0], "max": [1.0]},
        {"bufferView": 8, "componentType": 5126, "count": 2, "type": "VEC4"},
        {"bufferView": 9, "componentType": 5126, "count": 2, "type": "SCALAR",
         "min": [0.0], "max": [0.5]},
        {"bufferView": 10, "componentType": 5126, "count": 2, "type": "VEC4"},
        {"bufferView": 11, "componentType": 5126, "count": 3, "type": "VEC3",
         "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
        {"bufferView": 12, "componentType": 5126, "count": 3, "type": "VEC3"},
        {"bufferView": 13, "componentType": 5126, "count": 3, "type": "VEC2"},
        {"bufferView": 14, "componentType": 5123, "count": 3, "type": "SCALAR"},
    ]

    doc = {
        "asset": {"version": "2.0", "generator": "vge-test"},
        "scene": 0,
        "scenes": [{"nodes": [0, 2]}],
        "nodes": [
            {"name": "root", "translation": [0, 0, 0], "rotation": [0, 0, 0, 1],
             "children": [1]},
            {"name": "elbow", "translation": [0, 1, 0], "rotation": [0, 0, 0, 1],
             "children": [3]},
            {"name": "arm", "mesh": 0, "skin": 0},
            {"name": "elbow_marker", "mesh": 1, "translation": [0.25, 0.5, 0.0],
             "scale": [2.0, 2.0, 2.0]},
        ],
        "meshes": [
            {"primitives": [{"attributes": {
                "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2,
                "JOINTS_0": 3, "WEIGHTS_0": 4}, "indices": 5, "mode": 4}]},
            {"primitives": [{"attributes": {
                "POSITION": 11, "NORMAL": 12, "TEXCOORD_0": 13},
                "indices": 14, "mode": 4}]},
        ],
        "skins": [{"joints": [0, 1], "inverseBindMatrices": 6, "skeleton": 0}],
        "animations": [
            {"name": "flex",
             "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}],
             "samplers": [{"input": 7, "output": 8, "interpolation": "LINEAR"}]},
            {"name": "flex_fast",
             "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}],
             "samplers": [{"input": 9, "output": 8, "interpolation": "LINEAR"}]},
            {"channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}],
             "samplers": [{"input": 7, "output": 10, "interpolation": "LINEAR"}]},
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_blob = json.dumps(doc, separators=(",", ":")).encode()
    json_blob += b" " * ((4 - len(json_blob) % 4) % 4)

    total = 12 + 8 + len(json_blob) + 8 + len(bin_blob)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(json_blob), 0x4E4F534A))
        f.write(json_blob)
        f.write(struct.pack("<II", len(bin_blob), 0x004E4942))
        f.write(bin_blob)
    print(f"wrote {path}: {total} bytes, {n_vert + 3} verts, "
          f"{len(indices) + len(rigid_indices)} indices")


if __name__ == "__main__":
    build_glb(sys.argv[1])
