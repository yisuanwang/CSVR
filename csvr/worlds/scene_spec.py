"""Lower a small, typed rigid-world representation to built-in MuJoCo geometry."""

from math import log, pi, sqrt
from numbers import Real
from xml.etree import ElementTree as ET
import re

import numpy as np


V1, V2 = "rtwm.typed-world.v1", "rtwm.typed-world.v2"
NAME = re.compile(r"[A-Za-z][A-Za-z_0-9]{0,30}\Z")
INTERACTION_KEYS = {
    "push": ("force", "torque"),
    "impulse": ("delta_velocity",),
    "drive": ("velocity", "max_force"),
    "rotate": ("angle", "max_torque"),
}
SHAPES = {"box", "cylinder", "ellipsoid"}
MODES = {"fixed", "free", "hinge"}
FRAME_COUNT, FPS, HZ = 169, 24, 240


def number(value, low, high):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)) or not low <= value <= high:
        raise ValueError(f"Expected a number in [{low}, {high}], got {value!r}")
    return float(value)


def vector(value, count, low=-30.0, high=30.0):
    if not isinstance(value, list) or len(value) != count:
        raise ValueError(f"Expected {count} components, got {value!r}")
    return tuple(number(item, low, high) for item in value)


def keys(data, expected, at):
    if not isinstance(data, dict) or set(data) != set(expected):
        raise ValueError(f"Expected {sorted(expected)} at {at}")


def listed(value, maximum, name):
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(f"{name} requires a list with up to {maximum} entries")
    return value


def fmt(*values):
    return " ".join(f"{float(value):.12g}" for value in values)


def unit(value):
    direction = np.asarray(value, dtype=float)
    length = np.linalg.norm(direction)
    if length < 1e-8:
        raise ValueError("Orientation requires a nonzero direction")
    return direction / length


def camera(world, settings):
    keys(settings, ("eye", "target", "fov"), "camera")
    eye = np.array(vector(settings["eye"], 3))
    forward = unit(np.array(vector(settings["target"], 3)) - eye)
    up = [0, 0, 1] if abs(forward[2]) < 0.9999 else [0, 1, 0]
    right = unit(np.cross(forward, up))
    vertical = np.cross(right, forward)
    ET.SubElement(
        world,
        "camera",
        name="wm_camera",
        pos=fmt(*eye),
        xyaxes=fmt(*right, *vertical),
        fovy=fmt(number(settings["fov"], 15, 100)),
    )


def solref(restitution):
    # Nominal mapping for the contact solver. Effective restitution is measured in simulation.
    ratio = 1.0 if restitution == 0 else -log(restitution) / sqrt(pi * pi + log(restitution) ** 2)
    return fmt(0.020, max(0.04, ratio))


def cylinder(w, d, h, allow_oriented):
    if abs(w - d) <= 1e-5:
        return fmt(w / 2, h / 2), {}, 2
    if allow_oriented and abs(d - h) <= 1e-5:
        return fmt(d / 2, w / 2), {"euler": "0 90 0"}, 0
    if allow_oriented and abs(w - h) <= 1e-5:
        return fmt(w / 2, d / 2), {"euler": "-90 0 0"}, 1
    raise ValueError("A cylinder requires two equal cross-section diameters")


def orientation_matrix(roll, pitch, yaw):
    a, b, c = np.deg2rad([roll, pitch, yaw])
    sa, sb, sc = np.sin([a, b, c])
    ca, cb, cc = np.cos([a, b, c])
    rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return rz @ ry @ rx


def projected_extent(half_size, direction, shape, axis):
    if shape == "box":
        return float(np.abs(direction) @ half_size)
    if shape == "ellipsoid":
        return float(np.linalg.norm(direction * half_size))
    along = abs(direction[axis])
    radius = half_size[(axis + 1) % 3]
    return half_size[axis] * along + radius * sqrt(max(0, 1 - along**2))


def build_body(world, source, supports, allow_oriented, pitched):
    base_keys = (
        "id",
        "shape",
        "mode",
        "size",
        "xy",
        "support",
        "gap",
        "yaw",
        "mass",
        "friction",
        "restitution",
        "rgb",
    )
    mode = source["mode"]
    orientation_keys = tuple(key for key in ("roll", "pitch") if pitched and key in source)
    object_keys = (*base_keys, *orientation_keys)
    keys(source, (*object_keys, "hinge") if mode == "hinge" else object_keys, "object")
    name, shape = source["id"], source["shape"]
    if not isinstance(name, str) or not NAME.fullmatch(name) or name in supports:
        raise ValueError(f"Object ID is invalid or repeated: {name!r}")
    if shape not in SHAPES or mode not in MODES:
        raise ValueError(f"Unsupported shape or mode for {name}")
    x, y = vector(source["xy"], 2)
    w, d, h = vector(source["size"], 3, 0.002, 12)
    if source["support"] not in supports:
        raise ValueError(f"Missing earlier support for {name}")
    yaw = number(source["yaw"], -360, 360)
    roll, pitch = (number(source.get(key, 0), -180, 180) for key in ("roll", "pitch"))
    rotation = orientation_matrix(roll, pitch, yaw)
    extent, orientation, axis = (
        cylinder(w, d, h, allow_oriented or pitched)
        if shape == "cylinder"
        else (fmt(w / 2, d / 2, h / 2), {}, None)
    )
    half_size = np.array([w, d, h]) / 2
    gap = number(source["gap"], 0, 10)
    surface_point, normal = supports[source["support"]]
    radius = projected_extent(half_size, rotation.T @ normal, shape, axis)
    z = surface_point[2] + (radius - normal[:2] @ (np.array([x, y]) - surface_point[:2])) / normal[2] + gap
    placement = {"xyaxes": fmt(*rotation[:, 0], *rotation[:, 1])} if pitched else {"euler": fmt(0, 0, yaw)}
    base = ET.SubElement(world, "body", name=name, pos=fmt(x, y, z), **placement)
    if mode == "free":
        ET.SubElement(base, "freejoint", name=name + "_joint")
    if mode == "hinge":
        hinge = source["hinge"]
        keys(hinge, ("axis", "pivot", "range"), f"{name}.hinge")
        lo, hi = vector(hinge["range"], 2, -360, 360)
        if not lo <= 0 <= hi or hi - lo < 0.1:
            raise ValueError(f"{name} hinge range must include its initial angle, zero")
        ET.SubElement(
            base,
            "joint",
            name=name + "_joint",
            type="hinge",
            axis=fmt(*unit(vector(hinge["axis"], 3, -1, 1))),
            pos=fmt(*vector(hinge["pivot"], 3)),
            range=fmt(lo, hi),
            damping=".002",
        )
    friction = number(source["friction"], 0, 3)
    restitution = number(source["restitution"], 0, 0.98)
    ET.SubElement(
        base,
        "geom",
        name=name + "_geom",
        type=shape,
        size=extent,
        mass=fmt(number(source["mass"], 0.00001, 200)),
        friction=fmt(friction, 0.004, 0.0001),
        solref=solref(restitution),
        rgba=fmt(*vector(source["rgb"], 3, 0, 1), 1),
        **orientation,
    )
    centre = np.array([x, y, z])
    if pitched and (shape == "box" or shape == "cylinder" and axis == 2) and rotation[2, 2] > 0.25:
        normal = rotation[:, 2]
        supports[name] = centre + normal * half_size[2], normal
    else:
        up = np.array([0.0, 0.0, 1.0])
        top = projected_extent(half_size, rotation.T @ up, shape, axis)
        supports[name] = centre + up * top, up
    return name, mode


def parse_command(item, modes, pitched):
    name, kind = item["body"], item["kind"]
    fields = INTERACTION_KEYS.get(kind)
    if fields is None:
        raise ValueError(f"Unknown control {kind!r}")
    if pitched and kind == "impulse" and "delta_angular_velocity" in item:
        fields = (*fields, "delta_angular_velocity")
    if pitched and kind == "drive" and "angular_velocity" in item:
        fields = (*fields, "angular_velocity", "max_torque")
    keys(item, ("body", "kind", "start", "end", *fields), "commands entry")
    if modes.get(name) != ("hinge" if kind == "rotate" else "free"):
        raise ValueError(f"{kind} cannot command body {name}")
    start, end = number(item["start"], 0, 7), number(item["end"], 0, 7)
    if end - start < 1 / HZ - 1e-8:
        raise ValueError(f"{name} control window must span a solver tick")
    result = dict(body=name, kind=kind, start=start, end=end)
    limits = dict(
        force=2000,
        torque=100,
        delta_velocity=10,
        velocity=10,
        delta_angular_velocity=150,
        angular_velocity=150,
    )
    for field in fields:
        limit = limits.get(field)
        if limit is not None:
            result[field] = vector(item[field], 3, -limit, limit)
        elif field == "angle":
            result[field] = number(item[field], -360, 360)
        else:
            result[field] = number(item[field], 0.001, 500)
    return result


def compile_spec(spec, allow_oriented=False, solver_hz=HZ):
    keys(spec, ("schema", "supported", "gravity", "camera", "objects", "commands"), "spec")
    if spec["schema"] not in (V1, V2) or spec["supported"] is not True:
        raise ValueError("Unsupported scene specification")
    pitched = spec["schema"] == V2
    gravity = number(spec["gravity"], 0.01, 32)
    root = ET.Element("mujoco", model="typed_world")
    ET.SubElement(root, "compiler", angle="degree", autolimits="true")
    ET.SubElement(
        root, "option", timestep=fmt(1 / solver_hz), gravity=fmt(0, 0, -gravity), integrator="implicitfast"
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="960", offheight="544")
    ET.SubElement(visual, "headlight", ambient=".34 .34 .34", diffuse=".6 .6 .6")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world,
        "geom",
        name="ground",
        type="plane",
        size="15 15 .10",
        rgba=".46 .44 .42 1",
        friction=".6 .004 .0001",
        solref=".02 1",
    )
    ET.SubElement(
        world, "light", pos="-1.5 -1.2 3.5", dir=".3 .3 -1", directional="true", diffuse=".6 .6 .6"
    )
    camera(world, spec["camera"])
    modes = {}
    supports = {"ground": (np.zeros(3), np.array([0.0, 0.0, 1.0]))}
    for item in listed(spec["objects"], 25, "objects"):
        name, mode = build_body(world, item, supports, allow_oriented, pitched)
        modes[name] = mode
    if not modes:
        raise ValueError("At least one scene object is required")
    commands = [parse_command(item, modes, pitched) for item in listed(spec["commands"], 12, "commands")]
    return ET.tostring(root, encoding="unicode"), commands, modes
