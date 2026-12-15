"""Execute frozen typed scenes and export frame-aligned guides and solver state."""

from argparse import ArgumentParser
from ctypes.util import find_library
from fractions import Fraction
from hashlib import sha256
from math import ceil
from pathlib import Path
import gzip
import json
import os


os.environ.setdefault("MUJOCO_GL", "osmesa" if find_library("OSMesa") else "egl")

import av
import mujoco as mj
import numpy as np
from PIL import Image

from .scene_spec import FPS, FRAME_COUNT, HZ, compile_spec


WIDTH, HEIGHT = 960, 544


def bounded(force, maximum):
    norm = np.linalg.norm(force)
    return force if norm <= maximum else force * (maximum / norm)


def bind_commands(model, commands, solver_hz):
    schedule = []
    for command in commands:
        name = command["body"]
        body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
        start, end = (ceil(command[t] * solver_hz - 1e-9) for t in ("start", "end"))
        assert body > 0 and start < end
        settings = dict(command, body_id=body, start_tick=start, end_tick=end)
        if command["kind"] == "rotate":
            joint = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name + "_joint")
            assert joint >= 0
            axis = model.jnt_axis[joint]
            r = model.jnt_pos[joint]
            delta = r - axis * np.dot(axis, r)
            inertia = np.sum(model.body_inertia[body] * axis**2) + model.body_mass[body] * np.dot(
                delta, delta
            )
            settings.update(
                qpos=int(model.jnt_qposadr[joint]),
                velocity_dof=int(model.jnt_dofadr[joint]),
                kp=float(inertia * 18**2),
                kd=float(inertia * 2 * 0.88 * 18),
            )
        schedule.append(settings)
    return schedule


def rotational_inertia(model, data, body, vector):
    axes = data.ximat[body].reshape(3, 3)
    return axes @ (model.body_inertia[body] * (axes.T @ vector))


def apply(model, data, schedule, step, velocity):
    data.xfrc_applied.fill(0)
    data.qfrc_applied.fill(0)
    applied = []
    for command in schedule:
        start, end = command["start_tick"], command["end_tick"]
        if not start <= step < end:
            continue
        kind, body = command["kind"], command["body_id"]
        if kind == "rotate":
            q, dof = command["qpos"], command["velocity_dof"]
            phase = (step - start + 1) / (end - start)
            target = np.deg2rad(command["angle"]) * (phase**2 * (3 - 2 * phase))
            torque = command["kp"] * (target - data.qpos[q]) - command["kd"] * data.qvel[dof]
            actual = float(np.clip(torque, -command["max_torque"], command["max_torque"]))
            data.qfrc_applied[dof] += actual
            applied.append((command["body"], kind, abs(actual)))
            continue
        if kind == "push":
            force, torque = (np.array(command[name]) for name in ("force", "torque"))
        elif kind == "impulse":
            duration = (end - start) * model.opt.timestep
            force = np.array(command["delta_velocity"]) * model.body_mass[body] / duration
            torque = (
                rotational_inertia(
                    model, data, body, np.array(command.get("delta_angular_velocity", [0, 0, 0]))
                )
                / duration
            )
        else:
            mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, body, velocity, 0)
            error = np.array(command["velocity"]) - velocity[3:]
            force = bounded(error * model.body_mass[body] / 0.12, command["max_force"])
            if "angular_velocity" in command:
                angular_error = np.array(command["angular_velocity"]) - velocity[:3]
                torque = bounded(
                    rotational_inertia(model, data, body, angular_error) / 0.12, command["max_torque"]
                )
            else:
                torque = np.zeros(3)
        data.xfrc_applied[body, :3] += force
        data.xfrc_applied[body, 3:] += torque
        applied.append((command["body"], kind, float(max(np.linalg.norm(force), np.linalg.norm(torque)))))
    return applied


def contacts(model, data, names):
    result = set()
    for contact in data.contact:
        body_a, body_b = (int(model.geom_bodyid[geom]) for geom in (contact.geom1, contact.geom2))
        result.add(tuple(sorted((names[body_a], names[body_b]))))
    return result


def visibility(renderer, model, data, names, modes):
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera="wm_camera")
    image = renderer.render()
    renderer.disable_segmentation_rendering()
    geoms = image[..., 0][image[..., 1] == mj.mjtObj.mjOBJ_GEOM]
    counts = np.bincount(model.geom_bodyid[geoms], minlength=model.nbody)
    return {
        name: int(n)
        for name, n in zip(names, counts, strict=True)
        if modes.get(name) not in (None, "fixed")
    }


def settle(model, state, names, solver_hz):
    """Resolve small support gaps before a requested stationary prelude."""
    initial = state.xpos.copy()
    orientation = state.xquat.copy()
    for _ in range(2 * solver_hz):
        mj.mj_step(model, state)
    mj.mj_forward(model, state)
    shift = np.linalg.norm(state.xpos - initial, axis=-1)
    angle = np.rad2deg(2 * np.arccos(np.abs(np.sum(state.xquat * orientation, axis=-1)).clip(0, 1)))
    speed = float(np.max(np.abs(state.qvel), initial=0))
    if max(shift) > 0.025 or max(angle) > 4 or speed > 0.002:
        raise ValueError("The inferred support does not provide a nearby resting state")
    state.qvel.fill(0)
    state.qacc_warmstart.fill(0)
    state.time = 0
    mj.mj_forward(model, state)
    return dict(
        solver_steps=2 * solver_hz,
        maximum_speed_before_reset=speed,
        settled_displacement_m=dict(zip(names, shift.tolist())),
        settled_rotation_deg=dict(zip(names, angle.tolist())),
    )


def collect(path, model, modes, commands, pre_settle=False, solver_hz=HZ):
    steps_per_frame = solver_hz // FPS
    state = mj.MjData(model)
    mj.mj_forward(model, state)
    schedule = bind_commands(model, commands, solver_hz)
    names = ["ground"] + [mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)]
    preroll = settle(model, state, names, solver_hz) if pre_settle else None
    initial_xyz, initial_rot = state.xpos.copy(), state.xquat.copy()
    first = min((item["start_tick"] for item in schedule), default=0)
    drift = np.zeros(model.nbody)
    rotation = np.zeros(model.nbody)
    first_contact, first_applied = {}, {}
    velocity = np.zeros(6)
    video = path / "guide.mp4"
    with (
        mj.Renderer(model, width=WIDTH, height=HEIGHT) as renderer,
        av.open(str(video), "w") as container,
        gzip.open(path / "states.jsonl.gz", "wt") as records,
    ):
        visible = visibility(renderer, model, state, names, modes)
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.options = {"crf": "17", "preset": "fast"}
        stream.codec_context.thread_count = 2
        for index in range(FRAME_COUNT):
            for tick in range(max(0, (index - 1) * steps_per_frame), index * steps_per_frame):
                for name, kind, strength in apply(model, state, schedule, tick, velocity):
                    if strength > 1e-8:
                        first_applied.setdefault((name, kind), tick)
                mj.mj_step(model, state)
                mj.mj_forward(model, state)
                for pair in contacts(model, state, names):
                    first_contact.setdefault(pair, tick + 1)
                if tick + 1 <= first:
                    drift = np.maximum(drift, np.linalg.norm(state.xpos - initial_xyz, axis=-1))
                    dots = np.abs(np.sum(state.xquat * initial_rot, axis=-1)).clip(0, 1)
                    rotation = np.maximum(rotation, np.rad2deg(2 * np.arccos(dots)))
            assert abs(state.time - index / FPS) < 1e-8 and np.isfinite(state.qpos).all()
            assert np.isfinite(state.qvel).all() and not np.any(state.warning.number)
            mj.mj_energyPos(model, state)
            mj.mj_energyVel(model, state)
            renderer.update_scene(state, camera="wm_camera")
            image = renderer.render()
            if index in (0, 48, 96, 144, FRAME_COUNT - 1):
                Image.fromarray(image).save(path / f"frame-{index:03}.png")
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            for packet in stream.encode(frame):
                container.mux(packet)
            records.write(
                json.dumps(
                    dict(
                        frame=index,
                        t=index / FPS,
                        bodies=names,
                        xyz=state.xpos.tolist(),
                        orientation=state.xquat.tolist(),
                        qpos=state.qpos.tolist(),
                        qvel=state.qvel.tolist(),
                        energy_j=state.energy.tolist(),
                        contacts=sorted(contacts(model, state, names)),
                    )
                )
                + "\n"
            )
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(video)) as container:
        ids = [frame.pts * frame.time_base for frame in container.decode(video=0)]
    assert ids == [Fraction(i, FPS) for i in range(FRAME_COUNT)]
    source = dict(
        native_frames=FRAME_COUNT,
        rate=FPS,
        solver_hz=solver_hz,
        width=WIDTH,
        height=HEIGHT,
        preroll=preroll,
        initial_dynamic_visible_pixels=visible,
        first_scheduled_step=first,
        earliest_nonzero_controls=[
            dict(body=name, kind=kind, step=t) for (name, kind), t in first_applied.items()
        ],
        maximum_translation_before_input_m=dict(zip(names, drift.tolist())),
        maximum_rotation_before_input_deg=dict(zip(names, rotation.tolist())),
        first_contacts=[dict(bodies=pair, step=t) for pair, t in sorted(first_contact.items())],
        video_sha256=sha256(video.read_bytes()).hexdigest(),
    )
    return source


def run(spec_path, path, *, allow_oriented=False, pre_settle=False, solver_hz=HZ):
    raw = spec_path.read_bytes()
    spec = json.loads(raw)
    path.mkdir(parents=True, exist_ok=False)
    receipt = dict(
        spec_sha256=sha256(raw).hexdigest(),
        native_frames=0,
        permit_oriented_cylinders=allow_oriented,
        request_preroll=pre_settle,
    )
    try:
        xml, commands, modes = compile_spec(spec, allow_oriented, solver_hz)
        model = mj.MjModel.from_xml_string(xml)
    except (ValueError, KeyError, TypeError) as error:
        receipt.update(status="spec_rejected", diagnostic=repr(error))
    else:
        (path / "world.xml").write_text(xml + "\n")
        (path / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        try:
            result = collect(path, model, modes, commands, pre_settle, solver_hz)
        except (ValueError, AssertionError, RuntimeError) as error:
            receipt.update(status="native_execution_failed", diagnostic=repr(error))
        else:
            receipt.update(status="native_execution_verified", **result)
    (path / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt["status"], flush=True)

    return receipt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--oriented-cylinders", action="store_true")
    parser.add_argument("--settle", action="store_true")
    parser.add_argument("--solver-hz", type=int, choices=(240, 480, 960, 1920), default=HZ)
    args = parser.parse_args()
    receipt = run(
        args.spec,
        args.output,
        allow_oriented=args.oriented_cylinders,
        pre_settle=args.settle,
        solver_hz=args.solver_hz,
    )
    return 0 if receipt["status"] == "native_execution_verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
