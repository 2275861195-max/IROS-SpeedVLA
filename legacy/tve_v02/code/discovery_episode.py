"""Per-episode records for the preregistered execution-dynamics batch."""

import gzip
import hashlib
import json
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from discovery_telemetry import DiscoveryTelemetry, state_hash


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(item) for item in value]
    return value


def observation_hash(image, wrist, state):
    digest = hashlib.sha256()
    for value in (image, wrist, state):
        data = np.ascontiguousarray(value)
        digest.update(data.dtype.str.encode())
        digest.update(np.asarray(data.shape, dtype=np.int64).tobytes())
        digest.update(data.tobytes())
    return digest.hexdigest()


class DiscoveryEpisode:
    def __init__(self, env, directory, metadata, record_video):
        self.env = env
        self.directory = Path(directory)
        if self.directory.exists():
            raise FileExistsError(self.directory)
        self.directory.mkdir(parents=True)
        self.metadata = metadata
        self.telemetry = DiscoveryTelemetry(env)
        self.queries = []
        self.steps = []
        self.record_video = record_video
        self.writers = {}
        self.core = env.env
        self.object_names = sorted(self.core.obj_body_id)
        self.object_ids = [self.core.obj_body_id[name] for name in self.object_names]
        self.body_names = [env.sim.model.body_id2name(index) for index in self.object_ids]
        self.predicates = self.core.parsed_problem["goal_state"]
        xml = env.sim.model.get_xml()
        (self.directory / "model.xml").write_text(xml)
        mapping = {
            "model_sha256": hashlib.sha256(xml.encode()).hexdigest(),
            "geom_names": [env.sim.model.geom_id2name(i) for i in range(env.sim.model.ngeom)],
            "geom_bodyid": np.asarray(env.sim.model.geom_bodyid).tolist(),
            "body_names": [env.sim.model.body_id2name(i) for i in range(env.sim.model.nbody)],
            "gripper_important_geoms": self.env.robots[0].gripper.important_geoms,
            "object_body_ids": self.core.obj_body_id,
            "expected_substeps": self.telemetry.expected_substeps,
        }
        (self.directory / "model_mapping.json").write_text(json.dumps(serializable(mapping), indent=2))

    def state(self, obs):
        data = self.env.sim.data
        robot = self.env.robots[0]
        return {
            "eef_position": np.asarray(obs["robot0_eef_pos"]).copy(),
            "eef_quaternion": np.asarray(obs["robot0_eef_quat"]).copy(),
            "eef_linear_velocity": np.asarray(data.get_site_xvelp(robot.gripper.important_sites["grip_site"])).copy(),
            "eef_angular_velocity": np.asarray(data.get_site_xvelr(robot.gripper.important_sites["grip_site"])).copy(),
            "gripper_qpos": np.asarray(obs["robot0_gripper_qpos"]).copy(),
            "gripper_qvel": np.asarray(data.qvel[robot._ref_gripper_joint_vel_indexes]).copy(),
            "object_position": np.asarray(data.body_xpos[self.object_ids]).copy(),
            "object_quaternion": np.asarray(data.body_xquat[self.object_ids]).copy(),
            "object_linear_velocity": np.asarray(
                [data.get_body_xvelp(name) for name in self.body_names]
            ),
            "object_angular_velocity": np.asarray(
                [data.get_body_xvelr(name) for name in self.body_names]
            ),
            "predicates": None,
            "predicate_recording": "offline_only_no_extra_environment_calls",
            "qpos": np.asarray(data.qpos).copy(),
            "qvel": np.asarray(data.qvel).copy(),
            "state_hash": state_hash(self.env),
            "env_timestep": int(self.core.timestep),
            "sim_time": float(data.time),
        }

    def query(self, raw, execute, previous_raw, result, image, wrist, state, query_ordinal, active_step, condition,
              speed=None):
        if speed is None:
            speed = 1.0 if condition == "rt1p0" else 3.0
        source_boundaries = np.arange(len(execute) + 1) * float(speed)
        # Gripper source index of each executed step, as in runtime_retime (right-endpoint ZOH).
        gripper_index = [min(max(int(np.floor(np.nextafter(b, -np.inf))), 0), 9) for b in source_boundaries[1:]]
        self.queries.append({
            "query_ordinal": query_ordinal,
            "active_step": active_step,
            "physical_step": active_step + 10,
            "condition": condition,
            "raw_chunk": raw.copy(),
            "previous_raw_chunk": None if previous_raw is None else previous_raw.copy(),
            "retimed_chunk": execute.copy(),
            "speed": float(speed),
            "source_boundaries": source_boundaries,
            "source_gripper_index": gripper_index,
            "audit_key": result.get("audit_key"),
            "audit_seed": result.get("audit_seed"),
            "audit_query_id": result.get("audit_query_id"),
            "observation_hash": observation_hash(image, wrist, state),
            "state_hash": state_hash(self.env),
        })

    def step(self, obs, action, physical_step, active_step, query_ordinal, local_index):
        before = self.state(obs)
        # Send exactly what the uninstrumented path sends: ndarray.tolist() or the list itself.
        sent = action.tolist() if isinstance(action, np.ndarray) else list(action)
        result = self.telemetry.step(sent)
        next_obs, reward, done, info = result
        after = self.state(next_obs)
        self.steps.append({
            "physical_step": physical_step,
            "active_step": active_step,
            "query_ordinal": query_ordinal,
            "local_index": local_index,
            "action_sent": sent,
            "action_dtype_before_list_conversion": str(np.asarray(action).dtype),
            "gripper_command": sent[6],
            "before": before,
            "after": after,
            "substeps": self.telemetry.substeps,
            "execution_phase": getattr(self, "execution_phase", None),
            "reward": reward,
            "done": done,
        })
        if self.record_video:
            for camera, key in (("agentview", "agentview_image"), ("wrist", "robot0_eye_in_hand_image")):
                if camera not in self.writers:
                    self.writers[camera] = imageio.get_writer(
                        str(self.directory / (camera + ".mp4")), fps=20, codec="libx264", macro_block_size=1
                    )
                self.writers[camera].append_data(np.ascontiguousarray(next_obs[key][::-1, ::-1]))
        return result

    def finish(self, success):
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()
        if not self.steps or any(not row["substeps"] for row in self.steps):   # the count of each step is checked in telemetry.step
            raise RuntimeError("incomplete physical-step telemetry")
        traces = (("query.json.gz", self.queries), ("step.json.gz", self.steps))
        for filename, rows in traces:
            target = self.directory / filename
            temporary = target.with_suffix(target.suffix + ".tmp")
            with gzip.open(temporary, "wt", encoding="utf-8") as output:
                for row in rows:
                    output.write(json.dumps(serializable(row), allow_nan=False, separators=(",", ":")) + "\n")
            os.replace(temporary, target)
        videos = {}
        for camera in ("agentview", "wrist") if self.record_video else ():
            path = self.directory / (camera + ".mp4")
            with imageio.get_reader(str(path)) as reader:
                frames = sum(1 for _ in reader)
            if frames != len(self.steps):
                raise RuntimeError("video frame mismatch: %s %d/%d" % (camera, frames, len(self.steps)))
            videos[camera] = {"file": path.name, "frames": frames}
        report = dict(self.metadata, success=bool(success), status="COMPLETE", query_count=len(self.queries),
                      physical_steps=len(self.steps), object_names=self.object_names,
                      goal_predicates=self.predicates, videos=videos)
        target = self.directory / "episode.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(serializable(report), indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporary, target)
        self.telemetry.close()
        return report

    def close(self):
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()
        self.telemetry.close()
