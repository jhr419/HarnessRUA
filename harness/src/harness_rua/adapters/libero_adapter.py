"""Lazy LIBERO integration. Extended suites must register the standard benchmark API."""

import importlib
import json
import os
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from harness_rua.adapters.base import EmbodimentProfile, EnvAdapter
from harness_rua.core.types import ArmState, CameraFrame, ExecStatus, Pose3D
from harness_rua.platform_setup import configure_mujoco_platform

from .libero_tools import LiberoTools


class LiberoEnvAdapter(LiberoTools, EnvAdapter):
    def __init__(
        self,
        benchmark_name="libero_spatial",
        task_id=0,
        episode_idx=0,
        worker_rank=0,
        num_gpus=None,
        width=512,
        height=512,
        max_substeps=100,
        horizon=3000,
        suite_module=None,
    ):
        configure_mujoco_platform(worker_rank, num_gpus)
        try:
            from libero.libero import benchmark, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv
        except ImportError as exc:
            raise ImportError("Install LIBERO and compatible robosuite; see README.md") from exc
        if suite_module:
            importlib.import_module(suite_module)
        suites = benchmark.get_benchmark_dict()
        if benchmark_name not in suites and benchmark_name in {"libero_plus", "libero_pro"}:
            try:
                importlib.import_module(benchmark_name)
            except ImportError as exc:
                raise ImportError(
                    f"Install/register extension {benchmark_name}, or pass suite_module"
                ) from exc
            suites = benchmark.get_benchmark_dict()
        if benchmark_name not in suites:
            raise ValueError(f"Suite {benchmark_name!r} unavailable; registered: {sorted(suites)}")
        self.horizon = horizon
        self.suite = suites[benchmark_name]()
        self.task_id, self.episode_idx = task_id, episode_idx
        task = self.suite.get_task(task_id)
        self.instruction = task.language
        self.profile = EmbodimentProfile.from_yaml(
            Path(__file__).parents[1] / "configs/embodiments/franka_panda_osc.yaml"
        )
        self.width, self.height, self.max_substeps = width, height, max_substeps
        self.gripper_command = -1.0
        path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        gpu = int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "-1"))
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(path),
            horizon=horizon,
            ignore_done=True,
            camera_depths=True,
            camera_names=list(self.profile.camera_ids),
            camera_heights=height,
            camera_widths=width,
            render_gpu_device_id=gpu,
        )
        self.obs = None
        self._frame_observer = None
        self._recording_width = 512
        self._recording_height = 512

        # BDDL step and reward both call the judge even with ignore_done.
        # Keep robosuite dynamics and LIBERO _post_action, bypass scoring only.
        from libero.libero.envs.bddl_base_domain import BDDLBaseDomain

        domain = self.env.env
        domain.reward = lambda action=None: 0.0
        self._physics_step = super(BDDLBaseDomain, domain).step
        self._action_dim = domain.action_dim

    task_skills_enabled = True

    def collision_bounds(self, payload):
        """GT only. Preserve individual collider volumes, including dividers."""
        from harness_rua.tools.readonly.snapshot import Body

        if self.perception_mode != "gt":
            raise ValueError("GT unavailable")
        m, d = self.sim.model._model, self.sim.data._data
        result = []
        for i in range(m.ngeom):
            body = m.body(m.geom_bodyid[i]).name
            if not (m.geom_contype[i] or m.geom_conaffinity[i]) or body.startswith(
                (payload + "_", "robot0_", "gripper0_", "mount0_")
            ):
                continue
            rot = d.geom_xmat[i].reshape(3, 3)
            box = m.geom_aabb[i]
            if min(box[3:]) <= 0:
                continue
            pose = Pose3D(
                xyz=d.geom_xpos[i] + rot @ box[:3], quat_xyzw=Rotation.from_matrix(rot).as_quat()
            )
            result.append(
                Body(
                    ref=f"geom-{i}",
                    pose=pose,
                    size=2 * box[3:],
                    kind="surface" if m.geom_type[i] == 6 else "solid",
                    source="bound" if m.geom_type[i] == 6 else "aabb",
                )
            )
        return result

    def list_gt_entities(self):
        from .entities import libero_entities

        return libero_entities(self, task_skills=getattr(self, "task_skills_enabled", True))

    @property
    def sim(self):
        return self.env.env.sim

    def reset(self, task_spec=None, seed=0):
        if isinstance(task_spec, dict):
            self.episode_idx = task_spec.get("episode_idx", self.episode_idx)
            seed = task_spec.get("seed", seed)
        self._support_history = deque(maxlen=4)
        self._contact_history = deque(maxlen=4)
        self.release_step = self.tracking = self.active_request = None
        self._step_count = 0
        self.episode_terminated = False
        self.env.seed(seed)
        self.env.reset()
        states = self.suite.get_task_init_states(self.task_id)
        if not 0 <= self.episode_idx < len(states):
            raise IndexError("episode_idx exceeds the suite's fixed initial states")
        self.env.set_state(states[self.episode_idx])
        self.sim.forward()
        self.env._post_process()
        self.env._update_observables(force=True)
        self.obs = self.env.env._get_observations()
        self.gripper_command = -1.0
        self._emit_video_frame()
        for _ in range(10):
            self._step(np.array([0, 0, 0, 0, 0, 0, self.gripper_command]))
        joint_name = self.env.env.robots[0].gripper.joints[0]
        joint_id = self.sim.model.joint_name2id(joint_name)
        world_axis = self.sim.data._data.xaxis[joint_id]
        tcp_rotation = Rotation.from_quat(self.get_arm_state().tcp_pose_world.quat_xyzw)
        self.profile.gripper_closing_axis_tcp = tuple(tcp_rotation.inv().apply(world_axis))
        return {cid: self.get_camera_frame(cid) for cid in self.profile.camera_ids}

    def set_frame_observer(self, observer, width=512, height=512):
        self._frame_observer = observer
        self._recording_width, self._recording_height = width, height

    def _sample_physics(self):
        """Measure contacts at the same control steps as the camera stream, GT only."""
        domain = self.env.env
        m, d = self.sim.model._model, self.sim.data._data
        names = tuple(domain.objects_dict) + tuple(domain.fixtures_dict)
        pairs = set()
        contacts = []
        supports = set()
        details = []
        import mujoco

        for idx, contact in enumerate(d.contact):
            i, j = map(int, contact.geom)
            bodies = [m.body(m.geom_bodyid[g]).name for g in (i, j)]
            roots = [next((r for r in names if b.startswith(r + "_")), b) for b in bodies]
            nz = float(contact.frame[2])
            if abs(nz) > 0.7:
                upper, lower = (1, 0) if nz > 0 else (0, 1)
                for support in (bodies[lower], roots[lower]):
                    supports.add((roots[upper], support))
            pairs.add(frozenset(roots))
            contacts.append([*bodies, m.geom(i).name, m.geom(j).name])
            wrench = np.zeros(6)
            mujoco.mj_contactForce(m, d, idx, wrench)
            details.append(
                dict(geom_ids=[i, j], point=contact.pos.tolist(), wrench_contact=wrench.tolist())
            )
        self._support_history.append(supports)
        self._contact_history.append(pairs)
        self.latest_contacts = contacts
        stream = getattr(self, "physics_stream", None)
        if stream is not None:
            arm = self.get_arm_state()
            joints = {
                m.body(m.jnt_bodyid[j]).name: float(d.qpos[m.jnt_qposadr[j]])
                for j in range(m.njnt)
                if m.jnt_type[j] in (2, 3)
                and m.body(m.jnt_bodyid[j]).name.startswith(tuple(r + "_" for r in names))
            }
            stream.write(
                json.dumps(
                    dict(
                        step=self._step_count,
                        sim_time_s=float(d.time) - getattr(self, "recording_origin", 0),
                        tcp=arm.tcp_pose_world.xyz,
                        quat=arm.tcp_pose_world.quat_xyzw,
                        width=arm.gripper_width_m,
                        objects={
                            k: d.xpos[domain.obj_body_id[k]].tolist() for k in domain.objects_dict
                        },
                        joints=joints,
                        contacts=contacts,
                        contact_details=details,
                        request_id=getattr(self, "active_request", None),
                        tracking=getattr(self, "tracking", None),
                        control_command=getattr(self, "control_command", None),
                        residual_m=float(
                            np.linalg.norm(
                                np.subtract(self.tracking["goal"], arm.tcp_pose_world.xyz)
                            )
                        )
                        if getattr(self, "tracking", None)
                        else None,
                    )
                )
                + "\n"
            )
            stream.flush()

    staged_release = True

    def contact_side(self, contacts, tcp, axis):
        if self.perception_mode != "gt":
            return 0
        d = self.sim.data._data
        m = self.sim.model._model
        return np.sign(sum((d.xpos[m.body(name).id] - tcp.xyz) @ axis for name in contacts))

    def release_contacts(self, entity):
        if self.perception_mode != "gt" or not self._contact_history:
            return set()
        return {
            body
            for pair in self._contact_history[-1]
            if entity in pair
            for body in pair
            if "gripper" in body
        }

    def table_support(self, entity):
        return len(self._contact_history) >= 3 and all(
            any(
                entity in pair and any("table" in b for b in pair if b != entity) for pair in sample
            )
            for sample in list(self._contact_history)[-3:]
        )

    def vertical_support(self, item, owner):
        return len(self._support_history) >= 3 and all(
            (item, owner) in pairs for pairs in list(self._support_history)[-3:]
        )

    def stable_contact(self, first, second):
        return len(self._contact_history) >= 3 and all(
            frozenset([first, second]) in row for row in list(self._contact_history)[-3:]
        )

    def _emit_video_frame(self):
        if getattr(self, "motion_observer", None):
            self.motion_observer()
        if self.perception_mode == "gt" and hasattr(self, "_contact_history"):
            self._sample_physics()
        observer = getattr(self, "_frame_observer", None)
        if observer is not None:
            timestamp = float(self.sim.data.time)
            if self.obs is not None and (self._recording_width, self._recording_height) == (
                self.width,
                self.height,
            ):
                views = {
                    camera_id: np.ascontiguousarray(
                        self.obs[camera_id + "_image"][::-1], dtype=np.uint8
                    )
                    for camera_id in self.profile.camera_ids
                }
            else:
                views = {
                    camera_id: np.ascontiguousarray(
                        self.sim.render(
                            self._recording_width,
                            self._recording_height,
                            camera_name=camera_id,
                            depth=False,
                        )[::-1],
                        dtype=np.uint8,
                    )
                    for camera_id in self.profile.camera_ids
                }
            observer(views, timestamp)

    def hold_position(self, duration_s=1.0):
        for _ in range(round(duration_s * self.env.env.control_freq)):
            self._step(np.r_[np.zeros(6), self.gripper_command])

    def _step(self, action):
        from harness_rua.tools.tier1_core import ToolError

        if self.episode_terminated:
            raise ToolError("EXC_EPISODE_TERMINATED", "Simulator episode horizon reached")
        if getattr(self, "_action_dim", 7) == 4 and len(action) > 4:
            action = np.r_[action[:3], action[-1]]
        self.control_command = np.asarray(action).tolist()
        self.obs, _, _, _ = getattr(self, "_physics_step", self.env.step)(action)
        self._step_count += 1
        self._emit_video_frame()
        if self._step_count >= self.horizon:
            self.episode_terminated = True
            raise ToolError("EXC_EPISODE_TERMINATED", "Simulator episode horizon reached")

    def get_camera_frame(self, camera_id):
        rgb = np.ascontiguousarray(self.obs[camera_id + "_image"][::-1], dtype=np.uint8)
        raw = np.asarray(self.obs[camera_id + "_depth"]).squeeze()[::-1]
        near = self.sim.model.vis.map.znear * self.sim.model.stat.extent
        far = self.sim.model.vis.map.zfar * self.sim.model.stat.extent
        depth = (near / (1 - raw * (1 - near / far))).astype(np.float32)
        k, matrix = self.camera_geometry(camera_id)
        return CameraFrame(camera_id, rgb, depth, k, matrix, float(self.sim.data.time))

    def camera_geometry(self, camera_id):
        cid = self.sim.model.camera_name2id(camera_id)
        f = self.height / (2 * np.tan(np.deg2rad(self.sim.model.cam_fovy[cid]) / 2))
        k = np.array([[f, 0, self.width / 2], [0, f, self.height / 2], [0, 0, 1]])
        matrix = np.eye(4)
        matrix[:3, :3] = self.sim.data.get_camera_xmat(camera_id) @ np.diag([1, -1, -1])
        matrix[:3, 3] = self.sim.data.get_camera_xpos(camera_id)
        return k, matrix

    def get_arm_state(self, arm_id="arm_0"):
        if arm_id != "arm_0":
            raise ValueError("Only arm_0 is configured")
        # Measured physical finger positions, not the requested command.
        width = float(np.sum(np.abs(self.obs["robot0_gripper_qpos"])))
        return ArmState(
            arm_id=arm_id,
            joints=tuple(self.obs["robot0_joint_pos"]),
            tcp_pose_world=Pose3D(
                xyz=tuple(self.obs["robot0_eef_pos"]),
                quat_xyzw=tuple(self.obs["robot0_eef_quat"]),
                timestamp=float(self.sim.data.time),
            ),
            gripper_width_m=width,
        )

    contact_control = dict(pos_tol_m=0.009, ori_tol_deg=4.0, rot_gain=4.5)

    def follow_waypoints(
        self,
        arm_id,
        waypoints,
        cancel_token=None,
        *,
        pos_tol_m=None,
        ori_tol_deg=None,
        xy_tol_m=None,
        transit=False,
        speed_limit=1.0,
        rot_gain=2.0,
    ):
        pos_tol_m = pos_tol_m or self.profile.position_tolerance_m
        ori_tol_deg = ori_tol_deg or self.profile.orientation_tolerance_deg
        goal = None
        substeps = 0
        from harness_rua.core.transform import TransformManager

        tm = TransformManager()
        self.sync_transforms(tm)
        for waypoint_idx, goal in enumerate(waypoints):
            self.motion_target = dict(
                waypoint_index=waypoint_idx, target_world=goal.model_dump(mode="json")
            )
            if goal.frame_id != "world" or not self.profile.contains(goal, tm):
                return self._measured_result(
                    arm_id, goal, status=ExecStatus.UNREACHABLE, substeps=substeps
                )
            loose = transit and waypoint_idx < len(waypoints) - 1
            tol = self.profile.transit_tol_m if loose else pos_tol_m
            angle = self.profile.transit_tol_deg if loose else ori_tol_deg
            start = self.get_arm_state(arm_id).tcp_pose_world
            distance = float(np.linalg.norm(np.subtract(goal.xyz, start.xyz)))
            radians = (
                Rotation.from_quat(goal.quat_xyzw) * Rotation.from_quat(start.quat_xyzw).inv()
            ).magnitude()
            hz = getattr(getattr(getattr(self, "env", None), "env", None), "control_freq", 20)
            # Conservative OSC calibration, 0.198 m/s at 1, 0.043 at 0.2, 1.247 rad/s.
            speed = float(np.clip(speed_limit, 0.001, 1))
            fine = min(distance, 0.06)
            approach = distance - fine
            seconds = approach / (0.19 * speed) + fine / (0.19 * min(speed, 0.6))
            budget = min(
                600 - substeps,
                max(self.max_substeps, int(np.ceil(hz * 1.35 * max(seconds, radians / 1.2))) + 20),
            )
            history = deque(maxlen=8)
            self.vertical_stall = False
            for tick in range(budget + 1):
                if cancel_token and cancel_token.is_cancelled:
                    return self._measured_result(
                        arm_id, goal, status=ExecStatus.PREEMPTED, substeps=substeps
                    )
                current = self.get_arm_state(arm_id).tcp_pose_world
                ep = np.array(goal.xyz) - current.xyz
                er = (
                    Rotation.from_quat(goal.quat_xyzw) * Rotation.from_quat(current.quat_xyzw).inv()
                ).as_rotvec()
                position_ok = (
                    np.linalg.norm(ep) < tol
                    if xy_tol_m is None
                    else np.linalg.norm(ep[:2]) < xy_tol_m and abs(ep[2]) < pos_tol_m
                )
                if position_ok and np.linalg.norm(er) < np.deg2rad(angle):
                    break
                history.append(np.array(current.xyz))
                self.vertical_stall = bool(
                    len(history) >= 8
                    and ep[2] < 0
                    and np.ptp(np.array(history)[-8:, 2]) < 0.0006
                    and np.all(
                        np.linalg.norm(np.array(history)[-8:, :2] - goal.xyz[:2], axis=1) <= 0.022
                    )
                )
                if tick == budget:
                    continue
                precision = distance > 0.15 and np.linalg.norm(ep) <= fine
                limit = min(speed, 0.6) if precision else speed
                self.tracking = dict(
                    goal=goal.xyz,
                    waypoint=waypoint_idx,
                    tick=tick,
                    budget=budget,
                    precision=bool(precision),
                    limit=limit,
                    angular_error_rad=float(np.linalg.norm(er)),
                )
                self._step(
                    np.r_[
                        np.clip(ep * 20, -limit, limit),
                        np.clip(er * rot_gain, -1, 1),
                        self.gripper_command,
                    ]
                )
                self.tracking = None
                substeps += 1
            else:
                return self._measured_result(
                    arm_id,
                    goal,
                    status=ExecStatus.TIMEOUT,
                    substeps=substeps,
                    message=f"Waypoint {waypoint_idx} did not converge after {budget} steps",
                )
        return self._measured_result(arm_id, goal, status=ExecStatus.SUCCESS, substeps=substeps)

    def set_contact_width(self, arm_id, width):
        """Panda control is incremental. Brake with zero input at the requested opening."""
        initial = self.get_arm_state(arm_id).tcp_pose_world
        steps = 0
        for attempt in range(3):
            error = width - self.get_arm_state(arm_id).gripper_width_m
            # On release the fingers may be blocked by the object even though
            # the incremental actuator command is at its closed limit.
            if attempt == 0 and self.gripper_command == 1 and error > 0:
                error = width
            if abs(error) < 0.006:
                break
            # 25 physics ticks at 0.01 per tick change commanded aperture by 10 mm.
            for _ in range(min(6, max(1, round(abs(error) / 0.010)))):
                self._step(np.r_[np.zeros(6), -np.sign(error)])
                steps += 1
            self.set_gripper(arm_id, 0.5)
            steps += 15
        status = (
            ExecStatus.SUCCESS
            if abs(self.get_arm_state(arm_id).gripper_width_m - width) < 0.008
            else ExecStatus.TIMEOUT
        )
        return self._measured_result(arm_id, initial, status=status, substeps=steps)

    def set_gripper(self, arm_id, open_ratio):
        if open_ratio > 0 and getattr(self, "before_open", None):
            self.before_open()
        initial = self.get_arm_state(arm_id).tcp_pose_world
        self.gripper_command = 1 - 2 * float(np.clip(open_ratio, 0, 1))
        self.release_step = self._step_count if open_ratio >= 0.9 else None
        steps = self.profile.open_steps if open_ratio >= 0.9 else 15
        for _ in range(steps):
            self._step(np.r_[np.zeros(6), self.gripper_command])
        return self._measured_result(arm_id, initial, status=ExecStatus.SUCCESS, substeps=steps)

    def sync_transforms(self, tm):
        mount = np.eye(4)
        # Robot base body pose is the actual mounted base, not table/world identity.
        body_id = self.sim.model.body_name2id("robot0_base")
        mount[:3, :3] = self.sim.data.body_xmat[body_id].reshape(3, 3)
        mount[:3, 3] = self.sim.data.body_xpos[body_id]
        tm.set_transform("base_link", "arm_base", mount)
        tcp = self.get_arm_state().tcp_pose_world.to_matrix()
        tm.set_transform("arm_base", "ee_tcp", np.linalg.inv(mount) @ tcp, True)
        for cid in self.profile.camera_ids:
            frame = self.get_camera_frame(cid)
            if cid == "agentview":
                tm.set_transform("world", cid, frame.cam_to_world)
            else:
                tm.set_transform("ee_tcp", cid, np.linalg.inv(tcp) @ frame.cam_to_world)

    def evaluate_objective_success(self):
        return bool(self.env.env._check_success())

    def close(self):
        self.env.close()
