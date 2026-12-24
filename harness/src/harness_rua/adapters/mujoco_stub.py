"""A physical friction grasp, with no weld, object teleport."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from harness_rua.adapters.agent import RobotAdapter
from harness_rua.adapters.base import EmbodimentProfile, EnvAdapter
from harness_rua.core.catalog import Result
from harness_rua.core.types import ArmState, CameraFrame, ExecStatus, Pose3D
from harness_rua.platform_setup import configure_mujoco_platform


class NativeMuJoCoPickPlaceAdapter(EnvAdapter, RobotAdapter):
    def __init__(self, worker_rank=0, num_gpus=None, width=256, height=256):
        configure_mujoco_platform(worker_rank, num_gpus)
        import mujoco

        self.mj = mujoco
        self.profile = EmbodimentProfile()
        self.instruction = "Pick up the red cube and place it in the green goal zone."
        self.width, self.height = width, height
        self.model = mujoco.MjModel.from_xml_string(self._scene_xml())
        self.data = mujoco.MjData(self.model)
        self.renderer = None
        self.reset()

    def list_gt_entities(self):
        from .entities import entity, geom_bounds

        return [
            entity(name, category, *geom_bounds(self.model, self.data, [self.model.geom(geom).id]))
            for name, geom, category in [
                ("target_cube", "cube_geom", "rigid_object"),
                ("goal_zone", "goal_zone", "support_region"),
            ]
        ]

    @staticmethod
    def _scene_xml():
        return """<mujoco>
        <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
        <visual><global offwidth="640" offheight="480"/><map znear="0.01" zfar="5"/></visual>
        <default><geom friction="2 0.01 0.001" solref="0.005 1" solimp="0.95 0.99 0.001"/>
        <joint damping="1"/></default>
        <worldbody>
          <light pos="0 -0.2 1" diffuse="0.8 0.8 0.8"/>
          <geom name="table" type="box" pos="0 0 -0.025" size="0.45 0.45 0.025"
                rgba="0.5 0.5 0.5 1" contype="1" conaffinity="1"/>
          <geom name="goal_zone" type="box" pos="0.16 0.10 0.001" size="0.065 0.065 0.001"
                rgba="0.05 0.85 0.05 1" contype="1" conaffinity="1"/>
          <body name="target_cube" pos="-0.12 0 0.012"><freejoint/>
            <geom name="cube_geom" type="box" size="0.012 0.012 0.012" mass="0.02"
                  rgba="0.95 0.03 0.03 1" contype="3" conaffinity="3"/>
          </body>
          <camera name="agentview" pos="0 0 0.7" xyaxes="1 0 0 0 1 0" fovy="65"/>
          <body name="mocap_target" mocap="true" pos="0 -0.18 0.25"/>
          <body name="gripper" pos="0 -0.18 0.25"><freejoint/>
            <geom type="box" pos="0 0 0.055" size="0.025 0.055 0.01"
                  rgba="0.25 0.25 0.3 1" contype="0" conaffinity="0"/>
            <camera name="wrist_cam" pos="0 0.18 0.2" xyaxes="1 0 0 0 1 0" fovy="85"/>
            <body name="left" pos="0 0.05 0">
              <joint name="left_finger" type="slide" axis="0 -1 0" range="0 0.045"/>
              <geom type="box" size="0.018 0.005 0.025" mass="0.1"
                    rgba="0.15 0.15 0.2 1" contype="2" conaffinity="2"/>
            </body>
            <body name="right" pos="0 -0.05 0">
              <joint name="right_finger" type="slide" axis="0 1 0" range="0 0.045"/>
              <geom type="box" size="0.018 0.005 0.025" mass="0.1"
                    rgba="0.15 0.15 0.2 1" contype="2" conaffinity="2"/>
            </body>
          </body>
        </worldbody>
        <equality><weld body1="mocap_target" body2="gripper" solref="0.004 1"/></equality>
        <actuator><position joint="left_finger" kp="120" ctrlrange="0 0.045"/>
                  <position joint="right_finger" kp="120" ctrlrange="0 0.045"/></actuator>
        </mujoco>"""

    def set_frame_observer(self, observer, width=512, height=512):
        self._frame_observer = observer
        self._frame_tick = 0
        self._frame_width, self._frame_height = width, height

    def _emit_video_frame(self):
        if getattr(self, "motion_observer", None):
            self.motion_observer()
        if getattr(self, "_frame_observer", None):
            if getattr(self, "want_frame", None) and not self.want_frame():
                return
            import cv2

            views = {
                c: cv2.resize(self.get_camera_frame(c).rgb, (self._frame_width, self._frame_height))
                for c in self.profile.camera_ids
            }
            self._frame_observer(views, float(self.data.time))

    def _step(self, count=1):
        if not getattr(self, "_frame_observer", None):
            self.mj.mj_step(self.model, self.data, nstep=count)
            return
        for _ in range(count):
            self.mj.mj_step(self.model, self.data)
            self._frame_tick += 1
            if self._frame_tick % 25 == 0:
                self._emit_video_frame()

    def reset(self, task_spec=None, seed=0):
        self.held = None
        self.mj.mj_resetData(self.model, self.data)
        self.data.mocap_pos[0] = [0, -0.18, 0.25]
        self.data.mocap_quat[0] = [1, 0, 0, 0]
        self.data.ctrl[:] = 0
        if getattr(self, "_frame_observer", None):
            self._frame_tick = 0
            self._emit_video_frame()
        self._step(100)
        return {cid: self.get_camera_frame(cid) for cid in self.profile.camera_ids}

    def get_camera_frame(self, camera_id):
        if self.renderer is None:
            self.renderer = self.mj.Renderer(self.model, self.height, self.width)
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera=camera_id)
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        # Modern mujoco.Renderer returns metric optical-axis depth, NOT a raw z buffer.
        depth = self.renderer.render().astype(np.float32, copy=True)
        self.renderer.disable_depth_rendering()
        k, extrinsic = self.camera_geometry(camera_id)
        return CameraFrame(camera_id, rgb, depth, k, extrinsic, float(self.data.time))

    def camera_geometry(self, camera_id):
        cid = self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_CAMERA, camera_id)
        f = self.height / (2 * np.tan(np.deg2rad(self.model.cam_fovy[cid]) / 2))
        k = np.array([[f, 0, self.width / 2], [0, f, self.height / 2], [0, 0, 1]])
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = self.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1, -1, -1])
        extrinsic[:3, 3] = self.data.cam_xpos[cid]
        return k, extrinsic

    def get_arm_state(self, arm_id=None):
        arm_id = arm_id or self.profile.arm_ids[0]
        if arm_id not in self.profile.arm_ids:
            raise ValueError(f"Unknown arm: {arm_id}")
        quat = self.data.body("gripper").xquat[[1, 2, 3, 0]]
        width = max(
            0.0,
            0.09
            - float(self.data.joint("left_finger").qpos[0])
            - float(self.data.joint("right_finger").qpos[0]),
        )
        return ArmState(
            arm_id=arm_id,
            joints=tuple(self.data.qpos[7:]),
            tcp_pose_world=Pose3D(
                xyz=tuple(self.data.body("gripper").xpos),
                quat_xyzw=tuple(quat),
                timestamp=self.data.time,
            ),
            gripper_width_m=width,
        )

    def follow_waypoints(self, arm_id, waypoints, cancel_token=None):
        pose = None
        steps = 0
        for pose in waypoints:
            if pose.frame_id != "world":
                raise ValueError("Waypoints must be in world frame")
            if not self.profile.contains(pose, self._transforms()):
                return self._measured_result(
                    arm_id, pose, status=ExecStatus.UNREACHABLE, substeps=steps
                )
            start = self.get_arm_state(arm_id).tcp_pose_world
            count = max(1, int(np.linalg.norm(np.array(pose.xyz) - start.xyz) / 0.001))
            rotations = Slerp([0, 1], Rotation.from_quat([start.quat_xyzw, pose.quat_xyzw]))
            for alpha in np.linspace(0, 1, count + 1)[1:]:
                if cancel_token and cancel_token.is_cancelled:
                    return self._measured_result(
                        arm_id, pose, status=ExecStatus.PREEMPTED, substeps=steps
                    )
                self.data.mocap_pos[0] = (1 - alpha) * np.array(start.xyz) + alpha * np.array(
                    pose.xyz
                )
                self.data.mocap_quat[0] = rotations(alpha).as_quat()[[3, 0, 1, 2]]
                self._step(4)
                steps += 4
        return self._measured_result(arm_id, pose, status=ExecStatus.SUCCESS, substeps=steps)

    def _transforms(self):
        from harness_rua.core.transform import TransformManager

        tm = TransformManager()
        self.sync_transforms(tm)
        return tm

    def set_gripper(self, arm_id, open_ratio):
        if open_ratio > 0 and getattr(self, "before_open", None):
            self.before_open()
        initial = self.get_arm_state(arm_id).tcp_pose_world
        self.data.ctrl[:] = 0.045 * (1 - np.clip(open_ratio, 0, 1))
        self._step(250)
        return self._measured_result(arm_id, initial, status=ExecStatus.SUCCESS, substeps=250)

    def sync_transforms(self, tm):
        tm.set_transform(
            "arm_base", "ee_tcp", self.get_arm_state().tcp_pose_world.to_matrix(), True
        )
        for cid in self.profile.camera_ids:
            frame = self.get_camera_frame(cid)
            if cid == "agentview":
                tm.set_transform("world", cid, frame.cam_to_world)
            else:
                tm.set_transform(
                    "ee_tcp",
                    cid,
                    np.linalg.inv(tm.get_transform("world", "ee_tcp")) @ frame.cam_to_world,
                )

    def evaluate_objective_success(self):
        pos = self.data.body("target_cube").xpos
        return bool(
            np.linalg.norm(pos[:2] - [0.16, 0.10]) < 0.055
            and pos[2] < 0.04
            and self.get_arm_state().gripper_width_m > 0.07
        )

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def initialize(self, config):
        self.perception_mode = config.get("mode", "obs")

    def bind(self, tm, world, detector, token, offset):
        from harness_rua.tools.tier1_core import CoreTools

        self.core = CoreTools(self, tm, world, detector, token)
        self.offset = offset

    def observe(self):
        return dict(
            robot={"held": self.held, "width_mm": self.get_arm_state().gripper_width_m * 1000},
            scene={},
            images=[self.get_camera_frame(c).rgb for c in self.profile.camera_ids[:2]],
        )

    def get_tools(self):
        return {
            n: self.perform
            for n in ("pick_place", "pick", "place", "locate_entity", "check_attachment", "move")
        }

    def perform(self, name, args, ctx):
        core = self.core
        arm = self.profile.arm_ids[0]
        camera = core.world.active_camera

        def locate(target, role):
            core.lookup_role = role
            hit = core.perc_detect_target(camera, target)
            obj = core.perc_project_3d(
                camera, [hit["bbox"][k] for k in ("u1", "v1", "u2", "v2")], target
            )
            ctx["trace"]("perc_project_3d", obj)
            return obj["object_id"]

        if name == "check_attachment":
            return Result(status="success", model_view=self.observe()["robot"])
        target = args["target"]
        if name == "locate_entity":
            return Result(status="success", model_view={"ref": locate(target, "target")})
        if args.get("strategy") or args.get("candidate_id"):
            return Result(
                status="failed", model_view={"error": "Stub supports default strategy only"}
            )
        if name == "move":
            if target != "home" or args.get("destination"):
                return Result(
                    status="failed", model_view={"error": "Stub supports move to home only"}
                )
            r = core.command("follow_waypoints", arm, [core.home_pose])
            return Result(
                status="success" if r.success else "failed",
                model_view={"status": r.status.value},
                resolved={"home": core.home_pose.model_dump(mode="json")},
                measured=r.model_dump(mode="json"),
                state_updates={"robot_changed": True},
            )
        plans = []
        if name != "place":
            ref = locate(target, "target")
            pid = core.plan_motion(arm, ref, "grasp", offset_xyz=list(self.offset))["plan_id"]
            self.offset = (0.0, 0.0, 0.0)
            plans.append(pid)
            ctx["trace"]("plan_motion", dict(plan_id=pid))
            core.exec_gripper(arm, "open")
            core.exec_motion(arm, pid)
            core.capture_grasp_offset(ref)
            core.exec_gripper(arm, "close")
            core.lift(arm)
            core.verify_physical_state(arm_id=arm, camera_id=camera, mode="grasp", target_ref=ref)
            self.held = ref
        moved = self.held
        if name != "pick":
            if not self.held:
                return Result(status="failed", model_view={"error": "empty gripper"})
            dest = locate(args.get("destination", target), "destination")
            pid = core.plan_motion(arm, dest, "place")["plan_id"]
            plans.append(pid)
            ctx["trace"]("plan_motion", dict(plan_id=pid))
            core.exec_motion(arm, pid)
            from harness_rua.core.release import release

            release(core, arm, self.held, pid)
            self.held = None
        return Result(
            status="success",
            model_view={"held": self.held},
            state_updates={"changed_entities": [moved], "robot_changed": True},
            resolved={"plans": plans},
            measured=self.observe()["robot"],
        )
