"""Minimal backend contract. The driver owns calibration and motion safety."""
from harness_rua.adapters.base import EnvAdapter


class CustomAdapter(EnvAdapter):
    def __init__(self, driver, profile):
        self.driver = driver
        self.profile = profile

    def reset(self, task_spec=None, seed=0):
        self.instruction = self.driver.reset(task_spec, seed)
        return {cid: self.get_camera_frame(cid) for cid in self.profile.camera_ids}

    def get_camera_frame(self, camera_id):
        return self.driver.rgbd(camera_id)  # CameraFrame with depth in metres

    def get_arm_state(self, arm_id="arm_0"):
        return self.driver.arm_state(arm_id)

    def follow_waypoints(self, arm_id, waypoints, cancel_token=None):
        return self.driver.execute(arm_id, waypoints, cancel_token)

    def set_gripper(self, arm_id, open_ratio):
        return self.driver.grip(arm_id, open_ratio)

    def sync_transforms(self, tm):
        self.driver.update_calibration(tm)

    def evaluate_objective_success(self):
        return bool(self.driver.success())

    def close(self):
        self.driver.close()
