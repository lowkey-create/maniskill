"""Native LIBERO free-space simulation and expert controller."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .fixed_plan import FIXED_START
from .plan import HOLD

FPS = 20
SIZE = 256
OPEN_GRIPPER = -1.0
JUNCTION_HOLD = 8
CAMERAS = {"image": "agentview", "wrist_image": "robot0_eye_in_hand"}


def image_state(obs):
    return np.concatenate((
        obs["robot0_eef_pos"],
        Rotation.from_quat(obs["robot0_eef_quat"]).as_rotvec(),
        obs["robot0_gripper_qpos"],
    )).astype(np.float32)


class SpatialMotion:
    def __init__(self, seed=7, render=True):
        from libero.libero.envs.env_wrapper import ControlEnv

        self.env = ControlEnv(
            has_offscreen_renderer=render,
            bddl_file_name=str(Path(__file__).with_name("free_space.bddl")),
            camera_names=list(CAMERAS.values()), camera_heights=SIZE, camera_widths=SIZE,
            control_freq=FPS, ignore_done=True, hard_reset=False, use_camera_obs=render,
            initialization_noise={"magnitude": 0.0, "type": "gaussian"},
        )
        self.render = render
        self.env.seed(seed)
        obs = self.env.reset()
        robot = self.robot = self.env.robots[0]
        self.controller = robot.controller
        self.sim = self.env.sim
        self.gripper = robot.gripper
        self.origin = self.sim.data.get_body_xpos(robot.robot_model.root_body).copy()
        self.rotation = Rotation.from_matrix(self.sim.data.get_body_xmat(robot.robot_model.root_body).copy())
        self.fixed_orientation = Rotation.from_matrix(self.controller.ee_ori_mat)
        self.scale = (self.controller.output_max - self.controller.output_min) / (
            self.controller.input_max - self.controller.input_min
        )
        contact_geoms = set(robot.robot_model.contact_geoms + self.gripper.contact_geoms)
        self.robot_geoms = {self.sim.model.geom_name2id(name) for name in contact_geoms}
        world_goal = self.to_world(FIXED_START)
        for _ in range(110):
            obs, *_ = self.env.step(self.action(obs, world_goal))
        if np.linalg.norm(self.base_position(obs) - FIXED_START) > 0.002:
            raise RuntimeError(f"Fixed start unreachable: {self.base_position(obs)}")
        self.initial_state = self.env.get_sim_state()
        self.initial_control = self.sim.data.ctrl.copy()
        self.initial_warmstart = self.sim.data.qacc_warmstart.copy()
        self.initial_gripper_action = self.gripper.current_action.copy()

    def to_world(self, base):
        return self.origin + self.rotation.apply(base)

    def base_position(self, obs):
        return self.rotation.inv().apply(obs["robot0_eef_pos"] - self.origin)

    def reset(self):
        self.env.reset()
        self.controller = self.robot.controller
        self.sim.data.ctrl[:] = self.initial_control
        self.gripper.current_action = self.initial_gripper_action.copy()
        self.env.set_init_state(self.initial_state)
        self.sim.data.qacc_warmstart[:] = self.initial_warmstart
        self.controller.update_initial_joints(self.sim.data.qpos[self.robot._ref_joint_pos_indexes])
        self.controller.goal_ori = self.fixed_orientation.as_matrix()
        return self.env.env._get_observations(force_update=True)

    def action(self, obs, goal):
        current = Rotation.from_matrix(self.controller.ee_ori_mat)
        rotation_error = (self.fixed_orientation * current.inv()).as_rotvec()
        delta = np.r_[goal - obs["robot0_eef_pos"], rotation_error] / self.scale
        return np.r_[np.clip(delta, self.controller.input_min, self.controller.input_max), OPEN_GRIPPER].astype(np.float32)

    def contact(self):
        return any((c.geom1 in self.robot_geoms) != (c.geom2 in self.robot_geoms)
                   for c in self.sim.data.contact[:self.sim.data.ncon])

    def rollout(self, motion=None, replay=None):
        obs = self.reset()
        measured = [self.base_position(obs)]
        collision = False
        frames = []
        actions = []
        goals = None
        if replay is None:
            chunks = []
            start = 0
            for index, end in enumerate(motion.segment_ends):
                hold = HOLD if index == len(motion.segment_ends) - 1 else JUNCTION_HOLD
                chunks.extend((motion.path[start + 1:end + 1], np.repeat(motion.path[end:end + 1], hold, axis=0)))
                start = end
            relative = np.concatenate(chunks)
            goals = self.to_world(relative + measured[0])
            commanded = (None for _ in goals)
        else:
            commanded = iter(replay)
        for index, action in enumerate(commanded):
            if action is None:
                action = self.action(obs, goals[index])
            if self.render and replay is None:
                frame = {key: np.ascontiguousarray(obs[f"{name}_image"][::-1, ::-1])
                         for key, name in CAMERAS.items()}
                frame["state"] = image_state(obs)
                frames.append(frame)
            actions.append(action)
            obs, *_ = self.env.step(action)
            measured.append(self.base_position(obs))
            collision |= self.contact()
        target = None if goals is None else np.vstack((measured[0], self.rotation.inv().apply(goals - self.origin)))
        return frames, np.asarray(actions), target, np.asarray(measured), collision

    def close(self):
        self.env.close()
