"""Runway Praxis-1 adapter for the bimanual YAM checkpoint (runwayml/praxis-1-yam).

Runs upstream's ``praxis.pipeline.PraxisPipeline`` (github.com/runwayml/praxis-1-oss)
in process. Praxis-1-yam is an end-effector policy: it reads the pose of each arm's
grasp site and returns grasp-site targets at 15 Hz. The Colosseum yam contract is
14 joint positions in and 14 absolute joint targets out at 30 Hz, so this adapter
converts on both sides and the robot stays on joint position control:

* state: forward kinematics of each arm's 6 joints through the I2RT YAM model that
  Runway's rig uses (MuJoCo Menagerie ``i2rt_yam/yam_linear_4310.xml``, site
  ``grasp_site``) gives ``[xyz, quat_wxyz]``. The arm bases sit at Runway's mounts
  (``praxis.bimanual.ARM_MOUNTS_M``, identity rotation): the rig frame of the
  checkpoint (x away from the bases, +y the left arm's side, z up).
* grippers: Colosseum 1 = open, Praxis 0 = open. Flipped both ways.
* images: Praxis takes 16:10 views only. Each view is centre-cropped to
  ``crop_aspect`` (640x480 -> 640x400) before upstream's fit rule (256x416 tiles).
* actions: ``Session.step`` returns absolute grasp-site targets in the rig frame.
  They are pulled back into reach (``praxis.bimanual.clamp_reach``), then
  damped least-squares IK over the same model (seeded from the current joints, then
  from the previous row) gives the joints. Joint rows are linearly interpolated by
  ``upsample`` (15 Hz -> 30 Hz: 21 rows -> 41).
* context: the server sends one frame per ``/act``, so the session is stateless
  (``max_context_chunks=0``): every call is a cold start at depth 0 with 21 rows.
  Upstream's robot client sends the executed frames for an observed context.

``policy`` options in the YAML:

* ``vae_weights`` (``Wan2.2_VAE.pth``), ``text_encoder`` (Qwen3.5-2B folder),
  ``yam_model`` (the Menagerie XML above).
* ``image_fields``: request image field -> Praxis view key (``image.exterior``,
  ``image.wrist_left``, ``image.wrist_right``).
* ``sampler``: the ``sampler`` section of upstream's ``configs/serve_yam.yaml``.
  The request's ``num_steps`` is ignored.
* ``seed`` (call ``k`` samples with ``seed + k``), ``skip_video_decoder``,
  ``crop_aspect`` (default ``[16, 10]``), ``reach_max_m`` (null: no reach clamp),
  ``upsample`` (default 2), ``ik`` (``iterations``, ``damping``, ``tolerance_m``,
  ``tolerance_rad``, ``max_step_rad``).
* ``warm_prompt_tokens``: ``[first, last]`` prompt token counts compiled at load, as
  upstream's server does (default ``[2, 24]``). The backbone's attention compiles once per
  token count; a longer instruction compiles on its first ``/act``.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any

import numpy as np

from robocolosseum.config import AppConfig
from robocolosseum.policies.base import BasePolicyAdapter

SIDES = ("left", "right")
IK_DEFAULTS = {"iterations": 100, "damping": 0.01, "tolerance_m": 1e-4, "tolerance_rad": 1e-3, "max_step_rad": 0.2}
# Reported on stderr: an IK row that ends farther than this from its target.
IK_WARN_M, IK_WARN_RAD = 0.005, 0.05


class PraxisAdapter(BasePolicyAdapter):
    def __init__(self, config: AppConfig) -> None:
        self.policy_cfg = config.policy
        opts = self.policy_cfg.options
        self.vae_weights = str(opts["vae_weights"])
        self.text_encoder = str(opts["text_encoder"])
        self.yam_model = Path(opts["yam_model"])
        self.image_fields = dict(opts["image_fields"])
        self.sampler_cfg = dict(opts["sampler"])
        self.seed = int(opts.get("seed", 0))
        self.skip_video_decoder = bool(opts.get("skip_video_decoder", True))
        self.crop_aspect = tuple(int(v) for v in opts.get("crop_aspect", (16, 10)))
        reach = opts.get("reach_max_m")
        self.reach_max_m = None if reach is None else float(reach)
        self.upsample = int(opts.get("upsample", 2))
        self.ik = {**IK_DEFAULTS, **dict(opts.get("ik") or {})}
        self.warm_prompt_tokens = tuple(int(v) for v in opts.get("warm_prompt_tokens", (2, 24)))
        self.session: Any = None

    def load(self) -> None:
        from praxis import bimanual
        from praxis.model import SamplerSettings
        from praxis.pipeline import PraxisPipeline

        pipe = PraxisPipeline(
            checkpoint=self.policy_cfg.checkpoint,
            vae_weights=self.vae_weights,
            text_encoder=self.text_encoder,
            device=self.policy_cfg.device,
            sampler=SamplerSettings.from_config(self.sampler_cfg),
        )
        if pipe.embodiment != "bimanual":
            raise ValueError(f"{self.policy_cfg.checkpoint} is a {pipe.embodiment!r} checkpoint, not bimanual (YAM)")
        self.pipe = pipe
        self.session = pipe.session(
            prompt="",
            seed=self.seed,
            max_context_chunks=0,  # stateless: one frame per request
            exec_horizon=None,
            skip_last_video=self.skip_video_decoder,
        )
        self.mounts = {side: np.asarray(m, dtype=np.float64) for side, m in zip(SIDES, bimanual.ARM_MOUNTS_M)}
        self.clamp_reach = bimanual.clamp_reach
        self.kin = YamKinematics(self.yam_model, **self.ik)
        self._warm_prompts(bimanual.warmup_obs(0, stack=1))

    def _warm_prompts(self, obs: dict) -> None:
        """Compile the attention of each prompt length, as upstream's ``praxis.serve.server.warmup``."""
        graphs = getattr(self.pipe, "action_cuda_graphs", None)
        first, last = self.warm_prompt_tokens
        # Eager: the 8 action CUDA graph slots stay for the robot's own prompts.
        with graphs.eager() if graphs is not None else contextlib.nullcontext():
            for tokens in range(first, last + 1):
                self.session.step({**obs, "task": " ".join(["the"] * tokens)})
        self.session.state.reset()  # seeds count from the first robot call

    def predict(self, observation: Any) -> np.ndarray:
        obs = observation.state
        state = np.asarray(obs.joints, dtype=np.float64).reshape(-1)
        if state.size != 14:
            raise ValueError(f"state has {state.size} values, expected 14")
        joints = {"left": state[0:6], "right": state[7:13]}
        grips = {"left": state[6], "right": state[13]}

        request: dict[str, Any] = {"task": _prompt(observation.instruction)}
        for side in SIDES:
            pos, quat = self.kin.fk(joints[side])
            request[f"robot_state.{side}.ee_pose"] = np.r_[pos + self.mounts[side], quat].astype(np.float32)
            request[f"grip.{side}"] = np.float32([1.0 - grips[side]])
        for field, key in self.image_fields.items():
            image = np.asarray(getattr(obs, field))
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"{field} must be uint8 RGB (H, W, 3), got {image.dtype} {image.shape}")
            request[key] = _crop_aspect(image, self.crop_aspect)

        result = self.session.step(request)
        rows = _command_rows(result.commands)  # (T, 2, 13): xyz, R row-major, grip; rig frame
        if self.reach_max_m is not None:
            self.clamp_reach(rows, 0, (self.reach_max_m,) * len(SIDES))

        actions = np.empty((len(rows), 14))
        worst = (0.0, 0.0)
        for a, side in enumerate(SIDES):
            q = joints[side]
            for t, row in enumerate(rows):
                q, err_m, err_rad = self.kin.ik(row[a, :3] - self.mounts[side], row[a, 3:12].reshape(3, 3), q)
                actions[t, 7 * a : 7 * a + 6] = q
                actions[t, 7 * a + 6] = 1.0 - row[a, 12]
                worst = (max(worst[0], err_m), max(worst[1], err_rad))
        if worst[0] > IK_WARN_M or worst[1] > IK_WARN_RAD:
            print(f"praxis: IK residual up to {worst[0] * 100:.1f} cm / {np.degrees(worst[1]):.1f} deg", file=sys.stderr)
        actions[:, [6, 13]] = np.clip(actions[:, [6, 13]], 0.0, 1.0)
        return _upsample(actions, self.upsample).astype(np.float32)


class YamKinematics:
    """FK and damped least-squares IK of one YAM arm's ``grasp_site``, in the arm's base frame."""

    def __init__(self, xml: Path, *, iterations: int, damping: float, tolerance_m: float,
                 tolerance_rad: float, max_step_rad: float, site: str = "grasp_site") -> None:
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site(site).id
        arm = [self.model.joint(f"joint{i}") for i in range(1, 7)]
        self.qpos = np.array([j.qposadr[0] for j in arm])
        self.dofs = np.array([j.dofadr[0] for j in arm])
        self.low, self.high = self.model.jnt_range[[j.id for j in arm]].T
        self.iterations, self.damping = int(iterations), float(damping)
        self.tol_m, self.tol_rad, self.max_step = float(tolerance_m), float(tolerance_rad), float(max_step_rad)
        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))

    def _set(self, q: np.ndarray) -> None:
        self.data.qpos[self.qpos] = q
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_comPos(self.model, self.data)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the site position and its quaternion ``[w, x, y, z]``."""
        self._set(np.asarray(q, dtype=np.float64))
        quat = np.empty(4)
        self.mj.mju_mat2Quat(quat, self.data.site_xmat[self.site])
        return self.data.site_xpos[self.site].copy(), quat

    def _error(self, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        quat, vel = np.empty(4), np.empty(3)
        current = self.data.site_xmat[self.site].reshape(3, 3)
        self.mj.mju_mat2Quat(quat, (rot @ current.T).reshape(-1))
        self.mj.mju_quat2Vel(vel, quat, 1.0)  # rotation vector, world frame
        return np.r_[pos - self.data.site_xpos[self.site], vel]

    def ik(self, pos: np.ndarray, rot: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Return the joints closest to the site pose ``(pos, rot)``, and the position / angle residual."""
        q = np.clip(np.asarray(seed, dtype=np.float64), self.low, self.high)
        lam = self.damping ** 2 * np.eye(6)
        for _ in range(self.iterations):
            self._set(q)
            err = self._error(pos, rot)
            if np.linalg.norm(err[:3]) < self.tol_m and np.linalg.norm(err[3:]) < self.tol_rad:
                break
            self.mj.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site)
            jac = np.vstack([self._jacp[:, self.dofs], self._jacr[:, self.dofs]])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + lam, err)
            step = np.abs(dq).max()
            if step > self.max_step:
                dq *= self.max_step / step
            q = np.clip(q + dq, self.low, self.high)
        self._set(q)
        err = self._error(pos, rot)
        return q, float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:]))


def _prompt(instruction: str) -> str:
    """The checkpoint was trained on captions with no closing period."""
    return instruction.strip().rstrip(".").strip()


def _crop_aspect(image: np.ndarray, aspect: tuple[int, int]) -> np.ndarray:
    """Centre-crop ``(H, W, 3)`` to the width:height ``aspect``."""
    h, w = image.shape[:2]
    if w * aspect[1] > h * aspect[0]:
        cw = h * aspect[0] // aspect[1]
        x0 = (w - cw) // 2
        return image[:, x0 : x0 + cw]
    ch = w * aspect[1] // aspect[0]
    y0 = (h - ch) // 2
    return image[y0 : y0 + ch]


def _command_rows(commands: list[dict]) -> np.ndarray:
    """Stack upstream's bimanual commands to ``(T, 2, 13)``: ``xyz3 | R9 row-major | grip1`` per arm."""
    rows = np.empty((len(commands), len(SIDES), 13))
    for t, command in enumerate(commands):
        for a, side in enumerate(SIDES):
            rows[t, a, :12] = np.asarray(command[f"robot_command.{side}"]["pose"], dtype=np.float64)
            rows[t, a, 12] = float(command[f"target_grip.{side}"])
    return rows


def _upsample(rows: np.ndarray, factor: int) -> np.ndarray:
    """Linear interpolation between consecutive rows: ``N`` rows -> ``(N - 1) * factor + 1``."""
    if factor <= 1 or len(rows) < 2:
        return rows
    t = np.arange((len(rows) - 1) * factor + 1) / factor
    i = np.minimum(t.astype(int), len(rows) - 2)
    w = (t - i)[:, None]
    return rows[i] * (1.0 - w) + rows[i + 1] * w
