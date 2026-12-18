"""CMU-AIRe Optimist adapter for bimanual YAM (github.com/MaxSobolMark/Optimist).

Runs upstream's native runtime (``optimist.inference.OptimistRuntime``, the
``optimist-robotics`` wheel built from the checkout) in process, with one candidate and
no value scoring. Optimist is an end-effector policy: it reads each arm's grasp pose
(xyz, xyzw quaternion, opening; left base frame) and returns a 90-step absolute chunk
at 30 Hz, ``[90, 20]``. The Colosseum yam contract is 14 joints in and 14 absolute
joint targets out, so this adapter converts on both sides with upstream's own
``optimist.inference.calibration.RigCalibration`` (its rig client's FK/IK over the
I2RT YAM URDF), driven by a rig profile (``rig``, upstream's ``rigs/*.json`` format):

* state: joints -> ``[1, 16]`` grasp poses. Grippers are already openings in [0, 1]
  (1 = open), so the calibration endpoints are closed 0 and open 1.
* actions: the chunk is solved from the current joints by upstream's IK (the rig client's
  ``JointBridge.decode``). Upstream rejects the whole chunk if any step does not converge;
  this adapter keeps the best-effort joints, clipped to the URDF limits, and logs the
  problem on stderr (``optimist: IK found no joint solution ...``). The all-zero YAM
  pose is a singularity where every step fails.
* history: Optimist needs 1.5 s of measured camera and pose history at <= 0.2 s spacing.
  The server sends one frame per ``/act``, so the history is that frame repeated:
  ``history_ticks`` copies at 30 Hz. The model therefore sees a still scene and no
  recent motion. Upstream's rig client streams real frames instead.

``policy`` options in the YAML:

* ``checkpoint``: the local CMU-AIRe/Optimist snapshot (a verified package directory).
* ``cache_dir``: where ``setup.sh optimist`` prepared the converted LTX-2.5 assets.
* ``rig``: the rig profile JSON (only ``name`` and ``arms`` are read).
* ``image_fields``: request image field -> Optimist camera role (``top``,
  ``left_wrist``, ``right_wrist``).
* ``seed``, ``history_ticks`` (default 47: 1.53 s at 30 Hz), ``next_task`` (optional
  second half of the Now/Next prompt, default none).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from robocolosseum.config import AppConfig
from robocolosseum.policies.base import BasePolicyAdapter

ROLES = ("top", "left_wrist", "right_wrist")
FPS = 30.0


class OptimistAdapter(BasePolicyAdapter):
    def __init__(self, config: AppConfig) -> None:
        self.policy_cfg = config.policy
        opts = self.policy_cfg.options
        self.cache_dir = Path(opts["cache_dir"])
        self.rig = Path(opts["rig"])
        self.image_fields = dict(opts["image_fields"])
        if sorted(self.image_fields.values()) != sorted(ROLES):
            raise ValueError(f"image_fields must map to {ROLES}, got {self.image_fields}")
        self.seed = int(opts.get("seed", 0))
        self.history_ticks = int(opts.get("history_ticks", 47))
        self.next_task = opts.get("next_task")
        self.runtime: Any = None

    def load(self) -> None:
        from optimist.inference.calibration import RigCalibration
        from optimist.inference.observation import ObservationHistory
        from optimist.inference.runtime import OptimistRuntime

        self.runtime = OptimistRuntime.from_pretrained(
            str(self.policy_cfg.checkpoint),
            num_candidates=1,
            seed=self.seed,
            cache_dir=self.cache_dir,
            local_files_only=True,
        )
        self.calibration = RigCalibration(self.rig, gripper_closed=(0.0, 0.0), gripper_open=(1.0, 1.0))
        self.history = ObservationHistory(self.runtime.metadata)

    def predict(self, observation: Any) -> np.ndarray:
        obs = observation.state
        joints = np.array(obs.joints, dtype=np.float32).reshape(-1)  # a copy: request arrays are read-only
        if joints.size != 14:
            raise ValueError(f"state has {joints.size} values, expected 14")
        joints[[6, 13]] = np.clip(joints[[6, 13]], 0.0, 1.0)

        state = self.calibration.request_state(joints).astype(np.float32)[None]
        images = {}
        for field, role in self.image_fields.items():
            image = np.asarray(getattr(obs, field))
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"{field} must be uint8 RGB (H, W, 3), got {image.dtype} {image.shape}")
            images[f"observation.images.{role}"] = np.ascontiguousarray(image.transpose(2, 0, 1))[None]
        tick: dict[str, Any] = {"observation.state": state, "task": [observation.instruction.strip()], **images}
        if self.next_task:
            tick["next_task"] = [str(self.next_task)]

        # One frame per request: fill the 1.5 s window with copies of it.
        self.history.reset()
        for k in range(self.history_ticks):
            self.history.append({**tick, "timestamp": np.array([k / FPS], dtype=np.float64)})
        prediction = self.runtime.predict(self.history.request())
        return self._joint_targets(np.asarray(prediction["actions"], dtype=np.float32), joints)

    def _joint_targets(self, actions: np.ndarray, joints: np.ndarray) -> np.ndarray:
        """``RigCalibration.joint_targets`` without rejecting the chunk: upstream raises when any step's IK does
        not converge (e.g. every step near the all-zero YAM pose, a singularity). Keep the IK's best joints,
        clipped to the URDF limits, and report the problem on stderr."""
        if actions.shape != (90, 20) or not np.isfinite(actions).all():
            raise ValueError(f"expected a finite [90, 20] chunk, got {actions.shape}")
        actions = actions.copy()
        actions[:, 18:] = np.clip(actions[:, 18:], 0.0, 1.0)
        bridge = self.calibration._bridge
        result = bridge.decode(actions, self.calibration._measured(joints))
        if result.problem:
            print(f"optimist: {result.problem}", file=sys.stderr)
        targets = np.asarray(result.targets, dtype=np.float32).copy()
        lower, upper = bridge.arms.joint_limits.T
        for columns in bridge.arms.arm_slices.values():
            targets[:, columns] = np.clip(targets[:, columns], lower, upper)
        targets[:, [6, 13]] = np.clip(targets[:, [6, 13]], 0.0, 1.0)
        return targets
