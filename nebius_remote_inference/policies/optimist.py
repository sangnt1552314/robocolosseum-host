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
* actions: the first ``runtime.max_horizon`` rows are solved from the current joints by upstream's
  IK and checked as its rig client checks them (every step solved, within the URDF limits, no
  jump). A chunk that fails is sampled again, 20 times as in upstream's client, then the request
  fails with ``RejectedChunk``. The all-zero YAM pose is a singularity where every step fails.
* history: Optimist needs 1.5 s of measured camera and pose history. The Client sends all 45 past
  states and 16 past frames per camera, at the steps Optimist samples. They are timed by control
  step: the arms hold still while a request is pending. The first request of a trial has no
  history, and the arms are still, so the current frame and pose are repeated.

``policy`` options in the YAML:

* ``checkpoint``: the local CMU-AIRe/Optimist snapshot (a verified package directory).
* ``cache_dir``: where ``setup.sh optimist`` prepared the converted LTX-2.5 assets.
* ``rig``: the rig profile JSON (only ``name`` and ``arms`` are read).
* ``image_fields``: request image field -> Optimist camera role (``top``,
  ``left_wrist``, ``right_wrist``).
* ``seed``, ``next_task`` (optional second half of the Now/Next prompt, default none).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from nebius_remote_inference.policies import RejectedChunk
from robocolosseum.config import AppConfig
from robocolosseum.policies.base import BasePolicyAdapter

ROLES = ("top", "left_wrist", "right_wrist")
FPS = 30.0
HISTORY_STEPS = 45  # the 1.5 s window
REJECTED_CHUNK_RETRIES = 20  # upstream's --rejected-chunk-retries


class OptimistAdapter(BasePolicyAdapter):
    # Upstream's YAM home pose (_YAM_HOME_JOINTS in its yam_policy_test.py), grippers open.
    warm_up_state = np.array([0, 1.134464, 1.396263, -1.570796, 0, 0, 1] * 2, dtype=np.float32)

    def __init__(self, config: AppConfig) -> None:
        self.policy_cfg = config.policy
        opts = self.policy_cfg.options
        self.cache_dir = Path(opts["cache_dir"])
        self.rig = Path(opts["rig"])
        self.image_fields = dict(opts["image_fields"])
        if sorted(self.image_fields.values()) != sorted(ROLES):
            raise ValueError(f"image_fields must map to {ROLES}, got {self.image_fields}")
        self.seed = int(opts.get("seed", 0))
        self.horizon = config.runtime.max_horizon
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
        # The bridge is what upstream's rig client uses. RigCalibration's own wrappers refuse a joint read
        # slightly past a URDF limit, which the rig client accepts.
        self.bridge = RigCalibration(self.rig, gripper_closed=(0.0, 0.0), gripper_open=(1.0, 1.0))._bridge
        self.history = ObservationHistory(self.runtime.metadata)

    def predict(self, observation: Any) -> np.ndarray:
        joints = np.array(observation.state.joints, dtype=np.float32).reshape(-1)
        if joints.size != 14:
            raise ValueError(f"state has {joints.size} values, expected 14")
        frames = {0: {field: np.asarray(getattr(observation.state, field)) for field in self.image_fields}}
        for field, image in frames[0].items():
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"{field} must be uint8 RGB (H, W, 3), got {image.dtype} {image.shape}")
        past = np.tile(joints, (HISTORY_STEPS, 1))
        if observation.history:
            past = observation.history["state"]
            for field in self.image_fields:
                for lag, image in observation.history["images"][field].items():
                    frames.setdefault(lag, {})[field] = image
        states = np.vstack([past, joints]).astype(np.float32)

        self.history.reset()
        for step, state in enumerate(states):
            lag = len(states) - 1 - step
            frame = frames[min(frames, key=lambda sent: abs(sent - lag))]
            tick: dict[str, Any] = {
                "timestamp": np.array([step / FPS], dtype=np.float64),
                "observation.state": self.bridge.request_state(state).astype(np.float32),
                "task": [observation.instruction.strip()],
            }
            if self.next_task:
                tick["next_task"] = [str(self.next_task)]
            for field, role in self.image_fields.items():
                tick[f"observation.images.{role}"] = np.ascontiguousarray(frame[field].transpose(2, 0, 1))[None]
            self.history.append(tick)

        for _ in range(1 + REJECTED_CHUNK_RETRIES):  # each call draws a new sample
            actions = self.runtime.predict(self.history.request())["actions"][: self.horizon]
            chunk = self.bridge.decode(actions, states[-1])
            if not chunk.problem:
                chunk.targets[:, [6, 13]] = np.clip(chunk.targets[:, [6, 13]], 0.0, 1.0)
                return chunk.targets
            print(f"optimist: rejected chunk: {chunk.problem}", file=sys.stderr)
        raise RejectedChunk(f"{1 + REJECTED_CHUNK_RETRIES} chunks rejected, the last one: {chunk.problem}")
