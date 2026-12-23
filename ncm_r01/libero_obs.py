# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
# Part of NCM R0.1 (inference only). See LICENSE and NOTICE.
"""The observation NCM R0.1 expects, built from a LIBERO (robosuite) observation as openpi's LIBERO example builds it.
quat2axisangle is robosuite's conversion (MIT licence, see NOTICE)."""
import math

import numpy as np


def quat2axisangle(quat):
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def observation(obs) -> dict:
    """LIBERO observation -> {"image", "wrist_image", "state"} for NCMR01.plan (both images rotated 180 degrees)."""
    return {"image": np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
            "wrist_image": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
            "state": np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                     obs["robot0_gripper_qpos"]]).astype(np.float32)}
