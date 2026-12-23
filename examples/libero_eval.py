"""Run NCM R0.1 on a LIBERO suite with plain acting, as in our results (needs LIBERO installed).

    python examples/libero_eval.py path/to/NCM-R0.1-weights --suite libero_spatial --episodes 50

Per episode: LIBERO's fixed start state, 10 settling steps with the dummy action (not counted), then at most the suite's
step limit; a plan every 2 steps (PlainActing). Cameras 256 x 256, environment seed 7.
"""
import argparse
import os

import numpy as np

from ncm_r01 import NCMR01, PlainActing
from ncm_r01.libero_obs import observation

LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
DUMMY = [0, 0, 0, 0, 0, 0, -1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--suite", default="libero_spatial", choices=sorted(LIMITS))
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--tasks", default="", help="comma list of task indices (default: all)")
    a = ap.parse_args()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    model = NCMR01(a.weights)
    suite = benchmark.get_benchmark_dict()[a.suite]()
    tasks = [int(t) for t in a.tasks.split(",")] if a.tasks else range(suite.n_tasks)
    wins = runs = 0
    for ti in tasks:
        task = suite.get_task(ti)
        env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                                 camera_heights=256, camera_widths=256)
        env.seed(7)
        states = suite.get_task_init_states(ti)
        for ep in range(a.episodes):
            env.reset()
            obs = env.set_init_state(states[ep % len(states)])
            for _ in range(10):
                obs, _, _, _ = env.step(DUMMY)
            acting, pending, done = PlainActing(2), [], False
            for _ in range(LIMITS[a.suite]):
                if not pending:
                    plan = model.plan([observation(obs)], [task.language])[0]
                    pending = list(acting.take(plan))
                obs, _, done, _ = env.step(pending.pop(0).tolist())
                if done:
                    break
            wins, runs = wins + int(done), runs + 1
            print("task %d episode %d: %s  (%d / %d)" % (ti, ep, "success" if done else "fail", wins, runs), flush=True)
        env.close()
    print("%s: %.1f%% (%d / %d)" % (a.suite, 100.0 * wins / max(runs, 1), wins, runs))


if __name__ == "__main__":
    main()
