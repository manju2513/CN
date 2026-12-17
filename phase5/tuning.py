"""Per-scenario BO re-tuning for Phase 5 scenarios, with the UNCHANGED Phase 3 procedure.

baselines.static.bayes_opt (GP-EI, Phase 3 search space and budget from config/phase3.yaml) is called as it is;
only the three names it looks up in its module are pointed, for the duration of the call, at Phase 5's:
  scenarios(p3)         -> the Phase 5 scenarios to tune
  tuning_seeds(p3, sc)  -> Phase 5 TUNING seeds (tuning_base + 1000 * scenario index + e; never final-test seeds)
  run_jobs(jobs, ...)   -> controller.evaluate.run_jobs with each job's scenario factors merged into its config
so the algorithm, its random seed, candidate grid, initial design and final choice are byte-for-byte Phase 3's.
"""

from __future__ import annotations

import contextlib

from phase5 import seeds as S
from phase5.matrix import job_p3


@contextlib.contextmanager
def phase5_bo_context(p5, scen: list[dict]):
    import baselines.static as bs
    from controller import evaluate as ev
    saved = (bs.scenarios, bs.tuning_seeds, bs.run_jobs)

    def run_jobs(jobs, workers=None, p3=None, progress=None):
        d = p3.to_dict()
        jobs = [{**j, "p3": job_p3(d, j["scenario"])} for j in jobs]
        return ev.run_jobs(jobs, workers, p3, progress)

    bs.scenarios = lambda p3: list(scen)
    bs.tuning_seeds = lambda p3, sc: S.tuning_seeds(p5, sc)
    bs.run_jobs = run_jobs
    try:
        yield bs
    finally:
        bs.scenarios, bs.tuning_seeds, bs.run_jobs = saved


def retune_bo(p5, p3, mech: str, scen: list[dict], workers: int):
    """-> (history DataFrame, {scenario name: params}). p3.output_dir sets the episode cache (<output_dir>/job_cache)."""
    with phase5_bo_context(p5, scen) as bs:
        return bs.bayes_opt(p3, mech, workers)
