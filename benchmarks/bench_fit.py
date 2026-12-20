"""Time and memory of idc.tl.fit and idc.tl.within_donor_test on synthetic data (idc.datasets.make_toy).

    python benchmarks/bench_fit.py stages                      # one fit, time per stage, profile
    python benchmarks/bench_fit.py lodo --n-jobs 1 4 8         # whole LODO per n_jobs, one process each

The default size is 12 donors, 22,596 cells and about 11,600 fitted genes. One fit then needs about 8 GB, and every
parallel fit adds about as much; use --genes to shrink the problem.
"""
import argparse
import cProfile
from collections import defaultdict
import functools
import io
import json
import os
import pstats
import resource
import subprocess
import sys
import threading
import time
import warnings

from threadpoolctl import threadpool_info, threadpool_limits

import idc
from idc import association, datasets, pu, tl, within_donor_nb

KEYS = dict(donor_key="donor", condition_key="condition", case="case", control="control", celltype_key="cell_type")


def cpus():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def peak_gb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e9 if sys.platform == "darwin" else 1e6)


def environment():
    blas = [f"{p['internal_api']} {p['version']} ({p['num_threads']} threads)" for p in threadpool_info()
            if p["user_api"] == "blas"]
    return {"cpus": cpus(), "blas": sorted(set(blas)), "idc": idc.__file__}


def make_data(args):
    return datasets.make_toy(n_donors_case=args.donors, n_donors_control=args.donors,
                             n_cells_per_donor=args.cells_per_donor, n_genes=args.genes, cell_types=["Beta"],
                             mean_scale=args.mean_scale, seed=0)


class Timers:
    def __init__(self):
        self.seconds, self.calls, self.lock = defaultdict(float), defaultdict(int), threading.Lock()

    def add(self, name, seconds):
        with self.lock:
            self.seconds[name] += seconds; self.calls[name] += 1

    def wrap(self, owner, attribute, name):
        original = getattr(owner, attribute)

        @functools.wraps(original)
        def timed(*a, **k):
            start = time.perf_counter()
            try:
                return original(*a, **k)
            finally:
                self.add(name, time.perf_counter() - start)
        setattr(owner, attribute, timed)


def stages(args):
    timers, fits = Timers(), []
    for attribute, name in (("normalize_counts", "normalization"), ("_mean_donor_cpm", "gene selection (CPM)"),
                            ("_low_level_data", "subset cells and genes"), ("fit_idc", "fit_idc"),
                            ("transform_cells", "transform_cells"), ("fit_pu", "fit_pu"), ("score_genes", "score_genes")):
        timers.wrap(tl, attribute, name)
    timers.wrap(pu, "fit_pu_initialization", "  PU initialization")
    timers.wrap(pu, "_fit_logistic", "  PU logistic fits")
    timers.wrap(association, "leading_eigenpairs", "  leading eigenpairs")
    inner = tl.fit_idc
    tl.fit_idc = lambda *a, **k: fits.append(inner(*a, **k)) or fits[-1]
    data = make_data(args)
    profile = cProfile.Profile()
    print(json.dumps({**environment(), "shape": data.shape, "density": round(data.X.nnz / data.n_obs / data.n_vars, 3)}))
    start = time.perf_counter()
    profile.enable()
    model = tl.fit(data, **KEYS, mode="full", return_model=True, verbose=False)
    profile.disable()
    total = time.perf_counter() - start
    execution = fits[0].provenance.execution["stage_runtime_seconds"]
    print(f"\none fit: {total:.1f} s, {len(fits[0].gene_names)} genes, peak memory {peak_gb():.1f} GB")
    for name in timers.seconds:
        print(f"  {name:32s}{timers.seconds[name]:9.2f} s  {timers.calls[name]:3d} calls")
    print("  inside fit_idc:")
    for name, seconds in execution.items():
        print(f"    {name:40s}{seconds:9.2f} s")
    donor = data[data.obs.donor == data.obs.donor.iloc[-1]].copy()
    start = time.perf_counter(); model.predict(donor, "Beta")
    print(f"  score one held-out donor ({donor.n_obs} cells): {time.perf_counter() - start:.2f} s")
    stats = io.StringIO(); pstats.Stats(profile, stream=stats).sort_stats("tottime").print_stats(args.top)
    print("\n".join(stats.getvalue().splitlines()[6:]))

    timers = Timers()
    timers.wrap(within_donor_nb.LeaveGeneOutScores, "__call__", "leave-gene-out scores (evaluate)")
    build = within_donor_nb.LeaveGeneOutScores.from_compact_state
    timers.wrap(within_donor_nb, "joint_binned_de", "auxiliary joint NB model")

    def timed_build(*a, **k):
        begin = time.perf_counter(); out = build(*a, **k)
        timers.add("leave-gene-out scores (build)", time.perf_counter() - begin)
        return out
    within_donor_nb.LeaveGeneOutScores.from_compact_state = timed_build
    profile = cProfile.Profile(); start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # full-model scores: same cost as held-out scores
        profile.runcall(tl.within_donor_test, data, model, celltype="Beta", verbose=False)
    print(f"\nwithin_donor_test: {time.perf_counter() - start:.1f} s, "
          f"{data.uns['idc']['de_info']['Beta']['n_test_genes']} genes")
    for name in timers.seconds:
        print(f"  {name:40s}{timers.seconds[name]:9.2f} s  {timers.calls[name]:3d} calls")
    stats = io.StringIO(); pstats.Stats(profile, stream=stats).sort_stats("tottime").print_stats(args.top)
    print("\n".join(stats.getvalue().splitlines()[6:]))


def lodo_once(args):
    data = make_data(args)
    n_jobs = args.n_jobs[0]
    start, cpu = time.perf_counter(), time.process_time()
    if args.blas_threads:
        with threadpool_limits(limits=args.blas_threads):
            tl.fit(data, **KEYS, n_jobs=n_jobs, verbose=args.verbose)
    else:
        tl.fit(data, **KEYS, n_jobs=n_jobs, verbose=args.verbose)
    wall = time.perf_counter() - start
    print(json.dumps({"n_jobs": n_jobs, "blas_threads": args.blas_threads or "default", "wall_s": round(wall, 1),
                      "busy_cpus": round((time.process_time() - cpu) / wall, 1), "peak_gb": round(peak_gb(), 1)}),
          flush=True)


def lodo(args):
    print(json.dumps(environment()), flush=True)
    for n_jobs in args.n_jobs:
        for blas in (None, max(1, cpus() // n_jobs)) if n_jobs > 1 else (None,):
            command = [sys.executable, __file__, "lodo-once", "--n-jobs", str(n_jobs), "--genes", str(args.genes),
                       "--cells-per-donor", str(args.cells_per_donor), "--donors", str(args.donors),
                       "--mean-scale", str(args.mean_scale)]
            command += ["--blas-threads", str(blas)] if blas else []
            command += ["--verbose"] if args.verbose else []
            if subprocess.run(command).returncode:
                print(f"n_jobs={n_jobs} failed (out of memory?)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["stages", "lodo", "lodo-once"])
    parser.add_argument("--n-jobs", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--blas-threads", type=int, help="lodo-once only: limit the BLAS threads of each fit")
    parser.add_argument("--genes", type=int, default=12450, help="simulated genes (about 93%% pass min_cpm)")
    parser.add_argument("--cells-per-donor", type=int, default=1883)
    parser.add_argument("--donors", type=int, default=6, help="donors per group")
    parser.add_argument("--mean-scale", type=float, default=0.4, help="sets the count density (about 0.19)")
    parser.add_argument("--top", type=int, default=12, help="stages: profile lines")
    parser.add_argument("--verbose", action="store_true")
    arguments = parser.parse_args()
    {"stages": stages, "lodo": lodo, "lodo-once": lodo_once}[arguments.what](arguments)
