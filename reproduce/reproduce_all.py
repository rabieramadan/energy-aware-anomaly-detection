#!/usr/bin/env python3
"""Run every reproduction driver in sequence and report pass/fail.

Each driver loads a shipped seqbank (data/seqbanks/*.npz), re-runs its
experiment, writes a CSV to results_repro/, and self-checks against the paper.

Usage:
    python reproduce/reproduce_all.py            # all
    python reproduce/reproduce_all.py r02 r03    # a subset by prefix

Wall time on a laptop CPU: ~10-15 min total (r06 cross-condition is the
longest at ~3 min; r01 severity ~2 min; the rest are under a minute each).
"""
import os, sys, subprocess, glob, time

HERE = os.path.dirname(os.path.abspath(__file__))
drivers = sorted(glob.glob(os.path.join(HERE, "r[0-9][0-9]_*.py")))
if len(sys.argv) > 1:
    want = tuple(sys.argv[1:])
    drivers = [d for d in drivers if os.path.basename(d).startswith(want)]
else:
    # r08 (Deep SVDD) needs PyTorch, which the classical-stack env does not.
    # It is skipped in the default sweep; run it explicitly in a torch env:
    #     python reproduce/reproduce_all.py r08     (requires torch)
    # or   python reproduce/r08_deep_svdd.py
    skipped = [d for d in drivers if os.path.basename(d).startswith("r08")]
    drivers = [d for d in drivers if d not in skipped]
    if skipped:
        print("Note: skipping r08_deep_svdd.py (needs PyTorch); run it separately "
              "in a torch env.\n")

env = dict(os.environ, PYTHONPATH=HERE)
print(f"Running {len(drivers)} reproduction drivers\n" + "=" * 50)
results = {}
for d in drivers:
    name = os.path.basename(d)
    print(f"\n>>> {name}")
    t0 = time.time()
    r = subprocess.run([sys.executable, d], env=env,
                       capture_output=True, text=True)
    out = r.stdout + r.stderr
    checks = [l for l in out.splitlines() if "[OK ]" in l or "[XX ]" in l]
    for l in checks:
        print("   " + l.strip())
    passed = all("[OK ]" in l for l in checks) and r.returncode == 0 and checks
    results[name] = "PASS" if passed else ("FAIL" if checks else "RAN")
    print(f"   -> {results[name]}  [{time.time()-t0:.0f}s]")

print("\n" + "=" * 50 + "\nSUMMARY")
for k, v in results.items():
    print(f"  {k:30s} {v}")
n_pass = sum(v == "PASS" for v in results.values())
print(f"\n{n_pass}/{len(results)} drivers reproduced the paper values within tolerance.")
