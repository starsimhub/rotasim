"""Exp 178 diagnostic: sweep sus_after_1 downward from the anchored best fit with all other parameters fixed; report cohort log-lik, anchor VE, anchor log-lik. Usage: profile_sus1.py <infnum|agebinned> <prior|noprior>. A fixed-other-parameters sweep, not a profile likelihood (no re-optimisation)."""
import os, sys, json
os.environ['MX_MODEL'], os.environ['MX_PRIOR'] = sys.argv[1], sys.argv[2]
import numpy as np
import run_one_fit as M
r = [json.loads(l) for l in open(M.HERE / f'outputs/fits_mexico_{sys.argv[1]}_{sys.argv[2]}.jsonl')][0]; bp = r['best_params']
print('best sus_after_1', bp['sus_after_1'], 'sus_r2', bp['sus_r2'], 'sus_r3', bp['sus_r3'], flush=True)
for v in [1.0, 0.9, 0.8, 0.7, 0.5, 0.3]:
    x = [dict(bp, sus_after_1=v)[n] for n in M.B.PARAM_NAMES]; ll = M.loglik(x); ve = M.anchor_ve(x)
    print(f'sus_after_1={v}: cohort loglik={ll:.2f} anchorVE={ve:.3f} anchor_ll={-0.5 * ((ve - 0.7) / 0.097) ** 2:.2f}', flush=True)
