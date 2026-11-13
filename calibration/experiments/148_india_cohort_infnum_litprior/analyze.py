"""Exp 148: India (Vellore/TN) cohort infnum with literature priors vs the exp59 unconstrained India infnum fit (different composite: logL not comparable)."""
import json, pathlib, importlib.util
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
_s = importlib.util.spec_from_file_location('a146', EXPS / '146_infnum_literature_priors_hasso/analyze.py'); A = importlib.util.module_from_spec(_s); _s.loader.exec_module(A)
fits = A.rd(HERE / 'outputs/fits_india_cohort_infnum_litprior.jsonl')
b = max(A.rd(EXPS / '59_india_ode_infnum_comparison/outputs/seed_runs.jsonl'), key=lambda q: q['best_logL']); bp = b['best_params']
s1, s2, s3 = bp['sus_after_1'], bp['sus_after_1'] * bp['sus_r2'], bp['sus_after_1'] * bp['sus_r2'] * bp['sus_r3']; om = [bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']]
base = dict(sigma=[1.0, s1, s2, s3], order_mult=om, mat_mean_d=float('nan'), base_beta=float(np.exp(bp['log_base_beta'])),
            desc=f"exp59 India infnum best of 6 (seed {b['seed']}): logL {b['best_logL']:.2f} (older composite, not comparable), sigma {[round(v,2) for v in [1,s1,s2,s3]]}, P(symp) {[round(v,2) for v in om]}; maternal duration not recomputed")
A.summarize({'India Vellore/TN cohort': (fits, base)}, HERE, 'exp148')
