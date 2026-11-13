"""Exp 147: Bangladesh MAL-ED cohort infnum with literature priors vs the unconstrained exp102 fit (bd_infnum_freetake)."""
import json, glob, pathlib, sys, importlib.util
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
_s = importlib.util.spec_from_file_location('a146', EXPS / '146_infnum_literature_priors_hasso/analyze.py'); A = importlib.util.module_from_spec(_s); _s.loader.exec_module(A)
fits = A.rd(HERE / 'outputs/fits_bangladesh_cohort_infnum_litprior.jsonl')
b = max(A.rd(glob.glob(str(EXPS / '102*/outputs/seed_runs_bd_infnum_freetake.jsonl'))[0]), key=lambda q: q['joint_logL']); bp = b['best_params']
s1, s2, s3 = bp['sus_after_1'], bp['sus_after_1'] * bp['sus_r2'], bp['sus_after_1'] * bp['sus_r2'] * bp['sus_r3']
base = dict(sigma=[1.0, s1, s2, s3], order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']], mat_mean_d=float('nan'), base_beta=float(np.exp(bp['log_base_beta'])),
            desc=f"exp102 bd_infnum_freetake best of 6 (seed {b['seed']}): joint logL {b['joint_logL']:.2f}, NH logL {b['nh_logL']:.2f}, course take {b['course_take']:.3f}, sigma {[round(v,2) for v in [1,s1,s2,s3]]}, P(symp) {[round(v,2) for v in [bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']]]}; maternal duration not recomputed")
A.summarize({'Bangladesh MAL-ED cohort': (fits, base)}, HERE, 'exp147')
