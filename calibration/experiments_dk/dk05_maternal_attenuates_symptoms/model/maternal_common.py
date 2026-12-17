"""Exp 102 shared helpers: maternal fraction, n-dose course take, and the p_U solver (independence default).
Generalises exp101's two-dose versions to any number of doses."""
import math
import numpy as np
from scipy.optimize import brentq

N_MAT_STAGES = 6


def frac_maternal(mean_duration_days, t_days, k=N_MAT_STAGES):
    """P(still in the k-stage Erlang maternal compartment at t)."""
    x = k * t_days / mean_duration_days
    return sum(math.exp(-x) * x ** i / math.factorial(i) for i in range(k))


def course_take(p_U, m, mean_duration_days, dose_ages_days):
    """Average n-dose seroconversion 1 - E[prod_k (1 - p_k)], p_k = m*p_U if maternally immune at dose k else p_U.
    Maternal status is monotone, so P(first j doses fall in M) = F(t_j) - F(t_{j+1}), F = frac_maternal."""
    t = sorted(dose_ages_days); n = len(t)
    F = [1.0] + [frac_maternal(mean_duration_days, x) for x in t] + [0.0]   # F[0]=1, F[1..n], F[n+1]=0 (placeholder)
    pM = m * p_U
    fail = 0.0
    for j in range(n + 1):                      # j = number of doses given while maternally immune
        prob = (F[j] - F[j + 1]) if j < n else F[n]
        if j == 0:
            prob = 1.0 - F[1]
        fail += prob * (1 - pM) ** j * (1 - p_U) ** (n - j)
    return 1.0 - fail


def solve_p_U(T, m, mean_duration_days, dose_ages_days):
    """p_U such that the average course seroconversion = T. Returns (p_U, feasible, T_achieved)."""
    t_max = course_take(1.0, m, mean_duration_days, dose_ages_days)
    if t_max < T:
        return 1.0, False, t_max
    return brentq(lambda p: course_take(p, m, mean_duration_days, dose_ages_days) - T, 0.0, 1.0), True, T


def make_shim(maternal_simulate_cohort, schedule_days, T=0.6, m=0.43, apply_schedule=None):
    """Drop-in for a site worker's simulate_cohort: unvaccinated calls pass through; vaccinated calls ignore the
    worker's per-dose `take`/schedule and use the per-course pin (independence default): p_U solved from the cohort's own
    maternal duration, p_M = m * p_U, schedule = `schedule_days`. Raises ValueError if course take T is unreachable."""
    schedule = list(schedule_days)               # schedule that defines the course pin (p_U solved over ALL these doses)
    applied = list(apply_schedule) if apply_schedule else schedule   # doses actually given (e.g. first dose only)

    def shim(cp, max_age_months=40.0, n_eval=800, dose_ages_days=None, coverage=0.0, take=0.0, **kw):
        if not dose_ages_days:
            return maternal_simulate_cohort(cp, max_age_months=max_age_months, n_eval=n_eval)
        mean_d = N_MAT_STAGES / cp.rate_M
        p_U, feasible, T_ach = solve_p_U(T, m, mean_d, schedule)
        if not feasible:
            raise ValueError(f'course take {T} unreachable at m={m}, maternal mean {mean_d:.0f} d (max {T_ach:.3f})')
        return maternal_simulate_cohort(cp, max_age_months=max_age_months, n_eval=n_eval, dose_ages_days=applied,
                                        coverage=coverage, take=p_U, take_M=m * p_U)
    return shim


class ShimDyn:
    """Like make_shim but the course take T is a mutable attribute (set per evaluation when T is a fitted parameter).
    Each DE worker process evaluates sequentially, so a plain attribute is safe."""
    def __init__(self, maternal_simulate_cohort, schedule_days, m=0.43, T=0.6):
        self.sim = maternal_simulate_cohort; self.schedule = list(schedule_days); self.m = m; self.T = T

    def __call__(self, cp, max_age_months=40.0, n_eval=800, dose_ages_days=None, coverage=0.0, take=0.0, **kw):
        if not dose_ages_days:
            return self.sim(cp, max_age_months=max_age_months, n_eval=n_eval)
        mean_d = N_MAT_STAGES / cp.rate_M
        p_U, feasible, T_ach = solve_p_U(self.T, self.m, mean_d, self.schedule)
        if not feasible:
            raise ValueError(f'course take {self.T:.3f} unreachable at m={self.m}, maternal mean {mean_d:.0f} d (max {T_ach:.3f})')
        return self.sim(cp, max_age_months=max_age_months, n_eval=n_eval, dose_ages_days=self.schedule,
                        coverage=coverage, take=p_U, take_M=self.m * p_U)
