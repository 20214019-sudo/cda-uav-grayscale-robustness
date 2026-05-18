# calc_stats_v8n_5seeds.py
import numpy as np
from scipy import stats

baseline = [0.755, 0.746, 0.783, 0.760, 0.743]  # seed42, 0, 1, 2, 3
cda      = [0.785, 0.750, 0.790, 0.790, 0.780]  # seed42, 0, 1, 2, 3

t, p = stats.ttest_ind(baseline, cda)
print(f"V8N Baseline: {np.mean(baseline):.3f}±{np.std(baseline):.3f}")
print(f"V8N CDA:      {np.mean(cda):.3f}±{np.std(cda):.3f}")
print(f"p값: {p:.3f}")