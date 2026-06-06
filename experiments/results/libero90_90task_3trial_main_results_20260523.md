# LIBERO-90 90-task x 3-trial Main Results

| Method | Episodes | Success | Trial 1 | Trial 2 | Trial 3 | Mean ? Std | Improvement vs E2 | Log |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| E2 baseline 10k | 270 | 110/270 (40.74%) | 42/90 (46.67%) | 40/90 (44.44%) | 28/90 (31.11%) | 40.74% ? 8.41% | - | `experiments/logs/e2_baseline_eval90_3trial/EVAL-libero_90-vqvla-2026_05_23-00_15_20--e2_baseline_90task_3trial.txt` |
| E3 state-conditioned + E2 warm-start 10k | 270 | 166/270 (61.48%) | 57/90 (63.33%) | 60/90 (66.67%) | 49/90 (54.44%) | 61.48% ? 6.32% | +20.74 pp | `experiments/logs/e3_e2warm_10k_eval90_3trial/EVAL-libero_90-vqvla-2026_05_21-15_37_18--e3_e2warm_10k_90task_3trial.txt` |
| E3 state-conditioned + E2 warm-start 15k | 270 | 158/270 (58.52%) | 57/90 (63.33%) | 55/90 (61.11%) | 46/90 (51.11%) | 58.52% ? 6.51% | +17.78 pp | `experiments/logs/e3_e2warm_15k_eval90_3trial/EVAL-libero_90-vqvla-2026_05_21-14_04_21--e3_e2warm_15k_90task_3trial.txt` |

Best checkpoint: **E3 state-conditioned + E2 warm-start 10k**, 166/270 = 61.48%.
