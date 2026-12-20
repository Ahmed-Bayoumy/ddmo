# Benchmark Results And Discussion

This page reports the benchmark described in {doc}`benchmark_setup`: 6120 fits of six configurations on 51 outputs of seven engineering problems, with 5 random training samples at each of 4 training-set sizes. `Ensemble` combines LS, RBF and Kriging; `Ensemble+RF` adds RandomForest with the same settings as the standalone forest. Kriging uses no random restarts and both ensembles use three folds, matching the dashboard's Fast training settings. The benchmark retains its cubic RBF and measures individual model fits, not the complete dashboard workflow. All numbers are medians over seeds on the fixed test split unless stated otherwise. The 4080 unaffected fits come from the earlier run; the 2040 forest-containing fits were rerun with the current forest. Every figure is generated from the combined `BM/results/forest-quality-combined/raw_results.csv` by `BM/make_doc_figures.py`.

## Key findings

:::{admonition} Summary
:class: note

1. **Performance depends on the model.** With 400 samples, Kriging and the default ensemble meet all three criteria on **33 of 51 outputs**, versus **32** for Ensemble+RF and **17** for RandomForest ({numref}`fig-bm-pass-matrix`).
2. **Accuracy comes early for Kriging.** It passes 19 outputs with 50 samples and 31 with 200 ({numref}`fig-bm-sample-efficiency`).
3. **Adding the forest changes predictions, not necessarily for the better.** At $n = 400$, Ensemble+RF improves median $R^2$ on 24 outputs and decreases it on 26, compared with the default ensemble; one is unchanged.
4. **Sensitivity varies.** At $n = 400$ the median seed-to-seed standard deviation of test $R^2$ is 0.0025 for Kriging, 0.0032 for the default ensemble and 0.0146 for RandomForest ({numref}`fig-bm-seeds`).
5. **Cost and accuracy trade off.** At $n = 400$, median fit and scoring times range from about 1 ms for LS to 13.3 s for Ensemble+RF, measured in separate parallel batches ({numref}`fig-bm-cost`).
6. **Difficult outputs remain.** Heavy-tailed truss responses, cylinder outputs near a singularity and three non-smooth location outputs are not reliably reproduced by these configurations.
:::

(airfoil-self-noise)=
## Airfoil self-noise holdout check

Separately from the seven generated problems, the supplied `AirfoilSelfNoise.csv`
contains the following dataset:

> Brooks, T., Pope, D., & Marcolini, M. (1989). *Airfoil Self-Noise* [Dataset].
> UCI Machine Learning Repository. <https://doi.org/10.24432/C5VW2C>.
> Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The supplied file converts the original whitespace-delimited data to CSV and
adds column headers; its numeric values and row order match the UCI data.
The dataset is licensed separately from DDMO's GPL-3.0-or-later software.
If redistributing the data, retain the attribution and license link and identify
any changes, as required by CC BY 4.0.
It has 1,503 rows, five inputs (`f`, `alpha`, `c`, `U_infinity`, `delta`) and
target `SSPL`. Using 1,127 rows for training and 376 for testing, the current
50-tree forest gave the following test $R^2$:

| Split and model seed | `max_features="sqrt"` | `max_features=0.8` |
|---|---:|---:|
| 0 | 0.9233 | 0.9391 |
| 7 | 0.9182 | 0.9372 |
| 42 | 0.9386 | 0.9419 |

These are random row splits, not grouped or external validation. On this machine,
sequential fit times were approximately 8.1–8.8 seconds for `"sqrt"` and
10.3–10.8 seconds for `0.8`. They are not comparable to the parallel timings
below. The CSV was supplied separately and is not included in this repository.
Given that file, the check can be repeated as follows:

```python
import numpy as np
import pandas as pd
from ddmo import RandomForest

data = pd.read_csv("AirfoilSelfNoise.csv")
X = data[["f", "alpha", "c", "U_infinity", "delta"]].to_numpy()
y = data["SSPL"].to_numpy()
for seed in (0, 7, 42):
    indices = np.random.default_rng(seed).permutation(len(y))
    n_train = int(0.75 * len(y))
    train, test = indices[:n_train], indices[n_train:]
    for features in ("sqrt", 0.8):
        model = RandomForest(random_state=seed, max_features=features).fit(X[train], y[train])
        print(seed, features, model.score(X[test], y[test]))
```

## Random Forest reference comparison

The README's NACA airfoil showcase uses a logarithmic error axis. At 400 samples,
the forest's plotted NRMSE is **0.0348**, not 0.08–0.10. The plotted value is
the median across seeds of the median NRMSE across the five outputs.

On the same training subsets and fixed test set, DDMO was compared with
scikit-learn 1.10.0's `RandomForestRegressor`. Both used 50 bootstrap trees,
`max_features=0.8`, unlimited depth and minimum leaf size 1. The seed also
controls each model's randomness, but the implementations use different random
number generators and therefore do not construct identical trees.

| Training samples | DDMO median NRMSE | scikit-learn median NRMSE |
|---|---:|---:|
| 25 | 0.1119 | 0.1071 |
| 50 | 0.0849 | 0.0866 |
| 100 | 0.0608 | 0.0639 |
| 200 | 0.0445 | 0.0449 |
| 400 | 0.0348 | 0.0348 |

For comparison, three-fold cross-validation on each 400-row training subset
selected among 50 or 100 trees, feature fractions 0.5, 0.8 or 1.0, and a
minimum leaf size of 1 or 2 (not every combination). The tuned scikit-learn
median was 0.0340. A DDMO forest with 100 trees and all features, guided by
those training-fold selections, scored 0.0345; individual outputs can improve
or worsen. These results do not establish that either setting is best for
another dataset.

Accuracy is comparable here, but training speed is not. For the `Cp_min`
output at 400 samples, three sequential single-threaded fits on this machine
had median times of about 0.93 seconds for DDMO and 0.05 seconds for
scikit-learn with the matched 50-tree settings; the 100-tree DDMO setting took
about 2.45 seconds. These illustrative timings depend on hardware and workload.

To repeat the 400-sample comparison from the repository root, install the
benchmark extra and `scikit-learn`, then run:

```python
import sys
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from ddmo import RandomForest

sys.path.insert(0, "BM")
import benchmark as bm

data = bm.load_dataset("aero_naca4_airfoil_panel", bm.HERE / "datasets")
scores = {"DDMO": [], "scikit-learn": []}
for seed in range(5):
    indices = np.random.default_rng(seed).permutation(len(data.X_train))[:400]
    per_seed = {name: [] for name in scores}
    for j in range(len(data.outputs)):
        y = data.Y_train[indices, j]
        mean, std = y.mean(), y.std() or 1.0
        models = {
            "DDMO": RandomForest(n_estimators=50, max_features=0.8, random_state=seed),
            "scikit-learn": RandomForestRegressor(
                n_estimators=50, max_features=0.8, random_state=seed, n_jobs=1
            ),
        }
        for name, model in models.items():
            model.fit(data.X_train[indices], (y - mean) / std)
            prediction = model.predict(data.X_test) * std + mean
            per_seed[name].append(bm.score(data.Y_test[:, j], prediction)["nrmse"])
    for name in scores:
        scores[name].append(np.median(per_seed[name]))
for name, values in scores.items():
    print(name, np.median(values))
```

## Overall pass rates

```{figure} figures/benchmarks/pass_matrix.png
:name: fig-bm-pass-matrix
:alt: Heatmap of the fraction of outputs passing all criteria for each model and dataset.
:width: 100%

Outputs passing all three criteria at $n = 400$ (median over 5 seeds), per model and dataset. A tick marks a dataset passed in full.
```

{numref}`fig-bm-pass-matrix` summarizes the verdict. RBF, Kriging and both ensembles pass the airfoil, pin fin and heat exchanger in full. RandomForest does not pass any dataset in full.

| Model | Outputs passing (of 51) | Datasets passed in full (of 7) | Mean rank by test $R^2$ |
|---|---|---|---|
| `Kriging` | **33** | 3 | **1.96** |
| `Ensemble` | **33** | 3 | 2.25 |
| `Ensemble+RF` | 32 | 3 | 2.18 |
| `RBF` | 27 | 3 | 4.49 |
| `LS` | 20 | 1 | 5.18 |
| `RandomForest` | 17 | 0 | 4.94 |

Mean rank compares all six configurations per output using median test $R^2$; lower is better. Kriging has the highest median $R^2$ on 29 outputs, the default ensemble on 5, Ensemble+RF on 14, LS on 1 and RandomForest on 2. {numref}`fig-bm-r2-heatmap` resolves this output by output.

```{figure} figures/benchmarks/r2_heatmap.png
:name: fig-bm-r2-heatmap
:alt: Heatmap of median test R-squared for each of the 51 outputs and six configurations, grouped by dataset.
:width: 80%

Median test $R^2$ for all 51 outputs at $n = 400$, grouped by dataset. Bold cells with a tick pass all three criteria. Values below 0 are shown at the lightest color.
```

## Learning curves

```{figure} figures/benchmarks/overview_r2.png
:name: fig-bm-overview
:alt: Small multiples of mean test R-squared versus training samples for each dataset and model.
:width: 100%

Test $R^2$ averaged over each dataset's outputs against the number of training samples. The solid line is the mean over seeds, the dashed line the median, and the band ±1 standard deviation.
```

Most dataset-averaged curves improve with more data, although some dip between adjacent sizes ({numref}`fig-bm-overview`). The median across seeds of the dataset-averaged $R^2$ at $n = 400$ is:

| Dataset | LS | RBF | Kriging | RandomForest | Ensemble | Ensemble+RF |
|---|---|---|---|---|---|---|
| `aero_naca4_airfoil_panel` | 0.953 | 0.992 | 0.999 | 0.952 | 0.998 | 0.998 |
| `heat_pin_fin` | 0.968 | 0.994 | 0.998 | 0.929 | 0.998 | 0.998 |
| `heat_counterflow_hx_entu` | 0.925 | 0.971 | 0.985 | 0.888 | 0.985 | 0.984 |
| `struct_thick_cylinder_lame` | 0.775 | 0.824 | 0.942 | 0.838 | 0.944 | 0.945 |
| `aero_finite_wing_liftingline` | 0.890 | 0.913 | 0.931 | 0.910 | 0.945 | 0.946 |
| `heat_2d_plate_conduction_fdm` | 0.718 | 0.686 | 0.832 | 0.798 | 0.843 | 0.864 |
| `struct_10bar_truss_fem` | 0.499 | 0.538 | 0.709 | 0.668 | 0.707 | 0.750 |

The quadratic LS curves flatten below Kriging on the cylinder, heat exchanger and plate, while the interpolating models continue to improve. The forest-inclusive ensemble has higher dataset-averaged $R^2$ than the default ensemble on the truss and plate, but lower values on several smooth problems. The gap between mean and median curves at small $n$ shows sensitivity to the training sample.

## Sample efficiency

```{figure} figures/benchmarks/sample_efficiency.png
:name: fig-bm-sample-efficiency
:alt: Number of outputs meeting the R-squared threshold and all criteria against training samples, per model.
:width: 100%

Number of outputs (of 51) with median $R^2 \ge 0.9$ (left) and passing all three criteria (right), as a function of training-set size.
```

{numref}`fig-bm-sample-efficiency` is the most direct evidence for the premise that surrogates can be built from few samples:

| Training samples | 50 | 100 | 200 | 400 |
|---|---|---|---|---|
| `Kriging` (all criteria) | 19 | 26 | 31 | 33 |
| `Ensemble` (all criteria) | 18 | 26 | 31 | 33 |
| `Ensemble+RF` (all criteria) | 18 | 26 | 31 | 32 |
| `RBF` (all criteria) | 13 | 19 | 22 | 27 |
| `LS` (all criteria) | 12 | 15 | 17 | 20 |
| `RandomForest` (all criteria) | 1 | 6 | 9 | 17 |

Kriging reaches 31 of its final 33 passes with **200 samples** and 19 with 50. The untuned forest gains passes as the sample size grows, but meets fewer criteria than the other configurations at each size.

With the earlier forest implementation and `"sqrt"` feature sampling, 11 outputs
passed at $n = 400$. The revised implementation and `0.8` default pass those
same 11 plus 6 more on the paired samples.

## Accuracy versus training cost

```{figure} figures/benchmarks/accuracy_vs_cost.png
:name: fig-bm-cost
:alt: Outputs passing all criteria against median fit time per output, one line per model with points for each training size.
:width: 85%

Outputs passing all criteria against the median fit time per output. Each line follows one model through $n = 50, 100, 200, 400$.
```

Median fit and scoring times at $n = 400$ were about **1 ms for LS**, **16 ms for RBF**, **6.47 s for RandomForest**, **2.56 s for Kriging**, **4.18 s for Ensemble** and **13.29 s for Ensemble+RF**. At $n = 200$, they were approximately 0.0006, 0.0033, 3.06, 0.16, 0.23 and 9.80 s respectively.

:::{note}
Times include fitting, prediction and scoring on the test set. They were measured with eight concurrent workers and one BLAS thread per worker, and are not end-to-end dashboard timings. The forest-containing configurations and the other configurations were measured in separate batches with different workloads, so their times are not directly comparable. Results depend on the hardware and workload. Kriging uses likelihood optimization with an analytic gradient ({numref}`alg-kriging-mle`).
:::

The ensembles refit their members to calculate cross-validated weights. Timing comparisons are affected by the concurrent workload and task scheduling, and should not be read as isolated latency measurements.

## The ensemble as a default

```{figure} figures/benchmarks/ensemble_vs_experts.png
:name: fig-bm-ensemble
:alt: Box plots of the ensemble R-squared minus the best and worst single-expert R-squared, per training size.
:width: 100%

Difference between the ensemble's median test $R^2$ and that of its best (left) and worst (right) single expert, one value per output. Boxes span the interquartile range; the black line is the median and the diamond the mean.
```

The weighted ensemble combines LS, RBF and Kriging with weights proportional to their inverse cross-validated MSE ({doc}`theory`). {numref}`fig-bm-ensemble` compares it with its own experts:

- **Against the best expert** (left), at $n = 400$ the default ensemble is within 0.02 $R^2$ on **48 of 51 outputs (94%)**.
- **Against the worst expert** (right), the ensemble generally improves on the least accurate member.

The figure compares the default three-member ensemble only. For Ensemble+RF, the corresponding figure against its four experts is 49 of 51 outputs within 0.02 $R^2$ of the best member. Compared with the default ensemble, adding the forest improves 24 outputs and reduces 26; its largest improvement is 0.117 on the plate's $y_{T_{\max}}$, which still fails the acceptance criteria. These results do not guarantee the best member selection for a new problem.

## Stability across training samples

```{figure} figures/benchmarks/seed_variability.png
:name: fig-bm-seeds
:alt: Median standard deviation of test R-squared across seeds against training samples, per model.
:width: 85%

Standard deviation of test $R^2$ across the 5 random training samples, median over the 51 outputs.
```

The spread across seeds reflects both the selected training sample and the model's seeded randomness ({numref}`fig-bm-seeds`). For Kriging, the median standard deviation of $R^2$ falls from 0.055 at $n = 50$ to 0.0025 at $n = 400$; for the default ensemble it falls from 0.059 to 0.0032, and for RandomForest from 0.071 to 0.015. At $n = 50$, quadratic LS has a median standard deviation of 0.14.

## Per-problem discussion

### Smooth problems: pin fin, heat exchanger, airfoil

```{figure} figures/benchmarks/learning_curves_heat_pin_fin.png
:name: fig-bm-lc-fin
:alt: Learning curves of R-squared, NRMSE and NMAX for the pin-fin dataset.
:width: 100%

Pin fin: learning curves of the three metrics, averaged over the 5 outputs.
```

On the pin fin, all configurations except RandomForest pass every output ({numref}`fig-bm-lc-fin`). On the heat exchanger and airfoil, RBF, Kriging and both ensembles pass every output. RandomForest passes 4 of 5 fin outputs, 2 of 6 exchanger outputs and 4 of 5 airfoil outputs.

### Cylinder: closed form, but rational

```{figure} figures/benchmarks/boxplots_struct_thick_cylinder_lame.png
:name: fig-bm-box-cyl
:alt: Box plots of R-squared, NRMSE and NMAX per output of the thick-cylinder dataset at 400 samples.
:width: 100%

Thick cylinder: spread over seeds of each metric per output at $n = 400$.
```

The Lamé solution is exact and smooth, yet LS and RBF pass none of its 8 outputs ({numref}`fig-bm-box-cyl`). The stresses are rational functions of the radii that are strongly curved near thin walls, which a quadratic can't follow, and the cubic RBF needs more points to resolve them. Kriging fits the hoop, axial and displacement outputs to $R^2 \ge 0.987$, and the ensemble to $R^2 \ge 0.979$. The remaining three failures (von Mises, Tresca and safety factor, $R^2 \approx 0.85$–$0.87$ in log space) all share the factor $p_i - p_o$ that vanishes inside the sampled domain (see {doc}`benchmark_setup`), and they also fail NMAX near that singularity. Von Mises and Tresca have identical scores because, at the bore, one is a constant multiple of the other.

### Truss: the high-dimensional case

```{figure} figures/benchmarks/boxplots_struct_10bar_truss_fem.png
:name: fig-bm-box-truss
:alt: Box plots of R-squared, NRMSE and NMAX per output of the 10-bar truss dataset at 400 samples.
:width: 100%

10-bar truss: spread over seeds of each metric per output at $n = 400$.
```

With 14 inputs, the truss remains difficult at 400 samples ({numref}`fig-bm-box-truss`). Kriging and the default ensemble pass 3 of 15 outputs, Ensemble+RF passes 2, and RandomForest passes 1. The member stresses and nodal displacements have heavy, **signed** tails that cannot be log-transformed. Ensemble+RF improves the dataset-averaged median $R^2$ from 0.707 to 0.750, but passes fewer outputs than the default ensemble.

### Non-smooth outputs: wing and plate

```{figure} figures/benchmarks/boxplots_heat_2d_plate_conduction_fdm.png
:name: fig-bm-box-plate
:alt: Box plots of R-squared, NRMSE and NMAX per output of the plate-conduction dataset at 400 samples.
:width: 100%

Plate conduction: spread over seeds of each metric per output at $n = 400$. The two location outputs are non-smooth by construction.
```

The location outputs $x_{T_{\max}}$, $y_{T_{\max}}$ and $\eta_{c_{l,\max}}$ are piecewise constant, jumping between grid points, and **no configuration passes them** ({numref}`fig-bm-box-plate`). RandomForest has the highest median $R^2$ on $y_{T_{\max}}$ (0.641), but still fails the criteria. The other plate outputs pass for RBF, Kriging and both ensembles; RandomForest passes two of the seven plate outputs.

## Why outputs fail

Of the 306 (configuration, output) pairs, 144 fail. Of those, 139 fail the $R^2$ threshold, 139 fail the worst-case NMAX threshold and 16 fail NRMSE. More than one threshold can fail for the same pair:

- **Heavy or signed tails** (truss stresses and displacements, cylinder equivalent stresses): a small number of extreme test points carry most of the variance.
- **Discontinuities** (the three location outputs): none of these fitted configurations meets all thresholds.
- **Model form** (LS): a global quadratic saturates on rational or exponential responses.

A good NRMSE combined with a poor $R^2$ or NMAX warrants investigating the error distribution, particularly tails and jumps.

## Threats to validity

- **Noise-free data.** All datasets are deterministic, so the benchmark measures approximation error only. With noisy data, interpolating models (RBF, Kriging with a tiny nugget) need regularization. Adding 1–5% output noise, as the dataset README suggests, is a natural extension.
- **Fixed, untuned configurations.** One setting per model is used for all problems. Per-problem tuning may improve some results. The cubic RBF differs from the dashboard's default.
- **Single-output fitting.** Each of the 51 outputs has its own surrogate. Correlations between outputs of the same problem are not exploited.
- **Fixed test split.** Seeds vary the training sample and the model's internal randomness, not the test set. The test sets are large (135–573 points), so test-sampling noise is small compared with the effects discussed here.
- **Timing under load.** Times were measured with eight concurrent processes (see the note in the section on training cost above).

## Conclusion

The benchmark supports the premise of DDMO with evidence rather than anecdote:

- Kriging and the default ensemble pass 33 of 51 outputs at 400 samples.
- RandomForest passes 17 outputs; the forest-inclusive ensemble passes 32.
- RBF and LS have lower reported median fit times, while the ensembles are close to their best member on most outputs; timing comparisons are limited by the separate workloads.

These results apply to the stated configurations and datasets; different member choices, tuning, noise or larger training sets may change the ranking.

## Complete per-dataset figures

The learning curves and box plots for all seven datasets, in the same format as the figures above.

### Learning curves

```{figure} figures/benchmarks/learning_curves_aero_naca4_airfoil_panel.png
:alt: Learning curves for the airfoil dataset.
:width: 100%

Airfoil panel method.
```

```{figure} figures/benchmarks/learning_curves_aero_finite_wing_liftingline.png
:alt: Learning curves for the finite-wing dataset.
:width: 100%

Finite wing (lifting line).
```

```{figure} figures/benchmarks/learning_curves_struct_10bar_truss_fem.png
:alt: Learning curves for the truss dataset.
:width: 100%

10-bar truss.
```

```{figure} figures/benchmarks/learning_curves_struct_thick_cylinder_lame.png
:alt: Learning curves for the thick-cylinder dataset.
:width: 100%

Thick cylinder.
```

```{figure} figures/benchmarks/learning_curves_heat_2d_plate_conduction_fdm.png
:alt: Learning curves for the plate-conduction dataset.
:width: 100%

Plate conduction.
```

```{figure} figures/benchmarks/learning_curves_heat_counterflow_hx_entu.png
:alt: Learning curves for the heat-exchanger dataset.
:width: 100%

Counter-flow heat exchanger.
```

### Box plots at $n = 400$

```{figure} figures/benchmarks/boxplots_aero_naca4_airfoil_panel.png
:alt: Box plots per output for the airfoil dataset.
:width: 100%

Airfoil panel method.
```

```{figure} figures/benchmarks/boxplots_aero_finite_wing_liftingline.png
:alt: Box plots per output for the finite-wing dataset.
:width: 100%

Finite wing (lifting line).
```

```{figure} figures/benchmarks/boxplots_heat_pin_fin.png
:alt: Box plots per output for the pin-fin dataset.
:width: 100%

Pin fin.
```

```{figure} figures/benchmarks/boxplots_heat_counterflow_hx_entu.png
:alt: Box plots per output for the heat-exchanger dataset.
:width: 100%

Counter-flow heat exchanger.
```
