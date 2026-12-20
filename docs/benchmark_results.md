# Benchmark Results And Discussion

This page reports the benchmark described in {doc}`benchmark_setup`: 4080 fits of four surrogate models on 51 outputs of seven engineering problems, with 5 random training samples at each of 4 training-set sizes. It does not include the random forest. Kriging uses no random restarts and the ensemble uses three folds, matching the dashboard's Fast training settings. The benchmark retains its cubic RBF and measures individual model fits, not the complete dashboard workflow. All numbers are medians over seeds on the fixed test split unless stated otherwise. Every figure is generated from `BM/results/fast/raw_results.csv` by `BM/make_doc_figures.py`.

## Key findings

:::{admonition} Summary
:class: note

1. **A few hundred samples are enough for most outputs.** With 400 samples, Kriging and the ensemble meet all three acceptance criteria on **33 of 51 outputs**. Leaving out the 14-input truss and the three non-smooth outputs, they pass **30 of the remaining 33**. Three of the seven problems are passed in full by at least one model ({numref}`fig-bm-pass-matrix`).
2. **Accuracy comes early.** Kriging already passes 19 outputs with 50 samples and 31 with 200. Beyond 200 samples the gains are small ({numref}`fig-bm-sample-efficiency`).
3. **The ensemble is close to the best expert on most outputs.** At $n = 400$ it is within 0.02 $R^2$ of the best of its three experts on 94% of outputs, and it beats the worst expert on every output from $n = 100$ upwards ({numref}`fig-bm-ensemble`).
4. **Results are stable.** The median seed-to-seed standard deviation of test $R^2$ falls from about 0.05 at $n = 50$ to 0.003 at $n = 400$ for Kriging and the ensemble ({numref}`fig-bm-seeds`).
5. **Cost and accuracy trade off.** LS and RBF fit in milliseconds and pass 20 and 27 outputs. Kriging and the ensemble pass 33 and take a few seconds per output at $n = 400$ in this run ({numref}`fig-bm-cost`).
6. **The failures are informative, not random.** They concentrate on three deliberately non-smooth outputs, on the heavy-tailed member stresses of the 14-input truss, and on quadratic LS for strongly non-polynomial responses. Almost every failure is a tail failure ($R^2$ and worst-case error) rather than a large typical error.
:::

## Overall pass rates

```{figure} figures/benchmarks/pass_matrix.png
:name: fig-bm-pass-matrix
:alt: Heatmap of the fraction of outputs passing all criteria for each model and dataset.
:width: 100%

Outputs passing all three criteria at $n = 400$ (median over 5 seeds), per model and dataset. A tick marks a dataset passed in full.
```

{numref}`fig-bm-pass-matrix` summarizes the verdict. The pin fin is passed in full by all four models, and the heat exchanger and the airfoil by every model except the quadratic LS.

| Model | Outputs passing (of 51) | Datasets passed in full (of 7) | Mean rank by test $R^2$ |
|---|---|---|---|
| `Kriging` | **33** | 3 | **1.47** |
| `Ensemble` | **33** | 3 | 1.67 |
| `RBF` | 27 | 3 | 3.12 |
| `LS` | 20 | 1 | 3.75 |

Kriging has the highest median $R^2$ on 33 outputs, the ensemble on 17 and LS on 1. {numref}`fig-bm-r2-heatmap` resolves this output by output. Every output is fitted to $R^2 > 0.9$ by at least one model, except the three non-smooth location outputs, three cylinder stress outputs (≈ 0.85–0.87) and most truss displacement and stress outputs.

```{figure} figures/benchmarks/r2_heatmap.png
:name: fig-bm-r2-heatmap
:alt: Heatmap of median test R-squared for each of the 51 outputs and 4 models, grouped by dataset.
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

| Dataset | LS | RBF | Kriging | Ensemble |
|---|---|---|---|---|
| `aero_naca4_airfoil_panel` | 0.953 | 0.992 | **0.999** | 0.998 |
| `heat_pin_fin` | 0.968 | 0.994 | **0.998** | **0.998** |
| `heat_counterflow_hx_entu` | 0.925 | 0.971 | **0.985** | **0.985** |
| `struct_thick_cylinder_lame` | 0.775 | 0.824 | 0.942 | **0.944** |
| `aero_finite_wing_liftingline` | 0.890 | 0.913 | 0.931 | **0.945** |
| `heat_2d_plate_conduction_fdm` | 0.718 | 0.686 | 0.832 | **0.843** |
| `struct_10bar_truss_fem` | 0.499 | 0.538 | **0.709** | 0.707 |

Two features stand out. The quadratic LS **saturates**: its curves flatten well below the others on the cylinder, the heat exchanger and the plate, because a degree-2 polynomial can't represent those responses whatever the sample size. The interpolating models (RBF and Kriging) keep improving. Second, the gap between the solid mean and dashed median lines at small $n$ shows that the mean is pulled down by a few poor fits. The median, which the acceptance criteria use, is the more robust summary.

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
| `RBF` (all criteria) | 13 | 19 | 22 | 27 |
| `LS` (all criteria) | 12 | 15 | 17 | 20 |

Kriging reaches 94% of its final pass count (31 of 33) with **200 samples**, and 58% with only 50. Doubling from 200 to 400 samples adds two outputs. For the problems in this suite, the useful budget is therefore in the low hundreds of evaluations, which is affordable even for simulations that take minutes to hours per run.

## Accuracy versus training cost

```{figure} figures/benchmarks/accuracy_vs_cost.png
:name: fig-bm-cost
:alt: Outputs passing all criteria against median fit time per output, one line per model with points for each training size.
:width: 85%

Outputs passing all criteria against the median fit time per output. Each line follows one model through $n = 50, 100, 200, 400$.
```

{numref}`fig-bm-cost` shows the two regimes of the package. Median fit and scoring times at $n = 400$ were about **1 ms for LS**, **22 ms for RBF**, **2.6 s for Kriging** and **4.4 s for the ensemble**. At $n = 50$, Kriging and the ensemble took 12 and 32 ms respectively; at $n = 200$, they took 0.20 and 0.33 s.

:::{note}
Times include fitting, prediction and scoring on the test set. They were measured with eight concurrent workers and one BLAS thread per worker, and are not end-to-end dashboard timings. Results depend on the hardware and workload. Kriging uses likelihood optimization with an analytic gradient ({numref}`alg-kriging-mle`).
:::

The ensemble costs about 1.6–2.8× as much as Kriging in this run, because the cross-validation used to set its weights refits all three experts.

## The ensemble as a default

```{figure} figures/benchmarks/ensemble_vs_experts.png
:name: fig-bm-ensemble
:alt: Box plots of the ensemble R-squared minus the best and worst single-expert R-squared, per training size.
:width: 100%

Difference between the ensemble's median test $R^2$ and that of its best (left) and worst (right) single expert, one value per output. Boxes span the interquartile range; the black line is the median and the diamond the mean.
```

The weighted ensemble combines LS, RBF and Kriging with weights proportional to their inverse cross-validated MSE ({doc}`theory`). {numref}`fig-bm-ensemble` compares it with its own experts:

- **Against the best expert** (left) the median difference is close to zero at every size (between −0.0015 and zero). At $n = 400$ the ensemble is within 0.02 $R^2$ of the best expert on **48 of 51 outputs (94%)** and at least as good on 17 (33%).
- **Against the worst expert** (right) it is better on **98% of outputs at $n = 50$ and on 100% from $n = 100$**, with a median gain of about 0.1 $R^2$.

Which single model is best varies by output. The ensemble tracks the best expert closely on most outputs in this suite, but it does not guarantee the best result on a new problem.

## Stability across training samples

```{figure} figures/benchmarks/seed_variability.png
:name: fig-bm-seeds
:alt: Median standard deviation of test R-squared across seeds against training samples, per model.
:width: 85%

Standard deviation of test $R^2$ across the 5 random training samples, median over the 51 outputs.
```

An engineer builds a surrogate from *one* sample of their model, so the spread across seeds measures how much the result depends on that particular sample ({numref}`fig-bm-seeds`). For Kriging, the median standard deviation of $R^2$ falls from 0.055 at $n = 50$ to 0.0025 at $n = 400$, and for the ensemble from 0.059 to 0.0032. LS is the most sample-sensitive at small $n$ (0.14 at $n = 50$), because a full quadratic (28 coefficients for $d = 6$, 120 for the truss) fitted to 50 points is barely determined. Its variability then flattens at about 0.011, as does RBF's.

## Per-problem discussion

### Smooth problems: pin fin, heat exchanger, airfoil

```{figure} figures/benchmarks/learning_curves_heat_pin_fin.png
:name: fig-bm-lc-fin
:alt: Learning curves of R-squared, NRMSE and NMAX for the pin-fin dataset.
:width: 100%

Pin fin: learning curves of the three metrics, averaged over the 5 outputs.
```

On the pin fin every model passes every output ({numref}`fig-bm-lc-fin`), and Kriging and the ensemble reach $R^2 \approx 0.97$ with only 50 samples. On the heat exchanger and the airfoil, RBF, Kriging and the ensemble pass every output. LS misses three heat-exchanger outputs (the outlet temperatures and the effectiveness, $R^2 \approx 0.88$–0.90) and the airfoil's $C_{p,\min}$ ($R^2 = 0.77$). Those are the most non-polynomial responses: saturation of $\varepsilon(\mathrm{NTU})$ and the suction-peak behaviour of $C_{p,\min}$. These problems represent the typical case the package is designed for: smooth responses over a moderate number of inputs.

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

With 14 inputs, the truss is the problem where 400 samples are clearly not enough ({numref}`fig-bm-box-truss`). The mass, which is bilinear in density and areas, is fitted to $R^2 = 1.000$ by every model, and the always-positive stress in member 1 to $R^2 \ge 0.93$. The other member stresses and the nodal displacements behave like $1/A_e$ in the loaded members, which produces heavy, **signed** tails that can't be log-transformed. For Kriging, the other member stresses have $R^2$ of 0.36–0.84 and the nodal displacements about 0.54, while their NRMSE is 4–8% of the range. The learning curve in {numref}`fig-bm-overview` is still rising at $n = 400$: this problem may need more data, transformed inputs or dimension reduction with {doc}`the collinearity filter <api>`.

### Non-smooth outputs: wing and plate

```{figure} figures/benchmarks/boxplots_heat_2d_plate_conduction_fdm.png
:name: fig-bm-box-plate
:alt: Box plots of R-squared, NRMSE and NMAX per output of the plate-conduction dataset at 400 samples.
:width: 100%

Plate conduction: spread over seeds of each metric per output at $n = 400$. The two location outputs are non-smooth by construction.
```

The location outputs $x_{T_{\max}}$, $y_{T_{\max}}$ and $\eta_{c_{l,\max}}$ are piecewise constant, jumping between grid points, and **no model passes them** ($R^2 \le 0.87$, and as low as −0.76 for $y_{T_{\max}}$). {numref}`fig-bm-box-plate` shows that this doesn't spill over to the other outputs of the same problems: the plate temperatures and heat flows pass for RBF, Kriging and the ensemble, and every other wing output passes for all four models. These outputs were included to confirm that the criteria do reject a surrogate when the target isn't a continuous function of the inputs. They do.

## Why outputs fail

Of the 204 (model, output) pairs, 91 fail. Every one of them fails the $R^2$ threshold, 87 also fail the worst-case NMAX threshold, but **only 11 fail NRMSE**. The typical error is small almost everywhere. What fails is the explained variance and the worst case, both of which are driven by the tails of the response:

- **Heavy or signed tails** (truss stresses and displacements, cylinder equivalent stresses): a small number of extreme test points carry most of the variance.
- **Discontinuities** (the three location outputs): no smooth interpolant can reproduce a jump.
- **Model form** (LS): a global quadratic saturates on rational or exponential responses.

This is also the practical message for users. A good NRMSE combined with a poor $R^2$ or NMAX points to tails or jumps in the data. The remedies are better input and output transformations or more samples in the extreme region, not a different interpolant.

## Threats to validity

- **Noise-free data.** All datasets are deterministic, so the benchmark measures approximation error only. With noisy data, interpolating models (RBF, Kriging with a tiny nugget) need regularization. Adding 1–5% output noise, as the dataset README suggests, is a natural extension.
- **Fixed, untuned configurations.** One setting per model is used for all problems. Per-problem tuning may improve some results. The cubic RBF differs from the dashboard's default.
- **Single-output fitting.** Each of the 51 outputs has its own surrogate. Correlations between outputs of the same problem are not exploited.
- **Fixed test split.** Seeds vary the training sample and the model's internal randomness, not the test set. The test sets are large (135–573 points), so test-sampling noise is small compared with the effects discussed here.
- **Timing under load.** Times were measured with eight concurrent processes (see the note in the section on training cost above).

## Conclusion

The benchmark supports the premise of DDMO with evidence rather than anecdote:

- Across seven engineering problems from three disciplines, a few hundred samples give surrogates that meet strict accuracy criteria on nearly all smooth outputs.
- Kriging is the most accurate and most sample-efficient family.
- RBF and LS are orders of magnitude cheaper to train and remain adequate for the smoother responses.
- The weighted ensemble is close to the best family on most outputs in this suite.

The failures are concentrated where theory predicts them (discontinuities, singular or heavy-tailed responses, and 14 inputs with only 400 samples), and the metrics make those cases visible instead of averaging them away.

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
