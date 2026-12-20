# Tutorials

(dashboard-quick-tutorial)=
## Dashboard quick tutorial

This example trains two models from a CSV file and exports one for reuse.
From a DDMO source checkout, install the dashboard and start it:

```bash
pip install -e ".[ui]"
ddmo-dashboard
```

Open the address printed in the terminal in your browser. Save the following
sample as `samples.csv`; each row is one observation, with two inputs and one
target:

```text
x1,x2,y
0,0,0
0,1,1
0,2,2
0,3,3
1,0,1
1,1,2
1,2,3
1,3,4
2,0,4
2,1,5
2,2,6
2,3,7
3,0,9
3,1,10
3,2,11
3,3,12
```

1. In **Data**, upload `samples.csv` and set **Target column** to `y`.
   Leave **Feature columns** empty to use `x1` and `x2` in CSV order.
   Keep the default **Test ratio** of `0.25` and **Random state** of `0`.
2. In **Models**, select **LS** and **Random Forest**, and deselect the other
   models. Keep **Fast** training; it uses three CV folds and no random
   Kriging restarts. Expand a model panel to change its settings.
3. Keep **Standard** ranking and select **Train and evaluate**. The leaderboard
   compares the models on held-out data, primarily by test RMSE (lower is
   better). The plots and metrics below it describe the top-ranked model:
   points near the ideal line and residuals near zero indicate closer fits.
4. To try an ensemble, also select **Weighted Ensemble**. Expand its settings,
   select **LS** and **Random Forest** as members, deselect the other members,
   and train again. Members use the settings in their corresponding model
   panels, even when they are not selected as standalone models.
5. Under **Export trained model**, select **LS** and click **Download .pkl**.
   From the download directory, load it in Python and predict using the same
   feature order:

   ```python
   from ddmo import load_model

   bundle = load_model("ddmo_ls_y.pkl")
   print(bundle.feature_names)  # ['x1', 'x2']
   print(bundle.predict([[1.5, 2.5]]))
   ```

Only load `.pkl` files you trust. This small synthetic dataset demonstrates the
workflow; use a larger representative dataset to assess model quality.

If you have an `AirfoilSelfNoise.csv` file with the columns `f`, `alpha`, `c`,
`U_infinity`, `delta` and `SSPL`, you can upload it instead. Select `SSPL` as
the target and the other five columns as features. See {ref}`airfoil-self-noise`
for the dataset citation and license.

## Tutorial 1: Compare surrogate models on sampled data

Train several models on the same dataset and compare their holdout accuracy.

```python
import numpy as np
from ddmo_backend.service import evaluate_models, split_train_test

rng = np.random.default_rng(42)
X = rng.uniform(-1.0, 1.0, size=(80, 2))
y = np.sin(2.5 * X[:, 0]) + 0.5 * X[:, 1] ** 2

X_train, X_test, y_train, y_test = split_train_test(X, y, test_ratio=0.2, random_state=7)
results = evaluate_models(
    ["ls", "rbf", "kriging", "ensemble"],
    params={"random_state": 7},
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
)
```

```{algorithm}
:name: alg-model-comparison

\begin{algorithm}
\caption{Model comparison tutorial workflow}
\begin{algorithmic}[1]
\Require $X \in \mathbb{R}^{n \times d}$, $y \in \mathbb{R}^n$, $\mathcal{M} = \{\text{LS}, \text{RBF}, \text{Kriging}, \text{Ensemble}\}$, $\rho = 0.2$
\Ensure $\mathcal{M}$ sorted by holdout error
\State $(X_{\mathrm{tr}}, X_{\mathrm{te}}, y_{\mathrm{tr}}, y_{\mathrm{te}}) \gets$ \Call{Split}{$X, y, \rho$}
\For{$m \in \mathcal{M}$}
    \State $\widehat{f}_m \gets \mathcal{A}_m(X_{\mathrm{tr}}, y_{\mathrm{tr}})$
    \State $e_m \gets y_{\mathrm{te}} - \widehat{f}_m(X_{\mathrm{te}})$
    \State $\mathrm{RMSE}_m \gets \lVert e_m \rVert_2 / \sqrt{n_{\mathrm{te}}}, \quad R^2_m \gets 1 - \lVert e_m \rVert_2^2 \,/\, \lVert y_{\mathrm{te}} - \bar{y}_{\mathrm{te}}\mathbf{1} \rVert_2^2$
\EndFor
\State \Return $\operatorname{argsort}_{m \in \mathcal{M}}\, \mathrm{RMSE}_m$
\end{algorithmic}
\end{algorithm}
```

## Tutorial 2: Feature screening before surrogate fitting

When input columns are redundant, screen them before fitting the surrogate:

```python
import numpy as np
from ddmo import CollinearityFilter, Kriging

rng = np.random.default_rng(1)
a, b, c = rng.normal(size=(3, 100))
X = np.column_stack([a, b, a + b, c])
y = a - c

filter_ = CollinearityFilter(method="vif").fit(X)
model = Kriging().fit(filter_.transform(X), y)
```

## Tutorial 3: Train and export from the dashboard backend

The backend can train a model and package it for reuse:

```python
from ddmo import save_model
from ddmo_backend.service import build_model

model = build_model("kriging", {"kriging_p": 2.0, "kriging_nugget": 1e-10})
model.fit(X_train, y_train)
save_model(model, "trained_model.pkl", feature_names=["x1", "x2"], target_name="response")
```

## Tutorial 4: Reuse a persisted model

```python
from ddmo import load_model

bundle = load_model("trained_model.pkl")
y_pred = bundle.predict(X_test)
```

## Tutorial 5: Use gradients in an optimizer

```python
import numpy as np
from scipy.optimize import minimize
from ddmo import Kriging

model = Kriging().fit(X_train, y_train)

result = minimize(
    lambda x: model.predict(x[None, :])[0],
    x0=np.zeros(X_train.shape[1]),
    jac=lambda x: model.predict_gradient(x[None, :])[0],
)
```

## Tutorial 6: Use a surrogate with OMADS and DMDO

Fit a DDMO model, keeping its input order consistent with the optimizer or
disciplinary analysis:

```python
import numpy as np
from ddmo import LS

X = np.linspace(-1, 1, 15).reshape(-1, 1)
model = LS(degree=2).fit(X, (X[:, 0] - 0.3) ** 2)

def analysis(x):
    return [float(model.predict(np.asarray(x).reshape(1, -1))[0])]
```

For OMADS, wrap the prediction as an objective and supply constraint values
in the second list (`0.0` means feasible here):

```python
from OMADS import mads

def objective(x):
    return [analysis(x)[0], [0.0]]

result = mads.main({
    "evaluator": {"blackbox": objective},
    "param": {
        "name": "ddmo-example", "baseline": [-0.8], "lb": [-1.0], "ub": [1.0],
        "var_names": ["x"], "scaling": [2.0], "post_dir": "./omads-results",
    },
    "options": {
        "seed": 1, "budget": 60, "tol": 1e-6, "display": False,
        "save_results": False, "is_verbose": False,
        "check_cache": True, "store_cache": True,
    },
    "search": {"type": "sampling", "s_method": "ACTIVE", "ns": 6, "visualize": False},
})[0]
print(result["fmin"])
```

For DMDO, the same `analysis` callable can be used as a disciplinary analysis
blackbox. It returns one value for the single output:

```python
from DMDO import COUPLING_TYPE, DA, variableData

common = {
    "sp_index": 1, "coupling_type": COUPLING_TYPE.UNCOUPLED, "link": None,
    "dim": 1, "baseline": 0.0, "scaling": 2.0, "lb": -1.0, "ub": 1.0,
}
x = variableData(name="x", value=0.2, **common)
y = variableData(name="y", value=0.0, **common)
discipline = DA(inputs=[x], outputs=[y], blackbox=analysis, links=None, coupling_type=None)
discipline.run()
print(y.value)
```

Install OMADS or DMDO separately in the environment where the script runs.
If OMADS raises `UnicodeEncodeError` when writing its progress bar on Windows,
enable UTF-8 output before starting Python. In PowerShell:

```powershell
$env:PYTHONIOENCODING = "utf-8"
python your_script.py
```

For an editable DDMO installation, source changes are loaded immediately, but
package metadata and extras are refreshed only after reinstalling. From the
DDMO checkout, run `python -m pip install -e ".[ui]"` in the intended
environment (or use `-e .` without the dashboard). For example:

```powershell
conda run -n dmdo-spiky python -m pip install -e ".[ui]"
```
