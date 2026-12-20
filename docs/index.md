<div class="ddmo-home-logo" role="img" aria-label="DDMO">
  <img class="brand-light" src="_static/logo-light.png" alt="">
  <img class="brand-dark" src="_static/logo-dark.png" alt="">
</div>

# An open-source framework for efficient data-driven models for optimization.

<div class="ddmo-hero">
  <p class="lead">
    DDMO fits data-driven models to sampled data for prediction and optimization.
    Compare models, evaluate their accuracy and export the fitted results.
  </p>
  <div class="actions">
    <a class="ddmo-button primary" href="guide.html">Get started</a>
    <a class="ddmo-button" href="api.html">API reference</a>
  </div>
</div>

## Why use DDMO?

<div class="ddmo-cards ddmo-features">
  <div class="ddmo-feature">
    <svg class="ddmo-card-icon" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <path d="M4 26h24M5 22c4-12 8-12 12-5s7 5 10-7"/>
      <circle cx="7" cy="18" r="2"/><circle cx="17" cy="17" r="2"/><circle cx="26" cy="12" r="2"/>
    </svg>
    <h3>Choose a model</h3>
    <p>Fit polynomial, radial basis function, Kriging, random forest or weighted ensemble models with one interface.</p>
  </div>
  <div class="ddmo-feature">
    <svg class="ddmo-card-icon" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <path d="M5 26h22M7 23l7-7 5 3 7-11M20 8h6v6"/>
    </svg>
    <h3>Use gradients</h3>
    <p>Compute analytic prediction gradients for supported models in gradient-based optimization.</p>
  </div>
  <div class="ddmo-feature">
    <svg class="ddmo-card-icon" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <path d="M4 9c5 0 7 6 12 6s7-6 12-6M4 16c5 0 7 6 12 6s7-6 12-6M4 23c5 0 7 6 12 6s7-6 12-6"/>
    </svg>
    <h3>Estimate uncertainty</h3>
    <p>Use Kriging predictions with standard errors to assess uncertainty at new points.</p>
  </div>
  <div class="ddmo-feature">
    <svg class="ddmo-card-icon" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <rect x="4" y="5" width="24" height="22" rx="2"/>
      <path d="M4 11h24M9 22v-6M15 22v-8M21 22v-4"/>
    </svg>
    <h3>Compare and export</h3>
    <p>Train models in the dashboard, inspect validation metrics and export fitted models.</p>
  </div>
  <div class="ddmo-feature">
    <svg class="ddmo-card-icon" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <path d="M5 7h22M8 7l6 8v9l4 2V15l6-8"/>
      <circle cx="7" cy="24" r="2"/><circle cx="25" cy="24" r="2"/>
    </svg>
    <h3>Screen features</h3>
    <p>Identify redundant input columns before fitting a surrogate model.</p>
  </div>
  <div class="ddmo-feature">
    <svg class="ddmo-card-icon" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <rect x="4" y="5" width="24" height="22" rx="2"/>
      <path d="M4 12h24M12 12v15M18 20l2 2 4-5"/>
    </svg>
    <h3>Assess generalization</h3>
    <p>Use holdout metrics and cross-validation to evaluate model predictions.</p>
  </div>
</div>

## Documentation

<div class="ddmo-cards">
  <a class="ddmo-card" href="guide.html">
    <svg class="ddmo-card-icon" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <path d="M5 6h8c2 0 3 1 3 3v18c0-2-1-3-3-3H5zM27 6h-8c-2 0-3 1-3 3v18c0-2 1-3 3-3h8z"/>
      <path d="M8 11h5M8 15h5M19 11h5M19 15h5"/>
    </svg>
    <strong>User guide</strong>
    <span class="desc">Install DDMO and fit a surrogate model.</span>
  </a>
  <a class="ddmo-card" href="theory.html">
    <svg class="ddmo-card-icon" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <circle cx="7" cy="16" r="3"/><circle cx="25" cy="8" r="3"/><circle cx="25" cy="24" r="3"/>
      <path d="M10 16h6M16 16l6-8M16 16l6 8"/>
    </svg>
    <strong>Theory &amp; algorithms</strong>
    <span class="desc">Model definitions and training algorithms.</span>
  </a>
  <a class="ddmo-card" href="backend.html">
    <svg class="ddmo-card-icon" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <ellipse cx="16" cy="7" rx="10" ry="4"/>
      <path d="M6 7v17c0 2 4.5 4 10 4s10-2 10-4V7M6 15c0 2 4.5 4 10 4s10-2 10-4"/>
    </svg>
    <strong>Backend</strong>
    <span class="desc">Data loading, model evaluation and ranking.</span>
  </a>
  <a class="ddmo-card" href="tutorials.html">
    <svg class="ddmo-card-icon" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <rect x="4" y="6" width="24" height="20" rx="2"/>
      <path d="M8 12l4 4-4 4M15 20h8"/>
    </svg>
    <strong>Tutorials</strong>
    <span class="desc">Examples of model comparison, feature selection and optimization.</span>
  </a>
  <a class="ddmo-card" href="benchmark_results.html">
    <svg class="ddmo-card-icon" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <path d="M5 5v22h23M10 22v-6h4v6M17 22V9h4v13M24 22v-9h4v9"/>
    </svg>
    <strong>Benchmarks</strong>
    <span class="desc">Results from seven engineering problems.</span>
  </a>
  <a class="ddmo-card" href="api.html">
    <svg class="ddmo-card-icon" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <path d="M12 8L5 16l7 8M20 8l7 8-7 8M18 5l-4 22"/>
    </svg>
    <strong>API reference</strong>
    <span class="desc">Classes and functions for models, data and persistence.</span>
  </a>
</div>

```{toctree}
:maxdepth: 2
:caption: Contents
:hidden:

guide
theory
backend
tutorials
api
```

```{toctree}
:maxdepth: 2
:caption: Benchmarks
:hidden:

benchmark_setup
benchmark_results
```

## Build locally

Install the documentation dependencies and build the HTML site:

```bash
pip install -e ".[docs,ui,test]"
sphinx-build -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in a browser after a successful build.
