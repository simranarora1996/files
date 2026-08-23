"""
Posterior contraction analysis: a global (prior-to-posterior) identifiability
diagnostic, complementing validate_recovery.py's SBC/coverage and
sensitivity_analysis.py's LOCAL one-at-a-time sensitivity around each
participant's fitted posterior mean.

Where sensitivity_analysis.py asks "how much does the fit move if I perturb
one parameter a little around a participant's already-fitted value",
this module asks a different, prior-wide question: for a held-out
validation set drawn from the FULL prior, how much does each parameter's
posterior actually shrink relative to the prior, and is that shrinkage
centered on the true value? This is the z-score / posterior-contraction
diagnostic of Schad, Betancourt & Vasishth (2021, "Toward a principled
Bayesian workflow"):

    contraction_i = 1 - var(posterior_i) / var(prior_i)
    z_i           = (posterior_mean_i - theta_true_i) / posterior_sd_i

Reading the scatter (contraction on x, z-score on y), per parameter:
  - contraction -> 1, |z| small : the data are highly informative about this
    parameter and the posterior recovers the truth well (good).
  - contraction -> 1, |z| large : the posterior is confidently WRONG --
    tight but biased (the case worth flagging).
  - contraction -> 0            : the data barely update the prior for this
    parameter at these settings (weak identifiability); a large |z| here is
    less concerning, since the posterior is close to the prior anyway.

Because A's prior is NOT itself Uniform (A = frac * b, with frac ~
Uniform(0.01, 0.9) and b ~ Uniform(0.5, 5) -- see
rdm_dr_simulator.PRIOR_RANGES / A_FRACTION_RANGE / sample_prior), prior
variance is estimated empirically by Monte Carlo from sample_prior rather
than assumed analytically, so this works unchanged for all 5 PARAM_NAMES.

Reuses validate_recovery.py's validation-set generation and posterior
sampling helpers (same (theta_true, posterior_samples) shape) instead of
duplicating them.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rdm_dr_simulator import PARAM_NAMES, sample_prior
from validate_recovery import (
    generate_validation_set, get_posterior_samples,
    _normalize_theta, _normalize_posterior_samples, _param_labels,
)


def estimate_prior_variance(n_prior_samples=200_000, seed=0):
    """Monte Carlo prior variance per PARAM_NAMES dimension (empirical --
    see module docstring for why A's prior isn't analytically Uniform)."""
    rng = np.random.default_rng(seed)
    theta = sample_prior(n_prior_samples, rng=rng)
    return theta.var(axis=0)  # (5,), PARAM_NAMES order


def posterior_contraction(theta_true, posterior_samples, prior_var=None):
    """Per validation-dataset, per-parameter z-score and posterior
    contraction (Schad et al., 2021).

    Returns (z_score, contraction), each (n_datasets, n_params).
    """
    theta_true = _normalize_theta(theta_true)
    posterior_samples = _normalize_posterior_samples(posterior_samples)
    n_params = min(theta_true.shape[1], posterior_samples.shape[2])

    if prior_var is None:
        prior_var = estimate_prior_variance()
    prior_var = np.asarray(prior_var)[:n_params]

    post_mean = posterior_samples[:, :, :n_params].mean(axis=1)
    post_var = posterior_samples[:, :, :n_params].var(axis=1)
    post_sd = np.sqrt(post_var)

    z_score = np.where(post_sd > 0, (post_mean - theta_true[:, :n_params]) / post_sd, np.nan)
    contraction = 1.0 - post_var / prior_var[None, :]
    return z_score, contraction


def contraction_plot(z_score, contraction, labels=None, out_png="contraction.png"):
    """One panel per parameter: contraction (x) vs. z-score (y), the
    Schad-et-al. "confidently wrong" diagnostic. A horizontal dashed line at
    z=0 marks unbiased; points near the top/bottom-right (high contraction,
    large |z|) are the ones worth investigating."""
    z_score = np.asarray(z_score)
    contraction = np.asarray(contraction)
    n_params = z_score.shape[1]
    labels = labels if labels is not None else PARAM_NAMES[:n_params]

    fig, axes = plt.subplots(1, n_params, figsize=(4 * n_params, 4))
    axes = np.atleast_1d(axes)
    for i, name in enumerate(labels):
        ax = axes[i]
        finite = np.isfinite(z_score[:, i]) & np.isfinite(contraction[:, i])
        ax.scatter(contraction[finite, i], z_score[finite, i], s=10, alpha=0.5)
        ax.axhline(0, color="k", ls="--", lw=1)
        ax.set_xlim(-0.05, 1.05)
        ax.set_xlabel(f"posterior contraction ({name})")
        if i == 0:
            ax.set_ylabel("posterior z-score")
        ax.set_title(name)
    plt.suptitle("Posterior contraction vs. z-score (Schad et al., 2021)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print(f"Saved {out_png}")


def run_contraction_analysis(approximator, n_datasets=200, n_obs=300,
                              num_posterior_samples=1000, seed=0,
                              out_png="contraction.png",
                              out_csv="contraction_summary.csv"):
    """Draws a held-out validation set from the full prior (same convention
    as validate_recovery.run_all), gets the trained network's posterior for
    each, and reports/plots contraction + z-score per parameter."""
    theta_true, data = generate_validation_set(n_datasets=n_datasets, n_obs=n_obs, seed=seed)
    posterior_samples = get_posterior_samples(approximator, data, num_samples=num_posterior_samples)
    labels = _param_labels(theta_true, posterior_samples)
    n_params = len(labels)

    prior_var = estimate_prior_variance()
    z_score, contraction = posterior_contraction(theta_true, posterior_samples, prior_var=prior_var)
    z_score, contraction = z_score[:, :n_params], contraction[:, :n_params]

    print("Posterior contraction summary (Schad et al., 2021):")
    rows = []
    for i, name in enumerate(labels):
        med_c = float(np.nanmedian(contraction[:, i]))
        med_abs_z = float(np.nanmedian(np.abs(z_score[:, i])))
        frac_low_contraction = float(np.mean(contraction[:, i] < 0.1))
        frac_high_abs_z = float(np.mean(np.abs(z_score[:, i]) > 2.5))
        print(f"  {name:5s}  median contraction = {med_c:.3f}   "
              f"median |z| = {med_abs_z:.3f}   "
              f"frac(contraction<0.1) = {frac_low_contraction:.2%}   "
              f"frac(|z|>2.5) = {frac_high_abs_z:.2%}")
        rows.append({
            "param": name,
            "median_contraction": med_c,
            "median_abs_z": med_abs_z,
            "frac_low_contraction": frac_low_contraction,
            "frac_high_abs_z": frac_high_abs_z,
        })

    contraction_plot(z_score, contraction, labels=labels, out_png=out_png)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")
    return z_score, contraction


if __name__ == "__main__":
    import bayesflow as bf  # noqa: F401  registers ContinuousApproximator for keras load
    import keras
    approximator = keras.saving.load_model("rdm_dr_approximator1.keras")
    run_contraction_analysis(approximator)
