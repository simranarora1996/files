"""
Step 9: Local (one-at-a-time) sensitivity analysis.

Two complementary local sensitivity analyses, both anchored on each
participant's ALREADY-FITTED posterior mean (posterior_summary.csv) rather
than swept across the full (much wider) prior -- this is the empirically
relevant region for the participants actually fit in this project.

Part A -- simulator-behavior sensitivity (pure numpy, no BayesFlow needed):
    Sweeps each of the 5 parameters one at a time around a participant's
    fitted center, holding the other 4 fixed, and tracks how simulator
    outputs (accuracy, P(DR), DRT shape, RT) respond. Answers: which
    parameter, perturbed locally, most strongly moves the quantities the
    project's headline finding is about (P(DR) over-prediction, DRT shape)?

Part B -- posterior/fit-robustness sensitivity (needs the trained
    approximator): perturbs each parameter by +-1 posterior SD, re-simulates,
    and re-runs the TRAINED network's posterior to see whether the shift
    lands on the perturbed parameter's own posterior mean (good local
    identifiability) or leaks into a different parameter's estimate
    (confounding). Answers: is the v_e/b/A trade-off visible in the
    posterior pairplots (posterior_pairs_S1.png etc.) and in
    validate_recovery.py's RMSE table actually quantifiable as a local
    response matrix, and which parameter is worst-identified?

`A` is not itself free in the prior -- it's `A = frac * b`,
`frac ~ Uniform(0.01, 0.9)` (rdm_dr_simulator.PRIOR_RANGES /
A_FRACTION_RANGE), enforcing A < b. Both parts therefore sweep in
(v_c, v_e, b, frac, t0) space and convert to (v_c, v_e, b, A, t0) only
immediately before calling the simulator, so A < b holds at every swept
point automatically.

Only participants S1 and S2 are analyzed: in double_responding_data.csv,
S2/S3/S4 are byte-identical rows, so S3/S4 would just duplicate S2.

Part A has no BayesFlow dependency and runs in any environment (see this
project's README for the same "what runs where" convention); Part B is
skipped if no approximator is passed in.
"""

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from rdm_dr_simulator import PARAM_NAMES, PRIOR_RANGES, A_FRACTION_RANGE, simulate_batch
from posterior_predictive import empirical_cdf_summary

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SENSITIVITY_PARTICIPANTS = ("S1", "S2")  # S3/S4 are byte-identical to S2 in
                                          # double_responding_data.csv -- skipped.

# Sweeps happen in (v_c, v_e, b, frac, t0) space, NOT (v_c, v_e, b, A, t0):
# A = frac * b is enforced everywhere else in this project (sample_prior,
# prior_fn) to keep A < b valid, so sweeping "frac" (holding b fixed) is the
# only way to locally perturb the starting-point width without ever
# producing an invalid A >= b.
SWEEP_PARAM_NAMES = ["v_c", "v_e", "b", "frac", "t0"]
SWEEP_PRIOR_BOUNDS = {
    "v_c": PRIOR_RANGES["v_c"],
    "v_e": PRIOR_RANGES["v_e"],
    "b": PRIOR_RANGES["b"],
    "frac": A_FRACTION_RANGE,
    "t0": PRIOR_RANGES["t0"],
}

# Part B's response-matrix rows (what was perturbed, in the true independent
# generative directions) and columns (the network's native posterior-mean
# output, PARAM_NAMES) don't line up name-for-name at index 3: perturbing
# "frac" (holding b fixed) is the valid way to move the starting-point
# width, but the network's posterior is reported in terms of "A" -- so row 3
# asks "if frac shifted (b fixed), how did the posterior mean of A move?"
ROW_TICK_LABELS = ["v_c", "v_e", "Δb", "Δfrac", "t0"]
COL_TICK_LABELS = list(PARAM_NAMES)  # ["v_c", "v_e", "b", "A", "t0"]

QOI_NAMES = ["accuracy", "p_dr", "p_dr_given_correct", "p_dr_given_error",
             "mean_rt", "mean_drt", "drt_skew_proxy"]
QOI_LABELS = {
    "accuracy": "Accuracy",
    "p_dr": "P(double response)",
    "p_dr_given_correct": "P(DR | correct)",
    "p_dr_given_error": "P(DR | error)",
    "mean_rt": "Mean RT (s)",
    "mean_drt": "Mean DRT (s)",
    "drt_skew_proxy": "DRT skew proxy",
}

DEFAULT_SD_MULTIPLES = np.linspace(-2.0, 2.0, 9)  # -2, -1.5, ..., +1.5, +2 SD

# Colorblind-safe categorical palette, fixed order, never cycled -- the same
# color means the same parameter in every panel and every participant.
PARAM_COLORS = {
    "v_c": "#2a78d6",
    "v_e": "#008300",
    "b":   "#e87ba4",
    "frac": "#eda100",
    "t0":  "#1baf7a",
}
PARAM_MARKERS = {"v_c": "o", "v_e": "s", "b": "^", "frac": "D", "t0": "v"}

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"
DIVERGING_NEG, DIVERGING_MID, DIVERGING_POS = "#2a78d6", "#f0efec", "#e34948"


def _style_axis(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRIDLINE, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)


def _nudge_labels(y_values, min_gap):
    """Greedy vertical de-collision for direct end-of-line labels: sort by
    y, push overlapping labels apart by at least min_gap, preserving order."""
    if len(y_values) == 0 or not np.isfinite(min_gap) or min_gap <= 0:
        return np.asarray(y_values, dtype=float)
    order = np.argsort(y_values)
    y_sorted = np.array(y_values, dtype=float)[order]
    for i in range(1, len(y_sorted)):
        if y_sorted[i] - y_sorted[i - 1] < min_gap:
            y_sorted[i] = y_sorted[i - 1] + min_gap
    out = np.empty_like(y_sorted)
    out[order] = y_sorted
    return out


# ---------------------------------------------------------------------------
# Shared: load each participant's fitted center + local scale
# ---------------------------------------------------------------------------

def load_fitted_center(participant, summary_csv="posterior_summary.csv",
                        raw_samples_pkl="posterior_samples_real_data.pkl"):
    """Returns (center, sd), both dicts keyed by SWEEP_PARAM_NAMES (plus an
    extra "A" entry in `sd`/`center`, used only for standardizing Part B's
    response-matrix columns -- see ROW_TICK_LABELS/COL_TICK_LABELS above).

    v_c/v_e/b/t0 come directly from posterior_summary.csv's own
    {name}_mean/{name}_sd columns. frac = A/b has no such column, so its
    mean/sd are derived from the raw posterior draws in raw_samples_pkl
    (empirical mean/std of A_i/b_i per draw) whenever available -- a naive
    delta-method estimate from posterior_summary.csv alone
    (frac_sd = A_sd/b_mean) ignores the substantial positive A-b posterior
    correlation and overstates frac_sd noticeably. Falls back to that
    delta-method estimate (with a warning) only if raw_samples_pkl is
    unavailable.
    """
    df = pd.read_csv(summary_csv)
    matches = df[df["participant"] == participant]
    if matches.empty:
        raise ValueError(f"No posterior summary for participant {participant!r} in {summary_csv}")
    row = matches.iloc[0]

    center = {name: float(row[f"{name}_mean"]) for name in ["v_c", "v_e", "b", "t0"]}
    sd = {name: float(row[f"{name}_sd"]) for name in ["v_c", "v_e", "b", "t0"]}
    center["A"] = float(row["A_mean"])
    sd["A"] = float(row["A_sd"])

    frac_hat = frac_sd = None
    if os.path.exists(raw_samples_pkl):
        with open(raw_samples_pkl, "rb") as f:
            raw = pickle.load(f)
        if participant in raw:
            samples = np.asarray(raw[participant])  # (n_draws, 5), PARAM_NAMES order
            b_col = samples[:, PARAM_NAMES.index("b")]
            a_col = samples[:, PARAM_NAMES.index("A")]
            frac_draws = a_col / b_col
            frac_hat, frac_sd = float(frac_draws.mean()), float(frac_draws.std())

    if frac_hat is None:
        frac_hat = center["A"] / center["b"]
        frac_sd = sd["A"] / center["b"]
        print(f"Warning: could not derive frac=A/b from raw posterior draws for "
              f"{participant!r} ({raw_samples_pkl!r} missing or lacks this participant) "
              f"-- falling back to a delta-method approximation for frac_sd, which "
              f"tends to overstate the true spread since it ignores the A-b "
              f"posterior correlation.")

    center["frac"] = frac_hat
    sd["frac"] = frac_sd
    return center, sd


# ---------------------------------------------------------------------------
# Shared: quantities of interest from a trials array (real or simulated)
# ---------------------------------------------------------------------------

def compute_qois(trials, min_dr_trials=20):
    """trials: array (n_obs, 4) = [rt, correct, dr, drt] -- works on both
    real (fit_real_data.load_participant_data) and simulated
    (rdm_dr_simulator.simulate_batch) trial arrays. Reuses
    posterior_predictive.empirical_cdf_summary for accuracy/P(DR|.) rather
    than reimplementing, and adds the whole-sample RT/DRT summaries it
    doesn't compute."""
    rt, dr, drt = trials[:, 0], trials[:, 2], trials[:, 3]
    cdf = empirical_cdf_summary(trials)
    dr_mask = dr == 1
    n_dr = int(dr_mask.sum())

    out = {
        "accuracy": cdf["correct_prop"],
        "p_dr": float(dr.mean()),
        "p_dr_given_correct": cdf["correct_dr_prop"],
        "p_dr_given_error": cdf["error_dr_prop"],
        "mean_rt": float(rt.mean()),
        "mean_drt": float(drt[dr_mask].mean()) if n_dr else np.nan,
        "n_dr_trials": n_dr,
    }
    if n_dr >= min_dr_trials:
        q10, q50, q90 = np.quantile(drt[dr_mask], [0.1, 0.5, 0.9])
        # Bowley-type skew proxy: >0 = front-loaded (the empirically
        # expected shape), ~0 = flat/uniform (the plain RDM's documented
        # DRT-shape failure mode, see README.md).
        out["drt_skew_proxy"] = (
            float(((q90 - q50) - (q50 - q10)) / (q90 - q10)) if q90 > q10 else np.nan
        )
    else:
        out["drt_skew_proxy"] = np.nan
    return out


# ---------------------------------------------------------------------------
# Part A -- simulator-behavior sensitivity
# ---------------------------------------------------------------------------

def make_sweep_grid(param_name, center, sd, sd_multiples):
    """Local grid for one sweep parameter, in raw units, clipped to that
    parameter's PRIOR range (not its own posterior CI -- the simulator
    prior and trained network are only ever defined out to the prior
    bounds). Returns (clipped_values, raw_values, was_clipped)."""
    sd_multiples = np.asarray(sd_multiples, dtype=float)
    raw_values = center[param_name] + sd_multiples * sd[param_name]
    lo, hi = SWEEP_PRIOR_BOUNDS[param_name]
    clipped_values = np.clip(raw_values, lo, hi)
    was_clipped = ~np.isclose(clipped_values, raw_values)
    return clipped_values, raw_values, was_clipped


def sweep_to_theta(v_c, v_e, b, frac, t0):
    """(n, 5) theta array in PARAM_NAMES order, with A = frac * b -- keeps
    A < b valid for any b in its prior range and any frac in (0.01, 0.9)."""
    v_c, v_e, b, frac, t0 = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(x, dtype=float)) for x in (v_c, v_e, b, frac, t0)))
    A = frac * b
    return np.stack([v_c, v_e, b, A, t0], axis=-1)


def simulator_sensitivity_sweep(center, sd, n_obs, sd_multiples=DEFAULT_SD_MULTIPLES,
                                 dt=0.005, t_max=2.5, dr_window=0.25, seed=0):
    """Local OAT sweep of all 5 parameters through the simulator. Returns a
    tidy long-format DataFrame: one row per (swept_param, sd_multiple), with
    raw/clipped parameter value, was_clipped flag, and every QOI_NAMES
    column. All non-center grid points across all 5 parameters are batched
    into ONE simulate_batch call; the shared center point (sd_multiple==0,
    identical for every parameter by construction) is simulated once and
    reused across all 5 lines.
    """
    rng = np.random.default_rng(seed)
    sd_multiples = np.asarray(sd_multiples, dtype=float)
    zero_idx = int(np.argmin(np.abs(sd_multiples)))

    grids = {p: make_sweep_grid(p, center, sd, sd_multiples) for p in SWEEP_PARAM_NAMES}

    def _center_kwargs(override_param=None, override_val=None):
        kw = {p: center[p] for p in SWEEP_PARAM_NAMES}
        if override_param is not None:
            kw[override_param] = override_val
        return kw

    batch_thetas = [sweep_to_theta(**_center_kwargs())]
    batch_index = [("_center_", zero_idx)]
    for pname in SWEEP_PARAM_NAMES:
        clipped, _, _ = grids[pname]
        for k, val in enumerate(clipped):
            if k == zero_idx:
                continue
            batch_thetas.append(sweep_to_theta(**_center_kwargs(pname, val)))
            batch_index.append((pname, k))

    theta_batch = np.concatenate(batch_thetas, axis=0)
    data = simulate_batch(theta_batch, n_obs=n_obs, dt=dt, t_max=t_max,
                           dr_window=dr_window, rng=rng)

    qois_by_index = {key: compute_qois(data[i]) for i, key in enumerate(batch_index)}
    center_qois = qois_by_index[("_center_", zero_idx)]

    rows = []
    for pname in SWEEP_PARAM_NAMES:
        clipped, raw, was_clipped = grids[pname]
        for k, sd_mult in enumerate(sd_multiples):
            qois = center_qois if k == zero_idx else qois_by_index[(pname, k)]
            row = {
                "swept_param": pname,
                "sd_multiple": sd_mult,
                "raw_value": raw[k],
                "clipped_value": clipped[k],
                "was_clipped": bool(was_clipped[k]),
            }
            row.update({name: qois[name] for name in QOI_NAMES})
            rows.append(row)
    return pd.DataFrame(rows)


def plot_simulator_sensitivity(sweep_df, empirical_qois=None, participant="",
                                out_png=None, axes=None):
    """7-panel small-multiples grid (one per QOI_NAMES), one line per swept
    parameter (fixed color/marker per parameter -- PARAM_COLORS/
    PARAM_MARKERS -- consistent across every panel and every participant).
    Clipped grid points render as hollow markers. Each line is direct-
    labeled at its right edge (5 series in one panel is past the safe
    color-only limit, so direct labels carry identity alongside the shared
    legend). If empirical_qois is given (compute_qois() on this
    participant's REAL trials), draws a dashed reference line per panel.
    """
    standalone = axes is None
    if standalone:
        fig, axes = plt.subplots(2, 4, figsize=(19, 8.5))
    axes_flat = np.ravel(axes)
    fig = axes_flat[0].figure

    for qi, qoi in enumerate(QOI_NAMES):
        ax = axes_flat[qi]
        _style_axis(ax)
        x_max = float(sweep_df["sd_multiple"].max())
        x_min = float(sweep_df["sd_multiple"].min())
        label_entries = []

        for pname in SWEEP_PARAM_NAMES:
            sub = sweep_df[sweep_df["swept_param"] == pname].sort_values("sd_multiple")
            x = sub["sd_multiple"].to_numpy()
            y = sub[qoi].to_numpy()
            clipped = sub["was_clipped"].to_numpy()
            color = PARAM_COLORS[pname]

            ax.plot(x, y, color=color, lw=2, zorder=3)
            ax.scatter(x[~clipped], y[~clipped], color=color, marker=PARAM_MARKERS[pname],
                       s=34, zorder=4, edgecolors="none")
            if clipped.any():
                ax.scatter(x[clipped], y[clipped], facecolors="none", edgecolors=color,
                           marker=PARAM_MARKERS[pname], s=34, zorder=4, linewidths=1.4)

            finite = np.isfinite(y)
            if finite.any():
                label_entries.append((pname, x[finite][-1], y[finite][-1], color))

        if empirical_qois is not None and np.isfinite(empirical_qois.get(qoi, np.nan)):
            ax.axhline(empirical_qois[qoi], color=INK_MUTED, ls="--", lw=1.2, zorder=2)

        if label_entries:
            y_range = np.nanmax(sweep_df[qoi]) - np.nanmin(sweep_df[qoi])
            min_gap = 0.05 * (y_range if np.isfinite(y_range) else 0.0) + 1e-9
            ys = _nudge_labels([e[2] for e in label_entries], min_gap)
            for (pname, x, y, color), y_nudged in zip(label_entries, ys):
                ax.text(x + 0.08, y_nudged, pname, fontsize=8, color=INK_SECONDARY,
                        va="center", ha="left")

        ax.set_title(QOI_LABELS[qoi], fontsize=10, color=INK_PRIMARY, loc="left")
        ax.set_xlabel("SD from fitted value", fontsize=8, color=INK_SECONDARY)
        ax.set_xlim(x_min - 0.15, x_max + 0.6)

    for j in range(len(QOI_NAMES), len(axes_flat)):
        axes_flat[j].axis("off")

    if standalone:
        legend_handles = [Line2D([0], [0], color=PARAM_COLORS[p], marker=PARAM_MARKERS[p],
                                  lw=2, markersize=6, label=p) for p in SWEEP_PARAM_NAMES]
        fig.legend(handles=legend_handles, loc="upper center", ncol=5, fontsize=9,
                   frameon=False, bbox_to_anchor=(0.5, 1.05))
        fig.text(0.5, -0.01, "Dashed gray line = participant's real (empirical) value. "
                 "Hollow markers = perturbation clipped to the prior range.",
                 ha="center", fontsize=8, color=INK_MUTED)
        fig.suptitle(f"Simulator-behavior local sensitivity — {participant}",
                     fontsize=12, color=INK_PRIMARY, y=1.11)
        plt.tight_layout()
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_png}")


def plot_simulator_sensitivity_grid(sweep_dfs, empirical_qois_by_participant,
                                     out_png="sensitivity_simulator_all.png"):
    """Rows = participant, cols = QOI_NAMES (7, +1 blank) -- reuses
    plot_simulator_sensitivity's per-panel logic via axes=..., mirroring
    posterior_predictive.plot_drt_distribution_grid's row-per-participant
    convention."""
    pids = list(sweep_dfs.keys())
    fig, axes = plt.subplots(len(pids), 8, figsize=(19, 4.6 * len(pids)))
    axes = np.atleast_2d(axes)
    for i, pid in enumerate(pids):
        plot_simulator_sensitivity(sweep_dfs[pid], empirical_qois_by_participant.get(pid),
                                   participant=pid, axes=axes[i])
        axes[i, 0].annotate(pid, xy=(-0.4, 0.5), xycoords="axes fraction",
                            fontsize=11, color=INK_PRIMARY, fontweight="bold",
                            ha="center", va="center", rotation=90)

    legend_handles = [Line2D([0], [0], color=PARAM_COLORS[p], marker=PARAM_MARKERS[p],
                              lw=2, markersize=6, label=p) for p in SWEEP_PARAM_NAMES]
    fig.legend(handles=legend_handles, loc="upper center", ncol=5, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.005, "Dashed gray line = participant's real (empirical) value. "
             "Hollow markers = perturbation clipped to the prior range.",
             ha="center", fontsize=8, color=INK_MUTED)
    fig.suptitle("Simulator-behavior local sensitivity", fontsize=13, color=INK_PRIMARY, y=1.05)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


# ---------------------------------------------------------------------------
# Part B -- posterior/fit-robustness sensitivity (needs the trained network)
# ---------------------------------------------------------------------------

def load_trained_approximator(path="rdm_dr_approximator1.keras"):
    """Mirrors run_pipeline.py's validate/fit/ppc stages exactly: import
    bayesflow first (registers ContinuousApproximator for Keras's
    deserializer), then keras.saving.load_model.

    NOTE: fit_real_data.py's own __main__ loads "rdm_dr_approximator.keras"
    (no "1"); run_pipeline.py's validate/fit/ppc stages load
    "rdm_dr_approximator1.keras" (with "1") -- a pre-existing inconsistency
    in this repo, out of scope here. This function follows
    run_pipeline.py's convention.
    """
    import bayesflow as bf  # noqa: F401  registers ContinuousApproximator for keras load
    import keras
    return keras.saving.load_model(path)


def get_posterior_means_batch(approximator, data, num_posterior_samples=1000):
    """data: (n_datasets, n_obs, 4). ONE approximator.sample() call for the
    whole batch (same conditions-batching + inference_variables/
    per-parameter-dict fallback unpacking as
    validate_recovery.get_posterior_samples), reduced to the posterior MEAN
    per dataset. Returns (n_datasets, 5) in PARAM_NAMES order."""
    conditions = {"trials": data}
    samples_dict = approximator.sample(conditions=conditions, num_samples=num_posterior_samples)
    n_datasets = data.shape[0]
    if "inference_variables" in samples_dict:
        samples = np.asarray(samples_dict["inference_variables"])
    else:
        cols = [np.asarray(samples_dict[name]).reshape(n_datasets, num_posterior_samples, -1)
                for name in PARAM_NAMES]
        samples = np.concatenate(cols, axis=-1)
    return samples.mean(axis=1)  # (n_datasets, 5)


def posterior_response_matrix(approximator, center, sd, n_obs, sd_multiples=(-1.0, 1.0),
                               num_posterior_samples=1000, dt=0.005, t_max=2.5,
                               dr_window=0.25, seed=0):
    """For each of the 5 sweep parameters, perturbs it by sd_multiples[0]/[1]
    SD (others held at `center`, each independently clipped to its own
    prior range), simulates one synthetic dataset per perturbed theta, and
    gets the trained network's posterior mean for each -- all 2*5 datasets
    in ONE batched approximator.sample() call via get_posterior_means_batch.

    Returns (R_raw, R_std, meta):
      R_raw[i, j] = d(posterior mean of PARAM_NAMES[j]) / d(true param i),
                    a finite difference using the ACTUAL post-clip delta as
                    the denominator (so one-sided clipping doesn't bias it).
      R_std[i, j] = R_raw[i, j] * sd[SWEEP_PARAM_NAMES[i]] / sd[PARAM_NAMES[j]]
                    -- dimensionless and comparable cell-to-cell; diagonal
                    ~= 1 means good local identifiability, off-diagonal != 0
                    means the posterior for column j moves when the TRUTH
                    is row i that shifted (confounding).
      meta        : dict with was_clipped_neg/was_clipped_pos (5,) bool
                    arrays, applied_delta, and the raw perturbed-theta /
                    posterior-mean arrays, for CSV export.
    """
    out_of_bounds = [p for p in SWEEP_PARAM_NAMES
                      if not (SWEEP_PRIOR_BOUNDS[p][0] <= center[p] <= SWEEP_PRIOR_BOUNDS[p][1])]
    if out_of_bounds:
        print(f"Warning: fitted center falls outside its own prior range for "
              f"{out_of_bounds} -- the trained network would be extrapolating beyond "
              f"where it was ever trained. Clipping the center itself before sweeping.")
    center = {p: float(np.clip(center[p], *SWEEP_PRIOR_BOUNDS[p])) for p in SWEEP_PARAM_NAMES}

    lo_mult, hi_mult = sd_multiples
    n = len(SWEEP_PARAM_NAMES)
    thetas = []
    applied_delta = np.zeros(n)
    was_clipped_neg = np.zeros(n, dtype=bool)
    was_clipped_pos = np.zeros(n, dtype=bool)

    for i, pname in enumerate(SWEEP_PARAM_NAMES):
        lo, hi = SWEEP_PRIOR_BOUNDS[pname]
        raw_minus = center[pname] + lo_mult * sd[pname]
        raw_plus = center[pname] + hi_mult * sd[pname]
        val_minus = float(np.clip(raw_minus, lo, hi))
        val_plus = float(np.clip(raw_plus, lo, hi))
        was_clipped_neg[i] = not np.isclose(val_minus, raw_minus)
        was_clipped_pos[i] = not np.isclose(val_plus, raw_plus)
        applied_delta[i] = val_plus - val_minus

        kw_minus = {p: center[p] for p in SWEEP_PARAM_NAMES}
        kw_minus[pname] = val_minus
        kw_plus = {p: center[p] for p in SWEEP_PARAM_NAMES}
        kw_plus[pname] = val_plus
        thetas.append(sweep_to_theta(**kw_minus))
        thetas.append(sweep_to_theta(**kw_plus))

    theta_batch = np.concatenate(thetas, axis=0)  # (2n, 5), PARAM_NAMES order
    rng = np.random.default_rng(seed)
    data = simulate_batch(theta_batch, n_obs=n_obs, dt=dt, t_max=t_max,
                           dr_window=dr_window, rng=rng)
    post_means = get_posterior_means_batch(approximator, data,
                                            num_posterior_samples=num_posterior_samples)  # (2n, 5)

    R_raw = np.full((n, n), np.nan)
    for i in range(n):
        if np.isclose(applied_delta[i], 0.0):
            print(f"Warning: perturbation for {SWEEP_PARAM_NAMES[i]!r} collapsed to zero "
                  f"width after clipping -- marking this row's response as NaN.")
            continue
        minus_means, plus_means = post_means[2 * i], post_means[2 * i + 1]
        R_raw[i, :] = (plus_means - minus_means) / applied_delta[i]

    row_sd = np.array([sd[p] for p in SWEEP_PARAM_NAMES])
    col_sd = np.array([sd[p] for p in PARAM_NAMES])  # requires sd to carry an "A" entry too
    R_std = R_raw * row_sd[:, None] / col_sd[None, :]

    meta = {
        "was_clipped_neg": was_clipped_neg,
        "was_clipped_pos": was_clipped_pos,
        "applied_delta": applied_delta,
        "theta_batch": theta_batch,
        "posterior_means": post_means,
    }
    return R_raw, R_std, meta


def _diverging_cmap():
    return LinearSegmentedColormap.from_list(
        "sensitivity_diverging", [DIVERGING_NEG, DIVERGING_MID, DIVERGING_POS], N=256)


def plot_response_matrix(R_std, meta, participant="", out_png=None, ax=None, vmax=None):
    """5x5 heatmap of R_std: rows = which TRUE parameter was perturbed
    (Δb/Δfrac disambiguate the b/A/frac reparameterization -- see
    ROW_TICK_LABELS above), columns = the network's native posterior-mean
    output (v_c, v_e, b, A, t0). Diverging colormap centered at 0 (blue =
    negative, red = positive, gray = ~0); each row's "own" cell (same
    position, e.g. row 0/v_c vs column 0/v_c) is outlined in ink; rows with
    a clipped perturbation get an asterisk on their tick label, since that
    entry is a valid but more one-sided local slope."""
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
    fig = ax.figure

    vmax = vmax if vmax is not None else np.nanmax(np.abs(R_std))
    vmax = max(float(vmax) if np.isfinite(vmax) else 1e-6, 1e-6)
    im = ax.imshow(R_std, cmap=_diverging_cmap(), norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))

    n = len(SWEEP_PARAM_NAMES)
    for i in range(n):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                edgecolor=INK_PRIMARY, linewidth=1.6, zorder=5))

    row_labels = [lbl + ("*" if meta["was_clipped_neg"][i] or meta["was_clipped_pos"][i] else "")
                  for i, lbl in enumerate(ROW_TICK_LABELS)]
    ax.set_xticks(range(n))
    ax.set_xticklabels(COL_TICK_LABELS, color=INK_SECONDARY)
    ax.set_yticks(range(n))
    ax.set_yticklabels(row_labels, color=INK_SECONDARY)
    ax.set_xlabel("posterior mean of", fontsize=8, color=INK_SECONDARY)
    ax.set_ylabel("true parameter perturbed", fontsize=8, color=INK_SECONDARY)

    for i in range(n):
        for j in range(n):
            val = R_std[i, j]
            if not np.isfinite(val):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color=INK_MUTED)
                continue
            text_color = "white" if abs(val) > 0.6 * vmax else INK_PRIMARY
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=text_color)

    ax.set_title(participant, fontsize=10, color=INK_PRIMARY, loc="left")
    for side in ax.spines.values():
        side.set_visible(False)

    if standalone:
        cbar = fig.colorbar(im, ax=ax, shrink=0.85)
        cbar.ax.tick_params(colors=INK_SECONDARY, labelsize=8)
        cbar.set_label("standardized response (SD units)", fontsize=8, color=INK_SECONDARY)
        fig.suptitle(f"Posterior/fit-robustness local sensitivity — {participant}\n"
                     f"(* = a clipped perturbation on that row)", fontsize=11, color=INK_PRIMARY)
        plt.tight_layout()
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_png}")
    return im


def plot_response_matrix_grid(R_std_by_participant, meta_by_participant,
                               out_png="sensitivity_posterior_all.png"):
    """Side-by-side heatmaps, one per participant, sharing ONE color scale
    (symmetric max-abs across all participants) so intensity is directly
    comparable across participants."""
    pids = list(R_std_by_participant.keys())
    vmax = max(np.nanmax(np.abs(R_std_by_participant[p])) for p in pids)
    fig, axes = plt.subplots(1, len(pids), figsize=(6.2 * len(pids) + 1, 5.5))
    axes = np.atleast_1d(axes)
    im = None
    for ax, pid in zip(axes, pids):
        im = plot_response_matrix(R_std_by_participant[pid], meta_by_participant[pid],
                                  participant=pid, ax=ax, vmax=vmax)
    cbar = fig.colorbar(im, ax=list(axes), shrink=0.8, pad=0.02)
    cbar.ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    cbar.set_label("standardized response (SD units)", fontsize=8, color=INK_SECONDARY)
    fig.suptitle("Posterior/fit-robustness local sensitivity (* = a clipped perturbation)",
                fontsize=12, color=INK_PRIMARY)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_sensitivity_analysis(approximator=None, participants=SENSITIVITY_PARTICIPANTS,
                              summary_csv="posterior_summary.csv",
                              raw_samples_pkl="posterior_samples_real_data.pkl",
                              csv_path=None):
    """Runs Part A (always) and Part B (only if `approximator` is given) for
    each participant in `participants`, saving plots + summary CSVs.
    Requires posterior_summary.csv to already exist (i.e. `run_pipeline.py
    fit` must have run first)."""
    if not os.path.exists(summary_csv):
        raise FileNotFoundError(
            f"{summary_csv} not found -- run `python run_pipeline.py fit` first, "
            f"since both parts of this analysis anchor on the already-fitted "
            f"posterior means/SDs.")

    from fit_real_data import load_participant_data
    all_trials = load_participant_data(csv_path) if csv_path is not None else load_participant_data()

    sweep_dfs, empirical_qois = {}, {}
    R_std_by_participant, meta_by_participant = {}, {}

    for pid in participants:
        if pid not in all_trials:
            print(f"Skipping {pid!r}: not found in the loaded participant data.")
            continue
        trials = all_trials[pid]
        n_obs = trials.shape[0]
        center, sd = load_fitted_center(pid, summary_csv=summary_csv, raw_samples_pkl=raw_samples_pkl)

        print(f"\n[Part A] {pid}: simulator-behavior sweep (n_obs={n_obs})...")
        sweep_df = simulator_sensitivity_sweep(center, sd, n_obs=n_obs)
        sweep_df.insert(0, "participant", pid)
        sweep_dfs[pid] = sweep_df
        empirical_qois[pid] = compute_qois(trials)
        plot_simulator_sensitivity(sweep_df, empirical_qois[pid], participant=pid,
                                   out_png=f"sensitivity_simulator_{pid}.png")

        if approximator is not None:
            print(f"[Part B] {pid}: posterior/fit-robustness response matrix...")
            R_raw, R_std, meta = posterior_response_matrix(approximator, center, sd, n_obs=n_obs)
            R_std_by_participant[pid] = R_std
            meta_by_participant[pid] = meta
            plot_response_matrix(R_std, meta, participant=pid,
                                 out_png=f"sensitivity_posterior_{pid}.png")

    if sweep_dfs:
        combined = pd.concat(sweep_dfs.values(), ignore_index=True)
        combined.to_csv("sensitivity_simulator_summary.csv", index=False)
        print("Saved sensitivity_simulator_summary.csv")
        plot_simulator_sensitivity_grid(sweep_dfs, empirical_qois)

    if R_std_by_participant:
        plot_response_matrix_grid(R_std_by_participant, meta_by_participant)
        rows = []
        for pid, R_std in R_std_by_participant.items():
            meta = meta_by_participant[pid]
            for i, rname in enumerate(SWEEP_PARAM_NAMES):
                for j, cname in enumerate(PARAM_NAMES):
                    rows.append({
                        "participant": pid, "true_param": rname, "response_param": cname,
                        "R_std": R_std[i, j],
                        "was_clipped_neg": bool(meta["was_clipped_neg"][i]),
                        "was_clipped_pos": bool(meta["was_clipped_pos"][i]),
                    })
        pd.DataFrame(rows).to_csv("sensitivity_posterior_response_matrix.csv", index=False)
        print("Saved sensitivity_posterior_response_matrix.csv")
    elif approximator is None:
        print("\nNo approximator given -- skipped Part B (posterior/fit-robustness). "
              "Pass a loaded approximator to run_sensitivity_analysis(...) to include it.")


if __name__ == "__main__":
    # Part-A-only demo: runs in any environment with numpy/pandas/matplotlib
    # (no BayesFlow needed), mirroring posterior_predictive.py's and
    # validate_recovery.py's existing "runs standalone" __main__ precedent.
    run_sensitivity_analysis(approximator=None)
