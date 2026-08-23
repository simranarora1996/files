"""
End-to-end driver, mirroring the 8 steps in the project brief (plus a 9th,
local sensitivity analysis). Run stage by stage (each is also
runnable/importable on its own):

    python3 run_pipeline.py sanity      # step 2 sanity check (works here, no BayesFlow needed)
    python3 run_pipeline.py train       # steps 2-4 (needs `pip install bayesflow`)
    python3 run_pipeline.py validate    # step 5 (needs a saved approximator)
    python3 run_pipeline.py contraction # step 5b (needs a saved approximator): global posterior-contraction diagnostic
    python3 run_pipeline.py fit         # step 6 (needs a saved approximator + real CSV)
    python3 run_pipeline.py ppc         # step 7 (needs fit results; demo mode works standalone)
    python3 run_pipeline.py sensitivity # step 9 (needs fit results; Part A works without BayesFlow)
"""
import sys
import keras 

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    stage = sys.argv[1]

    if stage == "sanity":
        import sanity_checks  # noqa: F401  (executes on import)

    elif stage == "train":
        from bayesflow_model import train
        train()

    elif stage == "validate":
        import bayesflow as bf
        from validate_recovery import run_all
        # approximator = bf.approximators.Approximator.load("rdm_dr_approximator1.keras")
        approximator = keras.saving.load_model("rdm_dr_approximator1.keras")
        run_all(approximator)

    elif stage == "contraction":
        # Step 5b: global posterior-contraction diagnostic (Schad et al.,
        # 2021) -- how much each parameter's posterior shrinks relative to
        # the prior across a held-out validation set drawn from the FULL
        # prior, and whether that shrinkage is centered on the truth.
        # Complements validate_recovery.py's SBC/coverage and
        # sensitivity_analysis.py's local, fit-anchored sensitivity.
        import bayesflow as bf  # noqa: F401  registers ContinuousApproximator for keras load
        from posterior_contraction import run_contraction_analysis
        approximator = keras.saving.load_model("rdm_dr_approximator1.keras")
        run_contraction_analysis(approximator)

    elif stage == "fit":
        import bayesflow as bf
        from fit_real_data import load_participant_data, fit_all_participants, summarize_posteriors
        # approximator = bf.approximators.Approximator.load("rdm_dr_approximator1.keras")
        approximator = keras.saving.load_model("rdm_dr_approximator1.keras")
        participants = load_participant_data()
        results = fit_all_participants(approximator, participants)
        summarize_posteriors(results)

    elif stage == "ppc":
        # Real-data posterior predictive checks. Load the real participant
        # trials + fitted posterior samples (re-fitting if no cached pickle),
        # then produce a Fig.-2-style PPC plot and a posterior pair-plot per
        # participant. (`import posterior_predictive` alone only defines the
        # functions -- it does NOT run the module's __main__ demo.)
        import os
        import pickle
        import bayesflow as bf  # noqa: F401  registers ContinuousApproximator for keras load
        from fit_real_data import load_participant_data, fit_all_participants
        from posterior_predictive import (
            plot_ppc, posterior_pairplot, plot_drt_distribution, plot_drt_distribution_grid,
        )

        participants = load_participant_data()

        pkl = "posterior_samples_real_data.pkl"
        if os.path.exists(pkl):
            with open(pkl, "rb") as f:
                results = pickle.load(f)
            print(f"Loaded cached posterior samples from {pkl}")
        else:
            approximator = keras.saving.load_model("rdm_dr_approximator1.keras")
            results = fit_all_participants(approximator, participants)
            with open(pkl, "wb") as f:
                pickle.dump(results, f)
            print(f"Saved posterior samples to {pkl}")

        for pid, trials in participants.items():
            samples = results[pid]
            plot_ppc(trials, samples, out_png=f"ppc_{pid}.png",
                     title=f"Posterior predictive check -- {pid}")
            posterior_pairplot(samples, out_png=f"posterior_pairs_{pid}.png",
                               title=f"Posterior marginals -- {pid}")
            plot_drt_distribution(trials, samples, out_png=f"drt_distribution_{pid}.png",
                                   title=f"DRT distribution -- {pid}")
        plot_drt_distribution_grid(participants, results)

    elif stage == "sensitivity":
        # Step 9: local one-at-a-time sensitivity analysis. Part A
        # (simulator behavior) always runs; Part B (posterior/fit
        # robustness) needs the trained approximator, loaded exactly as in
        # validate/fit/ppc above.
        import bayesflow as bf  # noqa: F401  registers ContinuousApproximator for keras load
        from sensitivity_analysis import run_sensitivity_analysis
        approximator = keras.saving.load_model("rdm_dr_approximator1.keras")
        run_sensitivity_analysis(approximator)

    else:
        print(f"Unknown stage '{stage}'. See module docstring.")


if __name__ == "__main__":
    main()
