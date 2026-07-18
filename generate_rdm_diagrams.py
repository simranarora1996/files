"""
Schematic (illustrative, not data-driven) diagrams explaining the RDM +
double-response mechanism for the presentation. These are hand-picked
example trajectories from the *actual* model dynamics (same equations as
rdm_dr_simulator.py), chosen via rejection sampling for a clean, readable
picture -- not a statistical summary like sanity_checks.png.

Run: python generate_rdm_diagrams.py
Produces: rdm_race_diagram.png, rdm_dr_diagram.png
"""

import numpy as np
import matplotlib.pyplot as plt


def simulate_path(v_c, v_e, b, A, dt, t_max, rng):
    """Simulate one trial, recording the full accumulator trajectories."""
    n_steps = int(round(t_max / dt))
    sqdt = np.sqrt(dt)

    x_c = np.empty(n_steps + 1)
    x_e = np.empty(n_steps + 1)
    x_c[0] = rng.uniform(0.0, A)
    x_e[0] = rng.uniform(0.0, A)

    cross_c, cross_e = -1, -1
    for i in range(1, n_steps + 1):
        x_c[i] = x_c[i - 1] + v_c * dt + rng.normal(0.0, 1.0) * sqdt
        x_e[i] = x_e[i - 1] + v_e * dt + rng.normal(0.0, 1.0) * sqdt
        if cross_c < 0 and x_c[i] >= b:
            cross_c = i
        if cross_e < 0 and x_e[i] >= b:
            cross_e = i

    t = np.arange(n_steps + 1) * dt
    return t, x_c, x_e, cross_c, cross_e


# ---------------------------------------------------------------------------
# Diagram 1: the basic race (winner-take-all initial response)
# ---------------------------------------------------------------------------

v_c, v_e, b, A, t0 = 3.0, 1.2, 1.8, 0.9, 0.25
dt, t_max = 0.001, 0.7

rng = np.random.default_rng(7)
for seed_try in range(2000):
    t, x_c, x_e, cross_c, cross_e = simulate_path(v_c, v_e, b, A, dt, t_max, rng)
    if cross_c > 0 and 150 < cross_c < 450 and (cross_e < 0 or cross_e > cross_c + 60):
        break  # clean, unhurried win for the correct accumulator

decision_step = cross_c
decision_time = decision_step * dt
rt = decision_time + t0

fig, ax = plt.subplots(figsize=(9.5, 5.5))

# starting-point band at t=0
ax.axvspan(-0.012, 0.012, ymin=0, ymax=A / (b * 1.15), color="tab:gray", alpha=0.25, lw=0)
ax.annotate("start ~ Uniform(0, A)", xy=(0, A), xytext=(0.06, A + 0.15),
            fontsize=10, color="dimgray",
            arrowprops=dict(arrowstyle="->", color="dimgray", lw=1))

ax.plot(t[:decision_step + 1], x_c[:decision_step + 1], color="tab:green", lw=2, label="correct accumulator (v_c)")
ax.plot(t[:decision_step + 1], x_e[:decision_step + 1], color="tab:red", lw=2, label="error accumulator (v_e)")

ax.axhline(b, color="black", ls="--", lw=1.3)
ax.text(t_max * 0.98, b + 0.04, "threshold b", ha="right", fontsize=10)

ax.scatter([decision_time], [b], color="tab:green", zorder=5, s=60)
ax.axvline(decision_time, color="tab:green", ls=":", lw=1.2)
ax.annotate(
    f"initial response\ndecision time = {decision_time:.2f}s\nobserved RT = decision time + t0 = {rt:.2f}s",
    xy=(decision_time, b), xytext=(decision_time + 0.05, b - 0.75),
    fontsize=9.5, color="tab:green",
    arrowprops=dict(arrowstyle="->", color="tab:green", lw=1),
)

ax.set_xlim(-0.03, t_max)
ax.set_ylim(0, b * 1.35)
ax.set_xlabel("Time since stimulus onset (s)")
ax.set_ylabel("Accumulated evidence")
ax.set_title("RDM: two accumulators race to threshold b\n(noisy drift, random starting point, first to cross wins)")
ax.legend(loc="upper left", fontsize=10)

plt.tight_layout()
plt.savefig("rdm_race_diagram.png", dpi=150)
plt.close(fig)
print("Saved rdm_race_diagram.png (example decision time drawn: %.3fs)" % decision_time)


# ---------------------------------------------------------------------------
# Diagram 2: double response -- the race keeps going after the initial
# response, corrective example (error wins initially, correct catches up)
# ---------------------------------------------------------------------------

v_c, v_e, b, A, t0 = 3.0, 1.6, 1.8, 0.9, 0.25
dt, t_max_total = 0.001, 0.6
dr_window = 0.25

rng = np.random.default_rng(21)
found = False
for seed_try in range(20000):
    t, x_c, x_e, cross_c, cross_e = simulate_path(v_c, v_e, b, A, dt, t_max_total, rng)
    if cross_e > 0 and cross_c > cross_e:
        gap = (cross_c - cross_e) * dt
        if 0.03 < gap < dr_window - 0.02:
            found = True
            break  # error wins first, correct crosses shortly after -> a DR trial

assert found, "increase seed_try budget"

t0_step = cross_e  # initial response = error accumulator
decision_time = t0_step * dt
dr_step = cross_c
drt = (dr_step - t0_step) * dt
window_end_step = t0_step + int(round(dr_window / dt))

t_rel = (np.arange(len(t)) - t0_step) * dt  # re-center so initial response = t=0

fig, ax = plt.subplots(figsize=(9.5, 5.5))

plot_end = min(len(t), window_end_step + 80)
ax.plot(t_rel[:plot_end], x_e[:plot_end], color="tab:red", lw=2, label="error accumulator (won initial race)")
ax.plot(t_rel[:plot_end], x_c[:plot_end], color="tab:green", lw=2, label="correct accumulator (keeps accumulating)")

ax.axhline(b, color="black", ls="--", lw=1.3)
ax.text(t_rel[plot_end - 1], b + 0.04, "threshold b", ha="right", fontsize=10)

ax.axvspan(0, dr_window, color="tab:purple", alpha=0.12, lw=0)
ax.text(dr_window / 2, b * 1.42, f"double-response window\n(tmax_DR = {int(dr_window*1000)} ms)",
        ha="center", fontsize=9.5, color="purple")

ax.scatter([0], [b], color="tab:red", zorder=5, s=60)
ax.axvline(0, color="tab:red", ls=":", lw=1.2)
ax.annotate("initial response\n(errs first)", xy=(0, b), xytext=(t_rel[0] + 0.01, b * 1.35),
            fontsize=9.5, color="tab:red", arrowprops=dict(arrowstyle="->", color="tab:red", lw=1))

drt_time = drt
ax.scatter([drt_time], [b], color="tab:green", zorder=5, s=60)
ax.axvline(drt_time, color="tab:green", ls=":", lw=1.2)
ax.annotate(f"double response (correction)\ndrt = {drt_time*1000:.0f} ms",
            xy=(drt_time, b), xytext=(drt_time + 0.02, b - 0.95),
            fontsize=9.5, color="tab:green", arrowprops=dict(arrowstyle="->", color="tab:green", lw=1))

ax.set_xlim(t_rel[0], t_rel[plot_end - 1])
ax.set_ylim(0, b * 1.55)
ax.set_xlabel("Time relative to initial response (s)")
ax.set_ylabel("Accumulated evidence")
ax.set_title("Double response: both accumulators keep running after the initial response\n(corrective example: error responds first, correct catches up within the window)")
ax.legend(loc="lower right", fontsize=10)

plt.tight_layout()
plt.savefig("rdm_dr_diagram.png", dpi=150)
plt.close(fig)
print("Saved rdm_dr_diagram.png (example drt drawn: %.3fs, decision time %.3fs)" % (drt, decision_time))
