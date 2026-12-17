"""
From one neuron to synchrony
============================
Simulates the FitzHugh-Nagumo model, a two-variable simplification of the
Hodgkin-Huxley equations, in two parts.

Part A: one neuron.
  As the input current I rises past a threshold, the neuron switches from
  resting to firing repeatedly (a Hopf bifurcation). Firing rate vs I shows
  where the switch happens.

Part B: a population of 100 neurons.
  Each neuron gets a slightly different input (so they fire at slightly
  different rates) plus random noise. They are electrically coupled with
  strength K: each neuron is pulled towards the population's average voltage,
  as gap junctions would do. As K increases, the population shifts from
  irregular, independent firing to synchrony. Synchrony is measured with the
  Golomb-Rinzel chi statistic: 0 = independent, 1 = perfectly in step.

Model (dimensionless units):
  dv/dt = v - v^3/3 - w + I + K (mean(v) - v) + noise
  dw/dt = eps (v + a - b w)
  v is the membrane voltage; w is a slow recovery variable (like K+ channel
  opening). Parameters a = 0.7, b = 0.8, eps = 0.08 are FitzHugh's.

Run:  python neuron_synchrony.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A, B, EPS = 0.7, 0.8, 0.08
DT = 0.05
RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)
rng = np.random.default_rng(1)


# ------------------------------------------------------------ simulation
def simulate(I, K=0.0, noise=0.0, T=600.0, record=False):
    """Euler-Maruyama integration of N coupled FitzHugh-Nagumo neurons.

    I: array of input currents, one per neuron (its length sets N).
    Returns voltages over time (steps x N) and the time axis.
    """
    I = np.atleast_1d(np.asarray(I, dtype=float))
    n, steps = I.size, int(T / DT)
    v = rng.uniform(-2, 2, n)          # random starting states
    w = rng.uniform(-0.5, 1.5, n)
    V = np.empty((steps, n))
    for t in range(steps):
        coupling = K * (v.mean() - v)
        dv = v - v**3 / 3 - w + I + coupling
        dw = EPS * (v + A - B * w)
        v = v + DT * dv + noise * np.sqrt(DT) * rng.standard_normal(n)
        w = w + DT * dw
        V[t] = v
    return V, np.arange(steps) * DT


def spike_times(V, t, threshold=1.0):
    """Times when each neuron's voltage crosses the threshold upwards."""
    up = (V[:-1] < threshold) & (V[1:] >= threshold)
    return [t[1:][up[:, i]] for i in range(V.shape[1])]


def synchrony_chi(V):
    """Golomb-Rinzel synchrony: variance of the average voltage divided by
    the average variance of single neurons. 0 = independent, 1 = in step."""
    return np.sqrt(V.mean(axis=1).var() / V.var(axis=0).mean())


# ------------------------------------------------------------ part A
def part_a():
    print("Part A: one neuron")
    currents = np.linspace(0, 1.0, 51)
    rates = []
    for I in currents:
        V, t = simulate([I], T=800)
        keep = t > 200                                   # ignore the start-up
        n_spikes = len(spike_times(V[keep], t[keep])[0])
        rates.append(n_spikes / (t[keep][-1] - t[keep][0]) * 100)  # per 100 time units
    rates = np.array(rates)
    onset = currents[np.argmax(rates > 0)]
    print(f"  firing starts at I = {onset:.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    for ax, I, title in ((axes[0], 0.2, "below threshold: rests"), (axes[1], 0.5, "above threshold: fires repeatedly")):
        V, t = simulate([I], T=200)
        ax.plot(t, V[:, 0], color="#2B3646", lw=1.4)
        ax.set_title(f"I = {I}  ({title})", fontsize=10)
        ax.set_xlabel("time"); ax.set_ylim(-2.4, 2.4)
    axes[0].set_ylabel("membrane voltage v")
    axes[2].plot(currents, rates, "o-", color="#C0392B", ms=3)
    axes[2].axvline(onset, color="grey", ls="--", lw=1)
    axes[2].set_xlabel("input current I"); axes[2].set_ylabel("spikes per 100 time units")
    axes[2].set_title(f"firing switches on at I ≈ {onset:.2f}", fontsize=10)
    fig.suptitle("Part A · a single FitzHugh–Nagumo neuron", fontweight="bold")
    fig.tight_layout(); fig.savefig(RESULTS / "A_single_neuron.png", dpi=200)
    return onset


# ------------------------------------------------------------ part B
def part_b(n=100, noise=0.06, repeats=6):
    print("Part B: 100 coupled neurons")
    I = rng.uniform(0.40, 0.80, n)      # different inputs -> different natural rates
    Ks = np.round(np.linspace(0, 0.12, 25), 3)
    # each K is simulated several times from different random starts and noise,
    # so the curve shows the typical behaviour rather than one lucky/unlucky run
    runs = np.empty((Ks.size, repeats))
    for k, K in enumerate(Ks):
        for r in range(repeats):
            V, t = simulate(I, K=K, noise=noise, T=500)
            runs[k, r] = synchrony_chi(V[t > 150])
        print(f"  K = {K:.3f}   synchrony = {runs[k].mean():.2f} ± {runs[k].std(ddof=1):.2f}")
    chis, sds = runs.mean(axis=1), runs.std(axis=1, ddof=1)

    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    for col, K in enumerate((0.0, Ks[np.argmax(chis > 0.5)] if (chis > 0.5).any() else 0.04, 0.12)):
        V, t = simulate(I, K=K, noise=noise, T=400)
        keep = t > 250
        ax = fig.add_subplot(gs[0, col])
        for i, s in enumerate(spike_times(V[keep], t[keep])):
            ax.plot(s, np.full(s.size, i), "|", color="#2B3646", ms=3)
        ax.set_title(f"coupling K = {K:.2f}   (synchrony {synchrony_chi(V[keep]):.2f})", fontsize=10)
        ax.set_xlabel("time"); ax.set_yticks([])
        if col == 0: ax.set_ylabel("neuron (each row) · spikes")
    ax = fig.add_subplot(gs[1, :])
    ax.fill_between(Ks, chis - sds, chis + sds, color="#C0392B", alpha=.18, lw=0, label="± 1 SD")
    ax.plot(Ks, chis, "o-", color="#C0392B", label=f"mean of {repeats} runs")
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlabel("coupling strength K (gap-junction conductance)")
    ax.set_ylabel("synchrony χ  (0 = independent, 1 = in step)")
    ax.set_ylim(0, 1.05); ax.grid(alpha=.3)
    ax.set_title("Increasing one parameter moves the population from irregular firing to synchrony", fontsize=10)
    fig.suptitle("Part B · 100 coupled FitzHugh–Nagumo neurons with noise", fontweight="bold")
    fig.tight_layout(); fig.savefig(RESULTS / "B_population_synchrony.png", dpi=200)
    return Ks, chis, sds


if __name__ == "__main__":
    onset = part_a()
    Ks, chis, sds = part_b()
    lines = ["# Results", "", f"Part A: a single neuron starts firing at I ≈ {onset:.2f}.", "",
             "Part B: synchrony vs coupling", "", "| K | synchrony χ (mean ± SD of 6 runs) |", "|---|---|"]
    lines += [f"| {k:.3f} | {c:.2f} ± {d:.2f} |" for k, c, d in zip(Ks, chis, sds)]
    (RESULTS / "report.md").write_text("\n".join(lines) + "\n")
    print("Done. See results/")
