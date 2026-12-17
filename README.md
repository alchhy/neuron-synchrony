# From one neuron to synchrony

How changing a single parameter moves a population of model neurons from irregular, independent firing into synchrony. A small numerical study of the FitzHugh–Nagumo model in Python (NumPy, Matplotlib).

![population synchrony](results/B_population_synchrony.png)

## The model

The FitzHugh–Nagumo model reduces the four Hodgkin–Huxley equations to two variables while keeping the behaviour that matters: a threshold, all-or-none spikes, and repetitive firing.

```
dv/dt = v − v³/3 − w + I + K·(v̄ − v) + noise      (membrane voltage)
dw/dt = ε·(v + a − b·w)                           (slow recovery, like K⁺ channels)
```

with FitzHugh's parameters a = 0.7, b = 0.8, ε = 0.08, in dimensionless units. The equations are integrated with the Euler–Maruyama method (time step 0.05), which handles the noise term correctly.

## Part A · one neuron

![single neuron](results/A_single_neuron.png)

Below a threshold input current the neuron settles to rest. Above it, the resting state becomes unstable (a Hopf bifurcation) and the neuron fires repeatedly. In this model the switch happens at **I ≈ 0.34**. The firing rate jumps straight to a non-zero value rather than rising from zero, which is characteristic of this type of transition (Type II excitability).

## Part B · 100 coupled neurons

Each of 100 neurons gets a different input current (0.40–0.80), so on its own each fires at a slightly different rate, and each receives independent noise. The neurons are coupled electrically, as gap junctions would couple them: every neuron is pulled towards the population's mean voltage with strength **K**.

Synchrony is measured with the Golomb–Rinzel statistic χ: the variance of the population-average voltage relative to the average variance of single neurons. χ ≈ 0 means the neurons fire independently; χ = 1 means they move in step. Each value of K was simulated 6 times from different random starting states and noise.

| Coupling K | Synchrony χ (mean ± SD, 6 runs) |
|---|---|
| 0.00 | 0.13 ± 0.05 |
| 0.02 | 0.33 ± 0.09 |
| 0.03 | 0.48 ± 0.09 |
| 0.04 | 0.63 ± 0.19 |
| 0.05 | 0.83 ± 0.08 |
| 0.06 | 0.92 ± 0.01 |
| 0.12 | 0.98 ± 0.00 |

**Findings**

- Without coupling the population fires irregularly (χ = 0.13).
- Synchrony rises steeply between K ≈ 0.02 and 0.06. Above K ≈ 0.06 the population locks into synchronous volleys (χ > 0.9).
- The run-to-run spread is largest in the transition zone (SD 0.19 at K = 0.04). Near a transition, small differences in starting state and noise decide whether the population locks in. This is typical of collective transitions in coupled oscillators.

## Why this matters for pharmacology

Many drugs act on single ion channels, but their clinical effects appear at the level of whole networks of neurons. For example, gap-junction blockers and antiepileptic drugs change how strongly neurons couple and how easily they fire, and epileptic seizures involve abnormal synchrony. Models like this one show how a change at the level of one conductance (here K) can produce a qualitative change in population behaviour.

## Limitations and next steps

- FitzHugh–Nagumo is a caricature of a neuron. The next step would be to repeat the analysis with Hodgkin–Huxley or Morris–Lecar neurons and real conductance values.
- All-to-all coupling is unrealistic. Sparse or spatially arranged networks would be more biologically plausible.
- Euler–Maruyama with a fixed step is simple but not the most accurate scheme. Checking that results don't change with a smaller time step would be a good robustness test.
- The transition could be located precisely with more K values and runs, and compared with theory for coupled oscillators (the Kuramoto model).

## Run it yourself

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python neuron_synchrony.py      # about 1 minute
```

## References

- FitzHugh R. (1961). Impulses and physiological states in theoretical models of nerve membrane. *Biophysical Journal* 1, 445–466.
- Nagumo J., Arimoto S. & Yoshizawa S. (1962). An active pulse transmission line simulating nerve axon. *Proceedings of the IRE* 50, 2061–2070.
- Golomb D. & Rinzel J. (1993). Dynamics of globally coupled inhibitory neurons with heterogeneity. *Physical Review E* 48, 4810–4814.
