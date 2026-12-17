# How good are simple market-making rules?

**Question.** A market maker can follow a simple rule, or solve for the best possible quotes. How much does the simple rule give up, and when does solving for the optimum backfire?

**Answer.** Shifting quotes against inventory earns 90% of the best possible score. Also leaning on an order-flow signal earns 99.8%. But the "optimal" strategy is fragile: if the maker thinks the signal is about 2.3 times stronger than it really is, it does worse than a rule that ignores the signal.

![Score against believed signal strength](wrong_beliefs.png)

## Results

Score = average profit per step, minus a penalty for holding inventory. Each rule uses its best settings.

| Strategy | Profit per step (ticks) | Typical position | Share of best score |
|---|---:|---:|---:|
| Fixed spread | 0.431 | 6.2 | 50.0% |
| Inventory skew | 0.445 | 1.6 | 90.4% |
| Inventory skew + signal | 0.498 | 2.1 | 99.8% |
| Optimal | 0.499 | 2.0 | 100% |

- The exact optimal score is 0.4781. A separate simulation of 20 million steps gives 0.4784 (SE 0.0005).
- Skew + signal stayed above 99.7% in all 12 settings tested (risk dislike, adverse selection and signal strength).
- Inventory skew alone fell to 72% when the signal was twice as strong.

**What the maker believes about the signal**

| Believed / true strength | 0 | 0.5 | 1 | 2 | 2.5 | 3 | 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Optimal for that belief | 92.3% | 98.1% | 100% | 93.5% | 87.6% | 81.4% | 69.7% |
| Best rule ignoring the signal | 90.4% | 90.4% | 90.4% | 90.4% | 90.4% | 90.4% | 90.4% |

Small errors cost about the same in either direction. Large ones do not: ignoring the signal's drift completely still keeps 92%, while overstating it has no such floor.

## Method

The state is inventory q (-10 to 10) and a three-level signal s. At most one order arrives per step.

- Chance a bid d ticks below the mid is hit: `A * exp(-k*d) * (1 - beta*s)`. The ask side uses `(1 + beta*s)`.
- After a fill, the mid jumps `kappa` ticks against the maker. This is adverse selection.
- Each step the mid drifts by `mu*s`, plus noise with standard deviation `sigma`.

The best quotes solve the long-run average Bellman equation, found by relative value iteration. Every other rule is scored exactly from its long-run state frequencies, so the comparison has no simulation noise. The closest published models are Avellaneda and Stoikov (2008) and Gueant, Lehalle and Fernandez-Tapia (2013). This version adds a signal and works in discrete time.

## Run

```bash
pip install -r requirements.txt
pytest -q               # 5 tests, about 15 seconds
python experiments.py   # every number above, about 20 seconds
```

The tests check exact scores against simulation, confirm that no random simple rule beats the optimum, and recover the known answer d = 1/k in the plain case.

## Limitations

- The parameters are illustrative, not fitted to a real market. The percentages describe this model only.
- There is no queue position, latency, order size or competing maker.
- The signal is seen perfectly and only its strength is misjudged. Real signals are noisy too.
- Quotes move in quarter ticks.
