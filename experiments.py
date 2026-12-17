"""Regenerates every number and the chart in the README. Takes about a minute.

Run: python experiments.py
"""
import json

import numpy as np

import market_maker as mm


def compare(m):
    policy, best = mm.solve(m)
    out = {"optimal": mm.evaluate(m, policy)}
    for name, args in (("fixed", (False, False)), ("inventory skew", (True, False)), ("skew + signal", (True, True))):
        settings = mm.best_rule(m, *args)
        out[name] = mm.evaluate(m, mm.rule(m, *settings)) | {"settings": settings}
    for row in out.values():
        row["share"] = row["score"] / best
    return out


def wrong_beliefs(m, multiples):
    """The maker thinks the signal drift is c * mu. How much does it really earn?"""
    _, best = mm.solve(m)
    blind = mm.evaluate(m, mm.rule(m, *mm.best_rule(m, True, False)))["score"] / best
    rows = []
    for c in multiples:
        believed = mm.with_changes(m, mu=c * m.mu)
        policy, _ = mm.solve(believed)
        simple = mm.rule(m, *mm.best_rule(believed))
        rows.append((float(c), mm.evaluate(m, policy)["score"] / best, mm.evaluate(m, simple)["score"] / best))
    return float(blind), rows


def main():
    m, res = mm.Market(), {}
    res["base"] = compare(m)
    policy, _ = mm.solve(m)
    res["simulation check"] = dict(zip(("score", "standard error"), map(float, mm.simulate(m, policy, 20_000, 1000))))
    res["sweeps"] = {}
    for field, values in (("phi", (.001, .005, .02, .05)), ("kappa", (0, .5, 1, 2)), ("mu", (0, .05, .1, .2))):
        for v in values:
            r = compare(mm.with_changes(m, **{field: v}))
            res["sweeps"][f"{field}={v}"] = {k: round(float(x["share"]), 4) for k, x in r.items()}
    blind, rows = wrong_beliefs(m, np.arange(0, 4.01, .25))
    res["signal-blind share"], res["wrong beliefs"] = blind, rows
    json.dump(res, open("results.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))
    chart(blind, rows)


def chart(blind, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c, opt, _ = zip(*rows)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    ax.plot(c, [100 * x for x in opt], color="#1f5fa8", lw=2.5)
    ax.axhline(100 * blind, color="#b5432a", lw=2)
    ax.axvline(1, color="#999999", lw=1, ls=":")
    ax.set(xlabel="Believed signal strength ÷ true strength", ylabel="Share of best possible score (%)",
           xlim=(0, 4), title="An optimal strategy built on an exaggerated signal")
    i = len(c) // 2
    ax.annotate("Optimal for what the\nmaker believes", (c[i], 100 * opt[i]), xytext=(8, 10), textcoords="offset points", color="#1f5fa8")
    ax.annotate("Best rule that ignores the signal", (0.08, 100 * blind), xytext=(0, 6), textcoords="offset points", color="#b5432a")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("wrong_beliefs.png")


if __name__ == "__main__":
    main()
