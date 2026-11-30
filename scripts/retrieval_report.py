"""Retrieval and end-to-end report for the evidence task (free-text resumes).

    pip install -e ".[semantic]"
    python scripts/retrieval_report.py --seeds 200 --out docs/results

Writes ``retrieval.json`` and ``retrieval.md`` into ``--out``.

**Retrieval quality.** For every candidate on seeds ``0..seeds-1`` and every
job skill the candidate has, the query is the skill's canonical name (what an
agent reading the job description would type) and the relevant line is the
one that carries it. Reported per retriever: recall@1, recall@3 and MRR@5,
overall and by how the evidence is written (skills list or bullet, canonical
name or alias). ``bm25 + alias table`` expands the query with the published
alias table that also generated the text: an upper reference, not a
retriever. The decoy rate is, for required skills a candidate lacks but has a
decoy line for, the share of searches whose top line is the decoy.

A random ranking of the candidate's lines (expected value) is the chance
baseline.

**End to end.** The task score of reference policies on the same seeds, with
and without search, per retriever, plus an ablation of the search policy's
absence inference. A budget sweep (60, 70, 80 steps) on seeds 1000-1199,
where the budget was chosen, shows how the comparison with reading depends on
the budget.

Intervals: 95% bootstrap over seeds (every candidate and query of a seed
resampled together), 1,000 resamples; differences are paired on seeds.
"""

from __future__ import annotations

import argparse
import functools
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

sys.path.insert(0, ".")

from recruitenv import policies, resume_text  # noqa: E402
from recruitenv.environment import RecruitmentEnvironment  # noqa: E402
from recruitenv.retrieval import Index  # noqa: E402

RETRIEVERS = ("bm25", "dense", "hybrid")
CHANCE = "random ranking (expected)"
SWEEP_SEEDS = range(1000, 1200)
SWEEP_BUDGETS = (60, 70, 80)
BOOT = 1000
STRATA = ("skills list, canonical", "skills list, alias", "bullet, canonical", "bullet, alias")


# ---------------------------------------------------------------------------
# retrieval quality
# ---------------------------------------------------------------------------


def _stratum(chunk_text: str, section: str, skill: str) -> str:
    where = "skills list" if section == "skills" else "bullet"
    form = "canonical" if resume_text.keyword_hits(chunk_text, [skill]) else "alias"
    return f"{where}, {form}"


def retrieval_rows(seeds: range) -> list[dict[str, Any]]:
    """One row per (seed, candidate, skill query) with the relevant line's rank per retriever."""
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        env = RecruitmentEnvironment()
        env.reset("evidence", seed)
        vs = env.verifier_state()
        jd = vs.job_description
        texts = [ch.text for c in vs.candidates for ch in c.resume_text]
        owners = [c.id for c in vs.candidates for _ in c.resume_text]
        chunk_at = [ch for c in vs.candidates for ch in c.resume_text]
        idx = {r: Index(texts, owners, r) for r in RETRIEVERS}
        n_all = len(texts)
        for c in vs.candidates:
            for skill in resume_text.job_skills(jd):
                rel = [i for i, ch in enumerate(chunk_at) if owners[i] == c.id and f"skill:{skill}" in ch.tags]
                decoy = [i for i, ch in enumerate(chunk_at) if owners[i] == c.id and f"decoy:{skill}" in ch.tags]
                if not rel and not decoy:
                    continue
                ranking = {r: idx[r].search(c.id, skill, n_all) for r in RETRIEVERS}
                ranking["bm25 + alias table"] = idx["bm25"].search(c.id, " ".join(resume_text.surface_forms(skill)), n_all)
                row: dict[str, Any] = {"seed": seed, "candidate": c.id, "skill": skill,
                                       "n_lines": len(c.resume_text)}
                if rel:
                    i = rel[0]
                    row["stratum"] = _stratum(chunk_at[i].text, chunk_at[i].section, skill)
                    row["rank"] = {r: (lst.index(i) + 1 if i in lst else None) for r, lst in ranking.items()}
                if decoy and not rel:
                    row["decoy_top1"] = {r: bool(lst) and lst[0] in decoy for r, lst in ranking.items()}
                rows.append(row)
    return rows


def _boot_mean(values_by_seed: dict[int, list[float]], rng: np.random.Generator) -> tuple[float, list[float]]:
    seeds = sorted(values_by_seed)
    sums = np.array([sum(values_by_seed[s]) for s in seeds])
    counts = np.array([len(values_by_seed[s]) for s in seeds])
    point = float(sums.sum() / counts.sum()) if counts.sum() else float("nan")
    draws = rng.integers(0, len(seeds), size=(BOOT, len(seeds)))
    est = sums[draws].sum(1) / np.maximum(counts[draws].sum(1), 1)
    return point, [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def _chance(n: int, name: str) -> float:
    """Expected metric when the relevant line is at a uniformly random rank among *n*."""
    if name == "recall@1":
        return 1.0 / n
    if name == "recall@3":
        return min(3, n) / n
    return sum(1.0 / r for r in range(1, min(5, n) + 1)) / n


def _value(row: dict[str, Any], retriever: str, metric: str) -> float:
    if retriever == CHANCE:
        return _chance(row["n_lines"], metric)
    return _metric(row["rank"][retriever], metric)


def _metric(rank: int | None, name: str) -> float:
    if name == "recall@1":
        return float(rank is not None and rank <= 1)
    if name == "recall@3":
        return float(rank is not None and rank <= 3)
    return 1.0 / rank if rank is not None and rank <= 5 else 0.0   # MRR@5


def retrieval_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    names = [*RETRIEVERS, "bm25 + alias table", CHANCE]
    out: dict[str, Any] = {"queries": sum("rank" in r for r in rows), "by_retriever": {}, "by_stratum": {},
                           "paired_differences": {}, "decoy_top1": {}}
    ranked = [r for r in rows if "rank" in r]
    for metric in ("recall@1", "recall@3", "MRR@5"):
        for name in names:
            by_seed: dict[int, list[float]] = {}
            for r in ranked:
                by_seed.setdefault(r["seed"], []).append(_value(r, name, metric))
            point, ci = _boot_mean(by_seed, rng)
            out["by_retriever"].setdefault(name, {})[metric] = {"value": point, "ci": ci}
            for stratum in STRATA:
                sub = [r for r in ranked if r["stratum"] == stratum]
                by_s: dict[int, list[float]] = {}
                for r in sub:
                    by_s.setdefault(r["seed"], []).append(_value(r, name, metric))
                point, ci = _boot_mean(by_s, rng) if by_s else (float("nan"), [float("nan")] * 2)
                cell = out["by_stratum"].setdefault(stratum, {"queries": len(sub)})
                cell.setdefault(name, {})[metric] = {"value": point, "ci": ci}
        for a, b in (("dense", "bm25"), ("hybrid", "bm25"), ("hybrid", "dense")):
            by_seed = {}
            for r in ranked:
                by_seed.setdefault(r["seed"], []).append(_metric(r["rank"][a], metric) - _metric(r["rank"][b], metric))
            point, ci = _boot_mean(by_seed, rng)
            out["paired_differences"].setdefault(f"{a} - {b}", {})[metric] = {
                "value": point, "ci": ci, "excludes_zero": ci[0] > 0 or ci[1] < 0}
    decoy_rows = [r for r in rows if "decoy_top1" in r]
    out["decoy_queries"] = len(decoy_rows)
    for name in names[:-1]:
        by_seed = {}
        for r in decoy_rows:
            by_seed.setdefault(r["seed"], []).append(float(r["decoy_top1"][name]))
        point, ci = _boot_mean(by_seed, rng)
        out["decoy_top1"][name] = {"value": point, "ci": ci}
    return out


# ---------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------


def _policies() -> dict[str, tuple[Callable, str]]:
    """label -> (policy, retriever)."""
    out: dict[str, tuple[Callable, str]] = {
        "oracle (ground truth)": (policies.oracle, "bm25"),
        "platforms only (no text)": (policies.platforms_only, "bm25"),
        "full read, fixed order": (policies.text_full_read, "bm25"),
        "adaptive reads (rubric_heuristic)": (policies.rubric_heuristic, "bm25"),
        "keyword hits only (no platforms, no aliases)": (policies.keyword_hits_only, "bm25"),
        "random labels": (policies.random_quota, "bm25"),
    }
    for r in RETRIEVERS:
        out[f"search, canonical queries, {r}"] = (functools.partial(policies.rubric_with_search, expand=False), r)
        out[f"search, alias-table queries, {r}"] = (policies.rubric_with_search, r)
    out["search, alias-table queries, bm25, no absence inference"] = (
        functools.partial(policies.rubric_with_search, infer_absence=False), "bm25")
    return out


def end_to_end(seeds: range, threshold: float) -> dict[str, Any]:
    rng = np.random.default_rng(1)
    scores: dict[str, list[float]] = {}
    steps: dict[str, list[int]] = {}
    for label, (pol, retriever) in _policies().items():
        t = time.time()
        sc, st = [], []
        for seed in seeds:
            env = RecruitmentEnvironment()
            env.reset("evidence", seed, retriever=retriever)
            pol(env)
            s = env.state()
            sc.append(s.episode_score)
            st.append(s.step_number)
        scores[label], steps[label] = sc, st
        print(f"  {label}: mean {np.mean(sc):.3f} in {time.time() - t:.0f}s", flush=True)
    n = len(seeds)
    draws = rng.integers(0, n, size=(BOOT, n))
    table = {}
    for label, sc in scores.items():
        a = np.array(sc)
        means = a[draws].mean(1)
        table[label] = {"mean": float(a.mean()), "ci": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
                        "pass_rate": float((a >= threshold).mean()), "mean_steps": float(np.mean(steps[label]))}
    pairs = [
        ("search, alias-table queries, bm25", "platforms only (no text)"),
        ("search, alias-table queries, bm25", "full read, fixed order"),
        ("search, alias-table queries, bm25", "adaptive reads (rubric_heuristic)"),
        ("search, canonical queries, bm25", "adaptive reads (rubric_heuristic)"),
        ("search, canonical queries, dense", "search, canonical queries, bm25"),
        ("search, canonical queries, hybrid", "search, canonical queries, bm25"),
        ("search, alias-table queries, bm25", "search, alias-table queries, dense"),
        ("search, alias-table queries, bm25", "search, canonical queries, bm25"),
        ("full read, fixed order", "platforms only (no text)"),
        ("search, alias-table queries, bm25", "search, alias-table queries, bm25, no absence inference"),
        ("search, alias-table queries, bm25, no absence inference", "search, alias-table queries, dense"),
    ]
    diffs = {}
    for a, b in pairs:
        d = np.array(scores[a]) - np.array(scores[b])
        means = d[draws].mean(1)
        ci = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
        diffs[f"{a} vs {b}"] = {"diff": float(d.mean()), "ci": ci, "excludes_zero": ci[0] > 0 or ci[1] < 0}
    return {"seeds": n, "threshold": threshold, "policies": table, "paired_differences": diffs}


def budget_sweep() -> dict[str, Any]:
    """Search against reading at several budgets, on the seeds the budget was chosen on."""
    import dataclasses

    from recruitenv import tasks as task_module

    base = task_module.TASK_REGISTRY["evidence"]
    rng = np.random.default_rng(2)
    pols = {
        "search, canonical queries, bm25": functools.partial(policies.rubric_with_search, expand=False),
        "search, alias-table queries, bm25": policies.rubric_with_search,
        "adaptive reads (rubric_heuristic)": policies.rubric_heuristic,
        "full read, fixed order": policies.text_full_read,
        "platforms only (no text)": policies.platforms_only,
    }
    out: dict[str, Any] = {"seeds": [SWEEP_SEEDS.start, SWEEP_SEEDS.stop - 1], "budgets": {}}
    try:
        for budget in SWEEP_BUDGETS:
            task_module.TASK_REGISTRY["evidence"] = dataclasses.replace(base, max_steps=budget)
            sc = {}
            for label, pol in pols.items():
                vals = []
                for seed in SWEEP_SEEDS:
                    env = RecruitmentEnvironment()
                    env.reset("evidence", seed)
                    pol(env)
                    vals.append(env.state().episode_score)
                sc[label] = np.array(vals)
            row: dict[str, Any] = {"means": {k: float(v.mean()) for k, v in sc.items()}, "vs_reading": {}}
            draws = rng.integers(0, len(SWEEP_SEEDS), size=(BOOT, len(SWEEP_SEEDS)))
            for label in ("search, canonical queries, bm25", "search, alias-table queries, bm25"):
                d = sc[label] - sc["adaptive reads (rubric_heuristic)"]
                m = d[draws].mean(1)
                ci = [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
                row["vs_reading"][label] = {"diff": float(d.mean()), "ci": ci, "excludes_zero": ci[0] > 0 or ci[1] < 0}
            out["budgets"][str(budget)] = row
            print(f"  budget {budget}: " + ", ".join(f"{k} {v:.3f}" for k, v in row["means"].items()), flush=True)
    finally:
        task_module.TASK_REGISTRY["evidence"] = base
    return out


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def _ci(ci: list[float]) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def to_markdown(result: dict[str, Any]) -> str:
    p, r, e = result["provenance"], result["retrieval"], result["end_to_end"]
    names = [*RETRIEVERS, "bm25 + alias table", CHANCE]
    lines = [
        "# Retrieval on the evidence task",
        "",
        f"Generated by `{p['command']}` at commit `{p['commit']}`. Seeds 0–{p['seeds'] - 1}; "
        f"dense model `{p['dense_model']}` at revision `{p['dense_revision'][:12]}`. "
        "Intervals are 95% bootstrap over seeds; differences are paired on seeds.",
        "",
        "## Retrieval quality",
        "",
        f"{r['queries']} queries: for every candidate and every job skill it has, the skill's canonical "
        "name as the query, and the line that carries the skill as the relevant result. "
        "`bm25 + alias table` expands the query with the published alias table that also wrote the "
        "text, so it is an upper reference rather than a retriever. The random ranking is the chance "
        "baseline (a resume has about a dozen lines). Overall recall mostly reflects the mix of "
        "canonical and alias lines the generator writes (59% canonical); see the breakdown below.",
        "",
        "| Retriever | recall@1 | recall@3 | MRR@5 |",
        "|---|---|---|---|",
    ]
    for name in names:
        m = r["by_retriever"][name]
        lines.append(f"| {name} | " + " | ".join(
            f"{m[k]['value']:.3f} {_ci(m[k]['ci'])}" for k in ("recall@1", "recall@3", "MRR@5")) + " |")
    lines += ["", "Paired differences:", "", "| Difference | recall@1 | recall@3 | MRR@5 |", "|---|---|---|---|"]
    for pair, m in r["paired_differences"].items():
        lines.append(f"| {pair} | " + " | ".join(
            f"{m[k]['value']:+.3f} {_ci(m[k]['ci'])}" for k in ("recall@1", "recall@3", "MRR@5")) + " |")
    lines += ["", "### By how the evidence is written (recall@3)", "",
              "| Evidence | Queries | " + " | ".join(names) + " |", "|---" * (len(names) + 2) + "|"]
    for stratum in STRATA:
        cell = r["by_stratum"][stratum]
        lines.append(f"| {stratum} | {cell['queries']} | " + " | ".join(
            f"{cell[n]['recall@3']['value']:.3f}" for n in names) + " |")
    lines += ["", f"### Decoys ({r['decoy_queries']} queries for a required skill the candidate lacks, "
              "where a decoy line names a near-miss)", "",
              "Share of searches whose top line is the decoy:", "", "| Retriever | Decoy at rank 1 |", "|---|---|"]
    for name in names[:-1]:
        lines.append(f"| {name} | {r['decoy_top1'][name]['value']:.3f} {_ci(r['decoy_top1'][name]['ci'])} |")
    lines += ["", "## End to end: task score with and without search", "",
              f"{e['seeds']} seeds, budget 70 steps, pass line {e['threshold']}.", "",
              "| Policy | Mean score [95% CI] | Pass rate | Mean steps used |", "|---|---|---|---|"]
    for label, m in e["policies"].items():
        lines.append(f"| {label} | {m['mean']:.3f} {_ci(m['ci'])} | {m['pass_rate']:.2f} | {m['mean_steps']:.1f} |")
    lines += ["", "| Paired difference | Mean [95% CI] | Interval excludes 0 |", "|---|---|---|"]
    for pair, m in e["paired_differences"].items():
        lines.append(f"| {pair} | {m['diff']:+.3f} {_ci(m['ci'])} | {'yes' if m['excludes_zero'] else 'no'} |")
    sw = result["budget_sweep"]
    lines += ["", f"## Budget sweep (seeds {sw['seeds'][0]}–{sw['seeds'][1]}, where the budget was chosen)", "",
              "| Budget | Platforms only | Full read | Adaptive reads | Search, canonical, bm25 | Search, alias table, bm25 "
              "| Canonical search − adaptive reads [95% CI] |", "|---|---|---|---|---|---|---|"]
    for b, row in sw["budgets"].items():
        m, v = row["means"], row["vs_reading"]["search, canonical queries, bm25"]
        lines.append(f"| {b} | {m['platforms only (no text)']:.3f} | {m['full read, fixed order']:.3f} "
                     f"| {m['adaptive reads (rubric_heuristic)']:.3f} | {m['search, canonical queries, bm25']:.3f} "
                     f"| {m['search, alias-table queries, bm25']:.3f} | {v['diff']:+.3f} {_ci(v['ci'])} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--out", default="docs/results")
    args = ap.parse_args()
    from recruitenv.retrieval import DENSE_MODEL, DENSE_REVISION
    from recruitenv.tasks import TASK_REGISTRY

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    seeds = range(args.seeds)
    t = time.time()
    rows = retrieval_rows(seeds)
    print(f"retrieval rows: {len(rows)} in {time.time() - t:.0f}s", flush=True)
    result = {
        "provenance": {"command": "python scripts/retrieval_report.py " + " ".join(sys.argv[1:]),
                       "commit": commit or "unknown", "seeds": args.seeds,
                       "dense_model": DENSE_MODEL, "dense_revision": DENSE_REVISION},
        "retrieval": retrieval_summary(rows),
        "end_to_end": end_to_end(seeds, TASK_REGISTRY["evidence"].success_threshold),
        "budget_sweep": budget_sweep(),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrieval.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (out / "retrieval.md").write_text(to_markdown(result))
    print(to_markdown(result))


if __name__ == "__main__":
    main()
