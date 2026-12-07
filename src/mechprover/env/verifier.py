import argparse
import json
from collections import Counter
from pathlib import Path

from mechprover.env.executor import Session, Step, contains, product_species, skeleton_species, species
from mechprover.eval.fukuyama_matching import checkpoints_matched

# Fixed scale of the count variant: p90 of checks per train-side route, as T1 does (instruction.md 6.4).
S_FIXED = 8.0
MAX_STEPS = 64


def reference_record(start: dict, product_smiles: str, intermediate_views) -> dict:
    """Verifier reference: start document, product, and reference intermediates as resonance-invariant species."""
    return {
        "start": start,
        "product_smiles": product_smiles,
        "intermediates": [list(skeleton_species(v)) for v in intermediate_views],
    }


def lcs(a: list, b: list) -> int:
    """Length of the longest common subsequence: reference intermediates matched in order."""
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]


def load_steps(route_path: Path) -> list[Step]:
    if not route_path.exists():
        return []
    return [Step.model_validate(s) for s in json.loads(route_path.read_text())["steps"]]


def score(reference: dict, route_path: Path) -> tuple[dict, dict]:
    """Return (flat metrics for reward.json, per-check report)."""
    # The route file comes from the agent container and is untrusted: a parse failure fails the replay gate.
    try:
        steps = load_steps(route_path)
    except Exception as exc:
        return score_steps(reference, [], f"{type(exc).__name__}: {exc}")
    return score_steps(reference, steps)


def score_steps(reference: dict, steps: list[Step], load_error: str | None = None) -> tuple[dict, dict]:
    product = reference["product_smiles"]
    intermediates = [tuple(k) for k in reference["intermediates"]]
    k = len(intermediates)
    stereo_required = product_species(product, True) != product_species(product, False)
    error, states = load_error, []
    if error is None:
        # The executor can raise any exception on untrusted steps; each one fails the replay gate.
        try:
            if len(steps) > MAX_STEPS:
                raise ValueError(f"Route has {len(steps)} steps; the limit is {MAX_STEPS}")
            states = Session(reference["start"], steps).views()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    replay_ok = error is None
    route_keys = [skeleton_species(v) for v in states[1:]]
    stereo_keys = [species(v, True) for v in states]
    final = states[-1] if states else None
    constitution = replay_ok and contains(species(final, False), product_species(product, False))
    stereo = constitution and contains(species(final, True), product_species(product, True))
    # Gold routes often keep working on byproducts after the product appears, so there is no
    # stop-at-first-arrival check; only revisiting a state is penalized.
    no_repeat = constitution and len(set(stereo_keys)) == len(stereo_keys)
    matched = lcs(route_keys, intermediates) if replay_ok else 0

    checks = [(f"intermediate_{i + 1}", replay_ok and i < matched) for i in range(k)]
    checks.append(("product_constitution", constitution))
    if stereo_required:
        checks.append(("product_stereo", stereo))
    checks.append(("no_repeat", no_repeat))
    total, passed = len(checks), sum(ok for _, ok in checks)

    s = float(replay_ok and constitution and (stereo or not stereo_required))
    r = matched / k if k else s
    solved = float(passed == total)
    metrics = {
        "reward": 1.0 if s == 1.0 and r == 1.0 else (s + r) / 4.0,
        "executes_to_product": s,
        "matches_reference": float(s == 1.0 and r == 1.0),
        "matched_fraction": r,
        "replay_ok": float(replay_ok),
        "product_constitution": float(constitution),
        "product_stereo": float(stereo),
        "no_repeat": float(no_repeat),
        "n_steps": float(len(steps)),
        "binary": solved,
        "ratio": passed / total,
        "count": passed / S_FIXED,
        "offset": 1.5 if solved else 0.5 * passed / total,
    }
    report = {"checks": dict(checks), "matched": matched, "reference_intermediates": k,
              "stereo_required": stereo_required, "error": error}
    if "fukuyama" in reference:
        metrics |= fukuyama_metrics(reference["fukuyama"], states if replay_ok else [])
    return metrics, report


def step_products(states) -> list[tuple[list[str], list[str]]]:
    """Species each step formed (with and without stereo), as the predicted products of that step."""
    out = []
    for before, after in zip(states, states[1:]):
        formed = [(Counter(species(after, s)) - Counter(species(before, s))).elements() for s in (True, False)]
        out.append(tuple(list(f) for f in formed))
    return out


def fukuyama_metrics(reference: dict, states) -> dict:
    """FukuyamaBench's own score: its checkpoints matched in order by the species each route step formed.

    Stereo marks are compared only when the reference writes them, as the benchmark's SMILES mostly omit them."""
    stereo = any(c in p["smiles"] for step in reference["steps"] for p in step for c in "@/\\")
    pathway = [with_stereo if stereo else flat for with_stereo, flat in step_products(states)]
    total = len(reference["checkpoints"])
    matched = checkpoints_matched(pathway, reference["steps"], reference["checkpoints"])
    return {"fukuyama_exact": float(matched == total), "fukuyama_checkpoints": matched / total}


def main() -> int:
    parser = argparse.ArgumentParser(description="Score a UMR-Gym route against the hidden reference.")
    parser.add_argument("--reference", type=Path, default=Path("/tests/reference.json"))
    parser.add_argument("--route", type=Path, default=Path("/app/route.json"))
    parser.add_argument("--out", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()
    metrics, report = score(json.loads(args.reference.read_text()), args.route)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "reward.json").write_text(json.dumps(metrics, indent=1))
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({**metrics, **report}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
