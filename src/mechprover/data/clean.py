import argparse
import gzip
import json
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path

import pandas as pd
import yaml
from huggingface_hub import hf_hub_download
from rdkit import Chem, rdBase
from tokenizers import Tokenizer

from mechprover.data import bundle
from mechprover.data.card import write_card
from mechprover.data.tasks import build, task_id_of
from mechprover.env.executor import (RouteError, contains, mapped_pieces, product_species, render, skeleton_species,
                                     species)
from mechprover.env.tool import step_argv
from mechprover.env.verifier import score_steps

ROOT = Path(__file__).resolve().parents[3]
INDEX_COLUMNS = ["path_key", "line", "reaction_id", "partition", "frozen_split", "extended_group", "events",
                 "source_family", "witness_source", "planning_status", "in_preview"]


class Log:
    """Records rows in, rows out and a count per drop reason for every step."""

    def __init__(self, path: Path):
        self.path = path
        path.write_text("")
        self.rows = []

    def step(self, name: str, rows_in: int, rows_out: int, drops: Counter | None = None, **extra):
        row = {"step": name, "rows_in": rows_in, "rows_out": rows_out, "drops": dict(drops or {}), **extra}
        self.rows.append(row)
        with self.path.open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)


@cache
def tokenizer(repo: str) -> Tokenizer:
    return Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))


def canon(smiles: str, stereo: bool) -> str | None:
    """Canonical form of a (possibly multi-molecule) SMILES, molecules sorted alphabetically."""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return ".".join(sorted(Chem.MolToSmiles(p, isomericSmiles=stereo) for p in Chem.GetMolFrags(mol, asMols=True)))


def presumed_material(umr: dict) -> tuple[bool, int]:
    """Presumed material: a phase whose conditions are a proposed completion, and atoms phases introduce."""
    phases = umr.get("phases") or []
    presumed = any((p.get("conditions") or {}).get("conditions_origin") == "proposed_completion" for p in phases)
    return presumed, sum(len(p.get("activate_atom_ids") or []) for p in phases)


def process(record: dict, root: Path, tokenizer_repo: str) -> tuple[dict, list[dict], dict | None]:
    """Replay, materialization, structure checks and tags for one route (cleaning steps 2, 3, 4, 7).

    Returns (path row, state rows, task-table payload); the last two are empty for a failed route.
    """
    src, umr, cls = record["source"], record["umr"], record["classification"]
    presumed, introduced = presumed_material(umr)
    row = {
        "path_key": record["path_key"], "task_id": task_id_of(record),
        "reactants_canon": canon(src["recorded_reactants_smiles"], False),
        "product_canon": canon(src["recorded_product_smiles"], False),
        "product_canon_iso": canon(src["recorded_product_smiles"], True),
        "template_sequence": "|".join(cls.get("template_sequence") or []),
        "named_tags": "|".join(cls.get("named_tags") or []), "coupling_type": cls.get("coupling_type"),
        "presumed_material": presumed, "introduced_atoms": introduced,
    }
    # Step 2: document-level replay as the bundle defines it (formal, endpoint, mapped inventory).
    try:
        summary, result = bundle.document_replay(root, record)
    except ValueError as exc:
        return {**row, "status": f"bundle_replay_error: {exc}"}, [], None
    row.update(formal=summary["formal"] == "passed", endpoint_matches=summary.get("endpoint_matches", False),
               inventory_matches=summary.get("inventory_matches", False))
    if summary["status"] != "passed":
        return {**row, "status": f"bundle_replay_{summary['status']}"}, [], None
    # Replaying as agent steps must give the document's intermediates, and the oracle must score 1.
    try:
        material = build(record)
    except RouteError as exc:
        return {**row, "status": f"agent_replay_error: {str(exc).splitlines()[0]}"}, [], None
    by_id = {v.view_id: v for v in result.document.views}
    document_views = [by_id[e["product_view_id"]] for e in umr["events"]]
    views = material.views
    # A document can switch Lewis view through resonance transforms, so compare resonance-invariant
    # keys and tag whether the exact forms differ.
    if [skeleton_species(v) for v in views[1:]] != [skeleton_species(v) for v in document_views]:
        return {**row, "status": "agent_document_mismatch"}, [], None
    row["resonance_view_differs"] = [species(v, True) for v in views[1:]] != [species(v, True) for v in document_views]
    metrics, report = score_steps(material.reference, material.steps)
    if metrics["reward"] != 1.0 or metrics["matches_reference"] != 1.0:
        return {**row, "status": "oracle_not_full_score", "oracle_error": report["error"]}, [], None
    if row["product_canon"] is None or row["reactants_canon"] is None:
        return {**row, "status": "unparseable_record_smiles"}, [], None
    # Steps 3 and 7: per-state materialization and tags.
    target = product_species(src["recorded_product_smiles"], False)
    hits = [i for i, v in enumerate(views) if contains(species(v, False), target)]
    texts = [render(v) for v in views]
    counts = [len(tokenizer(tokenizer_repo).encode(t).ids) for t in texts]
    steps = material.steps
    row.update(
        status="ok", n_events=len(steps), n_atoms=len(views[0].atoms),
        stereo_required=report["stereo_required"],
        product_in_initial=bool(hits and hits[0] == 0), product_first_step=hits[0] if hits else -1,
        state_tokens_initial=counts[0], state_tokens_max=max(counts),
        n_general_events=sum(bool(s.general_event) for s in steps),
        n_moves_only=sum(bool(s.moves) and not (s.general_event or s.template or s.rule) for s in steps),
        n_template=sum(bool(s.template) for s in steps), n_rule=sum(bool(s.rule) for s in steps),
        n_geometry=sum(len(s.geometry) for s in steps), n_bindings=sum(bool(s.bindings) for s in steps),
        phase_switch=len({s.phase for s in steps if s.phase}) > 1,
        event_types="|".join(sorted({s.event_type for s in steps})),
    )
    states = [{"path_key": record["path_key"], "index": i, "mapped_smiles": mapped_pieces(v),
               "species": list(species(v, True)), "tokens": n} for i, (v, n) in enumerate(zip(views, counts))]
    payload = {
        "task_id": material.task_id, "path_key": record["path_key"],
        "source": {k: src[k] for k in ("reaction_id", "name", "doi", "conditions", "recorded_reactants_smiles",
                                       "recorded_product_smiles")},
        "start": material.task["start"], "product_smiles": material.task["product_smiles"],
        "intermediates": material.reference["intermediates"],
        "steps": [s.model_dump(exclude_defaults=True) for s in steps],
        # Instruction start state and oracle commands, in the formats of umr show and umr step.
        "initial_state": texts[0],
        "oracle": [step_argv(s) for s in steps],
    }
    return row, states, payload


def fukuyama_reactions(directory: Path) -> list[tuple[set[str], str]]:
    """(reactant set, product) canonical SMILES without stereo for every FukuyamaBench reaction."""
    out = []
    for case in sorted(directory.iterdir()):
        for reaction in json.loads((case / "mechanism.json").read_text())["reactions"]:
            reactants = {canon(r["smiles"], False) for r in reaction["reactants"]} - {None}
            for product in reaction["products"]:
                key = canon(product["smiles"], False)
                if key:
                    out.append((reactants, key))
    return out


TAG_COLUMNS = ["split", "extended_group", "n_events", "source_family", "stereo_required", "presumed_material",
               "long_route", "protection_family", "state_tokens_max", "n_general_events", "n_geometry"]


def task_rows(payloads: dict[str, str], kept: pd.DataFrame) -> list[dict]:
    """Task table for the Harbor adapter: start document, product, intermediates, steps and tags."""
    tags = json.loads(kept.set_index("path_key")[TAG_COLUMNS].to_json(orient="index"))
    rows = [{**json.loads(payloads[key]), "split": tags[key]["split"], "tags": tags[key]} for key in kept.path_key]
    return sorted(rows, key=lambda r: r["task_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description="P1 cleaning pipeline for the ABSynth-UMR bundle.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.yaml")
    parser.add_argument("--limit", type=int, help="Process only the first N selected paths (smoke runs).")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    root = ROOT / cfg["bundle_root"]
    out = ROOT / cfg["output_dir"] / cfg["version"] / ("smoke" if args.limit else "")
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "log.jsonl")
    started = time.time()

    # Step 1: integrity check.
    verified = bundle.tools(root).verify(root, deep=True)
    if verified["paths"] != cfg["expected_paths"]:
        raise ValueError(f"Expected {cfg['expected_paths']} paths, found {verified['paths']}")
    index = pd.DataFrame(bundle.index(root))[INDEX_COLUMNS]
    log.step("load_and_verify", cfg["expected_paths"], len(index), hashes_checked=verified["document_hashes_checked"],
             partitions=verified["partitions"])

    # Select partitions and frozen splits; isolated reserved and isolated train never reach later steps.
    used = index.apply(lambda r: r.frozen_split in cfg["use"].get(r.partition, []), axis=1)
    selected = index[used].sort_values("path_key").head(args.limit) if args.limit else index[used]
    log.step("select_partitions", len(index), len(selected),
             Counter(f"not_used:{p}/{s}" for p, s in index[~used][["partition", "frozen_split"]].itertuples(index=False)))

    # Steps 2, 3, 4, 7 in parallel.
    worker = partial(process, root=root, tokenizer_repo=cfg["tokenizer"])
    rows, states, payloads = [], [], {}
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        for n, (row, state_rows, payload) in enumerate(
                pool.map(worker, bundle.records(root, keys=set(selected.path_key)), chunksize=8), 1):
            rows.append(row)
            states.extend(state_rows)
            if payload:
                payloads[row["path_key"]] = json.dumps(payload, ensure_ascii=False)
            if n % 500 == 0:
                print(f"replayed {n}/{len(selected)} in {time.time() - started:.0f}s", flush=True)
    paths = selected.merge(pd.DataFrame(rows), on="path_key", how="left", validate="one_to_one")
    replayed = paths.status == "ok"
    log.step("replay_and_materialize", len(paths), int(replayed.sum()),
             Counter(paths.status[~replayed].str.split(":").str[0]),
             states=len(states), oracle_full_score=int(replayed.sum()))
    paths["drop_reason"] = paths.status.where(~replayed, None)

    # A route whose start state already contains the product has nothing to learn.
    trivial = replayed & paths.product_in_initial.fillna(False).astype(bool)
    paths.loc[trivial, "drop_reason"] = "product_in_initial_state"
    log.step("validate_structures", int(replayed.sum()), int((replayed & ~trivial).sum()),
             Counter({"product_in_initial_state": int(trivial.sum())}))

    # Step 5: deduplicate. Train side keeps every distinct path; eval splits keep the smallest path_key per reaction.
    alive = paths.drop_reason.isna()
    heldout = paths.partition == "isolated"
    duplicate = alive & heldout & paths.duplicated(subset=["reaction_id"], keep="first")
    paths.loc[duplicate, "drop_reason"] = "duplicate_reaction_in_eval_split"
    train_side = paths.partition != "isolated"
    multi = paths[alive & train_side].groupby("reaction_id").size()
    log.step("deduplicate", int(alive.sum()), int((paths.drop_reason.isna()).sum()),
             Counter({"duplicate_reaction_in_eval_split": int(duplicate.sum())}),
             train_reactions_with_multiple_paths=int((multi > 1).sum()),
             train_paths_in_those_reactions=int(multi[multi > 1].sum()))

    # Step 6: leakage audit.
    alive = paths.drop_reason.isna()
    train_groups = set(paths.extended_group[alive & train_side])
    held_groups = set(paths.extended_group[alive & heldout])
    crossing = train_groups & held_groups
    if crossing:
        raise ValueError(f"extended_group crosses the train/held-out boundary: {sorted(crossing)[:10]}")
    held_pairs = set(zip(paths.reactants_canon[alive & heldout], paths.product_canon[alive & heldout]))
    same_reaction = alive & train_side & pd.Series(
        [(a, b) in held_pairs for a, b in zip(paths.reactants_canon, paths.product_canon)], index=paths.index)
    paths.loc[same_reaction, "drop_reason"] = "same_reaction_as_heldout"
    held_ids = set(paths.reaction_id[alive & heldout])
    held_templates = set(paths.template_sequence[alive & heldout])
    fuku = fukuyama_reactions(ROOT / cfg["fukuyama_dir"])
    fuku_products = {p for _, p in fuku}
    by_product = {}
    for reactants, product in fuku:
        by_product.setdefault(product, set()).update(reactants)
    fuku_hit = paths.drop_reason.isna() & pd.Series(
        [bool(p in by_product and set(r.split(".")) & by_product[p]) if isinstance(r, str) else False
         for r, p in zip(paths.reactants_canon, paths.product_canon)], index=paths.index)
    paths.loc[fuku_hit, "drop_reason"] = "fukuyama_overlap"
    alive_now = paths.drop_reason.isna()
    log.step("leakage_audit", int(alive.sum()), int(alive_now.sum()),
             Counter({"same_reaction_as_heldout": int(same_reaction.sum()), "fukuyama_overlap": int(fuku_hit.sum())}),
             group_overlap=0, train_reaction_id_overlap=int((alive & train_side & paths.reaction_id.isin(held_ids)).sum()),
             heldout_rows_sharing_train_template=int((alive_now & heldout & paths.template_sequence.isin(
                 set(paths.template_sequence[alive_now & train_side]))).sum()),
             heldout_rows=int((alive_now & heldout).sum()),
             train_rows_sharing_heldout_template=int((alive_now & train_side & paths.template_sequence.isin(held_templates)).sum()),
             fukuyama_product_only_overlap=int((alive & paths.product_canon.isin(fuku_products)).sum()))

    # Step 8: task filters and flags.
    alive = paths.drop_reason.isna()
    too_long = alive & (paths.state_tokens_max > cfg["filter"]["max_state_tokens"])
    paths.loc[too_long, "drop_reason"] = "state_exceeds_token_budget"
    paths["long_route"] = paths.n_events >= cfg["filter"]["flag_events_at_least"]
    paths["protection_family"] = paths.source_family.isin(
        [bundle.SOURCE_FAMILY[name] for name in cfg["filter"]["flag_families"]])
    kept = paths.drop_reason.isna()
    log.step("filter", int(alive.sum()), int(kept.sum()), Counter({"state_exceeds_token_budget": int(too_long.sum())}),
             flagged_long_route=int((kept & paths.long_route).sum()),
             flagged_protection=int((kept & paths.protection_family).sum()))

    # Splits: whole priority groups for dev, review as train_extra, isolated validation/test as val_id/test_id.
    groups = sorted(set(paths.extended_group[kept & (paths.partition == "priority")]), key=int)
    rng = random.Random(cfg["seed"])
    dev_groups = set(rng.sample(groups, round(len(groups) * cfg["dev_fraction"])))
    split = {"priority": "train", "review": "train_extra"}
    paths["split"] = [
        None if not k else ("dev" if p == "priority" and g in dev_groups else split.get(p) or
                            {"validation": "val_id", "test": "test_id"}[f])
        for k, p, g, f in zip(kept, paths.partition, paths.extended_group, paths.frozen_split)]
    sizes = paths[kept].groupby("split").agg(paths=("path_key", "size"), groups=("extended_group", "nunique"),
                                              reactions=("reaction_id", "nunique"))
    log.step("splits", int(kept.sum()), int(kept.sum()), splits=sizes.to_dict(orient="index"))

    paths.to_parquet(out / "paths.parquet", index=False)
    pd.DataFrame(states).to_parquet(out / "states.parquet", index=False)
    tasks = task_rows(payloads, paths[kept])
    with gzip.open(out / "tasks.jsonl.gz", "wt") as handle:
        for row in tasks:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    log.step("write_tables", int(kept.sum()), len(tasks), seconds=round(time.time() - started))
    write_card(out, cfg, log.rows, paths[kept])


if __name__ == "__main__":
    main()
