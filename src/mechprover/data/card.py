from pathlib import Path

import pandas as pd

SPLIT_ORDER = ["train", "dev", "train_extra", "val_id", "test_id"]
SPLIT_USE = {
    "train": "SFT, DPO and RL",
    "dev": "Model selection during training (whole priority groups)",
    "train_extra": "Additional training paths from the review partition; held back until the duplicate rule is settled",
    "val_id": "Checkpoint selection across stages (frozen validation groups)",
    "test_id": "In-distribution test (frozen test groups, one path per reaction)",
}


def table(frame: pd.DataFrame) -> str:
    head = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(frame[c]) else "---" for c in frame.columns) + "|"
    return "\n".join([head, rule] + ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)])


def withheld_note(withheld: pd.DataFrame | None) -> str:
    if withheld is None or withheld.empty:
        return ""
    sizes = ", ".join(f"`{s}` ({n} paths)" for s, n in withheld.split.value_counts().reindex(
        [s for s in SPLIT_ORDER if s in set(withheld.split)]).items())
    return (f"\nThis copy holds the train side only. The held-out splits {sizes} come from the `isolated` partition "
            "and are excluded from this repository.\n")


def write_card(out: Path, cfg: dict, log_rows: list[dict], kept: pd.DataFrame,
               withheld: pd.DataFrame | None = None) -> None:
    """Dataset card: counts per step, split sizes, presumed-material and review caveats, license."""
    steps = pd.DataFrame([{"step": r["step"], "rows in": r["rows_in"], "rows out": r["rows_out"],
                           "drops": "; ".join(f"{k} {v}" for k, v in r["drops"].items()) or "none"}
                          for r in log_rows])
    splits = (kept.groupby("split").agg(paths=("path_key", "size"), groups=("extended_group", "nunique"),
                                        reactions=("reaction_id", "nunique"),
                                        median_events=("n_events", "median"),
                                        stereo_share=("stereo_required", "mean"),
                                        presumed_share=("presumed_material", "mean"))
              .reindex([s for s in SPLIT_ORDER if s in set(kept.split)]).reset_index())
    splits["stereo_share"] = splits.stereo_share.map("{:.1%}".format)
    splits["presumed_share"] = splits.presumed_share.map("{:.1%}".format)
    splits["use"] = splits.split.map(SPLIT_USE)
    audit = next(r for r in log_rows if r["step"] == "leakage_audit")
    lengths = kept.n_events.astype(int).value_counts().sort_index()
    text = f"""---
license: other
configs:
- config_name: paths
  data_files: paths.parquet
- config_name: states
  data_files: states.parquet
- config_name: tasks
  data_files: tasks.jsonl.gz
---

# UMR-Gym native data, {cfg['version']}

Known-product mechanism reconstruction tasks built from the ABSynth-UMR bundle
(`{cfg['bundle_root']}`). Every kept path replays with the bundled executor (formal pass, recorded product
reached, mapped inventory matches), replays again as agent steps through the `umr` tool to the same
intermediates, and earns the full verifier reward when its own steps are submitted.
{withheld_note(withheld)}
## Counts after each step

{table(steps)}

## Splits

{table(splits)}

Splits are made by `extended_group`; no group crosses the train and held-out boundary. The
`isolated` partition contributes only its frozen validation and test groups; its reserved paths and the
train paths that share a group with them are not used.

## Leakage audit

- Held-out rows whose template sequence also occurs on the train side:
  {audit['heldout_rows_sharing_train_template']} of {audit['heldout_rows']}. The held-out splits therefore measure
  in-distribution performance.
- Train rows removed because their canonical reactants and product equal a held-out reaction:
  {audit['drops'].get('same_reaction_as_heldout', 0)}.
- Rows removed because product and a reactant match a FukuyamaBench reaction:
  {audit['drops'].get('fukuyama_overlap', 0)}. Rows whose product alone matches a FukuyamaBench product:
  {audit['fukuyama_product_only_overlap']} (kept).

## Route length of kept paths

{table(pd.DataFrame({'events': lengths.index, 'paths': lengths.values}))}

## Caveats

- **Unreviewed chemistry.** Human chemical approval is 0 for every record. Replay success means the route
  is formally valid in UMR, not that a chemist confirmed it.
- **Presumed material.** The executor's starting inventory can include presumed reagents and a presumed
  quench or workup that the source record does not list (`presumed_material` tag; share per split above).
  Task instructions show the executor's inventory, not only the recorded reactants.
- **Known product only.** The recorded product may have influenced template choice and atom mapping during
  reconstruction, so the data supports known-product reconstruction, not product prediction.
- **Reference bias.** Intermediates come from one reconstructed route per path; a different valid mechanism
  scores on the structural term only.

## License

Source data: ABSynth (https://allchemy.net/#absynth, doi:10.1021/jacs.6c08434). Redistribution and
training use follow the authorization obtained from the ABSynth providers. Keep every derived repository
private until the release terms are confirmed. UMR executor: MIT (named-reaction data CC BY 4.0).
"""
    (out / "README.md").write_text(text)
