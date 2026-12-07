import gzip
import json
import random
import shlex
import shutil
import tomllib
from pathlib import Path

from umr_gym.harness import BUDGET

TEMPLATE_DIR = Path(__file__).parent / "task-template"
REPO = Path(__file__).resolve().parents[4]
DEFAULT_TASKS = REPO / "outputs" / "clean" / "v1" / "tasks.jsonl.gz"


def base_image() -> str:
    """Docker tag and E2B template name of the shared image: umr-gym-base:<mechprover version>."""
    version = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["version"]
    return f"umr-gym-base:{version}"


def fill(text: str, values: dict) -> str:
    """Fill {{name}} placeholders; braces and $ in JSON, bash and TOML are left alone."""
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", str(value))
    if "{{" in text:
        raise ValueError(f"Unfilled placeholder near: {text[text.index('{{'):][:40]}")
    return text


def toml_value(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def phases_text(start: dict) -> str:
    phases = start.get("phases") or []
    if not phases:
        return ""
    lines = ["", "## Phases", "",
             "The reaction runs in declared phases. Steps stay in the current phase until you switch with "
             "`--phase <id>`. Atoms introduced by a later phase cannot react before you switch to it.", ""]
    for p in phases:
        intro = ", ".join(map(str, p.get("activate_atom_ids") or []))
        conditions = {k: v for k, v in (p.get("conditions") or {}).items() if not k.endswith("_zh")}
        line = f"- `{p['phase_id']}` ({p['kind']})"
        if intro:
            line += f": introduces atoms {intro}"
        if conditions:
            line += f"; conditions {json.dumps(conditions, ensure_ascii=False)}"
        lines.append(line)
    return "\n".join(lines) + "\n"


class UMRGymAdapter:
    def __init__(
        self,
        output_dir: Path,
        limit: int | None = None,
        overwrite: bool = False,
        task_ids: list[str] | None = None,
        tasks_file: Path = DEFAULT_TASKS,
        splits: list[str] | None = None,
        image: str | None = None,
        budget: int = BUDGET,
        network_mode: str = "no-network",
        seed: int | None = None,
    ):
        self.output_dir = Path(output_dir)
        self.limit = limit
        self.overwrite = overwrite
        self.task_ids = set(task_ids) if task_ids else None
        self.tasks_file = Path(tasks_file)
        self.splits = set(splits) if splits else None
        self.image = image or base_image()
        self.budget = budget
        self.network_mode = network_mode
        self.seed = seed

    def rows(self) -> list[dict]:
        with gzip.open(self.tasks_file, "rt") as handle:
            rows = [json.loads(line) for line in handle]
        rows = [r for r in rows if (self.splits is None or r["split"] in self.splits)
                and (self.task_ids is None or r["task_id"] in self.task_ids)]
        if self.seed is not None:
            random.Random(self.seed).shuffle(rows)
        return rows[: self.limit] if self.limit else rows

    def write_task(self, row: dict) -> Path:
        target = self.output_dir / row["task_id"]
        if target.exists():
            if not self.overwrite:
                return target
            shutil.rmtree(target)
        shutil.copytree(TEMPLATE_DIR, target)
        source, tags = row["source"], row["tags"]
        values = {
            "task_id": row["task_id"],
            "split": row["split"],
            "name": source["name"],
            "name_toml": toml_value(source["name"]),
            "reactants": source["recorded_reactants_smiles"],
            "conditions": source["conditions"],
            "product": row["product_smiles"],
            "initial_state": row["initial_state"],
            "phases": phases_text(row["start"]),
            "budget": self.budget,
            "image": self.image,
            "network_mode": self.network_mode,
            "path_key": row["path_key"],
            "n_events": int(tags["n_events"]),
            "source_family": toml_value(tags["source_family"]),
            "stereo_required": toml_value(bool(tags["stereo_required"])),
            "presumed_material": toml_value(bool(tags["presumed_material"])),
            "extended_group": toml_value(str(tags["extended_group"])),
            "oracle": "\n".join("umr step " + " ".join(shlex.quote(a) for a in argv) for argv in row["oracle"]),
        }
        for path in target.rglob("*"):
            if path.is_file():
                path.write_text(fill(path.read_text(), values))
        # Start state and known product only; the reference route stays in tests/.
        environment = target / "environment"
        environment.mkdir()
        task = {"task_id": row["task_id"], "start": row["start"], "product_smiles": row["product_smiles"]}
        (environment / "task.json").write_text(json.dumps(task))
        (environment / "route.json").write_text(json.dumps({"steps": []}))
        # reference_extra carries benchmark-specific scoring data, such as FukuyamaBench's checkpoints.
        reference = {"start": row["start"], "product_smiles": row["product_smiles"],
                     "intermediates": row["intermediates"], **row.get("reference_extra", {})}
        (target / "tests" / "reference.json").write_text(json.dumps(reference))
        for script in ("solution/solve.sh", "tests/test.sh"):
            (target / script).chmod(0o755)
        return target

    def run(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        rows = self.rows()
        for row in rows:
            self.write_task(row)
        print(f"Wrote {len(rows)} tasks to {self.output_dir}")
