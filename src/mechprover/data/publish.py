import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import yaml
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import RepositoryNotFoundError

from mechprover.data.card import write_card

ROOT = Path(__file__).resolve().parents[3]
HELDOUT_PARTITION = "isolated"
# Each part goes to its own private repo: the held-out partition never shares a repo with training data.
PARTS = {"train": {"title": "UMR-Gym native data", "splits": {"train", "dev", "train_extra"}},
         "heldout": {"title": "UMR-Gym held-out data", "splits": {"val_id", "test_id"}}}
FILES = ["README.md", "log.jsonl", "paths.parquet", "states.parquet", "tasks.jsonl.gz"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_private(api: HfApi, repo: str) -> bool:
    return api.repo_info(repo, repo_type="dataset").private


def anonymous_denied(repo: str) -> bool:
    try:
        HfApi(token=False).repo_info(repo, repo_type="dataset")
    except RepositoryNotFoundError:
        return True
    return False


def ensure_private(api: HfApi, repo: str) -> None:
    # Nothing is uploaded unless the repo is private and hidden from anonymous requests.
    if not is_private(api, repo):
        api.update_repo_settings(repo, private=True, repo_type="dataset")
    if not is_private(api, repo) or not anonymous_denied(repo):
        raise RuntimeError(f"{repo} is not private; nothing uploaded")


def selected(paths: pd.DataFrame, part: str) -> pd.Series:
    heldout = paths.partition == HELDOUT_PARTITION
    return heldout if part == "heldout" else ~heldout


def stage(src: Path, dst: Path, cfg: dict, part: str) -> dict:
    """Copy of one part of a cleaned version: the train side, or the held-out partition alone."""
    paths = pd.read_parquet(src / "paths.parquet")
    mask = selected(paths, part)
    rows, other = paths[mask], paths[~mask & paths.split.notna()]
    keys = set(rows.path_key)
    states = pd.read_parquet(src / "states.parquet")
    states = states[states.path_key.isin(keys)]
    with gzip.open(src / "tasks.jsonl.gz", "rt") as handle:
        tasks = [row for row in map(json.loads, handle) if row["path_key"] in keys]
    splits = set(rows.split.dropna()) | {t["split"] for t in tasks}
    if not splits <= PARTS[part]["splits"]:
        raise RuntimeError(f"{part} copy contains splits {sorted(splits - PARTS[part]['splits'])}")
    if len(tasks) != rows.split.notna().sum():
        raise RuntimeError(f"{len(tasks)} tasks for {rows.split.notna().sum()} kept paths")

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    rows.to_parquet(dst / "paths.parquet", index=False)
    states.to_parquet(dst / "states.parquet", index=False)
    with gzip.open(dst / "tasks.jsonl.gz", "wt") as handle:
        for row in tasks:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    shutil.copy(src / "log.jsonl", dst / "log.jsonl")
    log_rows = [json.loads(line) for line in (src / "log.jsonl").read_text().splitlines()]
    write_card(dst, cfg, log_rows, rows[rows.split.notna()], withheld=other, title=PARTS[part]["title"])
    return {"part": part, "splits": rows.split.value_counts().to_dict(), "states": len(states),
            "tasks": len(tasks), "withheld": other.split.value_counts().to_dict()}


def verify(api: HfApi, repo: str, dst: Path, check_dir: Path, part: str) -> dict:
    """Re-reads the uploaded files and compares hashes with the staged copy."""
    remote = set(api.list_repo_files(repo, repo_type="dataset"))
    missing = set(FILES) - remote
    if missing:
        raise RuntimeError(f"missing on {repo}: {sorted(missing)}")
    if check_dir.exists():
        shutil.rmtree(check_dir)
    for name in FILES:
        got = Path(hf_hub_download(repo, name, repo_type="dataset", local_dir=check_dir))
        if sha256(got) != sha256(dst / name):
            raise RuntimeError(f"{name} differs after upload")
    uploaded = pd.read_parquet(check_dir / "paths.parquet")
    if not selected(uploaded, part).all():
        raise RuntimeError(f"rows outside the {part} part found on {repo}")
    return {"private": is_private(api, repo), "anonymous_denied": anonymous_denied(repo),
            "files": sorted(remote), "partitions": sorted(set(uploaded.partition))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload one part of a cleaned version to a private HF dataset.")
    parser.add_argument("--repo", required=True, help="Hugging Face dataset repo, for example namespace/name.")
    parser.add_argument("--part", choices=sorted(PARTS), default="train",
                        help="train: priority and review splits; heldout: the isolated val_id and test_id splits.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Stage the files without touching the Hub.")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    src = ROOT / cfg["output_dir"] / cfg["version"]
    work = ROOT / ".work" / "publish" / args.repo.replace("/", "__")
    dst = work / "staged"
    summary = stage(src, dst, cfg, args.part)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.dry_run:
        return

    api = HfApi()
    ensure_private(api, args.repo)
    commit = api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=dst, allow_patterns=FILES,
                               commit_message=f"{PARTS[args.part]['title']} {cfg['version']}")
    print(json.dumps({"commit": commit.oid, **verify(api, args.repo, dst, work / "check", args.part)}), flush=True)


if __name__ == "__main__":
    main()
