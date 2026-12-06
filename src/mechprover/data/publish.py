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


def stage(src: Path, dst: Path, cfg: dict) -> dict:
    """Train-side copy of a cleaned version: drops every row from the held-out partition."""
    paths = pd.read_parquet(src / "paths.parquet")
    native = paths[paths.partition != HELDOUT_PARTITION]
    heldout = paths[(paths.partition == HELDOUT_PARTITION) & paths.split.notna()]
    keys = set(native.path_key)
    states = pd.read_parquet(src / "states.parquet")
    states = states[states.path_key.isin(keys)]
    with gzip.open(src / "tasks.jsonl.gz", "rt") as handle:
        tasks = [row for row in map(json.loads, handle) if row["path_key"] in keys]
    heldout_splits = set(heldout.split)
    if heldout_splits & set(native.split.dropna()) or any(t["split"] in heldout_splits for t in tasks):
        raise RuntimeError("held-out split found in the train-side copy")
    if len(tasks) != native.split.notna().sum():
        raise RuntimeError(f"{len(tasks)} tasks for {native.split.notna().sum()} kept train-side paths")

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    native.to_parquet(dst / "paths.parquet", index=False)
    states.to_parquet(dst / "states.parquet", index=False)
    with gzip.open(dst / "tasks.jsonl.gz", "wt") as handle:
        for row in tasks:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    shutil.copy(src / "log.jsonl", dst / "log.jsonl")
    log_rows = [json.loads(line) for line in (src / "log.jsonl").read_text().splitlines()]
    write_card(dst, cfg, log_rows, native[native.split.notna()], withheld=heldout)
    return {"splits": native.split.value_counts().to_dict(), "states": len(states), "tasks": len(tasks),
            "withheld": heldout.split.value_counts().to_dict()}


def verify(api: HfApi, repo: str, dst: Path, check_dir: Path) -> dict:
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
    partitions = set(pd.read_parquet(check_dir / "paths.parquet").partition)
    if HELDOUT_PARTITION in partitions:
        raise RuntimeError(f"{HELDOUT_PARTITION} rows found on {repo}")
    return {"private": is_private(api, repo), "anonymous_denied": anonymous_denied(repo),
            "files": sorted(remote), "partitions": sorted(partitions)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload the train side of a cleaned version to a private HF dataset.")
    parser.add_argument("--repo", required=True, help="Hugging Face dataset repo, for example namespace/name.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Stage the files without touching the Hub.")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    src = ROOT / cfg["output_dir"] / cfg["version"]
    work = ROOT / ".work" / "publish" / args.repo.replace("/", "__")
    dst = work / "staged"
    summary = stage(src, dst, cfg)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.dry_run:
        return

    api = HfApi()
    ensure_private(api, args.repo)
    commit = api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=dst, allow_patterns=FILES,
                               commit_message=f"UMR-Gym native data {cfg['version']}, train side")
    print(json.dumps({"commit": commit.oid, **verify(api, args.repo, dst, work / "check")}), flush=True)


if __name__ == "__main__":
    main()
