"""
Main entry point for the template adapter. Do not modify any of the existing flags.
You can add any additional flags you need.

Constructs the Adapter class defined in adapter.py and calls run() to generate tasks
in the Harbor format at the configured output directory.
"""

import argparse
from pathlib import Path

from .adapter import DEFAULT_TASKS, UMRGymAdapter
from .harness import BUDGET

# Default output dir: <repo>/datasets/<adapter_id>
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[4] / "datasets" / "umr-gym"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write generated tasks",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Generate only the first N tasks",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing tasks",
    )
    parser.add_argument(
        "--task-ids",
        nargs="+",
        default=None,
        help="Only generate these task IDs",
    )
    parser.add_argument("--tasks-file", type=Path, default=DEFAULT_TASKS,
                        help="Task table written by the P1 cleaning pipeline (tasks.jsonl.gz)")
    parser.add_argument("--splits", nargs="+", default=None,
                        help="Only these splits (train, dev, train_extra, val_id, test_id)")
    parser.add_argument("--image", help="Shared base image for every task (default: umr-gym-base:<project version>)")
    parser.add_argument("--budget", type=int, default=BUDGET, help="Tool-call budget stated in the instruction")
    parser.add_argument("--network-mode", default="no-network", help="[environment].network_mode")
    parser.add_argument("--seed", type=int, default=None, help="Shuffle with this seed before --limit")
    args = parser.parse_args()

    adapter = UMRGymAdapter(
        args.output_dir,
        overwrite=args.overwrite,
        limit=args.limit,
        task_ids=args.task_ids,
        tasks_file=args.tasks_file,
        splits=args.splits,
        image=args.image,
        budget=args.budget,
        network_mode=args.network_mode,
        seed=args.seed,
    )

    adapter.run()


if __name__ == "__main__":
    main()
