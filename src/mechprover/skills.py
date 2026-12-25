import argparse
import json
from pathlib import Path

from mechprover.train.umr_examples import examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine reusable mechanism skills from the public UMR catalogue.")
    parser.add_argument("--umr-root", type=Path, default=Path("vendor/UMR-Language"))
    parser.add_argument("--out", type=Path, required=True, help="Directory for the two skill libraries")
    args = parser.parse_args()
    _, _, library, recursive, _ = examples(args.umr_root)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, entries in (("library", library), ("recursive_library", recursive)):
        (args.out / f"{name}.json").write_text(json.dumps(entries, indent=2) + "\n")
    print(json.dumps({"skills": len(library), "composed_skills": len(recursive) - len(library)}))


if __name__ == "__main__":
    main()
