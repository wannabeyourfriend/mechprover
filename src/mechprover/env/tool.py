import argparse
import json
import os
import sys
from pathlib import Path

from mechprover.env.executor import Geometry, Session, Step, contains, product_species, render, species
from mechprover.env.verifier import MAX_STEPS

TASK_FILE = "task.json"
ROUTE_FILE = "route.json"


def workdir() -> Path:
    return Path(os.environ.get("UMR_WORKDIR", "/app"))


def parse_pairs(text: str) -> dict[str, int | list[int]]:
    """Parse 'acid=37,base=18' or 'diene=1/2/3/4,dienophile=22/23'."""
    out = {}
    for item in filter(None, (x.strip() for x in text.split(","))):
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"Expected name=atom, got '{item}'")
        parts = [int(v) for v in value.split("/")]
        out[key.strip()] = parts if "/" in value else parts[0]
    return out


def format_pairs(values: dict) -> str:
    return ",".join(f"{k}={'/'.join(map(str, v)) if isinstance(v, list) else v}" for k, v in values.items())


def parse_geometry(text: str) -> Geometry:
    """Parse 'kind:atoms:orientation:reference_atoms', e.g. 'tetrahedral_addition:4:CCW:3,5,23'."""
    parts = text.split(":")
    if len(parts) != 4:
        raise ValueError(f"Expected kind:atoms:orientation:reference_atoms, got '{text}'")
    kind, atoms, orientation, refs = parts
    return Geometry(kind=kind, atom_ids=[int(a) for a in atoms.split(",")], orientation=orientation,
                    reference_atoms=[int(a) for a in refs.split(",") if a])


def format_geometry(g: Geometry) -> str:
    return f"{g.kind}:{','.join(map(str, g.atom_ids))}:{g.orientation}:{','.join(map(str, g.reference_atoms))}"


def step_argv(step: Step) -> list[str]:
    """The `umr step` arguments for a step; shared by the oracle, trajectory data and `umr route`."""
    argv = [step.moves] if step.moves else []
    if step.event_type != "POLAR":
        argv += ["--type", step.event_type]
    if step.direction == "reverse":
        argv.append("--reverse")
    if step.phase:
        argv += ["--phase", step.phase]
    if step.general_event:
        argv += ["--event", step.general_event, "--roles", format_pairs(step.roles)]
    if step.bindings:
        argv += ["--bind", format_pairs(step.bindings)]
    if step.template:
        argv += ["--template", step.template, "--region", ",".join(map(str, step.region))]
    if step.rule:
        argv += ["--rule", step.rule]
    for g in step.geometry:
        argv += ["--geometry", format_geometry(g)]
    return argv


def step_from_args(args) -> Step:
    return Step(
        moves=args.moves,
        event_type=args.type,
        direction="reverse" if args.reverse else "forward",
        general_event=args.event,
        roles=parse_pairs(args.roles) if args.roles else {},
        bindings=parse_pairs(args.bind) if args.bind else {},
        template=args.template,
        region=[int(a) for a in args.region.split(",")] if args.region else [],
        rule=args.rule,
        phase=args.phase,
        geometry=[parse_geometry(g) for g in args.geometry],
    )


def parse_step(argv: list[str]) -> Step:
    """Parse `umr step` arguments; a malformed list raises ValueError instead of exiting."""
    try:
        args = build_parser().parse_args(["step", *argv])
    except SystemExit as exc:
        raise ValueError(f"invalid umr step arguments {argv}") from exc
    return step_from_args(args)


def load_route(path: Path) -> list[Step]:
    if not path.exists():
        return []
    return [Step.model_validate(s) for s in json.loads(path.read_text())["steps"]]


def save_route(path: Path, steps: list[Step]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"steps": [s.model_dump(exclude_defaults=True) for s in steps]}, indent=1))
    tmp.replace(path)


def product_status(view, product_smiles: str) -> str:
    constitution = contains(species(view, False), product_species(product_smiles, False))
    stereo = contains(species(view, True), product_species(product_smiles, True))
    if stereo:
        return "Recorded product: present (constitution and stereochemistry match)."
    if constitution:
        return "Recorded product: constitution present, stereochemistry differs."
    return "Recorded product: not present."


def describe(session: Session, product_smiles: str) -> str:
    phase = next((s.phase for s in reversed(session.steps) if s.phase), None)
    head = f"Current state after {len(session.steps)} accepted step(s)" + (f", phase {phase}" if phase else "") + ":"
    return "\n".join([head, render(session.current()), product_status(session.current(), product_smiles)])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="umr", description="Apply elementary mechanism steps with the UMR executor.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("show", help="Print the current Lewis structure.")
    commands.add_parser("undo", help="Revert the last accepted step.")
    commands.add_parser("route", help="List the accepted steps as umr step commands.")
    pair = commands.add_parser("pair", help="Validate two primitive steps in order and commit both together.")
    pair.add_argument("commands", help="JSON array of two step argument lists.")
    sequence = commands.add_parser("sequence", help="Commit all expanded steps of one recursive macro atomically.")
    sequence.add_argument("commands", help=f"JSON array of 3 to {MAX_STEPS} step argument lists.")
    step = commands.add_parser("step", help="Apply one elementary step.")
    step.add_argument("moves", nargs="?", help="Electron moves, e.g. 'PAIR(2,6); SPLIT(6,7->7)'.")
    step.add_argument("--type", default="POLAR", help="Event type (default POLAR).")
    step.add_argument("--reverse", action="store_true", help="Run a pericyclic template in reverse.")
    step.add_argument("--phase", help="Switch to a declared phase (stays in effect for later steps).")
    step.add_argument("--event", help="Named general event; the executor compiles its moves from --roles.")
    step.add_argument("--roles", help="Roles of the general event, e.g. 'c=3,h=18,m=17,o=4'.")
    step.add_argument("--bind", help="Role bindings, e.g. 'acid=37,base=18,hydrogen=38' or 'diene=1/2/3/4'.")
    step.add_argument("--template", help="Pericyclic template id, e.g. DA_4_2.")
    step.add_argument("--region", help="Atoms of the pericyclic region, e.g. '1,2,3,4,22,23'.")
    step.add_argument("--rule", help="Rule template, e.g. LEWIS_DISSOCIATION.")
    step.add_argument("--geometry", action="append", default=[],
                      help="Stereo hypothesis kind:atoms:orientation:reference_atoms; repeatable.")
    submit = commands.add_parser("submit", help="Save a whole route without running it (direct harness).")
    submit.add_argument("file", type=Path, help='JSON {"steps": [[umr step arguments], ...]}.')
    return parser


def submit_route(route_path: Path, file: Path) -> int:
    """Save the parseable prefix of a submitted route; nothing is executed, the grader replays it."""
    submitted = json.loads(file.read_text())["steps"]
    steps = []
    for n, argv in enumerate(submitted, 1):
        try:
            steps.append(parse_step(argv))
        except ValueError as exc:
            save_route(route_path, steps)
            print(f"Step {n} could not be parsed ({exc}); saved the first {len(steps)} of {len(submitted)} steps.")
            return 1
    save_route(route_path, steps)
    print(f"Saved {len(steps)} steps.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = workdir()
    task = json.loads((root / TASK_FILE).read_text())
    route_path = root / ROUTE_FILE
    if args.command == "submit":
        return submit_route(route_path, args.file)
    # Only this tool should write the route file; a hand-broken file gets a diagnostic, not a traceback.
    try:
        session = Session(task["start"], load_route(route_path))
    except ValueError as exc:
        print(f"The route file {route_path} does not replay: {exc}")
        return 2
    product = task["product_smiles"]
    if args.command == "show":
        print(describe(session, product))
        return 0
    if args.command == "route":
        for n, s in enumerate(session.steps, 1):
            print(f"{n}. umr step " + " ".join(json.dumps(a) if " " in a or ";" in a else a for a in step_argv(s)))
        return 0
    if args.command == "undo":
        if not session.undo():
            print("Nothing to undo: no accepted steps.")
            return 1
        save_route(route_path, session.steps)
        print(f"Reverted the last step.\n{describe(session, product)}")
        return 0
    if args.command in ("pair", "sequence"):
        before = len(session.steps)
        try:
            commands = json.loads(args.commands)
            lower, upper = (2, 2) if args.command == "pair" else (3, MAX_STEPS)
            if not isinstance(commands, list) or not lower <= len(commands) <= upper or any(
                not isinstance(cmd, list) or not all(isinstance(s, str) for s in cmd) for cmd in commands
            ):
                raise ValueError("Expected two step argument lists" if args.command == "pair"
                                 else f"Expected 3 to {MAX_STEPS} step argument lists")
            for i, cmd in enumerate(commands, 1):
                accepted, reason = session.try_step(parse_step(cmd))
                if not accepted:
                    raise ValueError(f"Step {i}/{len(commands)}: {reason}")
        except ValueError as exc:
            print(f"REJECTED: {exc}\nState unchanged ({before} accepted step(s)).")
            return 1
        # Written back only after every step passes; each intermediate step is kept for the verifier's replay.
        save_route(route_path, session.steps)
        print(f"ACCEPTED as step {len(session.steps)}.\n{describe(session, product)}")
        return 0
    try:
        step = step_from_args(args)
    except ValueError as exc:
        print(f"REJECTED: could not parse the step: {exc}\nState unchanged ({len(session.steps)} accepted step(s)).")
        return 1
    accepted, message = session.try_step(step)
    if not accepted:
        print(f"REJECTED: {message}\nState unchanged ({len(session.steps)} accepted step(s)).")
        return 1
    save_route(route_path, session.steps)
    print(f"ACCEPTED as step {len(session.steps)}.\n{describe(session, product)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
