import json
import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from rdkit import Chem, rdBase

from mechanism_workbench.umr.dsl import Parser
from mechanism_workbench.umr.v08.pericyclic import PROFILES as PERICYCLIC_08
from mechanism_workbench.umr.v09.smiles import to_rdkit
from umr import VERSIONS

# Start-document fields that would reveal the reference route: events, analyses, resonance records, metadata.
LEAKY_EMPTY = {"events": [], "cycles": [], "analyses": [], "resonance_transforms": [], "evidence_exceptions": [],
               "metadata": {}}
MOVE_OPS = ("PAIR(", "SPLIT(", "SHIFT(", "FISHHOOK(")
AGENT_PREFIX = "agent"
ELIMINATION_PARENT = {"E1_ELIMINATION", "E1CB_ELIMINATION"}


class RouteError(ValueError):
    """A step of a route does not replay."""


class Geometry(BaseModel):
    """One stereo hypothesis, an entry of the event's conditions.local_geometry_hypotheses_v1."""

    model_config = ConfigDict(extra="forbid")
    kind: str
    atom_ids: list[int]
    orientation: str
    reference_atoms: list[int]


class Step(BaseModel):
    """One elementary step as the agent submits it; every other event field is generated here."""

    model_config = ConfigDict(extra="forbid")
    moves: str | None = None
    event_type: str = "POLAR"
    direction: Literal["forward", "reverse"] = "forward"
    general_event: str | None = None
    roles: dict[str, int] = Field(default_factory=dict)
    bindings: dict[str, int | list[int]] = Field(default_factory=dict)
    template: str | None = None
    region: list[int] = Field(default_factory=list)
    rule: str | None = None
    phase: str | None = None
    geometry: list[Geometry] = Field(default_factory=list)


def start_document(document: dict, record_id: str) -> dict:
    """Reduce a full UMR document to its initial state; shared by the tool and the verifier."""
    doc = json.loads(json.dumps(document))
    initial = next(s for s in doc["states"] if s["state_id"] == doc["initial_state_id"])
    doc["states"] = [initial]
    doc["views"] = [v for v in doc["views"] if v["view_id"] == initial["primary_view_id"]]
    for key, empty in LEAKY_EMPTY.items():
        if key in doc:
            doc[key] = empty
    doc["record_id"] = record_id
    for phase in doc.get("phases") or []:
        phase["event_ids"] = []
    # Local rules on reference intermediate views would leak the route and fail document validation.
    for key in ("valence_rules", "intermediate_rules"):
        if doc.get(key):
            doc[key] = [r for r in doc[key] if r["view_id"] == initial["primary_view_id"]]
    return doc


def parse_moves(text: str) -> list[dict]:
    """Parse 'PAIR(1,2); SPLIT(2,3->3)'; the semicolons are optional."""
    body = text.strip().rstrip(";")
    for op in MOVE_OPS:
        body = re.sub(r"\)\s+" + re.escape(op), "); " + op, body)
    parser = Parser("DO { " + body + "; }")
    parser.version = "1.0"
    return [a.model_dump(mode="json") for a in parser.actions()]


def moves_text(actions: list[dict]) -> str:
    out = []
    for a in actions:
        if a["op"] == "PAIR":
            out.append(f"PAIR({a['a']},{a['b']})")
        elif a["op"] == "SPLIT":
            out.append(f"SPLIT({a['a']},{a['b']}->{a['target']})")
        elif a["op"] == "SHIFT":
            out.append(f"SHIFT({a['a']},{a['b']},{a['c']})")
        else:
            out.append("FISHHOOK(" + json.dumps(a["source"]) + "," + json.dumps(a["destination"]) + ")")
    return "; ".join(out)


def phases_of(start: dict) -> list[str]:
    return [p["phase_id"] for p in start.get("phases") or []]


def build_events(start: dict, steps: list[Step]) -> list[dict]:
    """Turn steps into UMR events; a step without a phase stays in the previous step's phase."""
    phases = phases_of(start)
    phase = phases[0] if phases else None
    previous = next(s for s in start["states"] if s["state_id"] == start["initial_state_id"])["primary_view_id"]
    events = []
    for n, step in enumerate(steps, 1):
        if step.phase is not None:
            if step.phase not in phases:
                raise RouteError(f"Unknown phase '{step.phase}'. Declared phases: {', '.join(phases) or 'none'}")
            phase = step.phase
        event = {"event_id": f"{AGENT_PREFIX}.e{n}", "event_type": step.event_type, "reactant_view_id": previous,
                 "product_state_id": f"{AGENT_PREFIX}.s{n}", "product_view_id": f"{AGENT_PREFIX}.v{n}",
                 "actions": parse_moves(step.moves) if step.moves else None,
                 "direction": step.direction,
                 # Bookkeeping that named profiles require, with no chemistry in it; pericyclic
                 # templates accept only "concerted".
                 "evidence": [{"level": "proposed_completion", "source": "agent", "note": "agent step", "locations": []}],
                 "mechanism_assumption": "concerted" if step.template else "agent-proposed finite step",
                 "explanation": "agent step"}
        if step.general_event:
            event["general_event"] = step.general_event
            event["general_roles"] = step.roles
        if step.bindings:
            event["bindings"] = step.bindings
        if step.template:
            # The template family fixes the version; it is not the agent's choice.
            version = "0.8" if step.template in PERICYCLIC_08 else "0.2"
            event.update(template_id=step.template, template_version=version, region_atom_ids=step.region)
        if step.event_type in ELIMINATION_PARENT and events:
            # E1/E1cB eliminations must name the preceding ionization or deprotonation event.
            event["depends_on_event"] = events[-1]["event_id"]
        if step.rule:
            event["rule_template"] = step.rule
        if step.geometry:
            event["conditions"] = {"local_geometry_hypotheses_v1": [g.model_dump() for g in step.geometry]}
        if phase is not None:
            event["phase_id"] = phase
        events.append(event)
        previous = event["product_view_id"]
    return events


def document_with(start: dict, events: list[dict]):
    raw = json.loads(json.dumps(start))
    raw["events"] = events
    for phase in raw.get("phases") or []:
        phase["event_ids"] = [e["event_id"] for e in events if e.get("phase_id") == phase["phase_id"]]
    return VERSIONS[raw["schema_version"]][0].model_validate(raw)


def run(document):
    """Run a document exactly as umr.py and the bundle's replay do."""
    engine = VERSIONS[document.schema_version][1]
    with rdBase.BlockLogs():
        result = engine(document, propose_quench=False, max_views=1, max_expansions=1)
        if not result.execution_complete and (document.resonance_transforms or len(document.views) > 1):
            result = engine(document, propose_quench=False, max_views=16, max_expansions=64)
    return result


def failure(result) -> str:
    """The executor's diagnostic as text, shown to the agent on a rejected step."""
    lines = [str(e) for e in result.errors]
    report = result.failed_event_report
    if report:
        for key in ("error", "reason", "message", "formal_status"):
            if report.get(key) and str(report[key]) not in lines:
                lines.append(str(report[key]))
    return "\n".join(lines) or "Execution did not complete."


def committed(result, n: int) -> bool:
    """All n events committed atomically as electron actions; other execution modes do not count."""
    return (result.execution_complete and len(result.events) == n
            and all(e.get("atomic_commit") and e.get("execution_mode") == "electron_actions" for e in result.events))


class Session:
    """The current state is the product of the last accepted step; every attempt replays from the start."""

    def __init__(self, start: dict, steps: list[Step] | None = None):
        self.start = start
        self.steps = list(steps or [])
        self.result = self._replay(self.steps)
        if not committed(self.result, len(self.steps)):
            raise RouteError(failure(self.result))

    def _replay(self, steps):
        return run(document_with(self.start, build_events(self.start, steps)))

    def views(self):
        """LewisView of the initial state and after each accepted step."""
        by_id = {v.view_id: v for v in self.result.document.views}
        initial = next(s for s in self.result.document.states if s.state_id == self.start["initial_state_id"])
        return [by_id[initial.primary_view_id]] + [by_id[f"{AGENT_PREFIX}.v{n}"] for n in range(1, len(self.steps) + 1)]

    def current(self):
        return self.views()[-1]

    def try_step(self, step: Step) -> tuple[bool, str]:
        # The accepted prefix replays, so any exception here comes from the submitted step; the
        # executor raises arbitrary exception types on malformed input.
        try:
            result = self._replay(self.steps + [step])
        except Exception as exc:
            return False, f"Invalid step ({type(exc).__name__}): {exc}"
        if not committed(result, len(self.steps) + 1):
            return False, failure(result)
        self.steps.append(step)
        self.result = result
        return True, "accepted"

    def undo(self) -> bool:
        if not self.steps:
            return False
        self.steps.pop()
        self.result = self._replay(self.steps)
        return True


def gold_steps(document: dict) -> list[Step]:
    """The agent step for each event of the reference route (oracle and cold-start data)."""
    steps = []
    for e in document["events"]:
        conditions = e.get("conditions") or {}
        template = e.get("template_id")
        steps.append(Step(
            moves=moves_text(e["actions"]) if e.get("actions") else None,
            event_type=e["event_type"],
            direction=e.get("direction") or "forward",
            general_event=e.get("general_event"),
            roles=e.get("general_roles") or {} if e.get("general_event") else {},
            bindings=e.get("bindings") or {},
            template=template,
            region=e.get("region_atom_ids") or [] if template else [],
            rule=e.get("rule_template"),
            phase=e.get("phase_id"),
            geometry=conditions.get("local_geometry_hypotheses_v1") or [],
        ))
    return steps


# The executor's element rules admit hypervalent states (for example I(V) in IBX-type oxidants) that RDKit's
# default valence table rejects. Those molecules skip only the valence check; all others sanitize as before.
LENIENT = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES


def sanitize(mol) -> None:
    try:
        Chem.SanitizeMol(mol)
    except Chem.AtomValenceException:
        mol.UpdatePropertyCache(strict=False)  # implicit H counts, which the skipped step would compute
        Chem.SanitizeMol(mol, LENIENT)


def remove_hs(mol):
    """Chem.RemoveHs with the same sanitization as `sanitize` (RemoveHs alone re-runs the strict check)."""
    out = Chem.RemoveHs(mol, sanitize=False)
    sanitize(out)
    return out


def fragments(mol) -> tuple:
    """Chem.GetMolFrags(asMols=True) with the same sanitization as `sanitize`."""
    parts = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    for part in parts:
        sanitize(part)
    return parts


def mol_of(view):
    with rdBase.BlockLogs():
        mol = to_rdkit(view)
        sanitize(mol)
    return mol


def unmapped_smiles(molecule, stereo: bool) -> str:
    clone = Chem.Mol(molecule)
    for atom in clone.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(remove_hs(clone), isomericSmiles=stereo)


def species(view, stereo: bool) -> tuple[str, ...]:
    """Sorted multiset of unmapped canonical SMILES of every species in the state."""
    with rdBase.BlockLogs():
        return tuple(sorted(unmapped_smiles(p, stereo) for p in fragments(mol_of(view))))


def skeleton_key(fragment) -> str:
    """Resonance-invariant key: connectivity and H count per atom, plus net charge and radical electrons.

    Resonance forms differ only in bond orders, formal charges and lone-pair positions, so every
    Lewis form of one species gets the same key.
    """
    charge = sum(a.GetFormalCharge() for a in fragment.GetAtoms())
    radicals = sum(a.GetNumRadicalElectrons() for a in fragment.GetAtoms())
    skeleton = Chem.RWMol(fragment)
    for atom in skeleton.GetAtoms():
        atom.SetNumExplicitHs(atom.GetTotalNumHs())
        atom.SetNoImplicit(True)
        atom.SetFormalCharge(0)
        atom.SetNumRadicalElectrons(0)
        atom.SetIsAromatic(False)
        atom.SetAtomMapNum(0)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in skeleton.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    return f"{Chem.MolToSmiles(skeleton, isomericSmiles=False)}|{charge:+d}|{radicals}"


def skeleton_species(view) -> tuple[str, ...]:
    """Sorted multiset of resonance-invariant keys of every species; used to match intermediates."""
    with rdBase.BlockLogs():
        mol = remove_hs(mol_of(view))
        return tuple(sorted(skeleton_key(p) for p in fragments(mol)))


def product_species(product_smiles: str, stereo: bool) -> tuple[str, ...]:
    with rdBase.BlockLogs():
        target = Chem.MolFromSmiles(product_smiles)
        if target is None:
            raise ValueError(f"Unparseable product SMILES: {product_smiles}")
        return tuple(sorted(unmapped_smiles(p, stereo) for p in fragments(target)))


def contains(state: tuple[str, ...], target: tuple[str, ...]) -> bool:
    """Every target species (with multiplicity) is in the state, as in the bundle's endpoint check."""
    have = Counter(state)
    return all(have[k] >= n for k, n in Counter(target).items())


def mapped_pieces(view) -> list[str]:
    """One atom-mapped Kekulé SMILES with explicit charges per species."""
    with rdBase.BlockLogs():
        mol = to_rdkit(view)
        return [Chem.MolToSmiles(p, canonical=True, isomericSmiles=True, kekuleSmiles=True)
                for p in fragments(mol)]


def render(view) -> str:
    """State as the agent sees it: one mapped SMILES per species, then H, lone pairs, charge and radicals per atom."""
    pieces = mapped_pieces(view)
    charge = sum(a.formal_charge or 0 for a in view.atoms)
    lines = [f"Species ({len(pieces)}), total charge {charge:+d}:"] + [f"  {p}" for p in pieces]
    atoms = []
    for a in sorted(view.atoms, key=lambda x: x.atom_id):
        radical = a.radical_electrons or 0
        lp = "?" if a.nonbonding_electrons is None else str((a.nonbonding_electrons - radical) // 2)
        text = f"{a.atom_id}:{a.element} H{a.hydrogens} lp{lp}"
        if a.formal_charge:
            text += f" {a.formal_charge:+d}"
        if radical:
            text += f" rad{radical}"
        atoms.append(text)
    lines.append("Atoms (id:element H lone-pairs charge):")
    lines.append("  " + "; ".join(atoms))
    return "\n".join(lines)
