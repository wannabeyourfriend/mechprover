import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

SLOT = re.compile(r"\$(\d+)")
COMPOSITE = {"umr_macro", "umr_batch"}
MAX_MACRO_STEPS = 64  # Same per-route step limit as the verifier.


def bind_slots(steps, values):
    template = json.dumps(steps)
    return json.loads(SLOT.sub(lambda m: str(values[int(m[1]) - 1]), template))


@dataclass(frozen=True)
class Actions:
    mode: str
    library: dict
    macro_only: bool = False

    @classmethod
    def load(cls, mode, path=None, count=None, macro_only=False):
        if not mode:
            if path or count is not None or macro_only:
                raise ValueError("Specify skill mode for a library")
            return None
        if mode in ("batch", "primitive") and not path and count is None:
            return cls(mode, {})
        if mode not in ("skill", "recursive") or not path:
            raise ValueError("Skill and recursive modes require a skill library")
        items = json.loads(Path(path).read_text())
        size = count if count is not None else len(items)
        if not 1 <= size <= len(items):
            raise ValueError("Invalid skill count")
        actions = cls(mode, dict(list(items.items())[:size]), macro_only=macro_only)
        if mode == "recursive":
            for key in actions.library:
                actions.width(key)
        return actions

    def digest(self):
        return hashlib.sha256(json.dumps(self.library, sort_keys=True).encode()).hexdigest()

    def _steps(self, key, path=()):
        # Only cycles along the ancestor chain are errors; separate branches may reuse the same child skill.
        if not isinstance(key, str) or key not in self.library:
            raise ValueError(f"Unknown skill {key}")
        if key in path or len(path) >= MAX_MACRO_STEPS // 2:
            raise ValueError(f"Skill cycle or excessive depth at {key}")
        entry = self.library[key]
        if not isinstance(entry, dict) or type(entry.get("arity")) is not int or entry["arity"] <= 0:
            raise ValueError(f"Invalid arity for {key}")
        if "steps" in entry:
            steps = entry["steps"]
            if ("body" in entry or not isinstance(steps, list) or len(steps) != 2
                    or not all(isinstance(s, dict) for s in steps)):
                raise ValueError(f"{key} must contain exactly two primitive steps")
        else:
            body = entry.get("body")
            if self.mode != "recursive" or not isinstance(body, list) or len(body) != 2:
                raise ValueError(f"{key} must contain exactly two child calls in recursive mode")
            steps = []
            for child in body:
                if not isinstance(child, dict) or set(child) != {"call", "atoms"}:
                    raise ValueError(f"Invalid child call for {key}")
                substeps = self._steps(child["call"], (*path, key))
                slots = child["atoms"]
                if (not isinstance(slots, list) or len(slots) != self.library[child["call"]]["arity"]
                        or not all(isinstance(s, str) and SLOT.fullmatch(s) for s in slots)
                        or len(set(slots)) != len(slots)):
                    raise ValueError(f"Invalid child atom slots for {key}")
                steps.extend(bind_slots(substeps, slots))
                if len(steps) > MAX_MACRO_STEPS:
                    raise ValueError(f"{key} exceeds {MAX_MACRO_STEPS} primitive steps")
        template = json.dumps(steps)
        slots = SLOT.findall(template)
        if (len(slots) != template.count("$") or len(set(slots)) != entry["arity"]
                or set(slots) != {str(i + 1) for i in range(entry["arity"])}):
            raise ValueError(f"Invalid arity or template slots for {key}")
        return steps

    def width(self, key):
        return len(self._steps(key))

    def expand(self, name, args):
        if name == "umr_batch" and self.mode == "batch":
            steps = args.get("steps")
            if (set(args) != {"steps"} or not isinstance(steps, list) or len(steps) != 2
                    or not all(isinstance(s, dict) for s in steps)):
                raise ValueError("Provide exactly two step objects")
            return steps
        if name == "umr_macro" and self.mode in ("skill", "recursive"):
            key, atoms = args.get("id"), args.get("atoms")
            if set(args) != {"id","atoms"} or not isinstance(key, str) or key not in self.library:
                raise ValueError("Use a listed skill ID and atoms")
            steps = self._steps(key)
            entry = self.library[key]
            if (not isinstance(atoms, list) or len(atoms) != entry["arity"]
                    or not all(type(n) is int and n > 0 for n in atoms) or len(set(atoms)) != len(atoms)):
                raise ValueError(f"{key} requires {entry['arity']} distinct positive atom IDs")
            # Only atom slots of the frozen template are filled, so the values cannot introduce other commands.
            return bind_slots(steps, atoms)
        raise ValueError(f"Unavailable action {name}")

    def system(self, budget):
        if self.macro_only:
            prompt = ("Reconstruct the reaction mechanism using the UMR executor. This episode exposes only "
                      "umr_macro, umr_show, umr_route and finish. Do not call umr_step or umr_undo. "
                      "Call finish when the full mechanism is complete and the recorded product is present. "
                      f"Budget: {budget} primitive operations.")
        else:
            prompt = ("Reconstruct the reaction mechanism using the UMR executor. Use umr_step for a single "
                      "elementary step. Inspect a state with umr_show or the route with umr_route. "
                      "umr_undo reverts one primitive step. Call finish when the full mechanism is complete "
                      f"and the recorded product is present. Budget: {budget} primitive operations.")
        if self.mode == "primitive":
            return prompt
        if self.mode == "recursive":
            prompt += (" A macro costs its full number of expanded primitive steps, even on rejection. "
                       "Each body calls two listed skills in order using its own ordered atom slots. "
                       "All steps commit together or none do. Only the resulting state is returned.")
        else:
            prompt += (" A paired call costs two operations. The two steps execute in order. If either fails, "
                       "neither is committed. A successful call returns the state after both steps.")
        if self.mode == "batch":
            return prompt + " Use umr_batch to provide two consecutive step objects in steps."
        menu = "\n".join(f"{k}: {json.dumps(e if 'body' in e else e['steps'],separators=(',',':'))}"
                         for k,e in self.library.items())
        fallback = " Do not call umr_step; use umr_macro for every mechanism step." if self.macro_only \
            else " Fall back to umr_step if needed."
        return prompt + (" Use umr_macro with id and an ordered atoms array. $1 is its first atom, $2 the "
                         f"second, and so on.{fallback}\n" + menu)


def task_text(instruction, task_id, budget):
    text = re.sub(r"(?m)^- Name: .*?$", f"- Name: {task_id}", instruction, count=1)
    body, rules = text.split("## Rules and scoring", 1)
    grading = rules[rules.index("- The grader replays"):]
    return (body + "## Rules and scoring\n\n"
            f"- You have at most {budget} primitive operations. Do not edit the route file.\n"
            "- Finish after the complete mechanism reaches the recorded product.\n" + grading)
