from collections import defaultdict


def _windows(calls, start):
    # Each consecutive macro shares an atom with the preceding window; first occurrence sets the outer slot order.
    signature, slots = [], {}
    for end, name, args in calls[start:]:
        if name != "umr_macro":
            break
        atoms = args["atoms"]
        if slots and slots.keys().isdisjoint(atoms):
            break
        indices = tuple(slots.setdefault(atom, len(slots) + 1) for atom in atoms)
        signature.append((args["id"], indices))
        if len(signature) >= 2:
            yield tuple(signature), list(slots), end


def _calls(record, library):
    calls, end = [], 0
    for message in record["messages"][2:-2:2]:
        call, = message["tool_calls"]
        fn = call["function"]
        name, args = fn["name"], fn["arguments"]
        if name == "umr_macro":
            atoms = args["atoms"]
            if len(set(atoms)) != len(atoms) or len(atoms) != library[args["id"]]["arity"]:
                raise ValueError(f"Invalid atom slots in {record['task_id']}")
            end += 2
        elif name == "umr_step":
            end += 1
        else:
            raise ValueError(f"Unexpected training action {name}")
        calls.append((end, name, args))
    return calls


def mine_recursive(records, groups, library, count=16):
    def streams():
        for record in records:
            task = record["task_id"]
            if record["split"] != "train" or record["action_space"] != "skill" or task not in groups:
                raise ValueError(f"Expected a training Skill trajectory for {task}")
            yield task, groups[task], _calls(record, library)

    return mine_compositions(streams(), library, count)


def mine_compositions(streams, library, count):
    if count < 0 or any("body" in entry for entry in library.values()):
        raise ValueError("Expected a flat pair library and a nonnegative count")
    supports = defaultdict(set)
    tasks = defaultdict(set)
    for task, group, calls in streams:
        for start in range(len(calls)):
            for signature, _, _ in _windows(calls, start):
                supports[signature].add(group)
                tasks[signature].add(task)

    # A prefix has at least the support of its full window, and ties favor shorter windows, so definitions only call
    # existing entries.
    ranked = sorted((key for key in supports if len(supports[key]) >= 2),
                    key=lambda key: (-len(supports[key]), -len(tasks[key]), len(key), key))
    merged, names = dict(library), {}
    for rank, signature in enumerate(ranked[:count], 1):
        left = signature[0][0] if len(signature) == 2 else names[signature[:-1]]
        right, indices = signature[-1]
        name = names[signature] = f"R{rank:02d}"
        if name in merged:
            raise ValueError(f"Duplicate recursive ID {name}")
        n = merged[left]["arity"]
        merged[name] = {
            "arity": max(n, max(indices)),
            "body": [{"call": left, "atoms": ["$" + str(i) for i in range(1, n + 1)]},
                     {"call": right, "atoms": ["$" + str(i) for i in indices]}],
        }
    return merged


def _signature(library, name, slots, parents=()):
    if name in parents:
        raise ValueError(f"Cyclic macro definition at {name}")
    entry = library[name]
    if "body" not in entry:
        return ((name, slots),)
    return tuple(pair for part in entry["body"]
                 for pair in _signature(library, part["call"],
                                        tuple(slots[int(s[1:]) - 1] for s in part["atoms"]),
                                        (*parents, name)))


def compress(calls, library):
    # Longest match over the original paired calls; the last step's position is kept to align executor observations.
    index = {_signature(library, name, tuple(range(1, spec["arity"] + 1))): name
             for name, spec in library.items() if "body" in spec}
    result, i = [], 0
    while i < len(calls):
        chosen, size = calls[i], 1
        for key, atoms, end in _windows(calls, i):
            if key in index:
                chosen = end, "umr_macro", {"id": index[key], "atoms": atoms}
                size = len(key)
        result.append(chosen)
        i += size
    return result
