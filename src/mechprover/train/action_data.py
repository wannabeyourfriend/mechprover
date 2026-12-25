import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from mechprover.env.executor import Step, moves_text, parse_moves
from mechprover.env.tool import parse_step, step_argv as oracle_argv
from umr_gym.actions import Actions, task_text
from umr_gym.harness import action_tools, step_arguments, step_argv


def map_atoms(x, rename):
    if isinstance(x, dict):
        return {k:map_atoms(x[k],rename) for k in sorted(x)}
    if isinstance(x, list):
        return [map_atoms(v,rename) for v in x]
    return rename(x) if type(x) is int else x


def pattern(a, b):
    # Only parsed atom positions become slots; type names, reaction phases and geometry are kept.
    ids, spec = {}, []
    touched = [set(),set()]
    for i,step in enumerate((a,b)):
        def bind(n):
            touched[i].add(n)
            return ids.setdefault(n,len(ids)+1)
        raw = dict(step)
        if "moves" in raw:
            raw["moves"] = parse_moves(raw["moves"])
        spec.append(map_atoms(raw, bind))
    if not touched[0].intersection(touched[1]):
        return None
    return json.dumps(spec,sort_keys=True,separators=(",",":")),list(ids)


def compile_pair(spec):
    # Slot numbers move to a separate range temporarily so the command-line serializer can be reused.
    nums = set()
    def marker(i):
        nums.add(i)
        return 900000+i
    steps = map_atoms(json.loads(spec),marker)
    result = []
    for step in steps:
        if "moves" in step:
            step["moves"] = moves_text(step["moves"])
        result.append(step_arguments(oracle_argv(Step.model_validate(step))))
    raw = re.sub(r"(?<!\d)9\d{5}(?!\d)",lambda m:"$"+str(int(m[0])-900000),json.dumps(result))
    return {"steps":json.loads(raw),"arity":len(nums)}


def mine(rows, k):
    groups, tasks = defaultdict(set),defaultdict(set)
    for row in rows:
        assert row["split"]=="train"
        for a,b in zip(row["steps"],row["steps"][1:]):
            match = pattern(a,b)
            if match:
                key,_ = match
                groups[key].add(row["tags"]["extended_group"])
                tasks[key].add(row["task_id"])
    order = sorted((s for s in groups if len(groups[s])>=2),key=lambda s:(-len(groups[s]),-len(tasks[s]),s))
    keys = {s:f"M{i+1:02d}" for i,s in enumerate(order[:k])}
    library = {name:compile_pair(s) for s,name in keys.items()}
    return keys,library,len(order)


def actions_for(row, actions, keys):
    steps = row["steps"]
    i=0
    while i<len(steps):
        n=1
        name="umr_step"
        args=step_arguments(row["oracle"][i])
        if i+1<len(steps) and actions.mode=="batch":
            name,n="umr_batch",2
            args={"steps":[args,step_arguments(row["oracle"][i+1])]}
        if i+1<len(steps) and actions.mode=="skill":
            match=pattern(*steps[i:i+2])
            if match and match[0] in keys:
                name,n="umr_macro",2
                args={"id":keys[match[0]],"atoms":match[1]}
        expanded=actions.expand(name,args) if n==2 else [args]
        assert [parse_step(step_argv(x)) for x in expanded]==[Step.model_validate(s) for s in steps[i:i+n]],row["task_id"]
        i+=n
        yield i,name,args


def transform(record,row,actions,keys,budget):
    source=record["messages"]
    key=row["task_id"]
    assert record["split"]==row["split"]=="train" and len(source)==2*len(row["steps"])+4
    for i,expected in enumerate(row["oracle"]):
        original=source[2*i+2]["tool_calls"][0]["function"]
        assert original["name"]=="umr_step" and step_argv(original["arguments"])==expected
        assert source[2*i+3]["content"].startswith(f"ACCEPTED as step {i+1}.")
    instruction=Path("datasets/umr-gym-train",key,"instruction.md").read_text()
    messages=[{"role":"system","content":actions.system(budget)},
              {"role":"user","content":task_text(instruction,"Reaction",budget)}]
    for end,name,args in actions_for(row,actions,keys):
        # A paired action exposes only the real observation after its second step. The verifier replays both steps.
        obs=source[2*end+1]
        call={"id":obs["tool_call_id"],"type":"function","function":{"name":name,"arguments":args}}
        messages.extend([{"role":"assistant","content":"","tool_calls":[call]},obs])
    messages.extend(source[-2:])
    return {**record,"action_space":actions.mode,"messages":messages,"tools":action_tools(actions)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--actions",type=Path,required=True)
    p.add_argument("--tasks",type=Path,default=Path("outputs/clean/v1/tasks.jsonl.gz"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--limit",type=int,default=4475)
    p.add_argument("--budget",type=int,default=128)
    p.add_argument("--skill-count",type=int,default=16)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with gzip.open(args.tasks) as f:
        rows={r["task_id"]:r for r in map(json.loads,f) if r["split"] in {"train","dev"}}
    with gzip.open(args.actions) as f:
        ids=[r["task_id"] for r in map(json.loads,f)][:args.limit]
    assert len(ids)==len(set(ids))==args.limit
    keys,lib,total=mine((rows[t] for t in ids),args.skill_count)
    assert len(lib)==args.skill_count
    (args.out/"library.json").write_text(json.dumps(lib,indent=2)+"\n")
    stats={"candidates":total,"train":len(ids),"k":len(lib),"budget":args.budget}
    with (args.out/"dev_coverage.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(["task_id","group","family","steps","batch_calls","skill_calls","skills"])
        for row in rows.values():
            if row["split"]=="dev":
                ops=list(actions_for(row,Actions("skill",lib),keys))
                n=len(row["steps"])
                w.writerow([row["task_id"],row["tags"]["extended_group"],row["tags"]["source_family"],n,
                            (n+1)//2,len(ops)," ".join(a["id"] for _,name,a in ops if name=="umr_macro")])
    for mode in ("primitive","batch","skill"):
        actions=Actions(mode,lib if mode=="skill" else {})
        counts=Counter()
        with gzip.open(args.actions) as f,gzip.open(args.out/f"{mode}.jsonl.gz","wt",compresslevel=4) as dst:
            for task,record in zip(ids,map(json.loads,f),strict=False):
                assert task==record["task_id"]
                result=transform(record,rows[task],actions,keys,args.budget)
                counts.update(m["tool_calls"][0]["function"]["name"] for m in result["messages"][2::2])
                dst.write(json.dumps(result,ensure_ascii=False,separators=(",",":"))+"\n")
        assert counts["finish"]==len(ids)
        stats[mode]=dict(counts)
        print(mode,counts,flush=True)
    (args.out/"stats.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    main()
