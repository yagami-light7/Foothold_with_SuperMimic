"""核对 M7.7 历史日志、落脚事件与可行域。"""

from bisect import bisect_right
import csv
import json
from pathlib import Path
from statistics import median, quantiles


PHASES = ("startup", "approach", "first_riser", "middle", "last_riser", "exit", "stand")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matches(course, limits):
    heights = [100*x for x in course["heights"]]
    depths = [100*x for x in course["depths"]]
    return (all(limits["height_cm"][0]-1e-8 <= v <= limits["height_cm"][1]+1e-8 for v in heights)
            and all(limits["depth_cm"][0]-1e-8 <= v <= limits["depth_cm"][1]+1e-8 for v in depths)
            and limits["levels"][0] <= len(heights) <= limits["levels"][1]
            and bool(course["ref"]["profile"]) == limits["variable"])


def phase_bounds(ref):
    aims = ref["aims"]
    end = ref["end"]
    if not aims:
        return (0,0,0,0,end,end,end)
    x, _, _, _, _, run, _ = ref["surface"]
    levels = sum(ref["levels"])
    edges = [edge for edge,_ in ref["profile"]] or [x+run*(i+1) for i in range(levels)]
    treads = [bisect_right(edges,a[1]) for a in aims]
    first = treads.index(1) if 1 in treads else 0
    last = treads.index(len(edges)) if len(edges) in treads else len(aims)-1
    # 单级的首次跨阶和末级共用一段。重复边界自然形成零长度阶段。
    start_last = max(aims[first][5], aims[last][4])
    end_cross = aims[min(last+1,len(aims)-1)][5]
    return (0,aims[0][4],aims[first][4],aims[first][5],start_last,end_cross,aims[-1][5])


def catalogue_audit(cfg, courses, out):
    rows, reach = [], {}
    sets = {"historical_joint": cfg["course_stages"], **cfg["direction_stages"]}
    for track, stages in sets.items():
        signs = (1,-1) if track=="historical_joint" else (1,) if track=="up" else (-1,)
        recorded = []
        for i, limits in enumerate(stages):
            accepted = [c for c in courses if c["sign"] in signs and matches(c,limits)]
            for label, sign in (("up",1),("down",-1)):
                if sign not in signs:
                    continue
                group = [c for c in accepted if c["sign"]==sign]
                heights = [h*100 for c in group for h in c["heights"]]
                depths = [d*100 for c in group for d in c["depths"]]
                rows.append(dict(track=track,stage=i,direction=label,candidates=len(group),
                    left=sum(c["first"]==0 for c in group),right=sum(c["first"]==1 for c in group),
                    regular=sum(not c["ref"]["profile"] for c in group),
                    variable=sum(bool(c["ref"]["profile"]) for c in group),
                    height_cm=f"{min(heights):g}–{max(heights):g}" if group else "",
                    depth_cm=f"{min(depths):g}–{max(depths):g}" if group else "",
                    levels="/".join(map(str,sorted({len(c["heights"]) for c in group}))),
                    cadence_hz="/".join(f"{f:g}" for f in sorted({c["frequency"] for c in group}))))
            recorded.append(dict(stage=i,available=all(any(c["sign"]==s for c in accepted) for s in signs),
                                 cases=[c["ref"]["name"] for c in accepted]))
        reach[track]=recorded
    table(out/"curriculum_catalogue_audit.csv", rows)
    write(out/"curriculum_reachability.json",reach)
    return reach


def touchdown(rows, suites):
    result = []
    for suite in suites:
        events = [r for r in rows if r["case"].startswith(suite+"_")]
        if not events:
            continue
        delays = [1000*float(r["delay_s"]) for r in events if r["delay_s"]]
        q = quantiles(delays,n=20,method="inclusive") if len(delays)>1 else [None]*19
        result.append(dict(suite=suite,planned=len(events),timed=len(delays),
             strict=sum(r["strict_matched"]=="1" for r in events),
             early_stop=sum("early_stop" in r["reasons"].split("|") for r in events),
             median_ms=median(delays) if delays else None,p5_ms=q[0],p95_ms=q[-1],
             **{f"early_{ms}ms":sum(x<=-ms+1e-8 for x in delays) for ms in (20,40,60,100)}))
    return result


def historical(root, source, out, cfg):
    config=json.loads((root/"effective_config.json").read_text())
    courses=json.loads((root/"preflight/feasible_domain.json").read_text())["accepted"]
    assert len(courses)==37
    records=read(root/"train.csv")
    assert [int(r["iteration"]) for r in records]==list(range(1,6401))
    rounds=[r for r in records if int(r["joint"])>0]
    window=int(cfg["short_evaluation_every"])
    controls=[sum(int(r["transitions"])+int(r["invalid_replay"]) for r in rounds[i:i+window])//config["actual_batch"]
              for i in range(0,len(rounds),window)]
    selected=[c for c in courses if matches(c,cfg["course_stages"][0])]
    coverage=[]
    for c in selected:
        ref=c["ref"]
        phases=phase_bounds(ref)
        coverage.append(dict(case=ref["name"],direction="up" if c["sign"]>0 else "down",
             ticks=ref["end"],phase_access_upper_bound=dict(zip(PHASES,[p<=max(controls) for p in phases],strict=True)),
             planned_landings=len(ref["aims"]),
             landings_within_max_historical_window=sum(a[5]<=max(controls) for a in ref["aims"])))
    after=[r for r in rounds if int(r["joint"])>=501]
    end_counts={}
    for terrain in ("flat","up","down","left","right","step_up","step_down","stairs_up","stairs_down"):
        end_counts[terrain]={k:sum(int(r[f"{terrain}/{k}"]) for r in after) for k in ("ended","fall")}
        if terrain.startswith("stairs"):
            end_counts[terrain]["natural"]=end_counts[terrain]["ended"]-end_counts[terrain]["fall"]
    historical=dict(actual_batch=config["actual_batch"],utd_reference_envs=config["utd_reference_envs"],
        utd=config["utd"],transitions=sum(int(r["transitions"]) for r in records),
        per_period_control_steps=controls,forced_reset_calls_inferred=len(controls),
        forced_reset_lanes_per_call=config["actual_batch"],
        forced_reset_lanes_total_inferred=config["actual_batch"]*len(controls),coverage_after_first_panel=dict(
            joint_rounds=len(rounds)-window,fraction=(len(rounds)-window)/len(rounds)),
        actual_per_reference_ticks_recoverable=False, coverage_caps=coverage,termination_from_j501=end_counts,
        actor_gradient_norm=[dict(joint_begin=i+1,joint_end=i+250,
            median=median(float(r["pi_gradnorm"]) for r in rounds[i:i+250]),
            max=max(float(r["pi_gradnorm"]) for r in rounds[i:i+250])) for i in range(0,len(rounds),250)])
    write(out/"historical_rollout_audit.json", historical)
    inventory=[]
    import torch

    for directory in (source.parent,root/"checkpoints"):
        for path in sorted(directory.glob("*.pt")):
            if path.name not in ("best_unified_final.pt","best_unified.pt","last.pt") and directory==source.parent:
                continue
            state=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
            p=state["progress"]
            inventory.append(dict(file=str(path),adaptation=p["adaptation"],joint=p["joint"],
                                  batch=state["batch"],role="M7.6" if directory==source.parent else "M7.7"))
    write(out/"checkpoint_inventory.json",dict(local=inventory,server_inventory="未获得本轮远程操作授权"))
    timing=[]
    for name in ("source_policy","best_unified","last"):
        timing.extend(dict(policy=name,**r) for r in touchdown(read(root/f"preflight/{name}_touchdowns.csv"),("D2","D3","D6")))
    table(out.parent/"diagnostics/touchdown_timing.csv",timing)
    return historical,catalogue_audit(cfg,courses,out),timing
