"""独立同步 M7.3 数值指标，训练停止后补传末尾并关闭实验。"""

from argparse import ArgumentParser
import csv
import math
import os
from pathlib import Path
from time import sleep
from uuid import uuid4


def numbers(row, prefix, exclude=()):
    vals={}
    for key,s in row.items():
        if key in exclude or key is None or s is None:
            continue
        try:
            x=float(s)
        except ValueError:
            continue
        if math.isfinite(x):
            vals[f"{prefix}/{key}"]=x
    return vals


def table(path):
    if path.is_file():
        with path.open() as stream:
            yield from csv.DictReader(stream)


def sync(output, mode, milestone="M7.3", name=None):
    os.environ.pop("SWANLAB_PROJECT",None)
    import swanlab

    path=output/"swanlab_run_id"
    identity=path.read_text().strip() if path.exists() else uuid4().hex[:16]
    settings=swanlab.Settings(interactive=False,probe=swanlab.Settings.Probe(
        hardware=False,runtime=False,requirements=False,conda=False,git=False,swanlab=False,monitor=False))
    run=swanlab.init(project="SuperMimic",name=name or f"Roban {milestone} Terrain-conditioned",id=identity,resume="allow",
        public=False,mode=mode,on_online_error="raise",log_dir=str(output/"swanlab"),settings=settings,
        config={"robot":"Roban","source_joint":{"M7.3":6000,"M7.4":6000,"M7.6":5500,"M7.7":3000,"M7.7.1":3000}.get(milestone),
                "wm_input":141 if milestone in ("M7.5","M7.6","M7.7","M7.7.1") else 109,"online_reference":1.,
                "terrain_version":{"M7.3":1,"M7.4":2,"M7.5":3,"M7.6":4,"M7.7":5,"M7.7.1":5}[milestone]})
    path.write_text(identity+"\n")
    link=run.url if mode=="online" else ""
    print(f"SwanLab {mode}：{identity} {link}",flush=True)
    last=-1
    sent_panels=set()
    finish="crashed"
    try:
        while True:
            exitcode=(output/"train.exitcode").read_text().strip()
            for row in table(output/"train.csv"):
                step=int(row.get("iteration") or -1)
                if step<=last or row.get("right/reset_probability") is None:
                    continue
                run.log(numbers(row,"train",("iteration",)),step=step)
                last=step
            for row in table(output/"wm_validation.csv"):
                name=f"wm/{row['terrain']}/{row['horizon']}"
                step=int(row["iteration"])
                token=(name,step)
                if token not in sent_panels:
                    run.log(numbers(row,name,("iteration","horizon")),step=step)
                    sent_panels.add(token)
            panels={}
            for row in table(output/"evaluation.csv"):
                name=f"eval/{row['suite']}/{row['terrain']}"
                token=(name,int(row["iteration"]))
                if token not in sent_panels:
                    panels.setdefault(token,[]).append(row)
            for (name,step),rows in sorted(panels.items(),key=lambda item:item[0][1]):
                average={k:sum(values)/len(values) for k in ("survived","complete","foot_rmse_m","root_tilt_deg",
                    "root_xy_m","root_z_m","root_heading_deg","swing_clearance_m","slip_m","support_seconds",
                    "nonfoot_contacts","joint_a","joint_jerk","action_rate","strict_complete","both_transferred",
                    "edge_peak_n","landing_z_rmse_mm","support_fraction","full_edge_peak_n","edge_impulse_ns")
                    if (values:=[float(r[k]) for r in rows if r.get(k)])}
                average["touchdown_match"]=sum(int(r["matched"]) for r in rows)/max(1,sum(int(r["planned"]) for r in rows))
                offset={"M7.6":200,"M7.7":400,"M7.7.1":400}.get(milestone,500)
                run.log(numbers(average,name),step=step+offset if step else 0)
                sent_panels.add((name,step))
            if exitcode!="running":
                finish="success" if exitcode=="0" else "crashed"
                break
            sleep(10)
    finally:
        run.finish(state=finish)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--mode",choices=("online","offline"),default="online")
    parser.add_argument("--milestone",choices=("M7.3","M7.4","M7.5","M7.6","M7.7","M7.7.1"),default="M7.3")
    args=parser.parse_args()
    sync(args.output,args.mode,args.milestone,args.name)
