"""分层规则楼梯与逐级参数的候选、验收及有限训练目录。"""

from dataclasses import asdict, dataclass, replace
from functools import partial
import json
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from .collision import CollisionDiagnostics
from .m71_experiments import Case, generate, root_failure_kind, validate_reference
from .m72_online import RefinedTerrainGenerator
from .m3141_validation import write_csv
from .m77_terrain import TreadTerrain
from .support_geometry import SupportGeometry


@dataclass(frozen=True)
class Course:
    ref: Case
    heights: tuple
    depths: tuple
    sign: int
    first: int
    frequency: float
    layout: str
    seed: int
    draws: int = 0
    rejects: str = ""

    @property
    def cm(self):
        return round(100*max(self.heights),2)

    @property
    def levels(self):
        return len(self.heights)


class Generator(RefinedTerrainGenerator):
    def __init__(self,*args,height_look=28,reach_scale=.992,**kwargs):
        super().__init__(*args,**kwargs)
        self.root.reach_scale=reach_scale
        if height_look != 28:
            self.root.set_height_lookahead(height_look,self.refill)
            if self.cache_goals:
                self._init_forecast_cache(self.refill+self.root.look+self.root.height_look+1)


def course(geometry, heights, depths, sign, first, frequency, *, variant="step_to", seed=0, tag="grid", random=False,
           root_margin=0.):
    # 第 0 踏面为接近区。最后一个开放踏面沿出楼方向延伸。
    heights,depths=tuple(heights),tuple(depths)
    n=len(heights)
    edge=np.r_[.27,.27+np.cumsum(depths[:-1])]
    z0=0. if sign>0 else sum(heights)
    top=z0+sign*np.cumsum(heights)
    variable=bool(np.ptp(heights)>1e-9 or np.ptp(depths)>1e-9)
    profile=tuple(zip(edge.tolist(),top.tolist(),strict=True)) if variable else ()
    surface=(.27-depths[0],0.,float(z0),0.,0.,depths[0],sign*heights[0])
    stem=f"{tag}_{'up' if sign>0 else 'down'}_{round(heights[0]*100):02d}_{round(depths[0]*100):02d}_{frequency:g}_{n}_{'LR'[first]}"
    name=stem+(f"_{seed}" if random else "")+(f"_z{round(root_margin*1000)}" if root_margin else "")
    ref=Case(name,surface,levels=(0,n),profile=profile,root_margin=root_margin)
    rng=np.random.default_rng(seed)
    steps=[]
    schedule=[0,0]+[level for level in range(1,n+1) for _ in range(2 if variant=="step_to" else 1)]
    if variant=="alternate":
        schedule.append(n)
    schedule+=[n+1,n+1]
    widths=[(.015,.14)]+[(float(x),float(x+d)) for x,d in zip(edge,depths,strict=True)]
    widths.append((float(edge[-1]+depths[-1]*.56),float(edge[-1]+depths[-1]+.19)))
    spacing=50./frequency
    swing=min(56,int(round(spacing*.80)))
    counts={}
    draws=0
    reasons={"edge_margin":0,"relative_pose":0}
    last=np.array([[0.,.12,z0],[0.,-.12,z0]])
    rows=[]
    for i,tread in enumerate(schedule):
        side=(first+i)%2
        old=last[side].copy()
        bounds=widths[tread]
        current_z=z0 if tread==0 else top[min(tread,n)-1]
        for _ in range(14):
            draws+=1
            yaw=float(rng.uniform(-.085,.085)) if random else 0.
            poly=Rotation.from_euler("z",yaw).apply(geometry.local_polygons[side])
            # 接近及离开是无阶沿的开阔平台，模拟足中心仍限于预定区间。
            lo=bounds[0] if tread==0 or tread>n else bounds[0]-poly[:,0].min()+.011
            if tread==0:
                hi=min(bounds[1],edge[0]-poly[:,0].max()-.011)
            else:
                hi=bounds[1] if tread>=n else bounds[1]-poly[:,0].max()-.011
            if hi<=lo:
                reasons["edge_margin"]+=1
                continue
            center=(lo+hi)*.5
            stagger=(-1 if counts.get(tread,0)%2==0 else 1)*min(.019,(hi-lo)*.18)
            x=float(rng.uniform(lo,hi)) if random else center+stagger
            y=(.12,-.12)[side]+(float(rng.uniform(-.014,.014)) if random else 0.)
            goal=np.array([x,y,current_z])
            stance=last[1-side]
            moved=np.linalg.norm(goal-old)
            if (abs(x-stance[0])>.49 or abs(y-stance[1])<.195 or moved>.72 or
                x<old[0]-.008 or x<stance[0]-.15):
                reasons["relative_pose"]+=1
                continue
            tick=30+round(i*spacing)
            duration=swing+int(rng.integers(-2,3)) if random else swing
            duration=min(duration,56,int(spacing)-4)
            steps.append((side,x,y,yaw,tick,tick+duration))
            rows.append((int(min(tread,n)),float(x-stance[0]),float(moved)))
            last[side]=goal
            counts[tread]=counts.get(tread,0)+1
            break
        else:
            return Course(ref,heights,depths,sign,first,frequency,variant,seed,draws,
                          ";".join(f"{k}={v}" for k,v in reasons.items() if v)),rows
    ref=replace(ref,aims=tuple(steps),end=steps[-1][-1]+30)
    return Course(ref,heights,depths,sign,first,frequency,variant,seed,draws,
                  ";".join(f"{k}={v}" for k,v in reasons.items() if v)),rows


def screen(geometry):
    # 分层扫描包含每个目标坐标值，再以方向和先跨脚配对。
    triples=[(2,35,1.),(3,35,1.),(5,35,.8),(7,35,.8),(10,35,.6),(12,35,.6),(15,35,.6),
             (2,25,.8),(3,30,1.),(3,40,1.),(5,45,.8),(3,35,.6),(3,35,1.2),(3,35,1.5),(5,30,1.)]
    return [course(geometry,[h/100]*2,[d/100]*2,sign,side,f,seed=j)
            for j,(h,d,f) in enumerate(triples) for sign in (1,-1) for side in (0,1)]


def long_courses(geometry,accepted):
    data=[]
    seen=set()
    # 先让两方向均有代表，再展开可行组合的长度和逐级变化。
    for item in sorted(accepted,key=lambda c:(-c.cm,c.frequency,c.first)):
        role=(item.sign,item.first)
        if role in seen:
            continue
        seen.add(role)
        for n in (3,4,6,8):
            data.append(course(geometry,item.heights[:1]*n,item.depths[:1]*n,item.sign,item.first,item.frequency,tag="long"))
    for sign in (1,-1):
        for side in (0,1):
            for j,n in enumerate((4,6,8)):
                rng=np.random.default_rng(17700+sign*10+side*100+j)
                h=tuple(rng.uniform(.023,.042,n))
                d=tuple(rng.uniform(.304,.388,n))
                data.append(course(geometry,h,d,sign,side,.84,tag="variable",random=True,
                                   seed=17700+sign*10+side*100+j))
    return data


def serialize(item):
    return asdict(item)


def deserialize(row):
    ref=row["ref"]
    for k in ("surface","command","levels"):
        ref[k]=tuple(ref[k])
    for k in ("aims","profile"):
        ref[k]=tuple(map(tuple,ref[k]))
    return Course(Case(**ref),tuple(row["heights"]),tuple(row["depths"]),row["sign"],row["first"],
                  row["frequency"],row["layout"],row["seed"],row["draws"],row["rejects"])


def validate_set(args,cpu,items,horizon,*,check=True):
    robot=cpu.tasks.robot
    result=[]
    rows=[]
    visuals={}
    for start in range(0,len(items),args.batch):
        batch=items[start:start+args.batch]
        valid=[(item,steps) for item,steps in batch if item.ref.aims]
        notes={}
        if valid:
            refs=[v.ref for v,_ in valid]
            timer=perf_counter()
            g,streams,rejections=generate(cpu,refs,args.device,generator_type=partial(Generator,height_look=horizon),
                                          terrain=TreadTerrain.from_cases(refs))
            seconds=perf_counter()-timer
            failures={f.environment:f for f in g.failures()}
            for i,(item,steps) in enumerate(valid):
                case=item.ref
                failure=failures.get(i)
                consumed=min(int(g.ring.head[i]),case.end)
                prefix=min(int(g.ring.tail[i]),case.end)
                track={k:v if k in ("surface","limits") else v[:prefix+1] for k,v in streams.get(case.name,{}).items()}
                info=dict(published=int(g.ring.tail[i]),consumed=consumed,expected=case.end,
                          failure=failure.reason.name if failure else "SUBMISSION" if i in rejections else "",
                          failure_tick=failure.tick if failure else "",subcode=failure.detail if failure else rejections.get(i,""),
                          lp=root_failure_kind(g,i) if failure and failure.reason.name=="ROOT_HEIGHT" else "",
                          solve_s=seconds/len(valid))
                complete=(consumed==case.end and not failure and i not in rejections)
                if check and complete:
                    diagnostics=validate_reference(robot,track,case,actual_root=True)
                    dq=np.diff(track["joint_position"][:,1:13],axis=0)
                    flips=(dq[:-1]*dq[1:]<0)&(np.abs(dq[:-1])>.015)&(np.abs(dq[1:])>.015)
                    root_xy_step=float(np.linalg.norm(np.diff(track["root_position"][:,:2],axis=0),axis=-1).max(initial=0.))*1e3
                    diagnostics.update(root_xy_step_mm=root_xy_step,leg_flip_frames=int(flips.any(-1).sum()))
                    info.update(diagnostics)
                    contact=track["contact"]
                    timing=all(contact[lift,side] and not contact[lift+1,side] and contact[touch,side] and
                               not contact[touch-1,side] for side,_,_,_,lift,touch in case.aims)
                    smooth_ok=(diagnostics["a_joint"]<=750. and root_xy_step<=20.)
                    info["contact_timing_pass"]=int(timing)
                    info["passed"]=int(diagnostics["kinematics"]==1 and timing and contact[-1].all() and smooth_ok)
                    if not info["passed"]:
                        info["failure"]="SMOOTHNESS" if (diagnostics["kinematics"]==1 and timing and contact[-1].all()) else "INDEPENDENT_VALIDATION"
                else:
                    info["passed"]=int(complete)
                notes[case.name]=info
                if info["passed"]:
                    result.append(item)
                if track:
                    visuals[case.name]=track
            del g
        for item,steps in batch:
            row=dict(case=item.ref.name,direction="up" if item.sign>0 else "down",first="LR"[item.first],
                     levels=item.levels,min_height_cm=100*min(item.heights),max_height_cm=item.cm,
                     min_depth_cm=100*min(item.depths),max_depth_cm=100*max(item.depths),frequency=item.frequency,
                     variable=int(bool(item.ref.profile)),height_look=horizon,layout=item.layout,seed=item.seed,
                     root_margin_mm=item.ref.root_margin*1000,
                     sampler_draws=item.draws,sampler_rejects=item.rejects,
                     step_length_m=max((abs(x[1]) for x in steps),default=0.),
                     swing_displacement_m=max((x[2] for x in steps),default=0.))
            row.update(notes.get(item.ref.name,dict(failure="SAMPLER",passed=0)))
            rows.append(row)
        print(f"联合域 {start+len(batch)}/{len(items)}｜通过 {len(result)}｜前视 {horizon}",flush=True)
    return result,rows,visuals


def domain(args,cpu):
    geometry=SupportGeometry.from_collision(CollisionDiagnostics(cpu.tasks.robot),cpu.raw.sole_offset)
    pre=args.output/"preflight"
    selected=screen(geometry)
    # 先比较代表组的可执行前缀，实际选择保留原 Z 速度/加速度门槛。
    pilot=[x for x in selected if x[0].cm in (2,3,5,7) and round(x[0].depths[0]*100)==35
           and x[0].frequency in (.8,1.) and x[0].first==0]
    contrasts=[]
    for horizon in (28,44):
        good,rows,_=validate_set(args,cpu,pilot,horizon,check=False)
        contrasts.append((len(good),sum(r.get("consumed",0) for r in rows),-horizon,rows))
    _,_,neg_horizon,_=max(contrasts,key=lambda item:item[:3])
    horizon=-neg_horizon
    write_csv(pre/"lookahead.csv",[r for c in contrasts for r in c[-1]])
    accepted,rows,tracks=validate_set(args,cpu,selected,horizon)
    extended=long_courses(geometry,accepted)
    extra,other,detail=validate_set(args,cpu,extended,horizon)
    accepted+=extra
    rows+=other
    tracks.update(detail)
    save_domain(pre,horizon,accepted,rows,tracks,(*selected,*extended))


def save_domain(pre,horizon,accepted,rows,tracks,items):
    from collections import Counter
    write_csv(pre/"feasible_domain.csv",rows)
    counts=Counter((r["direction"],r["variable"],r["failure"] or "PASS",r.get("lp","")) for r in rows)
    write_csv(pre/"failure_breakdown.csv",[dict(direction=d,variable=v,reason=k,lp=p,count=n)
                                             for (d,v,k,p),n in sorted(counts.items())])
    # 可训练目录留全部被接受配置，视频只保留能覆盖不同高度、方向、长度及失败类型的代表。
    wanted=set()
    for select in (lambda r:r["variable"],lambda r:r["levels"]>=4,lambda r:3<=r["max_height_cm"]<=5,
                   lambda r:7<=r["max_height_cm"]<=10,lambda r:True):
        for sign in ("up","down"):
            pool=[r for r in rows if r["direction"]==sign and select(r) and r["case"] in tracks]
            for passed in (0,1):
                eligible=[r for r in pool if r["passed"]==passed]
                if eligible:
                    item=max(eligible,key=lambda r:(r["levels"],r["max_height_cm"],r["consumed"]))
                    wanted.add(item["case"])
    metadata={c.ref.name:serialize(c) for c,_ in items}
    record=dict(version=5,height_look=horizon,accepted=[serialize(c) for c in accepted],
                video_cases=[metadata[r["case"]]|{"passed":r["passed"],"failure":r["failure"],
                             "consumed":r.get("consumed",0),"failure_tick":r.get("failure_tick","")}
                             for r in rows if r["case"] in wanted])
    (pre/"feasible_domain.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n")
    np.savez_compressed(pre/"reference_rollouts.npz",**{f"{case}/{k}":v for case in wanted for k,v in tracks[case].items()})
    print(f"选定内部前视 {horizon} 帧｜完整验收 {len(accepted)}/{len(rows)}",flush=True)


def refine(args,cpu):
    # 原下楼可行条目集中在 25 cm 踏面。以该区域为中心测试微变参数和预下沉。
    import csv

    pre=args.output/"preflight"
    former=json.loads((pre/"feasible_domain.json").read_text())
    with (pre/"feasible_domain.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    jobs=[]
    geometry=SupportGeometry.from_collision(CollisionDiagnostics(cpu.tasks.robot),cpu.raw.sole_offset)
    for d in (.30,.32):
        for side in (0,1):
            for margin in (0.,.008,.016):
                jobs.append(course(geometry,[.02]*2,[d]*2,-1,side,.8,tag="margin",root_margin=margin))
    for side in (0,1):
        for n,mid in ((4,.258),(6,.260),(8,.265)):
            for margin in (0.,.012):
                seed=19100+side*20+n
                rng=np.random.default_rng(seed)
                h=tuple(rng.uniform(.020,.023,n))
                d=tuple(rng.uniform(mid-.007,mid+.007,n))
                jobs.append(course(geometry,h,d,-1,side,.8,tag="variable_near",random=True,seed=seed,root_margin=margin))
    horizon=former["height_look"]
    # 已通过的候选重新检查实际启停及触地节点，合并新一轮验收证据。
    known=[(deserialize(item),[]) for item in former["accepted"]]
    keep={item.ref.name for item,_ in known}
    tracked={}
    with np.load(pre/"reference_rollouts.npz") as archive:
        for k in archive.files:
            name,field=k.split("/",1)
            tracked.setdefault(name,{})[field]=archive[k]
    updates,details,new=validate_set(args,cpu,(*known,*jobs),horizon)
    tracked.update(new)
    original={r["case"]:r for r in rows}
    for r in details:
        if r["case"] in original:
            for key in ("step_length_m","swing_displacement_m"):
                r[key]=original[r["case"]][key]
    rows=[r for r in rows if r["case"] not in keep and not r["case"].startswith(("margin_","variable_near_"))]
    fields=("passed","consumed","levels","variable","max_height_cm")
    for row in rows:
        for k in fields:
            if row.get(k) not in ("",None):
                row[k]=float(row[k]) if k=="max_height_cm" else int(row[k])
            elif k=="consumed":
                row[k]=0
    cases={item["ref"]["name"]:(deserialize(item),[]) for item in former["video_cases"]}
    cases.update({item.ref.name:(item,a) for item,a in (*known,*jobs)})
    # 原采样指标由首次试验保留。
    save_domain(pre,horizon,updates,rows+details,tracked,list(cases.values()))
