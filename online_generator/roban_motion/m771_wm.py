"""对相同真实 Newton 窗口执行 WM 开环预测。"""

from argparse import Namespace
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from supermimic.integration.m60_task import OnlineTicket
from supermimic.mdp import flatten_state,normalize_xi,unflatten_state

from .m771_audit import read,table
from .m771_diagnostics import candidates,checkpoint_actors
from .m771_runtime import load_catalogue
from .m76_training import ContactLearner
from .m77_eval import SubstepCapture,run
from .m77_runtime import components,runtime


HORIZONS=(1,4,8,16,24,32)


class WindowCapture(SubstepCapture):
    def __init__(self,*args,output,**kwargs):
        super().__init__(*args,**kwargs)
        self.output=output
        self.frames={}
        self.actions={}

    def frame(self,k,f,state,ticket,failed):
        sim=self.c.sim
        ids=self.ids
        record=ticket.reader(ticket,f[:,None],ticket.offsets(f[:,None]))[:,0]
        self.frames[k]=dict(s=flatten_state(state)[ids].cpu(),record=record[ids].cpu(),f=f[ids].cpu(),
            episode=ticket.episode[ids].cpu(),version=ticket.versions[ids,0].cpu(),xi=sim.xi[ids].cpu(),
            prev=sim.a_prev[ids].cpu(),prev2=sim.a_prev2[ids].cpu())

    def control(self,k,action,pd,alive):
        ids=self.ids
        self.actions[k]=dict(a=action[ids].cpu(),pd=pd[ids].cpu(),alive=alive[ids].cpu())

    def trial(self,i,t,row):
        super().trial(i,t,row)
        last=int(row["steps"])
        if last<33:
            return
        load=t["full_tread"][:last+1]>10.
        planned=t["ref_contact"][:last+1].astype(bool)
        prev=load[:-1]
        released=np.flatnonzero((prev&~load[1:]).any(1))+1
        landed=np.flatnonzero((~prev&load[1:]).any(1))+1
        switch=np.flatnonzero((planned[:-1]!=planned[1:]).any(1))+1
        failure=[last-1] if row["termination"]=="fall_height_or_tilt" else []
        nonfoot=[last-1] if row["termination"]=="nonfoot_terrain" else []
        centres={"release":released,"unload_failure":np.flatnonzero((~planned&load).any(1)),
            "touchdown":landed,"missed_support":np.flatnonzero((planned&~load).any(1)),
            "riser_impact":np.flatnonzero(t["full_edge"][:last+1].max(1)>=100.),
            "support_switch":switch,"pre_fall":failure,"pre_nonfoot_stop":nonfoot}
        for name,options in centres.items():
            if not len(options):
                continue
            center=int(options[len(options)//2])
            first=min(max(0,center-16),last-33)
            frames=[self.frames[k] for k in range(first,first+33)]
            actions=[self.actions[k] for k in range(first,first+32)]
            if not all(x["alive"][i] for x in actions):
                continue
            if not all(x["episode"][i]==frames[0]["episode"][i] and x["f"][i]==frames[0]["f"][i]+k
                       for k,x in enumerate(frames)):
                continue
            a=self.entries[i][1]
            window={k:torch.stack([x[k][i] for x in frames]) for k in frames[0]}
            window.update({k:torch.stack([x[k][i] for x in actions]) for k in ("a","pd")})
            window.update(kind=name,case=a.name,seed=int(a.seed),terrain=a.terrain,
                load=torch.as_tensor(load[first:first+33]),edge=torch.as_tensor(t["full_edge"][first:first+33]))
            self.output.append(window)


@torch.no_grad()
def predictions(ref,learner,w,device,policy):
    tensors={k:v.to(device) for k,v in w.items() if torch.is_tensor(v)}
    s=tensors["s"]
    tick=tensors["f"]
    terrain=tick.new_tensor([w["terrain"]])
    frames=tensors["record"][None]
    versions=tensors["version"][None]
    first=tick[:1]
    ids=torch.zeros_like(first)
    truth=ids==0
    ticket=OnlineTicket(ids,first,tensors["episode"][:1],ids,truth,tick[-1:],versions,
                        lambda _t,_f,ofs:frames[ids[:,None],ofs],truth)
    pred=unflatten_state(s[:1])
    rows=[]
    with ref.terrain.bind(terrain):
        for i,a in enumerate(tensors["pd"],1):
            pd=a[None]
            xi=normalize_xi(tensors["xi"][i-1:i])
            pred=learner.wm.step(pred,ref.task.effective_action(pd),xi)
            if i not in HORIZONS:
                continue
            actual=unflatten_state(s[i:i+1])
            f=tick[i:i+1]
            common=dict(command=ticket,ep_step=f,pd_target=pd,a_prev2=tensors["prev2"][i-1:i])
            action=tensors["a"][i-1:i]
            prev=tensors["prev"][i-1:i]
            ra=ref.task.reward(actual,f,action,prev,**common)
            rb=ref.task.reward(pred,f,action,prev,**common)
            pa,qa,*_=ref.terrain.foot_state(actual)
            pb,qb,*_=ref.terrain.foot_state(pred)
            ga=ref.terrain.clearance(pa,qa)
            gb=ref.terrain.clearance(pb,qb)
            geometric=ref.task.cfg.contact_height
            Newton=tensors["load"][i]
            error=learner.wm.state_error(pred,actual)
            rms=lambda v:float(v.square().mean().sqrt())
            rows.append(dict(policy=policy,case=w["case"],seed=w["seed"],kind=w["kind"],start_tick=int(first),
                horizon=i,root_mm=1000*rms(error[:,:3]),root_rad=rms(error[:,3:6]),
                joint_rad=rms(error[:,12:33]),joint_speed_rad_s=rms(error[:,33:]),foot_mm=1000*rms(pa-pb),
                foot_rotation_deg=float(torch.rad2deg(2*torch.asin(((qa-qb).square().sum((-2,-1)).sqrt()
                                             /(2*np.sqrt(2))).clamp(0,1))).mean()),
                clearance_mm=1000*rms(ga-gb),real_reward=float(ra),imagined_reward=float(rb),
                reward_error=rms(ra-rb),real_proxy_agreement=float(((ga<=geometric)==Newton).float().mean()),
                imagined_proxy_agreement=float(((gb<=geometric)==Newton).float().mean()),
                edge_peak_n=float(tensors["edge"][i].max())))
    return rows


def diagnose(args,cfg):
    windows=[]
    catalogue=load_catalogue(args.historical)
    source=checkpoint_actors(args)
    work=source|candidates(args)
    names={"D6_grid_up_02_35_1_2_L","D6_grid_down_02_25_0.8_2_L"}
    # 已同步的周期记录中，该扰动上楼试次在第 335 步因姿态或高度失败。
    failure_case="D6_long_up_10_35_0.6_6_R"
    with TemporaryDirectory() as temp:
        actor=Path(temp)/"actor.pt"
        collect=Namespace(**(vars(args)|{"batch":min(args.batch,16)}))
        if not args.fall_only:
            weights=torch.load(work["m77_j3500"],map_location="cpu",weights_only=True,mmap=True)
            torch.save(weights["pi"],actor)
            run(collect,cfg,actor_path=actor,iteration=3500,catalogue=catalogue,
                entries_for=lambda ref:[(i,e) for i,e in enumerate(ref.entries) if e.name in names
                                        or (e.name==failure_case and e.seed==77103)],
                capture_type=lambda *a:WindowCapture(*a,output=windows))
            for w in windows:
                w["rollout_actor"]="m77_j3500"
        weights=torch.load(work["m76_j3000"],map_location="cpu",weights_only=True,mmap=True)
        torch.save(weights["pi"],actor)
        end_windows=[]
        run(collect,cfg,actor_path=actor,iteration=3000,catalogue=catalogue,
            entries_for=lambda ref:[(i,replace(e,seed=77203 if e.perturb else 77201))
                for i,e in enumerate(ref.entries) if e.name=="D6_variable_up_02_31_0.84_6_R_17811"],
            capture_type=lambda *a:WindowCapture(*a,output=end_windows))
        for w in end_windows:
            if w["kind"] in ("pre_fall","pre_nonfoot_stop"):
                w["rollout_actor"]="m76_j3000"
                windows.append(w)
    if not windows:
        raise RuntimeError("未取得无跨 Episode 的真实接触窗口")
    pars,motion,original=components(args.device,cfg)
    _,ref=runtime(args,cfg,1,motion,original,catalogue=catalogue)
    results_path=args.output/"diagnostics/wm_contact_validation.csv"
    rows=[]
    if args.fall_only and results_path.is_file():
        rows=[r|{"rollout_actor":r.get("rollout_actor","m77_j3500")} for r in read(results_path)
              if r.get("rollout_actor","m77_j3500")!="m76_j3000"]
    for tag,weights_path in work.items():
        ck=torch.load(weights_path,map_location="cpu",weights_only=True,mmap=True)
        learner=ContactLearner(ref,ck,pars,cfg)
        rows.extend(r|{"rollout_actor":w["rollout_actor"]} for w in windows for r in predictions(ref,learner,w,args.device,tag))
    summary=defaultdict(list)
    for row in rows:
        summary[row["policy"],int(row["horizon"])].append(row)
    fields=("root_mm","root_rad","joint_rad","joint_speed_rad_s","foot_mm","foot_rotation_deg","clearance_mm",
            "reward_error","real_proxy_agreement","imagined_proxy_agreement")
    table(results_path,rows)
    table(args.output/"diagnostics/wm_horizon_comparison.csv",[dict(policy=p,horizon=h,windows=len(rs),
        **{k:sum(float(r[k]) for r in rs)/len(rs) for k in fields}) for (p,h),rs in summary.items()])
    return len(windows)
