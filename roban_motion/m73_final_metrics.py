"""独立评估的逐步触地、动态恢复和同窗 WM 指标。"""
from collections import defaultdict

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from supermimic.integration.m4_evaluation import (CONTACT_FORCE_N, MIN_STANCE_S, MIN_SWING_LIFT_M,
    MIN_SWING_S, TOUCHDOWN_WINDOW_S, TOUCHDOWN_XY_ERROR_M)
from supermimic.mdp import flatten_state, unflatten_state
from .m73_assessment import wm_panel
from .m72_bridge import _conditioned_wm
from .m7_3 import OUT
from .m73_domain import TERRAINS
from .m73_runtime import TerrainNorm

DT=.02
def rms(x):
    return float(np.sqrt(np.square(x).mean())) if np.size(x) else None


def events(t,last,meta):
    actual=t["force"][:last+1]>CONTACT_FORCE_N
    for side in range(2):
        ref=t["ref_contact"][:,side].astype(int)
        touch=np.flatnonzero(np.diff(ref)==1)+1
        lift=np.flatnonzero(np.diff(ref)==-1)+1
        measured=np.flatnonzero(np.diff(actual[:,side].astype(int))==1)+1
        used=set()
        for i,k in enumerate(touch):
            row=dict(meta,touch_s=k*DT,foot=("left","right")[side],matched=0)
            candidates=sorted((int(j) for j in measured if j not in used),key=lambda j:abs(j-k))
            failures=[]
            if not candidates or abs(candidates[0]-k)*DT>TOUCHDOWN_WINDOW_S:
                failures.append("early_stop" if k>last else ("timing" if candidates else "no_contact"))
            else:
                j=candidates[0]; used.add(j)
                start=min(j,lift[min(i,len(lift)-1)]) if len(lift) else j
                clearance=float(t["gap"][start:j+1,side].max())
                stop=j
                while stop<=last and actual[stop,side]:
                    stop+=1
                off=j
                while off>0 and not actual[off-1,side]:
                    off-=1
                err=float(np.linalg.norm(t["foot"][j,side,:2]-t["ref_landing"][k,side,:2]))
                load=(stop-j)*DT
                unload=(j-off)*DT
                slide=float(np.linalg.norm(t["foot"][j:stop,side]-t["foot"][j,side],axis=-1).max(initial=0))
                row.update(actual_s=j*DT,delay_s=(j-k)*DT,xy_m=err,lift_m=clearance,
                           unload_s=unload,load_s=load,slip_m=slide)
                failures += [name for name,bad in (("position",err>TOUCHDOWN_XY_ERROR_M),
                    ("clearance",clearance<MIN_SWING_LIFT_M),("load",load<MIN_STANCE_S),
                    ("unload",unload<MIN_SWING_S)) if bad]
            yield row | dict(matched=int(not failures),reasons="|".join(failures))


class Capture:
    def __init__(self,c,names,trials):
        self.c,self.names,self.trials=c,names,trials
        self.events,self.commands,self.visuals=[],[],{}
        self.frames,self.controls={},{}
        self.width=len(trials)
        ix=[i for i,t in enumerate(trials) if
            (t.suite in ("Gentle","Long","Cross","Dynamic","FlatShort") and t.seconds in (0,30,60))
            or (t.suite in ("M64-D0","M64-D3") and t.seconds in (30,60))]
        ids=[i+w*self.width for w in range(len(names)) for i in ix]
        self.probe=torch.tensor(ids,device=c.sim.device,dtype=torch.long)
        self.base={}

    def initial(self,state):
        for x in state:
            first=x[:self.width]
            for other in x.split(self.width)[1:]:
                torch.testing.assert_close(first,other,atol=1e-7,rtol=0.)

    def trace(self,out,batch,n):
        keys=list(batch)
        shapes={k:batch[k].shape[1:] for k in keys}
        self.layout=[(k,shapes[k],int(np.prod(shapes[k]))) for k in keys]
        device=batch["p"].device
        packed=torch.cat([batch[k][:n].to(device=device,dtype=torch.float32).reshape(n,-1) for k in keys],dim=1)
        out.setdefault("packed",[]).append(packed.cpu().numpy())

    def finish(self,out):
        a=np.stack(out.pop("packed"))
        result={}
        left=0
        for key,shape,dims in self.layout:
            x=a[:,:,left:left+dims].reshape((*a.shape[:2],*shape))
            if key=="ref_contact":
                x=x.astype(bool)
            if key=="failure":
                x=x.astype(np.int8)
            result[key]=x
            left+=dims
        for key in ("ref_root","ref_rot","ref_foot","ref_contact","active"):
            for i in range(1,len(self.names)):
                np.testing.assert_allclose(result[key][:,:self.width],
                    result[key][:,i*self.width:(i+1)*self.width],atol=2e-6,rtol=0,err_msg=key)
        return result

    @staticmethod
    def take(k):
        return k>=30 and (k-30)%170<=16

    def frame(self,k,f,state,ticket,failed):
        if k%500==0:
            print(f"控制帧 {k}",flush=True)
        if not len(self.probe) or not self.take(k):
            return
        ids=self.probe
        ticks=f[:,None]
        data=ticket.reader(ticket,ticks,ticket.offsets(ticks))[:,0]
        self.frames[k]=dict(s=flatten_state(state)[ids].cpu(),record=data[ids].cpu(),
            f=f[ids].cpu(),episode=ticket.episode[ids].cpu(),version=ticket.versions[ids,0].cpu(),
            term=(failed[ids]==1).cpu(),failed=failed[ids].cpu())

    def control(self,k,action,pd,alive):
        if k not in self.frames:
            return
        sim,ids=self.c.sim,self.probe
        vals=dict(a=action,a_prev=sim.a_prev,a_prev2=sim.a_prev2,pd_target=pd,
                  a_exec=sim.mdp.effective_action(pd),xi=sim.xi,alive=alive)
        self.controls[k]={name:x[ids].cpu() for name,x in vals.items()}

    def trial(self,i,t,row):
        trial=self.trials[i%self.width]
        group=self.names[i//self.width]
        last=int(row["steps"])
        meta=dict(group=group,case=trial.name,seed=trial.seed,suite=trial.suite,terrain_id=trial.terrain)
        _,dx,dy=TERRAINS[trial.terrain]
        row.update(meta,duration_s=(len(t["q"])-1)*DT,step_length=trial.command[0],frequency=trial.command[1],yaw=trial.command[2],
                   slope_x=dx,slope_y=dy)
        e=list(events(t,last,meta))
        assert sum(x["matched"] for x in e)==row["matched"] and len(e)==row["planned"],(meta,e,row)
        self.events.extend(e)
        tilt=np.degrees(np.arccos(np.clip(np.sum(t["R"][:last+1,:,2]*
                Rotation.from_quat(t["ref_rot"][:last+1],scalar_first=True).as_matrix()[:,:,2],
                axis=-1),-1,1)))
        foot=np.linalg.norm(t["foot"][:last+1]-t["ref_foot"][:last+1],axis=-1)
        swing=~t["ref_contact"][:last+1]
        bad=swing & (t["gap"][:last+1]<-.001)
        row.update(swing_penetration_frames=int(bad.sum()),swing_frames=int(swing.sum()),
                   swing_scrape_frames=int((bad & (t["force"][:last+1]>CONTACT_FORCE_N)).sum()))
        for phase,mask in (("start",np.arange(last+1)*DT<1),
                ("steady",(np.arange(last+1)*DT>=1)&(np.arange(last+1)*DT<row["duration_s"]-1)),
                ("stop",np.arange(last+1)*DT>=row["duration_s"]-1)):
            row[f"{phase}_tilt"]=rms(tilt[mask])
            row[f"{phase}_foot"]=rms(foot[mask])
        for name,sl in (("lower",slice(1,13)),("upper",slice(13,21))):
            qd=t["qd"][10:last+1,sl]
            row[f"{name}_acc"]=rms(np.diff(qd,axis=0)/DT)
            row[f"{name}_jerk"]=rms(np.diff(qd,n=2,axis=0)/DT**2)
        row["rate"]=rms(np.diff(t["cmd"][10:last+1],axis=0)/DT)
        for key in ("unload_s","delay_s"):
            row[key]=rms([x[key] for x in e if key in x])
        if not trial.seconds:
            key=f"{group}:{trial.suite}:{trial.name}:{trial.seed}"
            self.visuals[key]=np.stack((np.pad(tilt,(0,len(t["q"])-len(tilt)),constant_values=np.nan),
                np.pad(np.sqrt(np.square(foot).mean(-1)),(0,len(t["q"])-len(foot)),constant_values=np.nan)))

        changes=[]
        for tick,cmd in trial.script:
            effective=np.flatnonzero(np.max(np.abs(t["active"][tick:]-np.array(cmd)),axis=-1)<1e-6)
            eff=int(effective[0]+tick) if len(effective) else None
            changes.append((tick,eff,cmd))
        for j,(tick,eff,cmd) in enumerate(changes):
            next_tick=(changes[j+1][1] or changes[j+1][0]) if j+1<len(changes) else len(t["q"])
            recovery=None
            end=min(last+1,next_tick)
            if eff is not None and end-eff>=20:
                kernel=np.ones(20)/20
                pos=np.convolve(np.square(foot[eff:end]).mean(-1),kernel,"valid")
                angle=np.convolve(np.square(tilt[eff:end]),kernel,"valid")
                index=np.flatnonzero((pos<=.015**2)&(angle<=2.**2))
                if len(index):
                    recovery=float((int(index[0])+20)*DT)
            self.commands.append(dict(meta,requested_s=tick*DT,active_s=None if eff is None else eff*DT,
                delay_s=None if eff is None else (eff-tick)*DT,recovered=int(recovery is not None),recovery_s=recovery,
                step_length=cmd[0],frequency=cmd[1],yaw=cmd[2]))
        replay=(trial.seed==76021 and (trial.name in (
            "FlatShort_0","FlatShort_1","FlatShort_3","Long_5_30","Long_10_30",
            "Cross_13_30","Cross_18_30","Dynamic_5_60")))
        if replay:
            prefix=f"video:{group}:{trial.name}:"
            for k in ("p","R","q","foot","gap","force","ref_root","ref_rot","ref_q","ref_foot","ref_contact","ref_landing","active"):
                self.visuals[prefix+k]=t[k]
            self.visuals[prefix+"info"]=np.asarray([trial.terrain,last])

    def windows(self):
        sets=defaultdict(list)
        for tick in sorted(self.controls):
            if (tick-30)%170 or tick+16 not in self.frames or tick+15 not in self.controls:
                continue
            a=[self.frames[k] for k in range(tick,tick+17)]
            u=[self.controls[k] for k in range(tick,tick+16)]
            valid=torch.stack([x["alive"] for x in u]).all(0)
            valid &= torch.stack([x["f"]==a[0]["f"]+step for step,x in enumerate(a)]).all(0)
            for j,env in enumerate(self.probe.tolist()):
                if not valid[j]:
                    continue
                trial=self.trials[env%self.width]
                side="dynamic" if trial.suite=="Dynamic" else trial.terrain
                item={key:torch.stack([x[key][j] for x in u]) for key in u[0] if key!="alive"}
                item.update(s=torch.stack([x["s"][j] for x in a[:-1]]),s1=torch.stack([x["s"][j] for x in a[1:]]),
                    record=torch.stack([x["record"][j] for x in a]),versions=torch.stack([x["version"][j] for x in a]),
                    term=torch.stack([x["term"][j] for x in a[1:]]),f=torch.stack([x["f"][j] for x in a[:-1]]),
                    episode=torch.stack([x["episode"][j] for x in a[:-1]]),terrain=torch.full((16,),trial.terrain),
                    dynamic=torch.tensor(trial.suite=="Dynamic"))
                sets[self.names[env//self.width],side].append(item)
        output={}
        for (group,_),pool in sets.items():
            output.setdefault(group,[]).extend(pool[i] for i in np.linspace(0,len(pool)-1,min(len(pool),16)).astype(int))
        return {g:{k:torch.stack([r[k] for r in rows]) for k in rows[0]} for g,rows in output.items()}


@torch.no_grad()
def world_models(c,capture,saved,archive=None):
    from supermimic.integration.m60_task import OnlineTicket
    data=capture.windows()
    if capture.width and capture.trials[0].seconds==0:
        data["Historical"]=torch.load(OUT/"wm_validation.pt",weights_only=True,map_location="cpu")
    out=[]
    for name,raw in data.items():
        if name!="Historical":
            dev=c.sim.device
            p={k:x.to(dev) for k,x in raw.items()}
            ids=torch.arange(len(p["s"]),device=dev)
            truth=torch.ones_like(ids,dtype=torch.bool)
            f=p["f"][:,0]; td=p["terrain"][:,0]
            ticket=OnlineTicket(ids,f,p["episode"][:,0],ids,truth,f+16,p["versions"],
                 lambda _t,_f,ofs:p["record"][ids[:,None],ofs],truth)
            rewards=[]
            with c.ref.terrain.bind(td):
                for i in range(16):
                    frame=f+i+1
                    rewards.append(c.task.reward(unflatten_state(p["s1"][:,i]),frame,p["a"][:,i],p["a_prev"][:,i],
                        command=ticket,ep_step=frame,a_prev2=p["a_prev2"][:,i],pd_target=p["pd_target"][:,i]))
            raw["r"]=torch.stack(rewards,1).cpu()
        for group,(_,ck) in saved.items():
            if "in_norm.terrain_count" in ck["wm"]:
                from supermimic.networks import WorldModel

                wm=WorldModel(terrain_provider=c.ref.terrain).to(c.sim.device)
                wm.in_norm=TerrainNorm(wm.in_norm)
                wm.load_state_dict(ck["wm"])
                c.learner.wm=wm
            else:
                c.learner.wm=_conditioned_wm(ck,c.ref.terrain,c.sim.device)
            rows=wm_panel(c,raw,int(group.rsplit("J",1)[1]))
            out.extend(dict(dataset=name,group=group,**r) for r in rows)
    if archive is not None:
        torch.save({k:v for k,v in data.items() if k!="Historical"},archive)
    return out
