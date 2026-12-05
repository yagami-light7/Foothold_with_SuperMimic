"""保留原落脚计分，并单独检查踏面、立面和完整支撑转移。"""
import re

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .m73_final_metrics import events


class StairContacts:
    def __init__(self,base,expected,*,positions=False):
        self.base=base
        self.positions=positions
        self.pieces={i:expected[name][:2] for i,label in enumerate(base.backend.get_model().shape_label)
                     if (name:=next((n for n in expected if f"/{n}/" in label),None)) is not None}
        self.tread_count=max(5,1+max((value[1] for value in self.pieces.values()),default=-1))

    def read(self,ids,state=None):
        from supermimic.standing_diagnostics import aggregate_ground_contacts, ground_contact_subset

        b=self.base
        wp, c=b.wp,b.contacts
        state = b.backend.get_state_0() if state is None else state
        b.backend._solver.update_contacts(c,state)
        n=int(wp.to_torch(c.rigid_contact_count).sum())
        s0=wp.to_torch(c.rigid_contact_shape0)[:n].long()
        s1=wp.to_torch(c.rigid_contact_shape1)[:n].long()
        take=ground_contact_subset(b._shape_body,b._body_env,s0,s1,ids)
        a,d=s0[take].cpu().numpy(),s1[take].cpu().numpy()
        force=wp.to_torch(c.force)[:n][take].cpu().numpy()
        normal=wp.to_torch(c.rigid_contact_normal)[:n][take].cpu().numpy()
        self.level=np.full((b.env.N,2),-1,dtype=np.int64)
        self.top=np.zeros((b.env.N,2,self.tread_count))
        self.edge=np.zeros((b.env.N,2,2))
        self.edge_force_sum=np.zeros((b.env.N,2))
        if self.positions:
            pose=wp.to_torch(state.body_q).cpu().numpy()
            points=wp.to_torch(c.rigid_contact_point0)[:n][take].cpu().numpy()
            self.contact_xyz=np.zeros((b.env.N,2,3))
            weight=np.zeros((b.env.N,2))
        for k,(x,y,v,u) in enumerate(zip(a,d,force,normal,strict=True)):
            ground,body=(x,y) if b.shape_body[x]<0 else (y,x)
            if ground not in self.pieces:
                continue
            label=b.labels[b.shape_body[body]]
            name=label.rsplit("/",1)[-1]
            if name not in b.foot_body_names:
                continue
            env=int(re.search(r"/env_(\d+)/",label)[1])
            foot=b.foot_body_names.index(name)
            level=self.pieces[ground][1]
            if abs(u[2])>=.85:
                self.top[env,foot,level]+=abs(float(v[2]))
                if self.positions:
                    # 使用最终 Newton 子步的踏面承重接触点，转换到试次坐标系。
                    point=points[k]
                    body0=b.shape_body[x]
                    if body0>=0:
                        point=Rotation.from_quat(pose[body0,3:]).apply(point)+pose[body0,:3]
                    self.contact_xyz[env,foot]+=abs(float(v[2]))*point
                    weight[env,foot]+=abs(float(v[2]))
            if abs(u[0])>=.70:
                value=abs(float(np.dot(v[:3],u)))
                self.edge_force_sum[env,foot]+=value
                self.edge[env,foot,0]+=int(value>10.)
                self.edge[env,foot,1]=max(self.edge[env,foot,1],value)
        if self.positions:
            origins=b.env.scene.env_origins.cpu().numpy()
            self.contact_xyz=np.where(weight[...,None]>10.,
                self.contact_xyz/np.maximum(weight[...,None],1e-6)-origins[:,None,:],np.nan)
        return aggregate_ground_contacts(b.shape_body,b.labels,a,d,force,b.env.N,foot_body_names=b.foot_body_names)


class Evaluation:
    strict_diagnostics=False

    def __init__(self,c,entries,expected,command_lanes=None):
        self.c,self.entries,self.expected=c,entries,expected
        self.command_lanes=command_lanes

    def sensors(self,sim):
        return StairContacts(sim.ground_contacts(),self.expected)

    def initial(self,state):
        assert all(bool(x.isfinite().all()) for x in state)
        if self.command_lanes is not None:
            # 改令用冻结试次顺序和种子，评估分批或重试时不受物理环境编号影响。
            ref=self.c.ref
            n=len(self.entries)
            ref.command_lanes=ref.generator.envs.clone()
            lanes=ref.command_lanes[:n]
            lanes.copy_(lanes.new_tensor(self.command_lanes))
            seeds=lanes.new_tensor([e.seed for _,e in self.entries])
            ref.next_change[:n]=210+(lanes*17+seeds*13).remainder(81)

    def frame(self,*_):
        pass

    def control(self,*_):
        pass

    def contact(self,batch,sensors,sole,R,ticket,f):
        ref=ticket.sample(f[:,None],("foot_R",))
        batch.update(tops=torch.from_numpy(sensors.top),edges=torch.from_numpy(sensors.edge),
                     sole_R=R,target_R=ref["foot_R"][:,0])

    def trace(self,out,batch,n):
        for key,value in batch.items():
            out.setdefault(key,[]).append(value[:n].cpu().numpy().copy())

    def finish(self,out):
        return {k:np.asarray(v) for k,v in out.items()}

    def trial(self,i,t,row):
        clip,entry=self.entries[i]
        m=self.c.ref.courses[clip]
        if m is None:
            return
        last=int(row["steps"])
        row.update(cm=m.cm,first="L" if m.first==0 else "R",levels=m.levels)
        scratch=dict(t)
        scratch["force"]=t["tops"].sum(-1)
        strict=transfer=accepted=0
        z_err=[]; angles=[]; areas=[]; wrong=0
        failures={}
        wrong_frames=[]
        index,interval=self.tread_rules(m)
        original=sum(e["matched"] for e in events(t,last,{}))
        assert original==row["matched"]
        for e in events(scratch,last,{}):
            for name in filter(None,e["reasons"].split("|")):
                failures[name]=failures.get(name,0)+1
            if "actual_s" not in e:
                self.contact_event(i,t,e|dict(strict_matched=0))
                continue
            f=int(round(e["actual_s"]/.02)); k=int(round(e["touch_s"]/.02))
            side=int(e["foot"]=="right")
            target=t["ref_landing"][k,side]
            dst=index(target[0])
            seen=int(t["tops"][f,side].argmax())
            wrong+=int(seen!=dst)
            if seen!=dst:
                wrong_frames.append(f)
            err=abs(t["foot"][f,side,2]-(target[2]-.003))
            delta=Rotation.from_matrix(t["sole_R"][f,side].T@t["target_R"][k,side]).magnitude()
            poly=self.c.ref.terrain.corners[side].cpu().numpy()@t["sole_R"][f,side].T+t["foot"][f,side]
            # 用实际足底凸多边形在当前目标踏面的交面积，边侧外伸不算支撑。
            area=platform_fraction(poly[:,:2],*interval(dst))
            z_err.append(err); angles.append(np.degrees(delta)); areas.append(area)
            failed_geometry=tuple(name for name, passed in (
                ("wrong_tread",seen==dst),("height",err<=.009),
                ("tilt",delta<=np.deg2rad(8.)),("support_area",area>=.90)) if not passed)
            for name in failed_geometry:
                failures[name]=failures.get(name,0)+1
            ok=e["matched"] and not failed_geometry
            self.contact_event(i,t,e|dict(strict_matched=int(ok),expected_tread=dst,contact_tread=seen,
                               height_error_mm=float((t["foot"][f,side,2]-target[2]+.003)*1000),
                               orientation_error_deg=float(np.degrees(delta)),support_fraction=area,
                               reasons="|".join(filter(None,(e["reasons"],*failed_geometry)))))
            strict+=int(ok)
            if dst==m.levels and ok:
                transfer|=1<<side
            accepted+=int(t["tops"][f,side,dst]>10.)
        edge=t["edges"][:last+1]
        swing=~t["ref_contact"][:last+1]
        gap=t["gap"][:last+1]
        row.update(strict_matched=strict,strict_complete=int(row["survived"] and transfer==3 and strict==row["planned"]
                           and edge[...,1].max(initial=0)<100 and not row["nonfoot_contacts"]),
                   both_transferred=int(transfer==3),target_contacts=accepted,wrong_tread=wrong,
                   landing_z_rmse_mm=float(np.sqrt(np.mean(np.square(z_err)))*1000) if z_err else "",
                   landing_tilt_deg=float(np.mean(angles)) if angles else "",
                   support_fraction=float(np.mean(areas)) if areas else "",
                   edge_events=int(np.count_nonzero(np.diff((edge[...,0]>0).astype(int),axis=0)==1)),
                   edge_peak_n=float(edge[...,1].max(initial=0)),
                   swing_negative=int((swing&(gap<-.001)).sum()),
                   swing_scrape=int((swing&(gap<-.001)&(t["force"][:last+1]>10)).sum()))
        if self.strict_diagnostics:
            names=("early_stop","timing","no_contact","position","clearance","load","unload",
                   "wrong_tread","height","tilt","support_area")
            row.update({f"strict_fail_{k}":failures.get(k,0) for k in names})
            self.window_candidates(i,t,row,wrong_frames)

    def window_candidates(self,*_):
        pass

    def contact_event(self,*_):
        pass

    def tread_rules(self,course):
        x0,_,_,_,_,width,_=course.ref.surface
        index=lambda x:int(np.clip(np.floor((x-x0)/width),0,course.levels))
        interval=lambda dst:(x0+dst*width if dst else -np.inf,
                             x0+(dst+1)*width if dst<course.levels else np.inf)
        return index,interval


def platform_fraction(poly,lo,hi):
    from scipy.spatial import ConvexHull

    ordered=poly[ConvexHull(poly).vertices]
    def area(x):
        return abs(np.dot(x[:,0],np.roll(x[:,1],1))-np.dot(x[:,1],np.roll(x[:,0],1)))/2
    whole=area(ordered)
    for bound,sign in ((lo,1),(hi,-1)):
        if not np.isfinite(bound):
            continue
        out=[]
        for a,b in zip(ordered,np.roll(ordered,-1,axis=0),strict=True):
            keep,other=sign*(a[0]-bound)>=0,sign*(b[0]-bound)>=0
            if keep:
                out.append(a)
            if keep!=other:
                out.append(a+(b-a)*(bound-a[0])/(b[0]-a[0]))
        if len(out)<3:
            return 0.
        ordered=np.asarray(out)
    return float(np.clip(area(ordered)/whole,0.,1.))


def evaluation_entries(ref,full):
    return [(i,e) for i,e in enumerate(ref.entries) if e.name and (full or e.name.startswith(("D0","D1","D2")))]


def evaluate(c,iteration,*,full=True,independent=False,capture_type=Evaluation,after_batch=None):
    from supermimic.integration.m451_perturb import apply_perturbation
    from supermimic.integration.m4_evaluation import read_only_pose
    from .m73_assessment import _cycle_batch

    entries=evaluation_entries(c.ref,full)
    frozen_lanes={i:lane for lane,(i,_) in enumerate(evaluation_entries(c.ref,True))} if independent else None
    records=[]
    old=c.sim.perturb_probability
    c.sim.perturb_probability=0.
    try:
        for start in range(0,len(entries),c.sim.N):
            batch=entries[start:start+c.sim.N]
            lanes=[frozen_lanes[i] for i,_ in batch] if independent else None
            capture=capture_type(c,batch,c.expected_geometry,lanes)
            if independent:
                print(f"J{iteration} 评估试次 {start+1}–{start+len(batch)}/{len(entries)}",flush=True)
            records.extend(_cycle_batch(c,iteration,batch,apply_perturbation,read_only_pose,capture=capture))
            if after_batch is not None:
                after_batch(capture)
    finally:
        c.sim.perturb_probability=old
        if not independent:
            c.reset(c.ref.generator.envs)
    return records
