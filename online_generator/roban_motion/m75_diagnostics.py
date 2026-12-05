"""真实 Replay、预测地图和足部同步验收。"""

import numpy as np
import torch

from supermimic.integration.m60_training import reference_end_tick
from supermimic.mdp import unflatten_state
from supermimic.rotations import yaw_mat

from .m7_3 import replay_row
from .m73_assessment import _cycle_batch, wm_panel
from .m73_final_metrics import Capture
from .m74_evaluation import Evaluation


@torch.no_grad()
def audit_history(c, row):
    r,ref = c.replay,c.ref
    ids = ref.generator.envs
    original = replay_row(c,row,ids)
    pose = unflatten_state(r.data["s"][row])
    terrain = r.data["terrain"][row]
    version = r.data["terrain_version"][row]
    assert bool((version==ref.terrain_version).all())
    heightmap = ref.heightmap(*pose[:2],terrain)
    return (*original,version.clone(),heightmap.clone())


@torch.no_grad()
def audit_imagination(c):
    learner = c.learner
    start,history,ticket = learner.sample(c.replay,c.snapshots)
    end = reference_end_tick(c.ref.provider,ticket.clip)
    learner.audit_maps = []
    try:
        learner.simulation(start,history,ticket,end)
        frames = learner.audit_maps
    finally:
        learner.audit_maps = None
    assert len(frames)==16
    torch.testing.assert_close(frames[0][0],unflatten_state(start["s"])[0],atol=0.,rtol=0.)
    changes = 0
    peak = 0.
    h = c.ref.heightmap
    for p,R,got,ids in frames:
        torch.testing.assert_close(ids,start["terrain"],atol=0.,rtol=0.)
        heading = yaw_mat(R).to(h.grid)
        xy = torch.einsum("bij,xyj->bxyi",heading[:,:2,:2],h.grid)+p[:,None,None,:2]
        truth = h.terrain.query(xy,ids[:,None,None])
        expected = ((truth.height-p[:,2,None,None]+h.nominal_z)/h.clip).clamp(-1,1)
        expected = torch.where(truth.valid,expected,0.).to(got)
        torch.testing.assert_close(got[:,0],expected,rtol=0.,atol=2e-6)
        assert (got[:,1].bool()==truth.valid).all()
        delta = float((got-frames[0][2]).abs().max())
        changes += delta>1e-6
        peak = max(peak,delta)
    assert changes>0
    return dict(imagined_maps=len(frames),changed_maps=changes,map_change_max=peak)


class WindowCapture(Evaluation):
    strict_diagnostics=True
    labels=("current_edge","current_switch","current_wrong_tread","current_scrape","current_pre_fall")
    probe_suites=("D2",)

    def __init__(self,c,entries,expected,command_lanes=None):
        super().__init__(c,entries,expected,command_lanes)
        self.frames,self.controls,self.windows={},{},[]
        probes=[i for i,(_,e) in enumerate(entries) if e.name.startswith(self.probe_suites)]
        self.probe=torch.tensor(probes,device=c.sim.device,dtype=torch.long)
        self.indices={env:j for j,env in enumerate(probes)}
        self.end=max((int(c.ref.lengths[entries[i][0]]) for i in probes), default=-1)

    def take(self,k):
        return k<=self.end

    frame=Capture.frame
    control=Capture.control

    @classmethod
    def dataset(cls,windows):
        return {k:torch.stack([w[k] for w in windows]) for k in windows[0]} | {"panel_names":list(cls.labels)}

    def window_candidates(self,i,t,row,wrong_frames):
        if i not in self.indices:
            return
        clip,_=self.entries[i]
        course=self.c.ref.courses[clip]
        last=int(row["steps"])
        edge=course.ref.surface[0]+course.ref.surface[5]
        nearby=np.flatnonzero((np.abs(t["foot"][:last+1,:,0]-edge)<.05).any(1))
        switch=np.flatnonzero(np.diff(t["ref_contact"][:last+1].astype(int),axis=0).any(1))+1
        scrape=np.flatnonzero(((~t["ref_contact"][:last+1]) & (t["gap"][:last+1]<-.001)
                               & (t["force"][:last+1]>10)).any(1))
        fall=[last] if row["termination"]=="fall_height_or_tilt" else []
        for tag,candidates in enumerate((nearby,switch,wrong_frames,scrape,fall)):
            if len(candidates):
                self.add_window(i,tag,int(candidates[len(candidates)//2]),last)

    def add_window(self,i,tag,frame,last):
        if last<16:
            return
        j=self.indices[i]
        start=min(max(0,frame-8),last-16)
        a=[self.frames.get(k) for k in range(start,start+17)]
        u=[self.controls.get(k) for k in range(start,start+16)]
        if any(x is None for x in (*a,*u)) or not all(bool(x["alive"][j]) for x in u):
            return
        if not all(x["episode"][j]==a[0]["episode"][j] and x["f"][j]==a[0]["f"][j]+k
                   for k,x in enumerate(a)):
            return
        stack=lambda data,key:torch.stack([x[key][j] for x in data])
        item={k:stack(u,k) for k in ("a","a_prev","a_prev2","pd_target","a_exec","xi")}
        item.update(s=stack(a[:-1],"s"),s1=stack(a[1:],"s"),record=stack(a,"record"),
                    versions=stack(a,"version"),term=stack(a[1:],"term"),f=stack(a[:-1],"f"),
                    episode=stack(a[:-1],"episode"),terrain=torch.full((16,),self.entries[i][1].terrain),panel=torch.tensor(tag))
        self.windows.append(item)


@torch.no_grad()
def draw_heightmap(c,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from supermimic.integration.m4_evaluation import read_only_pose
    from supermimic.integration.m451_perturb import apply_perturbation

    ref,sim = c.ref,c.sim
    entries = [(i,e) for i,e in enumerate(ref.entries) if e.name in (
        "D2_step_up_02_1_L","D2_step_down_02_1_L") and not e.perturb]
    assert len(entries)==2
    h = ref.heightmap
    slots = (0,106,148)
    fig,axes = plt.subplots(2,len(slots),figsize=(11,6),layout="constrained",sharex=True,sharey=True)
    row_ids = ref.generator.envs[:2]
    clips = ref.generator.fk.index([i for i,_ in entries])
    tid = ref.entry_terrain[clips]

    class MapFrames(WindowCapture):
        def frame(self,k,f,state,ticket,failed):
            super().frame(k,f,state,ticket,failed)
            if k not in slots:
                return
            p,R = state[:2]
            matrix = yaw_mat(R)[row_ids,:2,:2]
            sole = ref.terrain.foot_state(state)[0][row_ids]
            feet = (sole[...,:2]-p[row_ids,None,:2]) @ matrix
            maps = h(p[row_ids],R[row_ids],tid)
            for j,ax in enumerate(axes[:,slots.index(k)]):
                grid = h.grid.cpu().numpy()
                height = maps[j,0].cpu().numpy()*h.clip*1000
                mesh = ax.pcolormesh(grid[:,:,1],grid[:,:,0],height,cmap="RdBu_r",vmin=-100,vmax=100,shading="nearest")
                param = h.terrain.parameters[tid[j]]
                edge_x = param[0]+param[5]
                world_x = (h.grid @ matrix[j].to(h.grid).mT)[...,0]+p[j,0]
                if float(world_x.min())<float(edge_x)<float(world_x.max()):
                    ax.contour(grid[:,:,1],grid[:,:,0],(world_x-edge_x).cpu().numpy(),levels=[0],colors="#152637")
                for side,(color,marker) in enumerate((("#fabb45","L"),("#42d5df","R"))):
                    lateral,forward = feet[j,side].flip(0).cpu().numpy()
                    ax.scatter(lateral,forward,c=color,edgecolors="#152637",s=65,zorder=5)
                    ax.annotate(marker,(lateral,forward),xytext=(5,2),textcoords="offset points",fontweight="bold")
                ax.scatter(0,0,c="#172236",marker="+",s=70)
                ax.set_title(f"{'Up' if 'step_up' in entries[j][1].name else 'Down'} 2 cm · {k*.02:.2f} s")
                ax.set_aspect("equal")
            self.mesh=mesh

    capture=MapFrames(c,entries,c.expected_geometry)
    c.eval_action=lambda state,ids,history,goal:c.learner.pi(history,goal,h(*state[:2],ids))
    try:
        _cycle_batch(c,0,entries,apply_perturbation,read_only_pose,capture=capture)
    finally:
        del c.eval_action
    fig.suptitle("Roban local height map · Newton ground truth and measured soles")
    fig.supxlabel("Root heading frame lateral coordinate (m)")
    fig.supylabel("Root heading frame forward coordinate (m)")
    fig.colorbar(capture.mesh,ax=axes,label="Height relative to Root datum (mm)")
    fig.savefig(path,dpi=155)
    plt.close(fig)
    assert len(capture.windows)>0
    panel=wm_panel(c,WindowCapture.dataset(capture.windows),0)
    assert {r["horizon"] for r in panel}=={1,4,8,16}
    assert all(np.isfinite(r["foot_position_rmse"]) and np.isfinite(r["reward_rmse"]) for r in panel)
    return len(capture.windows)
