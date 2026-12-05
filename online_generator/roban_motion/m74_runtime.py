"""台阶几何、外部足步和 M7.3 采集契约的接入。"""
import numpy as np
import torch

from .foothold import Footstep
from .m311_kinematics import qyaw
from .m313_reference import SharedSnapshotPool, WIDTH
from .m72_bridge import terrain_solids, surface_normal
from .m72_online import RefinedTerrainGenerator
from .m73_domain import TERRAINS, plan, origins, scene_config, audit_geometry
from .m73_runtime import Collection, Runtime, TerrainBatch, Entry
from .m74_domain import courses


GROUPS=("flat","up","down","left","right","step_up","step_down","stairs_up","stairs_down")
VERSION=2


class StairTerrain(TerrainBatch):
    def __init__(self,g,task):
        super().__init__(g,task)
        self.corners=g.foothold.local.float()

    def stair_rows(self,count,device):
        return self.terrain.parameters[self.terrain_ids((count,),device),5]>0

    def foot_patch(self,sole,rotation,target):
        vertices=sole[:,:,None]+(rotation[:,:,None]@self.corners[None,...,None]).squeeze(-1)
        z=self.sample(vertices[...,:2])
        target_z=self.sample(target[...,:2]).height
        return z, (z.valid & ((z.height-target_z[...,None]).abs()<1e-5)).float().mean(-1)

    def foot_terms(self,raw,contact,fp,fR,ref,task):
        from supermimic.roban_task import long_tail_position
        rows=self.stair_rows(len(fp),fp.device)[:,None]
        landing=ref["landing_goal"][:,0]
        anchor=ref["stance_p"][:,0]
        patch,_=self.foot_patch(fp,fR,anchor)
        supported=(patch.height.amax(-1)-patch.height.amin(-1)<1e-5) & patch.valid.all(-1)
        same=self.foot_patch(fp,fR,landing)[1]
        # 立面几何距离仍用于净空，但只有落在一个合法踏面的足底才作为支撑。
        allowed=contact*torch.where(rows,supported,True).to(contact)
        planned=ref["contact"][:,0]
        valid=ref["contact_valid"][:,0]
        raw["contact_schedule"]=(valid*(1-(allowed-planned.float()).square())).mean(-1)
        target=ref["foot_p"][:,0]
        clear=self.clearance(fp,fR)
        reference_height=self.clearance(target,ref["foot_R"][:,0])
        c=task.cfg
        gate=long_tail_position((clear-reference_height).square(),c.swing_clearance_std)
        mix=ref["landing_mix"][:,0]
        land_xy=long_tail_position((fp[...,:2]-landing[...,:2]).square().sum(-1),c.swing_position_std)
        land_3d=long_tail_position((fp-landing).square().sum(-1),c.swing_position_std)
        old=land_xy*torch.lerp(gate,contact,mix)
        new=land_3d*torch.lerp(gate,allowed*same,mix)
        raw["touchdown"]+=(ref["landing_window"][:,0]*torch.where(rows,new-old,0.)).mean(-1)
        return raw,allowed

    def collision_delta(self,centers,radius):
        # 保留原碰撞球、权重和作用体，只在台阶行用踏面实体和竖直立面的球形距离。
        ids=self.terrain_ids((len(centers),),centers.device)
        step=self.stair_rows(len(centers),centers.device)[:,None]
        x0,_,z0,_,_,run,rise=self.terrain.parameters[ids].to(centers).unbind(-1)
        x,y,z=centers.unbind(-1)
        width=torch.where(run>0,run,1.)[:,None]
        col=((x-radius-x0[:,None])/width).floor()[...,None]+torch.arange(self.geom.columns,device=x.device)
        level=self.terrain.column(col,ids[:,None,None])
        left=x0[:,None,None]+col*width[...,None]
        top=z0[:,None,None]+level*rise[:,None,None]
        dx=torch.maximum(left-x[...,None],x[...,None]-left-width[...,None])
        dz=z[...,None]-top
        outside=torch.sqrt(dx.clamp_min(0).square()+dz.clamp_min(0).square()+1e-14)
        signed=outside+torch.maximum(dx,dz).clamp_max(0.)
        new=torch.relu(radius-signed.amin(-1))
        old=torch.relu(self.sample(centers[...,:2]).height.to(z)+radius-z)
        return torch.where(step,(old/.05).square()-(new/.05).square(),0.).mean(-1)


def catalogue(generator_csv, slope_entries):
    import csv

    with generator_csv.open() as f:
        accepted={r["case"] for r in csv.DictReader(f) if r["passed"]=="1"}
    accepted_courses=[c for c in courses() if c.ref.name in accepted]
    # 左右先跨共用同一实体地形，足步脚别保留在 Episode 票据里。
    terrain=[plan("",i,(.16,1.,0.),245) for i in range(len(TERRAINS))]
    shapes={}
    group=[GROUPS.index(t[0]) for t in TERRAINS]
    entries=list(slope_entries)
    meta=[None]*len(entries)
    for course in accepted_courses:
        c=course.ref
        key=(c.surface,c.levels)
        if key not in shapes:
            shapes[key]=len(terrain)
            terrain.append(c)
            group.append((5 if course.levels==1 else 7)+int(course.sign<0))
        entries.append(Entry(shapes[key],(0.,0.,0.)))
        meta.append(course)
    return terrain,group,entries,meta


class StairRuntime(Runtime):
    terrain_version=VERSION
    groups=GROUPS
    terrain_batch_type=StairTerrain

    def __init__(self,cpu,motion,original,count,entries,device,terrain,groups,meta,*,
                 generator_type=RefinedTerrainGenerator,terrain_bank=None):
        from supermimic.integration.m64_domain import ExpandedAPI

        class Generator(ExpandedAPI,generator_type):
            """扩展平地许可使用原 M6.4 API，台阶只接受冻结外部计划。"""

        super().__init__(cpu,motion,original,count,entries,device,generator_type=Generator,terrain_cases=terrain,
                         terrain_group_ids=groups,terrain_bank=terrain_bank)
        self.courses=meta
        self.surfaces=terrain
        g=self.generator
        width=max(len(c.ref.aims) for c in meta if c is not None)
        data=g.fk.tensor([list(m.ref.aims if m else ())+[(0,)*6]*(width-(len(m.ref.aims) if m else 0))
                          for m in meta])
        side,x,y,heading,lift,touch=data.unbind(-1)
        self.external=touch>0
        p=Footstep(side.long(),torch.stack((x,y,torch.zeros_like(x)),-1),qyaw(heading),lift.long(),touch.long())
        result=g.foothold.adapt(p,self.entry_terrain[:,None])
        if not bool(((result.issue==0)|~self.external).all()):
            raise ValueError("冻结目录的外部落点未经整足底检查")
        self.plan=result.step
        self.due=torch.where(self.external,(touch.long()-g.future).clamp_min(0),-1000)
        stage=self.external.any(-1)
        self.lengths[stage]=g.fk.index([m.ref.end for m in meta if m is not None])
        self.stop_tick[stage]=-1000

    def submit(self,ids):
        g=self.generator
        clip=self.provider.clips[ids]
        due=self.due[clip]==g.ring.head[ids,None]
        active=due.any(-1)
        if not bool(active.any()):
            return
        env=ids[active]; clips=clip[active]; flags=due[active]
        order=(~flags).long().argsort(dim=-1,stable=True)
        row=clips[:,None]
        token=g.footstep_token(env)
        ans=g.submit_footsteps(env,Footstep(*(x[row,order] for x in self.plan)),flags.gather(1,order),
                             episode=token.episode,version=token.version)
        if bool((~ans.accepted).any()):
            # 生成器拒绝保留无效状态；采集端会屏蔽转移并复位。
            invalid=env[~ans.accepted]
            from .m71_foot import TerrainFailure
            g.motion_failure[invalid]=int(TerrainFailure.FOOTHOLD)
            g.failure_tick[invalid]=g.ring.head[invalid]
            g.failure_version[invalid]=g.ring.revision[invalid]
            g.failure_detail[invalid]=ans.issue[~ans.accepted]

    def reset(self,ids,clip):
        initial=super().reset(ids,clip)
        self.submit(ids)
        return initial

    def resume_catalogue(self):
        return (tuple((c.surface,c.levels) for c in self.surfaces),
                tuple((e.terrain,e.command,e.seconds,e.dynamic,e.name,e.seed,e.perturb,
                       m.ref.aims if m else ()) for e,m in zip(self.entries,self.courses,strict=True)))

    def commands_now(self,running):
        super().commands_now(running)
        self.submit(self.generator.envs[running])


def stair_scene(count,robot,terrain):
    from isaaclab.assets import AssetBaseCfg
    import isaaclab.sim as sim

    scene=scene_config(count)
    points=origins("cpu").tolist()
    expected={}
    for tid,case in enumerate(terrain[len(TERRAINS):],len(TERRAINS)):
        i=tid-len(TERRAINS)
        origin=np.array([14.*(i%4),64.+5.*(i//4),0.])
        points.append(origin.tolist())
        for level,(_,top,q,half) in enumerate(terrain_solids(robot,case)):
            label=f"m74_{tid}_{level}"
            p=origin+top-surface_normal(q)*half[2]
            asset=AssetBaseCfg(prim_path=f"/World/{label}",
                 spawn=sim.CuboidCfg(size=tuple(2*half),collision_props=sim.CollisionPropertiesCfg()),
                 init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(p),rot=tuple(q[[1,2,3,0]])))
            setattr(scene,label,asset)
            expected[label]=(tid,level,p,half,top)
    return scene,torch.tensor(points),expected


def audit_stairs(sim,expected,runtime):
    from warp import to_torch

    model=sim.physics.get_model()
    shape=to_torch(model.shape_transform).cpu().numpy()
    size=to_torch(model.shape_scale).cpu().numpy()
    result=audit_geometry(sim)
    for name,(tid,_,p,half,top) in expected.items():
        indices=[i for i,s in enumerate(model.shape_label) if f"/{name}/" in s]
        if len(indices)!=1:
            raise RuntimeError(f"Newton 缺少踏面 {name}")
        i=indices[0]
        error=max(abs(shape[i,:3]-p).max(),abs(size[i]-half).max(),abs(shape[i,3:6]).max())
        hold=runtime.generator.foothold.terrain
        query=hold.query(runtime.generator.fk.tensor(top[None,:2]),runtime.generator.fk.index([tid]))
        error=max(error,abs(float(query.height[0])-top[2]))
        result=max(result,error)
    if result>2e-5:
        raise RuntimeError(f"台阶地形顶面或阶沿不一致：{result}")
    return result


class StairCollection(Collection):
    @staticmethod
    def snapshot_type(provider,steps):
        return SharedSnapshotPool(provider,steps,width=WIDTH+6)

    def _fault(self,ticket,failed,cause,before,after,*,action=None,pd=None):
        if self.fault is None or self.fault.is_file():
            return
        from supermimic.integration.m60_training import save_checkpoint
        from supermimic.mdp import flatten_state

        g=self.ref.generator
        ids=failed
        times=ticket.first[:,None]+torch.arange(67,device=g.envs.device)
        kept=torch.minimum(times,ticket.limit[:,None])
        # 参考推进本身若失败，现场版本可能已变化；使用 Replay 已冻结的 67 个结点。
        row=self.replay.ptr
        historical=cause=="reference"
        if historical:
            all_ids=g.envs
            ticket=self.snapshots.load(torch.full_like(all_ids,row),all_ids)
            kept=torch.minimum(times,ticket.limit[:,None])
        window=ticket.reader(ticket,kept,ticket.offsets(kept))
        solver=self.sim
        geom=self.ref.terrain.terrain
        data=dict(reason=cause,env=ids.cpu(),control=self.steps,episode=ticket.episode[ids].cpu(),
                  terrain=g.terrain_ids[ids].cpu(),spec=geom.parameters[g.terrain_ids[ids]].cpu(),
                  levels=geom.levels[g.terrain_ids[ids]].cpu(),versions=ticket.versions[ids].cpu(),
                  tick=ticket.first[ids].cpu(),reference=window[ids].cpu(),
                  before=flatten_state(before)[ids].cpu(),after=flatten_state(after)[ids].cpu(),
                  action=None if action is None else action[ids].cpu(),pd=None if pd is None else pd[ids].cpu(),
                  reference_failure=g.motion_failure[ids].cpu(),overflow=solver._solver_overflow[ids].cpu(),
                  last_substep_constraints=solver._solver_nefc[ids].cpu())
        save_checkpoint(self.fault,data)
