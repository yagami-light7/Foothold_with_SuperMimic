"""固定世界模型验证集与课程推进评估。"""

import numpy as np
import torch

from supermimic.integration.m60_task import OnlineTicket
from supermimic.integration.m60_training import save_checkpoint
from supermimic.mdp import normalize_xi, unflatten_state
from supermimic.rotations import mat_to_quat

from .m313_training import checked_physics
from .m72_bridge import _joint_report
from .m73_domain import GROUPS
from .m73_runtime import Entry


def evaluation_entries(flat):
    for seed, perturb in ((64091,False),(64093,True)):
        for i, command in enumerate(flat):
            for seconds in (0,30):
                yield Entry(0,command,seconds,False,f"D0_{i}_{seconds}",seed,perturb)
            if i<5:
                yield Entry(0,command,24,True,f"D0_dynamic_{i}",seed,perturb)
        for tid in (1,2,3,6,7,8):
            yield Entry(tid,(.16,1.,0.),0,False,f"D1_{tid}",seed,perturb)
        for tid in (5,10):
            yield Entry(tid,(.16,1.,0.),30,False,f"D2_{tid}",seed,perturb)
        for tid in (4,9,11,16,13,18):
            yield Entry(tid,(.12,.85,0.),12,False,f"D3_{tid}",seed,perturb)
        for tid in (3,8,5,10):
            yield Entry(tid,(.16,1.,0.),30,True,f"D4_{tid}",seed,perturb)


@torch.no_grad()
def freeze_wm(c, path, *, groups=None):
    """固定独立种子的真实时间窗，包含原动作、采集时地形及三维奖励结点。"""
    r, ref = c.replay,c.ref
    device = r.data["f"].device
    ages = torch.arange(r.size-15,device=device)[:,None]+torch.arange(16,device=device)
    rows = r._row(ages)
    step = r.data["ep_step"][rows]
    continuity = ((step[:,1:]==step[:,:-1]+1) & (~r.data["done"][rows[:,:-1]])).all(1)
    episode = r.data["episode"][rows]
    same = (episode==episode[:,:1]).all(1)
    good = continuity & same & (step[:,0]>=0)
    first = rows[:,0]
    group = ref.terrain_groups[r.data["terrain"][first]]
    indices = []
    masks=[(GROUPS[side],group==side) for side in range(3)] if groups is None else groups(group,good,rows)
    names=[]
    for index,(name,mask) in enumerate(masks):
        options = (good & mask).nonzero()
        if len(options)<6:
            raise RuntimeError(f"固定 WM 集缺少 {name} 的真实 16 步连续轨迹")
        n=32 if groups is None else min(len(options),32)
        names.extend([index]*n)
        indices.append(options[torch.linspace(0,len(options)-1,n,device=device).round().long()])
    t,e = torch.cat(indices).mT
    time = rows[t]
    ticket = c.snapshots.load(time[:,0],e)
    indices = ticket.first[:,None]+torch.arange(17,device=device)
    record = ticket.reader(ticket,indices,ticket.offsets(indices)).clone()
    data = {k:r.data[k][time,e[:,None]].cpu() for k in
            ("s","s1","a","a_prev","a_prev2","a_exec","pd_target","xi","r","term","f","terrain","episode")}
    data.update(record=record.cpu(),versions=ticket.versions[:,:17].cpu(),seed=74)
    if groups is not None:
        data.update(panel=torch.tensor(names),panel_names=[name for name,_ in masks])
    save_checkpoint(path,data)


@torch.no_grad()
def wm_panel(c, data, iteration, *, extended=False):
    wm, ref = c.learner.wm,c.ref
    p = {k:x.to(c.sim.device) for k,x in data.items() if isinstance(x,torch.Tensor)}
    td = p["terrain"][:,0]
    group = ref.terrain_groups[td]
    state = unflatten_state(p["s"][:,0])
    f = p["f"][:,0]
    ids = torch.arange(len(f),device=f.device)
    truth = torch.ones_like(f,dtype=torch.bool)
    ticket = OnlineTicket(ids,f,p["episode"][:,0],ids,truth,f+16,p["versions"],
                          lambda _t,_f,ofs:p["record"][ids[:,None],ofs],truth)
    rows = []
    with ref.terrain.bind(td):
        for step in range(16):
            state = wm.step(state,p["a_exec"][:,step],normalize_xi(p["xi"][:,step]))
            if step+1 not in (1,4,8,16):
                continue
            real = unflatten_state(p["s1"][:,step])
            x = wm.state_error(state,real)
            true_sole, true_r, *_ = ref.terrain.foot_state(real)
            predict_sole,predict_r,*_ = ref.terrain.foot_state(state)
            gap = ref.terrain.clearance(predict_sole,predict_r)-ref.terrain.clearance(true_sole,true_r)
            clock = f+step+1
            reward = ref.task.reward(state,clock,p["a"][:,step],p["a_prev"][:,step],command=ticket,ep_step=clock,
                                     a_prev2=p["a_prev2"][:,step],pd_target=p["pd_target"][:,step])
            if "r" in p:
                true_reward=p["r"][:,step]
            else:
                # 独立闭环窗口保留真实状态和动作，按历史参考重算同一奖励。
                true_reward=ref.task.reward(real,clock,p["a"][:,step],p["a_prev"][:,step],command=ticket,ep_step=clock,
                                            a_prev2=p["a_prev2"][:,step],pd_target=p["pd_target"][:,step])
            fields = dict(root_position=x[:,:3],root_rotation=x[:,3:6],joint_position=x[:,12:33],
                          joint_velocity=x[:,33:],foot_position=predict_sole-true_sole,clearance=gap,
                          reward=reward-true_reward,
                          termination=ref.task.termination(state,clock).float()-p["term"][:,step].float())
            landing = None
            if extended:
                chord = (predict_r-true_r).square().sum((-1,-2)).sqrt() / (2. * np.sqrt(2.))
                fields["foot_orientation_deg"] = torch.rad2deg(2. * chord.clamp(0, 1).asin())
                event = ticket.sample(clock[:,None],("landing_window","contact"))
                landing = event["contact"][:,0] & (event["landing_window"][:,0] > 0)
            categories = list(enumerate(ref.groups))
            if "panel" in p:
                categories=list(enumerate(data["panel_names"]))
                group=p["panel"]
            if "dynamic" in p:
                categories.append((len(GROUPS),"dynamic"))
                group = torch.where(p["dynamic"],len(GROUPS),group)
            for side, label in categories:
                mask = group==side
                if not bool(mask.any()):
                    continue
                row = dict(iteration=iteration,terrain=label,horizon=step+1,windows=int(mask.sum()),
                    **{f"{k}_rmse":float(v[mask].square().mean().sqrt()) for k,v in fields.items()})
                if extended:
                    selected = mask[:,None] & landing
                    row["touchdown_clearance_samples"] = int(selected.sum())
                    if row["touchdown_clearance_samples"]:
                        row["touchdown_clearance_rmse"] = float(gap[selected].square().mean().sqrt())
                rows.append(row)
    return rows


@torch.no_grad()
def cycle(c, iteration, *, full, subset=None):
    from supermimic.integration.m451_perturb import apply_perturbation
    from supermimic.integration.m4_evaluation import read_only_pose

    ref,sim = c.ref,c.sim
    selected = [(i,e) for i,e in enumerate(ref.entries) if e.name and (full or e.name[:2] in ("D0","D1") and not e.seconds)]
    if subset is not None:
        selected = [(i,e) for i,e in selected if e.name in subset and not e.perturb]
    rows = []
    was = sim.perturb_probability
    sim.perturb_probability = 0.
    try:
        for offset in range(0,len(selected),sim.N):
            rows.extend(_cycle_batch(c,iteration,selected[offset:offset+sim.N],
                                     apply_perturbation,read_only_pose))
    finally:
        sim.perturb_probability = was
        c.reset(ref.generator.envs)
    return rows


@torch.no_grad()
def _cycle_batch(c, iteration, entries, perturbation, read_only_pose, *, capture=None):
    from supermimic.integration.m4_evaluation import CONTACT_FORCE_N, TOUCHDOWN_WINDOW_S

    ref,sim,task = c.ref,c.sim,c.task
    eval_action = getattr(c,"eval_action",None)
    g = ref.generator
    n = len(entries)
    ids = g.envs[:n]
    pad = [entries[0]]*(sim.N-n)
    examples = entries+pad
    clip = g.fk.index([i for i,_ in examples])
    tid = ref.entry_terrain[clip]
    initial = ref.reset(g.envs,clip)
    sim.place(g.envs,tid,initial)
    perturbation(sim,[e.seed for _,e in examples],"combined",1.)
    nominal = g.fk.index([i for i,(_,e) in enumerate(examples) if not e.perturb])
    sim.place(nominal,tid[nominal],tuple(x[nominal] for x in initial))
    sim.refresh_startup_pose()
    if capture is not None:
        capture.initial(sim.state())
    initial_f = ref.lengths[clip]
    ends = int(initial_f[:n].max())
    alive = g.envs<n
    failed = g.envs.new_zeros(sim.N)
    broken = torch.zeros_like(alive)
    stages = {0:"",1:"fall_height_or_tilt",2:"physics_guard",3:"nonfoot_terrain",4:"reference"}
    sensors = sim.ground_contacts() if capture is None or not hasattr(capture,"sensors") else capture.sensors(sim)
    integrate = getattr(capture,"integrate",checked_physics)
    history = None
    traces = {}
    geom = ref.terrain.geom
    feet = torch.zeros_like(geom.kind,dtype=torch.bool)
    feet[geom.feet] = True
    for k in range(ends+1):
        ready = g.ensure_future()
        if not bool(ready.all()):
            gone = g.envs[~ready]
            failed[gone] = torch.where(failed[gone]==0,4,failed[gone])
            broken[gone] = True
            alive[gone] = False
            cached = ref.reset(gone,clip[gone])
            sim.place(gone,tid[gone],cached)
            if not bool(g.ensure_future().all()):
                raise FloatingPointError("周期评估复位后未恢复参考窗")
        f = g.ring.head.clone()
        state = sim.state()
        ticket = ref.provider.issue(f)
        with ref.terrain.bind(tid):
            sole,R,_,_ = ref.terrain.foot_state(state)
            gap = ref.terrain.clearance(sole,R)
            body_state = ref.terrain.fk.forward(state[0].double(),mat_to_quat(state[1]).double(),state[4].double())
            p,axes = geom.geom_pose(body_state)
            body = geom._ground(p,axes,geom.size,geom.kind,tid)[:,~feet].amin(-1)
            count,force,other = sensors.read(ids)
            normal = ref.terrain.sample(sole[...,:2]).normal
            load = (torch.as_tensor(force,device=sole.device)*normal).sum(-1)
            fall = task.termination(state,f)
        if k:
            failed = torch.where(alive & (failed==0) & fall,1,failed)
            failed = torch.where(alive & (failed==0) & (body<-.001),3,failed)
        reference = ticket.sample(f[:,None],("root_p","root_R","foot_p","contact","landing_goal"))
        ref_pos = dict(ref_root=reference["root_p"][:,0],ref_rot=mat_to_quat(reference["root_R"][:,0]),
                       ref_foot=reference["foot_p"][:,0],ref_contact=reference["contact"][:,0],
                       ref_landing=reference["landing_goal"][:,0])
        batch = dict(p=state[0],R=state[1],q=state[4],foot=sole,gap=gap,force=load,body_gap=body,
                     contact_count=torch.as_tensor(count),nonfoot_contact=torch.as_tensor(other),
                     failure=failed,cmd=sim.a_prev,**ref_pos)
        if capture is not None:
            batch.update(qd=state[5],active=g.ring.frames.read(g.envs,f).active_command,
                         ref_q=g.ring.frames.read(g.envs,f).joint_position)
            if hasattr(capture,"contact"):
                capture.contact(batch,sensors,sole,R,ticket,f)
            capture.frame(k,f,state,ticket,failed)
            capture.trace(traces,batch,n)
        else:
            for key,val in batch.items():
                traces.setdefault(key,[]).append(val[:n].cpu().numpy().copy())
        alive &= (failed==0) & (initial_f>k)
        if k==ends:
            break
        # 物理提前终止后仍推进正常 Reference，直接数出完整计划的落脚数。
        reference_active = (g.envs<n) & (initial_f>k) & (~broken)
        if not bool(alive.any()):
            ref.advance(reference_active)
            continue
        obs = task.goals.obs(task,state,sim.a_prev,sim.xi,f,ticket)
        history = obs[:,None].expand(-1,c.pars.hist,-1) if history is None else torch.cat((history[:,1:],obs[:,None]),1)
        goal = task.goals.goal(state,f,f,ticket)
        action = c.learner.pi(history,goal) if eval_action is None else eval_action(state,tid,history,goal)
        action = torch.where(alive[:,None],action,0.)
        pd = sim.pd_target(action)
        if capture is not None:
            capture.control(k,action,pd,alive)
        with read_only_pose(sim.robot):
            _,good = integrate(sim,state,pd,isolate_recoverable=True)
        if good is not None:
            failed = torch.where(alive & ~good,2,failed)
        if capture is not None and sim.a_prev2 is not None:
            sim.a_prev2.copy_(sim.a_prev)
        sim.ep_step,sim.f,sim.a_prev = f+alive,f+alive,action
        ref.advance(reference_active)
        # 已终止行复位到安全站姿，避免打断同批其它试次的物理求解。
        stopped = g.envs[~alive | (failed!=0)]
        sim.place(stopped,tid[stopped],tuple(x[stopped] for x in initial))
    rows = []
    traces=(capture.finish(traces) if capture is not None else
            {key:np.asarray(values) for key,values in traces.items()})
    for i,(_,case) in enumerate(entries):
        t = {k:v[:int(initial_f[i])+1,i] for k,v in traces.items()}
        flags = t["failure"].tolist()
        first = next((j for j,value in enumerate(flags) if value),len(flags)-1)
        # 仅 Reference 端完整计划作为分母。
        ref_frame = dict(root_position=t["ref_root"],root_quaternion=t["ref_rot"],sole_position=t["ref_foot"],
                         contact=t["ref_contact"],target_position=t["ref_landing"])
        t.update(failure=[stages[x] for x in flags],ref=ref_frame)
        report = _joint_report(t,case.name,case.perturb)
        survived = first==int(initial_f[i]) and not flags[first]
        n_plan = report["planned"]
        timing = []
        for side in range(2):
            target = np.flatnonzero(np.diff(t["ref_contact"][:,side].astype(int))==1)+1
            actual = np.flatnonzero(np.diff((t["force"][:first+1,side]>CONTACT_FORCE_N).astype(int))==1)+1
            for node in target:
                if len(actual) and np.min(abs(actual-node))*.02<=TOUCHDOWN_WINDOW_S:
                    timing.append(np.min(abs(actual-node))*.02)
        rows.append(report | dict(iteration=iteration, suite=case.name[:2],terrain=ref.groups[ref.terrain_groups[tid[i]]],
                           survived=int(survived), complete=int(survived and n_plan>0 and report["matched"]>=n_plan),
                           planned=n_plan, seed=case.seed,
                           action_rate=float(np.sqrt(np.square(np.diff(t["cmd"][:first+1],axis=0)).mean())) if first else 0.,
                           touchdown_timing_s=float(np.sqrt(np.square(timing).mean())) if timing else ""))
        if capture is not None:
            capture.trial(i,t,rows[-1])
    return rows


def score(rows):
    if not rows:
        return (0.,0.,float("-inf"),float("-inf"))
    return (sum(x["survived"] for x in rows)/len(rows),
            sum(x["matched"] for x in rows)/max(1,sum(x["planned"] for x in rows)),
            -float(np.mean([x["foot_rmse_m"] for x in rows])),
            -float(np.mean([x["root_tilt_deg"] for x in rows])))
