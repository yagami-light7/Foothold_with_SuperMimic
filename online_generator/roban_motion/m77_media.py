"""连续楼梯逐级材质、计划足步及 Newton 闭环回放。"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from roban_newton_validation.media import VideoWriter

from .m37_video import BOLD, FONT, _Scene
from .m39_media import _check_video
from .m71_experiments import terrain_model
from .m71_media import _draw
from .m72_media import RenderStyle, _geom, _lit, _segment
from .m77_terrain import tread_intervals
from .robot import RobanModel


W,H,FPS=1920,1080,25
STYLE=RenderStyle()
COLORS=((.12,.70,.96),(.96,.47,.14))


def decoration(view,scenario,camera_x,sole=None,targets=None):
    surface,levels=scenario["surface"],scenario["levels"]
    rows=tread_intervals(surface,levels,scenario.get("profile",()))
    x0,y0,z0,dx,dy,run,rise=surface
    if run:
        for (a,b,z),(_,_,high) in zip(rows,rows[1:]):
            _segment(view,[b,-.8,max(z,high)+.001],[b,.8,max(z,high)+.001],.0016,STYLE.edge_color)
            _geom(view,mujoco.mjtGeom.mjGEOM_BOX,[.0004,.8,abs(high-z)/2],
                  [b+(.0005 if z>high else -.0005),0.,(z+high)/2],STYLE.riser_color)
    floor=lambda x,y: z0+(x-x0)*dx+(y-y0)*dy
    color=(.57,.68,.71,.5)
    for a,b,z in rows:
        a=max(a,camera_x-1.5)
        b=min(b,camera_x+1.6)
        if a>=b:
            continue
        elevation=(lambda x,y:z+.0005) if run else lambda x,y:floor(x,y)+.0005
        for y in np.arange(-.7,.71,.10):
            _segment(view,[a,y,elevation(a,y)],[b,y,elevation(b,y)],.0007,color)
        for x in np.arange(np.ceil(a*10)/10,b,.10):
            _segment(view,[x,-.7,elevation(x,-.7)],[x,.7,elevation(x,.7)],.0007,color)
    for feet,alpha,radius in ((sole,.95,.007),(targets,.55,.011)):
        if feet is None:
            continue
        for p,c in zip(feet,COLORS,strict=True):
            _geom(view,mujoco.mjtGeom.mjGEOM_SPHERE,[radius]*3,p+[0.,0.,.005],(*c,alpha))


def scenes(robot,scenario):
    params=(scenario["surface"],scenario["levels"],scenario.get("profile",()))
    for azimuth,size,side in ((124.,(1216,822),False),(90.,(600,456),True)):
        model=terrain_model(robot,*params)
        scene=_Scene(robot,azimuth,(0.,0.),size,model=model)
        _lit(scene,STYLE)
        scene.camera.distance=2.25 if side else 1.95
        scene.camera.elevation=-8 if side else -27.
        yield scene


def chapter(writer,robot,scenario,track,tag,status,*,slow=False):
    fonts=tuple(ImageFont.truetype(p,s) for p,s in ((BOLD,36),(BOLD,22),(FONT,19)))
    velocity=1 if slow else 2
    poses=track["pose"]
    main,side=scenes(robot,scenario)
    root=poses["root_position"]
    begin,end=0,len(root)
    if slow:
        tick=track.get("focus_tick")
        if tick is None:
            tick=int(np.argmax(track["edge"].max(1))) if "edge" in track else min(len(root)//2,len(root)-1)
        begin,end=max(0,tick-18),min(len(root),tick+20)
    displayed=root[begin:end]
    side.camera.lookat[:]=(displayed.min(0)+displayed.max(0))/2+[0.,0.,-.30]
    side.camera.distance=max(1.7,1.8*np.ptp(displayed[:,0])+.6)
    count=0
    try:
        for i in range(begin,end,velocity):
            image=Image.new("RGB",(W,H),"#131f2b")
            d=ImageDraw.Draw(image)
            d.text((29,18),scenario["case"].replace("_"," "),font=fonts[0],fill="#eaf3f6")
            d.text((31,63),f"{tag} | {'0.5x' if slow else '1x'} | {i*.02:.2f} s | {status}",font=fonts[1],fill="#d4e5ec")
            center=root[i]
            main.camera.lookat[:]=center+[.10,0.,-.23]
            deco=lambda v:decoration(v,scenario,center[0],track["sole"][i],track["targets"][i])
            image.paste(Image.fromarray(_draw(main,poses,i,(),shadows=True,decorate=deco,follow=False)),(30,115))
            image.paste(Image.fromarray(_draw(side,poses,i,(),shadows=True,decorate=deco,follow=False)),(1280,115))
            rows=tread_intervals(scenario["surface"],scenario["levels"],scenario.get("profile",()))
            levels=np.searchsorted([x[1] for x in rows[:-1]],track["targets"][i,:,0],side="right")
            contact=" ".join(k for k,on in zip("LR",track["contact"][i],strict=True) if on) or "none"
            fr=scenario.get("frequency",0.)
            d.text((1280,594),"Fixed side view",font=fonts[1],fill="#eaf3f6")
            d.text((1280,636),f"Cadence {fr:.2f} Hz | planned contact {contact}",font=fonts[2],fill="#d4e5ec")
            d.text((1280,667),f"Target tread IDs: L {levels[0]}  R {levels[1]}",font=fonts[2],fill="#d4e5ec")
            if len(rows)>1:
                for line,tid in enumerate(sorted(set(levels))):
                    rise=0. if tid==0 else rows[tid][2]-rows[tid-1][2]
                    depth=(rows[tid][1]-rows[tid][0])*100
                    if tid==0 or tid==len(rows)-1:
                        depth_text="open platform"
                    else:
                        depth_text=f"{depth:.1f} cm tread"
                    d.text((1280,704+line*30),f"Tread {tid}: {rise*100:+.1f} cm rise | {depth_text}",font=fonts[2],fill="#d4e5ec")
                if scenario.get("depths"):
                    heights=scenario["heights"]
                    depths=scenario["depths"]
                    d.text((1280,768),f"Course riser {100*min(heights):.1f}–{100*max(heights):.1f} cm | "
                           f"tread {100*min(depths):.1f}–{100*max(depths):.1f} cm",font=fonts[2],fill="#d4e5ec")
            if "level" in track:
                d.text((1280,797),f"IK Level {int(track['level'][i])}",font=fonts[1],fill="#eaf3f6")
            if "edge" in track:
                d.text((1280,797),f"Newton riser force peak: {track['edge'][i].max():.1f} N",font=fonts[2],fill="#eaf3f6")
                d.text((1280,830),f"20 ms riser impulse: {track['impulse'][i].sum():.3f} N·s",font=fonts[2],fill="#d4e5ec")
            if "physical_load" in track:
                loads=track["physical_load"][i]
                gaps=1000*track["clearance"][i]
                actual=np.where(track["actual_tread"][i].max(-1)>10.,track["actual_tread"][i].argmax(-1),-1)
                d.text((1280,862),f"Top force L {loads[0]:.1f} N / R {loads[1]:.1f} N | actual tread {actual[0]} / {actual[1]}",
                       font=fonts[2],fill="#d4e5ec")
                d.text((1280,891),f"Clearance L {gaps[0]:.1f} mm / R {gaps[1]:.1f} mm",font=fonts[2],fill="#d4e5ec")
                phase=track["footstep_phase"][i]
                d.text((1280,920),f"Footstep phase L {phase[0]:.2f} / R {phase[1]:.2f}",
                       font=fonts[2],fill="#d4e5ec")
            d.text((31,990),"Cyan left sole / amber right sole | Larger translucent dot = planned footstep | Gold = riser edge",
                   font=fonts[2],fill="#d4e5ec")
            writer.write(np.asarray(image))
            count+=1
    finally:
        main.renderer.close()
        side.renderer.close()
    return count


def reference_chapters(pre):
    domain=json.loads((pre/"feasible_domain.json").read_text())
    with np.load(pre/"reference_rollouts.npz") as data:
        for item in domain["video_cases"]:
            spec=item["ref"]
            case=spec["name"]
            names=("root_position","root_quaternion","joint_position","sole_position","target_position","contact","level")
            x={k:data[f"{case}/{k}"] for k in names}
            pose={k:x[k] for k in names[:3]}
            scenario=spec|dict(case=case,frequency=item["frequency"],heights=item["heights"],depths=item["depths"])
            targets=x["target_position"].copy()
            regions=tread_intervals(spec["surface"],spec["levels"],spec["profile"])
            edges=[t[1] for t in regions[:-1]]
            for foot,x0,y0,_,lift,land in spec["aims"]:
                if lift>=len(targets):
                    break
                z=regions[np.searchsorted(edges,x0,side="right")][2]+.003
                targets[lift:land+1,foot]=[x0,y0,z]
            status="PASS" if item["passed"] else f"VALID PREFIX | {item['failure']} @ {item['failure_tick']}"
            yield scenario,dict(pose=pose,sole=x["sole_position"],targets=targets,
                                contact=x["contact"],level=x["level"]),"Kinematic reference",status


def policy_chapters(pre,prefix="zero_shot"):
    scene=json.loads((pre/f"{prefix}_scenes.json").read_text())
    with (pre/f"{prefix}.csv").open() as f:
        rows=list(csv.DictReader(f))
    with np.load(pre/f"{prefix}_rollouts.npz") as data:
        for r in rows:
            ns=f"{r['case']}:{r['seed']}"
            if ns not in scene:
                continue
            x=lambda k:data[f"{ns}:{k}"]
            last=int(x("info")[1])+1
            pose=dict(root_position=x("p")[:last],joint_position=x("q")[:last],
                      root_quaternion=Rotation.from_matrix(x("R")[:last]).as_quat(scalar_first=True))
            status=r["termination"] or "survived"
            if r.get("strict_complete"):
                status+=f" | strict {r['strict_complete']} | match {r['strict_matched']}/{r['planned']}"
            details=dict(pose=pose,sole=x("foot")[:last],targets=x("ref_landing")[:last],contact=x("ref_contact")[:last],
                         edge=x("full_edge")[:last],impulse=x("edge_impulse")[:last])
            yield scene[ns],details,"Newton closed loop",status


def write_video(path,robot,chapters,*,slow=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    count=0
    with TemporaryDirectory(dir=path.parent,prefix=".render_") as work:
        temporary=Path(work)/path.name
        with VideoWriter(temporary,W,H,FPS) as writer:
            for item in chapters:
                count+=chapter(writer,robot,*item,slow=slow)
                print(f"{path.name}｜{item[0]['case']}",flush=True)
        _check_video(temporary,W,H,count)
        temporary.replace(path)
    print(f"{path} 完整解码通过｜{count} 帧",flush=True)


def figures(pre):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (pre/"feasible_domain.csv").open() as f:
        rows=list(csv.DictReader(f))
    rows=[r for r in rows if r["case"].startswith("grid")]
    hs=sorted({float(r["max_height_cm"]) for r in rows})
    ds=sorted({float(r["max_depth_cm"]) for r in rows})
    fs=sorted({float(r["frequency"]) for r in rows})
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for direction,pair in zip(("up","down"),axes,strict=True):
        for ax,labels,xkey in zip(pair,(ds,fs),("max_depth_cm","frequency"),strict=True):
            grid=np.full((len(hs),len(labels)),np.nan)
            for i,h in enumerate(hs):
                for j,v in enumerate(labels):
                    trials=[r for r in rows if r["direction"]==direction and float(r["max_height_cm"])==h and float(r[xkey])==v]
                    if trials:
                        n=sum(int(r["passed"]) for r in trials)
                        grid[i,j]=n/len(trials)
                        ax.text(j,i,f"{n}/{len(trials)}",ha="center",va="center",color="white" if grid[i,j]<.6 else "black")
            ax.imshow(grid,vmin=0,vmax=1,cmap="viridis",aspect="auto")
            ax.set(xticks=range(len(labels)),xticklabels=[f"{x:g}" for x in labels],yticks=range(len(hs)),
                   yticklabels=[f"{x:g}" for x in hs],xlabel="Tread depth (cm)" if xkey=="max_depth_cm" else "Cadence (Hz)",
                   ylabel="Riser height (cm)",title=direction.capitalize())
    fig.savefig(pre/"feasible_domain.png",dpi=160)
    plt.close(fig)


def render(args):
    pre=args.output/"preflight"
    robot=RobanModel()
    figures(pre)
    write_video(args.output/"videos/reference_showcase.mp4",robot,reference_chapters(pre))
    if (pre/"zero_shot_rollouts.npz").exists():
        chosen=[x for x in policy_chapters(pre) if (x[0]["seed"] in (74101,77101) or
                "down_03_1_R" in x[0]["case"] or (x[0]["case"].startswith("D6") and "strict 0" in x[3]))]
        write_video(args.output/"videos/zero_shot_baseline.mp4",robot,chosen)


def finish_videos(args,winner):
    pre=args.output/"preflight"
    root=args.output/"videos"
    robot=RobanModel()
    new=list(policy_chapters(pre,winner))
    old={(meta["case"],meta["seed"]):(meta,track,status)
         for meta,track,_,status in policy_chapters(pre,"source_policy")}
    stairs=[item for item in new if item[0]["case"].startswith("D6")]
    write_video(root/"continuous_stair_showcase.mp4",robot,stairs)
    bad=[item for item in stairs if "strict 0" in item[3]]
    write_video(root/"contact_diagnostics.mp4",robot,(bad[:3]+stairs[:3]),slow=True)
    fonts=(ImageFont.truetype(BOLD,32),ImageFont.truetype(FONT,22))
    with TemporaryDirectory(dir=root,prefix=".compare_") as temp:
        path=Path(temp)/"policy_comparison.mp4"
        count=0
        with VideoWriter(path,W,H,FPS) as writer:
            for meta,target,_,result in new:
                _,baseline,previous=old[meta["case"],meta["seed"]]
                scene=_Scene(robot,124.,(0.,0.),(900,720),
                             model=terrain_model(robot,meta["surface"],meta["levels"],meta.get("profile",())))
                _lit(scene,STYLE)
                scene.camera.distance=2.
                lengths=[len(x["pose"]["root_position"]) for x in (baseline,target)]
                try:
                    for i in range(0,max(lengths),2):
                        img=Image.new("RGB",(W,H),"#131f2b")
                        pen=ImageDraw.Draw(img)
                        pen.text((35,24),meta["case"],font=fonts[0],fill="#eaf3f6")
                        pen.text((35,82),f"Newton | 1x | seed {meta['seed']} | {i*.02:.2f} s",font=fonts[1],fill="#d4e5ec")
                        for x,track,n,label,status in zip((40,980),(baseline,target),lengths,("M7.6 J3000","M7.7"),
                                                        (previous,result),strict=True):
                            at=min(i,n-1)
                            p=track["pose"]["root_position"][at]
                            scene.camera.lookat[:]=p+[.09,0.,-.20]
                            deco=lambda v:decoration(v,meta,p[0],track["sole"][at],track["targets"][at])
                            pen.text((x,130),f"{label} | {status}",font=fonts[1],fill="#eaf3f6")
                            img.paste(Image.fromarray(_draw(scene,track["pose"],at,(),shadows=True,
                                                           decorate=deco,follow=False)),(x,169))
                        writer.write(np.asarray(img))
                        count+=1
                finally:
                    scene.renderer.close()
        _check_video(path,W,H,count)
        path.replace(root/path.name)
