"""渲染已采集的生命周期和 Newton 配对视频。"""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from roban_newton_validation.media import VideoWriter

from .m37_video import BOLD,FONT,_Scene
from .m39_media import _check_video
from .m71_experiments import terrain_model
from .m71_media import _draw
from .m72_media import _lit
from .m771_audit import read
from .m77_media import FPS,H,STYLE,W,decoration,policy_chapters,write_video
from .robot import RobanModel


BG="#132030"
FG="#e9f3f8"
CYAN="#51d6d8"
AMBER="#fcac57"


def lifecycle_video(args):
    data=read(args.output/"rollout_integrity/controlled_reference.csv")
    length=max(int(r["total"]) for r in data)
    rows=[r for r in data if int(r["total"])==length]
    times=np.array([int(r["control"]) for r in rows])
    live=np.array([int(r["tick"]) for r in rows])
    markers=[int(r["control"]) for r in rows if r["boundary"]=="1"]
    f=(ImageFont.truetype(BOLD,42),ImageFont.truetype(BOLD,28),ImageFont.truetype(FONT,24))
    root=args.output/"videos"
    root.mkdir(parents=True,exist_ok=True)
    count=0
    with TemporaryDirectory(dir=root) as temp:
        path=Path(temp)/"rollout_integrity.mp4"
        with VideoWriter(path,W,H,FPS) as writer:
            for tick in range(0,length+1,2):
                i=max(0,int(np.searchsorted(times,tick,side="right"))-1)
                row=rows[i]
                image=Image.new("RGB",(W,H),BG)
                pen=ImageDraw.Draw(image)
                pen.text((53,35),"M7.7.1 | Reference lifecycle across evaluation",font=f[0],fill=FG)
                pen.text((56,103),rows[0]["case"]+" | Controlled Generator test",font=f[2],fill=FG)
                pen.text((56,143),"Independent Newton test separately checks training state before and after evaluation.",
                         font=f[2],fill=FG)
                x0,y0,x1,y1=120,260,1800,770
                px=lambda t:x0+(x1-x0)*t/length
                py=lambda t:y1-(y1-y0)*t/length
                pen.rectangle((x0,y0,x1,y1),outline="#7e93aa",width=2)
                for reset in markers:
                    pen.line((px(reset),y0,px(reset),y1),fill="#547089",width=2)
                pen.text((px(markers[0])+12,y0+10),"Historical evaluation boundaries",font=f[2],fill=FG)
                here=int(round(float(np.interp(tick,times,live,left=0))))
                previous=max((x for x in markers if x<=tick),default=0)
                if here:
                    pen.line([(px(0),py(0)),*( (px(t),py(v)) for t,v in zip(times[:i+1],live[:i+1],strict=True)),
                              (px(tick),py(here))],fill=CYAN,width=7)
                for a,b in zip((0,*markers),(*markers,tick)):
                    if a>=tick:
                        break
                    p=min(b,tick)
                    pen.line([(px(a),py(0)),(px(p),py(p-a))],fill=AMBER,width=5)
                    if p in markers:
                        pen.line([(px(p),py(p-a)),(px(p),py(0))],fill=AMBER,width=4)
                pen.text((120,820),f"Preserved | Episode {row['episode']} | Tick {here} / {length} | "
                    f"Footsteps {row['footstep']} | Reset none",font=f[1],fill=CYAN)
                pen.text((120,881),f"Historical replay | Episode {sum(x<=tick for x in markers)+1} | "
                    f"Tick {tick-previous} | Footsteps {row['historical_footstep']} | "
                    f"Reset {'evaluation_reset' if previous and tick-previous<25 else 'none'}",font=f[1],fill=AMBER)
                pen.text((120,969),f"Control step {tick} | {tick*.02:.2f} s | 1x",font=f[2],fill=FG)
                writer.write(np.asarray(image))
                count+=1
        _check_video(path,W,H,count)
        path.replace(root/path.name)


def coverage_figures(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base=args.output/"rollout_integrity"
    rows=read(base/"controlled_reference.csv")
    by_case=defaultdict(list)
    for row in rows:
        by_case[row["case"]].append(row)
    fig,ax=plt.subplots(figsize=(11,6),layout="constrained")
    for case,group in by_case.items():
        ax.plot([int(r["control"]) for r in group],[int(r["tick"]) for r in group],label=case)
    ax.plot([int(r["control"]) for r in group],[int(r["historical_tick"]) for r in group],"--",label="Historical reset rule")
    ax.set(xlabel="Global control step",ylabel="Reference tick",title="Controlled Generator lifecycle")
    ax.legend(fontsize=8)
    fig.savefig(base/"reference_tick_coverage.png",dpi=150)
    plt.close(fig)
    for folder in sorted(args.output.glob("[abc]_*"))+[args.output/"preflight/b32_smoke",args.output/"preflight/b128_smoke"]:
        phases=folder/"phase_coverage.csv"
        ends=folder/"reset_reason_statistics.csv"
        if phases.is_file():
            counts=defaultdict(lambda:np.zeros(4))
            for row in read(phases):
                counts[row["phase"]]+=np.array([int(row[k]) for k in ("transitions","wm_windows","actor_starts","critic_starts")])
            fig,(ax,foot_ax)=plt.subplots(2,1,figsize=(10,8),layout="constrained")
            values=np.stack(list(counts.values()))
            for i,field in enumerate(("Transitions","WM windows","Actor starts","Critic starts")):
                col=values[:,i]
                ax.plot(list(counts),col/max(col.sum(),1),marker="o",label=field)
            ax.set(ylabel="Fraction within category",title=folder.name+" | Actual data coverage")
            ax.tick_params(axis="x",rotation=20)
            ax.legend()
            foot_data=folder/"footstep_coverage.csv"
            if foot_data.is_file():
                foot_counts=defaultdict(lambda:np.zeros(2))
                for row in read(foot_data):
                    foot_counts[int(row["index"])]+=np.array([int(row["visit_ticks"]),int(row["target_load_events"])])
                indices=sorted(foot_counts)
                visits,loads=np.stack([foot_counts[i] for i in indices]).T
                foot_ax.bar(indices,visits,color="#42739a",alpha=.8)
                foot_ax.set(xlabel="Planned footstep index",ylabel="Visited ticks")
                right=foot_ax.twinx()
                right.plot(indices,loads,marker="o",color="#a95722")
                right.set_ylabel("Target tread load events")
            fig.savefig(folder/"footstep_phase_coverage.png",dpi=150)
            plt.close(fig)
        if ends.is_file():
            fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
            for r in read(ends):
                ax.scatter(int(r["age"]),int(r["count"]),label=r["reason"])
            ax.set(xlabel="Episode age (control steps)",ylabel="Count",title=folder.name+" | Actual reset age")
            handles,labels=ax.get_legend_handles_labels()
            unique=dict(zip(labels,handles))
            ax.legend(unique.values(),unique.keys(),fontsize=8)
            fig.savefig(folder/"episode_lifetime_distribution.png",dpi=150)
            plt.close(fig)


def policy_videos(args,labels):
    base=args.output/"final_evaluation/preflight"
    out=args.output/"videos"
    out.mkdir(parents=True,exist_ok=True)
    robot=RobanModel()
    common={name:{(scene["case"],scene["seed"]):(scene,track,status)
                  for scene,track,_,status in policy_chapters(base,"holdout_"+name)} for name in labels}
    choices=("D2_step_down_03_1_R","D3_step_up_04_1_R","D6_grid_up_02_35_1_2_L","D6_grid_down_02_25_0.8_2_L",
             "D6_long_up_10_35_0.6_8_L","D6_long_down_03_35_0.6_8_L")
    keys=[next(k for k in common[labels[0]] if k[0]==name and k[1]==77301) for name in choices]
    font=(ImageFont.truetype(BOLD,34),ImageFont.truetype(FONT,20))
    count=0
    width=(W-40)//len(labels)-10
    height=870
    with TemporaryDirectory(dir=out) as folder:
        path=Path(folder)/"policy_comparison.mp4"
        with VideoWriter(path,W,H,FPS) as writer:
            for key in keys:
                meta,_,_=common[labels[0]][key]
                scene=_Scene(robot,124.,(0.,0.),(width,height),model=terrain_model(robot,meta["surface"],
                             meta["levels"],meta.get("profile",())))
                _lit(scene,STYLE)
                scene.camera.distance=2.1
                items=[common[name][key][1:] for name in labels]
                duration=max(len(t["pose"]["root_position"]) for t,_ in items)
                try:
                    for i in range(0,duration,2):
                        img=Image.new("RGB",(W,H),BG)
                        pen=ImageDraw.Draw(img)
                        pen.text((20,20),key[0]+f" | seed {key[1]} | {i*.02:.2f} s",font=font[0],fill=FG)
                        for lane,((track,status),name) in enumerate(zip(items,labels,strict=True)):
                            j=min(i,len(track["pose"]["root_position"])-1)
                            center=track["pose"]["root_position"][j]
                            scene.camera.lookat[:]=center+[.10,0.,-.23]
                            x=20+lane*(width+10)
                            pen.text((x,77),name,font=font[1],fill=FG)
                            pen.text((x,105),status.replace("fall_height_or_tilt","fall"),font=font[1],fill=FG)
                            img.paste(Image.fromarray(_draw(scene,track["pose"],j,(),shadows=True,follow=False,
                                decorate=lambda view:decoration(view,meta,center[0],track["sole"][j],track["targets"][j]))),(x,150))
                        writer.write(np.asarray(img))
                        count+=1
                finally:
                    scene.renderer.close()
        _check_video(path,W,H,count)
        path.replace(out/path.name)
    chapters={}
    focus=labels[-1]
    rows=list(policy_chapters(base,"holdout_"+focus))
    wanted={keys[0],keys[2],keys[3],keys[4]}
    with np.load(base/f"holdout_{focus}_rollouts.npz") as data:
        for meta,track,tag,status in rows:
            key=meta["case"],meta["seed"]
            if key not in wanted:
                continue
            n=len(track["pose"]["root_position"])
            prefix=f"{key[0]}:{key[1]}:"
            track.update(clearance=data[prefix+"gap"][:n],physical_load=data[prefix+"full_tread"][:n],
                         actual_tread=data[prefix+"tops"][:n],footstep_phase=data[prefix+"footstep_phase"][:n])
            plan=track["contact"][1:]
            load=track["physical_load"]>10.
            touchdown=~load[:-1]&load[1:]
            off=load[:-1]&~load[1:]
            landed_target=np.argmax(track["actual_tread"][1:],axis=-1)==meta["levels"][1]
            moments={
                "Normal release":(off&~plan).any(1),
                "Loaded during planned swing":(load[:-1]&load[1:]&~plan).any(1),
                "Early load":(touchdown&~plan).any(1),
                "Loaded scuff":((track["clearance"][1:]<-.001)&load[1:]&~plan).any(1),
                "Planned tread loading":(touchdown&plan).any(1),
                "Riser impact":track["edge"][1:].max(1)>=100.,
                "Final tread transfer":(touchdown&plan&landed_target).any(1),
            }
            for label,mask in moments.items():
                found=np.flatnonzero(mask)
                if len(found) and label not in chapters:
                    at=int(found[len(found)//2])+1
                    chapters[label]=(meta,track|{"focus_tick":at},f"{tag} | {label}",status)
    write_video(out/"contact_diagnostics.mp4",robot,list(chapters.values()),slow=True)
