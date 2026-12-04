"""用独立配对数据作图，并重用 M7.2 地形视频样式。"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import csv

import numpy as np


def read(root, name):
    merged=root/f"{name}.csv"
    if merged.is_file():
        with merged.open() as f:
            return list(csv.DictReader(f))
    result=[]
    override=(root/f"{name}_long-flat.csv").is_file() and name!="wm"
    for part in ("short","medium","long","long-flat"):
        p=root/f"{name}_{part}.csv"
        if p.is_file() and (part!="long-flat" or override):
            with p.open() as f:
                result.extend(r for r in csv.DictReader(f)
                              if not (override and part=="long" and r["suite"]=="M64-D3"))
    return result


def pack(root,winner):
    """只在最终验证通过后合并产物，保留可复核的逐步和绘图数据。"""
    import torch

    parts=("short","medium","long")
    for name in ("trials","footsteps","commands","wm"):
        rows=read(root,name)
        assert rows,name
        columns=list(dict.fromkeys(k for r in rows for k in r))
        with (root/f"{name}.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        for part in (*parts,"long-flat"):
            (root/f"{name}_{part}.csv").unlink(missing_ok=True)
    tracks={}
    windows={}
    for part in parts:
        with np.load(root/f"visual_{part}.npz") as data:
            tracks.update({k:data[k] for k in data.files if not k.startswith("video:") or
                           k.startswith(f"video:{winner}:")})
    for part in (*parts,"wm-cross","long-flat"):
        w=root/f"wm_windows_{part}.pt"
        if w.is_file():
            windows[part]=torch.load(w,weights_only=True,map_location="cpu")[winner]
    np.savez_compressed(root/"visual_data.npz",**tracks)
    if windows:
        torch.save(windows,root/"wm_independent.pt")
    for part in (*parts,"long-flat"):
        (root/f"visual_{part}.npz").unlink(missing_ok=True)
    for part in (*parts,"wm-cross","long-flat"):
        (root/f"wm_windows_{part}.pt").unlink(missing_ok=True)


def model_table(rows, switches, wm):
    # 任一配对行的参考失败使该工况不可用于判断策略能力；原始结局仍保留。
    invalid={(r["case"],r["seed"]) for r in rows if r["termination"]=="reference"}
    rows=[r for r in rows if (r["case"],r["seed"]) not in invalid]
    groups=list(dict.fromkeys(r["group"] for r in rows))
    lookup={(r["group"],r["case"],r["seed"]):r for r in rows}
    paired=[r for r in rows if r["suite"]!="Explore" and all(
        lookup.get((g,r["case"],r["seed"]),{}).get("survived")=="1" for g in groups)]
    summary={}
    for group in groups:
        bag=[r for r in rows if r["group"]==group and r["suite"]!="Explore"]
        flat=[r for r in bag if r["suite"].startswith("M64-")]
        long=[r for r in bag if r["suite"] in ("Long","Dynamic") or
              r["suite"]=="Cross" and float(r["duration_s"])>=30]
        by_dir={d:[r for r in long if r["terrain"]==d] for d in ("up","down","left","right")}
        def ratio(values,num,den=None):
            return sum(int(r[num]) for r in values)/max(1,sum(int(r[den]) for r in values) if den else len(values))
        dyn=[r for r in switches if r["group"]==group and r["suite"]=="Dynamic"]
        quality=[r for r in paired if r["group"]==group]
        feats={}
        for key in ("foot_rmse_m","root_tilt_deg","upper_jerk","lower_jerk"):
            by={s:[float(r[key]) for r in quality if r[key] and r["suite"]==s]
                for s in {r["suite"] for r in quality}}
            feats[key]=float(np.mean([np.mean(x) for x in by.values() if x]))
        wm16=[r for r in wm if r["group"]==group and r["dataset"] not in ("Historical","M6.4 J6000")
              and r["horizon"]=="16"]
        summary[group]=dict(n=len(bag),alive=sum(int(r["survived"]) for r in bag),
            complete=sum(int(r["complete"]) for r in bag),flat=ratio(flat,"survived"),
            flat_match=ratio(flat,"matched","planned"),minimum=min(ratio(x,"survived") for x in by_dir.values()),
            long=ratio(long,"survived"),matching=ratio(bag,"matched","planned"),
            recovery=ratio(dyn,"recovered"),paired=len(quality),
            wm=float(np.mean([float(r["foot_position_rmse"]) for r in wm16])) if wm16 else float("inf"),
            **feats)
    return summary


def choose(scores):
    base=scores["M6.4 J6000"]
    models=[g for g in scores if g!="M6.4 J6000"]
    alive=[g for g in models if scores[g]["minimum"]>=.95 and scores[g]["flat"]>=base["flat"]-.02
           and scores[g]["flat_match"]>=base["flat_match"]-.03]
    if not alive:
        top=max((scores[g]["minimum"],scores[g]["long"],scores[g]["flat"],scores[g]["flat_match"]) for g in models)
        alive=[g for g in models if (scores[g]["minimum"],scores[g]["long"],scores[g]["flat"],scores[g]["flat_match"])==top]
    best_match=max(scores[g]["matching"] for g in alive)
    best_recovery=max(scores[g]["recovery"] for g in alive)
    contact=[g for g in alive if scores[g]["matching"]>=best_match-.01 and scores[g]["recovery"]>=best_recovery-.05]
    if not contact:
        ranks={g:.7*scores[g]["matching"]+.3*scores[g]["recovery"] for g in alive}
        contact=[g for g in alive if ranks[g]>=max(ranks.values())-.01]
    med={key:np.median([scores[g][key] for g in models]) for key in ("upper_jerk","lower_jerk")}
    def quality(g):
        m=scores[g]
        jerk=np.mean([m[k]/max(med[k],1e-9) for k in med])
        return .45*m["foot_rmse_m"]/.025+.35*m["root_tilt_deg"]/3+.20*jerk
    ordered=sorted(contact,key=quality)
    contenders=[g for g in ordered if quality(g)<=quality(ordered[0])*1.02]
    return min(contenders,key=lambda g:scores[g]["wm"])


def figures(root,rows,events,wm,winner):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    groups=list(dict.fromkeys(r["group"] for r in rows))
    def ratio(rr):
        return 100*sum(int(r["matched"]) for r in rr)/max(1,sum(int(r["planned"]) for r in rr)) if rr else np.nan
    panels=[r for r in rows if int(r["terrain_id"]) and r["suite"]!="Explore"]
    terrains=sorted({(int(r["slope_x"]),int(r["slope_y"])) for r in panels})
    columns=sorted({(float(r["step_length"]),float(r["frequency"])) for r in panels})
    with PdfPages(root/"diagnostics.pdf") as pdf:
        fig,axs=plt.subplots(1,len(groups),figsize=(14,8),layout="constrained")
        for g,ax in zip(groups,axs,strict=True):
            h=np.array([[ratio([r for r in panels if r["group"]==g and
                 (int(r["slope_x"]),int(r["slope_y"]))==p and
                 (float(r["step_length"]),float(r["frequency"]))==c]) for c in columns] for p in terrains])
            im=ax.imshow(h,vmin=60,vmax=100,cmap="viridis",aspect="auto")
            ax.set(title=g,xticks=range(len(columns)),xticklabels=[f"{l:.2f} m\n{f:.2f} Hz" for l,f in columns],
                   yticks=range(len(terrains)),yticklabels=[f"X{x:+}° Y{y:+}°" for x,y in terrains])
            for i,j in np.argwhere(np.isfinite(h)):
                ax.text(j,i,f"{h[i,j]:.1f}",ha="center",va="center",fontsize=8,color="white" if h[i,j]<85 else "black")
        fig.colorbar(im,ax=axs,label="Touchdown matched (%)")
        fig.suptitle("Independent terrain cases · grouped by initial command"); pdf.savefig(fig); plt.close(fig)

        source=root/"visual_data.npz"
        with np.load(source if source.is_file() else root/"visual_short.npz") as short:
            fig,axs=plt.subplots(2,2,figsize=(12,7),layout="constrained")
            for col,side in enumerate(("FlatShort","Gentle")):
                for g in groups:
                    tracks=[short[k] for k in short.files if k.startswith(f"{g}:{side}:")]
                    if not tracks: continue
                    phase=np.linspace(0,1,201)
                    tracks=[np.array([np.interp(phase,np.linspace(0,1,len(v)),v) for v in a]) for a in tracks]
                    x=np.nanmean(tracks,axis=0)
                    for j,axis in enumerate(axs[:,col]):
                        axis.plot(phase,x[j]*(1 if j==0 else 1000),label=g)
                for ax in axs[:,col]:
                    ax.axvspan(0,.2,color="0.5",alpha=.1); ax.axvspan(.8,1,color="0.5",alpha=.1)
                    ax.set(xlabel="Fraction of reference duration",title=side)
                    ax.grid(alpha=.2)
            axs[0,0].set_ylabel("Tilt error (deg)")
            axs[1,0].set_ylabel("Foot error (mm)")
            axs[0,0].legend()
            pdf.savefig(fig); plt.close(fig)

        cross=[r for r in events if r["terrain_id"] in ("13","18") and r["suite"] in ("Cross","Held")
               and r["matched"]=="0"]
        reasons=("early_stop","timing","no_contact","position","clearance","load","unload")
        fig,axs=plt.subplots(2,2,figsize=(12,7),layout="constrained")
        for tide,axes in zip(("13","18"),axs,strict=True):
            for foot,ax in zip(("left","right"),axes,strict=True):
                for i,g in enumerate(groups):
                    count=Counter(k for r in cross if r["terrain_id"]==tide and r["group"]==g and r["foot"]==foot
                                  for k in r["reasons"].split("|"))
                    ax.bar(np.arange(len(reasons))+(i-(len(groups)-1)/2)*.19,[count[k] for k in reasons],width=.19,label=g)
                ax.set(title=f"{'Left' if tide=='13' else 'Right'} 3° slope · {foot} foot",xticks=range(len(reasons)),xticklabels=reasons)
        axs[0,0].legend(); pdf.savefig(fig); plt.close(fig)

        if wm:
            fig,axs=plt.subplots(2,4,figsize=(16,8),layout="constrained")
            fields=("root_position","root_rotation","joint_position","joint_velocity",
                    "foot_position","clearance","reward","termination")
            for field,ax in zip(fields,axs.flat,strict=True):
                for ds,style in (("Historical","--"),(winner,"-")):
                    for g in groups:
                        points=[]
                        for h in (1,4,8,16):
                            v=[(int(r["windows"]),float(r[field+"_rmse"])) for r in wm if r["dataset"]==ds and r["group"]==g
                               and int(r["horizon"])==h]
                            points.append(np.sqrt(sum(n*x*x for n,x in v)/sum(n for n,x in v)) if v else np.nan)
                        ax.plot((1,4,8,16),points,style,marker="o",label=f"{g} · {ds}")
                units={"root_position":"m","root_rotation":"rad","joint_position":"rad","joint_velocity":"rad/s",
                       "foot_position":"m","clearance":"m","reward":"reward","termination":"binary"}
                ax.set(title=field.replace("_"," ").title(),xlabel="Prediction horizon",
                       ylabel=f"RMSE · {units[field]}",xticks=(1,4,8,16))
                ax.grid(alpha=.25)
            axs[0,0].legend(fontsize=7); pdf.savefig(fig); plt.close(fig)


def video(root,winner,*,chapter_limit=None):
    from PIL import Image, ImageDraw, ImageFont
    from scipy.spatial.transform import Rotation
    from roban_newton_validation.media import VideoWriter
    from .m3_11 import setup
    from .m37_video import _Scene, FONT, BOLD
    from .m39_media import _check_video
    from .m71_experiments import terrain_model
    from .m71_media import _draw
    from .m72_media import RenderStyle, _lit, _segment

    robot=setup()[2].tasks.robot
    packed=root/"visual_data.npz"
    archives=[np.load(packed)] if packed.is_file() else [np.load(p) for p in
        (root/f"visual_{part}.npz" for part in ("short","medium","long")) if p.is_file()]
    chapters=(("FlatShort_0","Flat · forward start / stop"),("FlatShort_1","Flat · turn −0.15 rad/s"),
              ("FlatShort_3","Flat · spin"),("Long_5_30","Uphill · 5°"),("Long_10_30","Downhill · 5°"),
              ("Cross_13_30","Left cross slope · 3°"),("Cross_18_30","Right cross slope · 3°"),
              ("Dynamic_5_60","Uphill · 5° · 60 s command changes"))
    if chapter_limit is not None:
        chapters=chapters[:chapter_limit]
    font,sub,small=(ImageFont.truetype(BOLD,39),ImageFont.truetype(BOLD,26),ImageFont.truetype(FONT,23))
    style=RenderStyle()
    path=root/".comparison.partial.mp4"
    total=0
    with VideoWriter(path,1920,1080,25) as writer:
        for i,(scenario,title) in enumerate(chapters,1):
            prefix=f"video:{winner}:{scenario}:"
            z=next(a for a in archives if prefix+"info" in a)
            get=lambda k:z[prefix+k]
            tide,last=get("info")
            side="up" if 1<=tide<=5 else "down" if 6<=tide<=10 else "left" if 11<=tide<=15 else "right"
            angle=(int(tide)-1)%5+1 if tide else 0
            slope=np.tan(np.deg2rad(angle))
            dx=slope*(int(side=="up")-int(side=="down")); dy=slope*(int(side=="left")-int(side=="right"))
            surface=(0.,0.,0.,dx,dy,0.,0.)
            ref=dict(root_position=get("ref_root"),root_quaternion=get("ref_rot"),joint_position=get("ref_q"))
            act=dict(root_position=get("p"),root_quaternion=Rotation.from_matrix(get("R")).as_quat(scalar_first=True),
                     joint_position=get("q"))
            main=(934,610); smallsize=(934,290)
            model=terrain_model(robot,surface,(0,0))
            a,b,c=[_Scene(robot,az,(0.,0.),size,model=model)
                   for az,size in ((124.,main),(124.,main),(90.,smallsize))]
            for scene in (a,b,c):
                _lit(scene,style)
                scene.camera.distance=2.0 if scene is not c else 2.65
                scene.camera.elevation=-29. if scene is not c else -8.
            roots=ref["root_position"]
            contact=get("ref_contact"); feet=get("foot"); target=get("ref_landing"); command=get("active")
            print(f"视频 {i}/{len(chapters)} {scenario}",flush=True)
            # 固定坡面展示前 10 秒，60 秒动态脚本保持完整。统一按 50 Hz 取偶数帧。
            shown=min(len(roots),501) if scenario.startswith(("Long","Cross")) else len(roots)
            for frame in range(0,shown,2):
                q=min(frame,int(last))
                center=roots[frame]
                if model.nlight:
                    model.light_pos[0]=center+[-1.4,-1.6,2.8]
                def overlay(view, actual=False):
                    shade=(.50,.65,.66,.56)
                    x,y=np.round(center[:2]*10)/10
                    for j in np.arange(-.8,.81,.10):
                        for lo,hi in (((x+j,y-.65),(x+j,y+.65)),((x-.85,y+j),(x+.85,y+j))):
                            _segment(view,(*lo,dx*lo[0]+dy*lo[1]+.0005),(*hi,dx*hi[0]+dy*hi[1]+.0005),.00055,shade)
                    for f,color in enumerate(((.1,.77,1.,1.),(1.,.54,.18,1.))):
                        p=(feet[q,f] if actual else target[frame,f]).astype(float)+[0.,0.,.008]
                        _segment(view,p+[-.065,0.,0.],p+[.065,0.,0.],.006,color)
                img=Image.new("RGB",(1920,1080),"#13212b")
                pen=ImageDraw.Draw(img)
                pen.text((25,15),f"{i:02d}  {title}",font=font,fill="#f0f6fa")
                pen.text((25,70),"M7.2 · Online reference",font=sub,fill="white")
                pen.text((977,70),f"M7.3 · {winner} · Newton",font=sub,fill="white")
                for scene in (a,b,c):
                    scene.camera.lookat[:]=center+[.10,0.,-.17]
                for scene,d,k,xy,actual in ((a,ref,frame,(25,105),False),(b,act,q,(977,105),True),
                                             (c,act,q,(25,759),True)):
                    img.paste(Image.fromarray(_draw(scene,d,k,[],shadows=True,decorate=lambda v:overlay(v,actual),follow=False)),xy)
                pen.text((25,722),"Policy · side view",font=sub,fill="white")
                pen.text((982,757),f"{frame*.02:06.2f} s  /  {(shown-1)*.02:.2f} s  ·  1×",font=font,fill="white")
                l,f,w=command[frame]
                pen.text((985,829),f"Step {l:.2f} m     Cadence {f:.2f} Hz     Yaw {w:+.2f} rad/s",font=small,fill="#c8e1ea")
                status="".join(s for s,on in zip("LR",contact[frame]) if on)
                pen.text((985,880),f"Reference support: {status or '–'}     Cyan: left   Amber: right",font=small,fill="#c8e1ea")
                if q<frame:
                    pen.text((985,941),f"Policy terminated at {q*.02:.2f} s · last pose held",font=small,fill="#ff996e")
                writer.write(np.asarray(img))
                total+=1
            for scene in (a,b,c):
                scene.renderer.close()
    _check_video(path,1920,1080,total)
    path.replace(root/"comparison.mp4")
    print(f"视频已完整解码：{total} 帧",flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--video",action="store_true")
    p.add_argument("--pack",action="store_true")
    args=p.parse_args()
    if not (args.root/"trials.csv").is_file():
        for part in ("short","medium","long"):
            if not (args.root/f"trials_{part}.csv").is_file():
                raise SystemExit(f"缺少 {part} 结果")
    rows=read(args.root,"trials"); commands=read(args.root,"commands"); wm=read(args.root,"wm")
    scores=model_table(rows,commands,wm)
    winner=choose(scores)
    print(scores,flush=True); print(f"WINNER: {winner}",flush=True)
    figures(args.root,rows,read(args.root,"footsteps"),wm,winner)
    if args.video:
        video(args.root,winner)
    if args.pack and not (args.root/"trials.csv").is_file():
        pack(args.root,winner)


if __name__=="__main__":
    main()
