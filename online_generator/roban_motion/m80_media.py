"""对照视频显示相同时间轴以及最后合法帧，诊断图直接读取交付表。"""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .m37_video import BOLD, FONT, _Scene
from .m39_media import _check_video
from .m71_experiments import terrain_model
from .m71_media import _draw
from .m72_media import _lit, _segment
from .m77_media import STYLE, decoration
from .m80_ik import MODES
from .m80_trials import VIDEO, artifact
from roban_newton_validation.media import VideoWriter


LABELS = ("A | Hybrid + SQP", "B | Float null-space", "C | Float WDLS")
COLORS_PLOT = ("#3274a1", "#d1813c", "#41956b")


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def video(args,cpu,trials,*,modes=MODES,labels=LABELS,recenter_on_failure=False):
    output=args.output
    directories=getattr(args,"directories",None)
    wanted={t.case.name:t.case for t in trials}
    rows={(r["solver"],r["case"]):r for r in read(artifact(output,"feasible_domain_comparison.csv",directories))}
    root=output/"videos"
    root.mkdir(exist_ok=True)
    robot=cpu.tasks.robot
    font=ImageFont.truetype(FONT,21)
    big=ImageFont.truetype(BOLD,34)
    w,h=(614,682) if len(modes)==3 else (924,682)
    count=0
    with np.load(artifact(output,"reference_video_tracks.npz",directories)) as store, TemporaryDirectory(dir=root) as temporary:
        temp=Path(temporary)/"comparison.mp4"
        with VideoWriter(temp,1920,1080,25) as out:
            for name in VIDEO:
                if name not in wanted or not any(f"{m}/{name}/root_position" in store for m in modes):
                    continue
                c=wanted[name]
                scenario=dict(surface=c.surface, levels=c.levels, profile=c.profile)
                model=terrain_model(robot,c.surface,c.levels,c.profile)
                views=[]
                data=[]
                for mode in modes:
                    view=_Scene(robot,121.,(0.,0.),(w,h),model=model)
                    _lit(view,STYLE)
                    views.append(view)
                    prefix=f"{mode}/{name}/"
                    d={k[len(prefix):]:store[k] for k in store.files if k.startswith(prefix)}
                    data.append(d)
                path=next(d for d in data if d)["root_position"]
                try:
                    for frame in range(0,c.end+1,2):
                        center=path[min(frame,len(path)-1)]
                        canvas=Image.new("RGB",(1920,1080),"#15232f")
                        painter=ImageDraw.Draw(canvas)
                        L,f,yaw=c.command
                        painter.text((24,20),f"{name}   |   {frame*.02:.2f} s   |   real time 1x",font=big,fill="#eff6fc")
                        command=f"Command {L:.2f} m  /  {f:.2f} Hz  /  yaw {yaw:+.2f} rad/s"
                        if recenter_on_failure and c.aims:
                            command=f"External footstep plan   |   {len(c.aims)} landing targets"
                        clock="Shared clock and camera until rejection" if recenter_on_failure else "Same camera and clock"
                        painter.text((25,71),f"{command}    •    {clock}",font=font,fill="#a9c6d8")
                        for i,(mode,view,d) in enumerate(zip(modes,views,data,strict=True)):
                            x=24+i*(633 if len(modes)==3 else 948)
                            row=rows[mode,name]
                            bad=int(row["first_bad_tick"]) if row["first_bad_tick"] else None
                            stopped=bad is not None and frame>=bad
                            terminal=bool(row["failure"] and bad is None and frame>=c.end-1)
                            painter.text((x,116),labels[i],font=big,fill="#edf5fa")
                            painter.rectangle((x,165,x+w,165+h),fill="#0e171e")
                            if d:
                                j=min(frame,len(d["root_position"])-1)
                                actual=d["root_position"][j]
                                nom=d["root_guide"][j]
                                # 拒绝后保持上一合法姿态可见；两组仍以相同的帧号播放。
                                camera_center=actual if stopped and recenter_on_failure else center
                                view.camera.lookat[:]=camera_center+[.10,0.,-.20]

                                def markers(v):
                                    decoration(v,scenario,camera_center[0],d["sole_position"][j],d["target_position"][j])
                                    _segment(v,nom+[0,0,.19],nom+[0,0,.26],.008,(1.,.79,.27,.9))
                                    _segment(v,actual+[0,0,.22],actual+[0,0,.29],.005,(.36,1.,.48,.9))

                                pic=_draw(view,d,j,(),shadows=True,decorate=markers,follow=False)
                                canvas.paste(Image.fromarray(pic),(x,165))
                                ep=1000*np.linalg.norm(d["sole_position"][j]-d["target_position"][j],axis=-1).max()
                                a=0. if j<2 else np.max(np.abs(d["joint_position"][j]-2*d["joint_position"][j-1]+
                                                               d["joint_position"][j-2]))/.02**2
                                latency=d["solver_batch_ms"][j]
                                painter.text((x,864),f"Foot {ep:.3f} mm   |   Root {1000*np.linalg.norm(actual-nom):.1f} mm",
                                             font=font,fill="#d9e7f0")
                                level=f"L{int(d['level'][j])}   |   " if "level" in d else ""
                                painter.text((x,896),f"{level}{d['iterations'][j]} iter   |   batch {latency:.2f} ms   |   a {a:.0f} rad/s²",
                                             font=font,fill="#d9e7f0")
                            if stopped or terminal or not d:
                                reason=row["ik_detail"] or row["failure"]
                                painter.rectangle((x,166,x+w,207),fill="#74242a")
                                stopped_label="last valid FK held in view" if recenter_on_failure else "last valid FK held"
                                painter.text((x+10,173),f"FAIL: {reason}   |   {stopped_label}",font=font,fill="white")
                            painter.text((x,944),f"Published prefix {len(d.get('time',()))} frames  |  Whole trial "
                                         f"{'PASS' if row['passed']=='1' else row['failure']}",font=font,
                                         fill="#abccda" if row["passed"]=="1" else "#ef998d")
                        painter.text((24,1012),"Solid cyan / amber: FK soles     •     translucent: targets     •     "
                                     "yellow: nominal root     •     green: solved root",font=font,fill="#a9c6d8")
                        out.write(np.asarray(canvas))
                        count+=1
                finally:
                    for view in views:
                        view.renderer.close()
                print(f"渲染完成：{name}",flush=True)
        _check_video(temp,1920,1080,count)
        temp.replace(root/"comparison.mp4")


def figures(output,*,modes=MODES,labels=LABELS,solve_key="solver_ms",root_key="root_mm",directories=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    refs=read(artifact(output,"feasible_domain_comparison.csv",directories))
    sol=read(artifact(output,"solver_comparison.csv",directories))
    bench=read(artifact(output,"online_benchmark.csv",directories))
    root=output/"figures"
    root.mkdir(exist_ok=True)
    path=root/"ablation.pdf"
    with PdfPages(path) as pdf:
        families=list(dict.fromkeys(r["family"] for r in refs))
        data=np.zeros((len(modes),len(families)))
        counts={}
        for i,m in enumerate(modes):
            for j,f in enumerate(families):
                group=[r for r in refs if r["family"]==f and r["solver"]==m]
                n=sum(r["passed"]=="1" for r in group)
                data[i,j]=n/max(1,len(group))
                counts[i,j]=f"{n}/{len(group)}"
        fig,ax=plt.subplots(figsize=(10,3),layout="constrained")
        im=ax.imshow(data,vmin=0,vmax=1,aspect="auto",cmap="viridis")
        for (i,j),label in counts.items():
            ax.text(j,i,label,ha="center",va="center",color="white" if data[i,j]<.6 else "black")
        ax.set(xticks=range(len(families)),xticklabels=families,yticks=range(len(modes)),yticklabels=labels,
               title="Complete references: online + independent geometry and smoothness")
        fig.colorbar(im,ax=ax,label="Pass fraction")
        pdf.savefig(fig); plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(11,8),layout="constrained")
        for ax,key,label in zip(axes.flat,(solve_key,"foot_mm",root_key,"iterations"),
                                ("Single-frame solve [ms]","Foot error [mm]","Root error [mm]","Iterations"),strict=True):
            for i,m in enumerate((*modes,"sqp_only")):
                values=np.sort([float(r[key]) for r in sol if r.get("panel","final")=="final" and r["solver"]==m])
                if len(values):
                    ax.plot(values,np.arange(1,len(values)+1)/len(values),label=(labels+("Standalone SQP",))[i])
            if key in (solve_key,"foot_mm"):
                ax.set_xscale("symlog",linthresh=.01)
            ax.set(xlabel=label,ylabel="Empirical CDF")
        axes[0,0].legend(fontsize=8)
        pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
        for m,label,c in zip(modes,labels,COLORS_PLOT[:len(modes)],strict=True):
            rows=[r for r in bench if r["solver"]==m and r.get("kind")=="steady"]
            for ax,metric,y in ((axes[0],"fps","Consumed frames/s"),(axes[1],"p95_ms","Refill P95 [ms]")):
                sizes=sorted({int(r["batch"]) for r in rows if r.get(metric)})
                values=[[float(r[metric]) for r in rows if int(r["batch"])==s and r.get(metric)] for s in sizes]
                if sizes:
                    ax.plot(sizes,[np.median(z) for z in values],".-",color=c,label=label)
                    ax.fill_between(sizes,[min(z) for z in values],[max(z) for z in values],color=c,alpha=.15)
                ax.set(xscale="log",xlabel="Batch",ylabel=y)
            axes[0].legend(fontsize=8)
        pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
        for m,label,color in zip(modes,labels,COLORS_PLOT[:len(modes)],strict=True):
            rows=[r for r in bench if r["solver"]==m and r.get("kind")=="steady" and r.get("p95_ms")]
            for p,key in enumerate(("p50_ms","p95_ms","p99_ms","max_ms")):
                sizes=sorted({int(r["batch"]) for r in rows if r.get(key)})
                values=[np.median([float(r[key]) for r in rows if int(r["batch"])==s and r.get(key)]) for s in sizes]
                if sizes:
                    ax.plot(sizes,values,marker=".",color=color,alpha=(.45,.62,.82,1)[p],
                            linestyle=(":", "-.", "--", "-")[p],label=label+" "+key)
        ax.set(xscale="log",yscale="log",xlabel="Batch",ylabel="Refill latency [ms]")
        if ax.lines:
            ax.legend(fontsize=6,ncols=3)
        pdf.savefig(fig);plt.close(fig)
        with np.load(artifact(output,"reference_video_tracks.npz",directories)) as data:
            for name in VIDEO:
                fig,axs=plt.subplots(2,2,figsize=(11,7),layout="constrained")
                plotted=False
                for m,label,color in zip(modes,labels,COLORS_PLOT[:len(modes)],strict=True):
                    p=f"{m}/{name}/"
                    if p+"time" not in data:
                        continue
                    plotted=True
                    t,q=data[p+"time"],data[p+"joint_position"]
                    axs[0,0].plot(t,1000*np.linalg.norm(data[p+"root_position"]-data[p+"root_guide"],axis=-1),label=label,color=color)
                    axs[0,1].plot(t[1:],np.abs(np.diff(q,axis=0)).max(axis=1)/.02,label=label,color=color)
                    axs[1,0].plot(t[2:],np.abs(np.diff(q,n=2,axis=0)).max(axis=1)/.02**2,label=label,color=color)
                    axs[1,1].plot(t[3:],np.abs(np.diff(q,n=3,axis=0)).max(axis=1)/.02**3,label=label,color=color)
                for ax,y in zip(axs.flat,("Root offset [mm]","Joint velocity [rad/s]",
                                        "Joint acceleration [rad/s²]","Joint jerk [rad/s³]"),strict=True):
                    ax.set(xlabel="Reference time [s]",ylabel=y)
                if plotted:
                    axs[0,0].legend(fontsize=7)
                    fig.suptitle(name)
                    pdf.savefig(fig)
                plt.close(fig)
