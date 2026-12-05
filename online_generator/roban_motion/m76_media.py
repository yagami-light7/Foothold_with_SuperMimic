"""回放实际 Newton 配对轨迹并显示严格触地事件。"""

import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from roban_newton_validation.media import VideoWriter

from .collision import CollisionDiagnostics
from .m37_video import BOLD, FONT, _Scene
from .m39_media import _check_video
from .m71_experiments import terrain_model
from .m71_media import _draw
from .m72_media import RenderStyle, _decoration, _geom, _segment
from .robot import RobanModel
from .root import NominalReference
from .support_geometry import SupportGeometry


WIDTH, HEIGHT, FPS = 1920,1080,25
BACKGROUND="#131f2b"
FOREGROUND="#eaf3f6"
SECONDARY="#b9ced9"
FOOT_COLORS=((.12,.70,.96),(.96,.47,.14))
TITLES={"D0_0":"Level forward","D0_3":"Level right turn","D0_6":"Level in-place rotation",
        "D1_5":"5 deg uphill","D1_10":"5 deg downhill"}
STYLE=RenderStyle()


def style_view(scene, *, side=False):
    from .m72_media import _lit

    _lit(scene,STYLE)
    scene.camera.distance=2.1 if not side else 1.85
    scene.camera.elevation=STYLE.elevation if not side else -4.0
    scene.camera.azimuth=STYLE.azimuth if not side else STYLE.side_azimuth
    # 各画面使用相同模型和材质，侧视保持固定世界朝向。
    return scene


def read_track(data,policy,case,seed):
    ns=f"{policy}:{case}:{seed}:"
    keys=("p","R","q","foot","sole_R","force","gap","edges","target_R","ref_root",
          "ref_foot","ref_contact","ref_landing","active","contact_xyz","info")
    result={k:data[ns+k] for k in keys}
    result["last"]=int(result["info"][1])
    rotation=Rotation.from_matrix(result["R"]).as_quat(scalar_first=True)
    result["pose"]=dict(root_position=result["p"],root_quaternion=rotation,joint_position=result["q"])
    return result


def label(meta):
    name=meta["case"]
    if name in TITLES:
        return TITLES[name]
    _,kind,sign,cm,n,foot=name.split("_")
    height=f"{int(cm)} cm" if n=="1" else f"{n} x {int(cm)} cm"
    return f"{height} {'ascent' if sign=='up' else 'descent'} | {foot} foot first"


def outline(view, points, color, radius):
    for a,b in zip(points,np.roll(points,-1,axis=0),strict=True):
        _segment(view,a,b,radius,color)


def decorations(meta,track,polygon,ref_frame,actual_frame,foot_focus=None):
    geometry={"surface":meta["surface"],"limits":meta["levels"]}

    def paint(view):
        _decoration(view,geometry,STYLE)
        sides=range(2) if foot_focus is None else (foot_focus,)
        for s in sides:
            color=FOOT_COLORS[s]
            target=track["ref_landing"][ref_frame,s].copy()
            target[2]+=.003
            r=track["target_R"][ref_frame,s]
            desired=polygon[s]@r.T+target
            outline(view,desired,(*color,.55),.002)
            if foot_focus is not None:
                _segment(view,target,target+.045*r[:,2],.0025,(*color,.70))
            p=track["foot"][actual_frame,s]
            actual=track["sole_R"][actual_frame,s]
            poly=polygon[s]@actual.T+p+[0.,0.,.002]
            outline(view,poly,(*color,1.),.0031)
            hit=track["contact_xyz"][actual_frame,s]
            if np.isfinite(hit).all():
                _geom(view,mujoco.mjtGeom.mjGEOM_SPHERE,[.006]*3,hit+[0.,0.,.003],(*color,1.))
            if foot_focus is not None:
                _segment(view,p,p+.048*actual[:,2],.0028,(.90,.96,.96,1.))
    return paint


def frame_base(title,text,fonts):
    img=Image.new("RGB",(WIDTH,HEIGHT),BACKGROUND)
    pen=ImageDraw.Draw(img)
    pen.text((38,27),title,fill=FOREGROUND,font=fonts[0])
    pen.text((40,78),text,fill=SECONDARY,font=fonts[2])
    return img,pen


def policy_video(path,robot,polygons,data,selection,rows,fonts):
    names=("m75_j5500",selection["policy"])
    titles=("M7.5 J5500",f"M7.6 J{selection['joint']}")
    results={(r["policy"],r["case"],int(r["seed"])):r for r in rows}
    count=0
    with VideoWriter(path,WIDTH,HEIGHT,FPS) as writer:
        for meta in selection["video_cases"]:
            case,seed=meta["case"],meta["seed"]
            tracks=[read_track(data,name,case,seed) for name in names]
            rec=[results[name,case,seed] for name in names]
            main=style_view(_Scene(robot,STYLE.azimuth,(0.,0.),(900,606),
                model=terrain_model(robot,meta["surface"],meta["levels"])))
            side=style_view(_Scene(robot,STYLE.side_azimuth,(0.,0.),(900,232),
                model=terrain_model(robot,meta["surface"],meta["levels"])),side=True)
            length=len(tracks[0]["ref_root"])
            # 30 秒坡面脚本展示前 8 秒，短段与所有台阶回放完整 Reference 时长。
            shown=min(length,401) if case in ("D1_5","D1_10") else length
            limits=tracks[0]["ref_root"][:shown]
            side.camera.lookat[:]=(limits.min(0)+limits.max(0))/2+[.02,0.,-.34]
            side.camera.distance=max(1.65,2.15*np.ptp(limits[:,0]))
            try:
                for tick in np.minimum(np.arange(0,shown+1,2),shown-1):
                    cmd=tracks[0]["active"][tick]
                    terrain=" | first 8 s" if shown<length else ""
                    text=(f"1x | seed {seed} | t = {tick*.02:05.2f} s{terrain}"
                          f"   |   {cmd[0]:.2f} m / {cmd[1]:.2f} Hz / {cmd[2]:+.2f} rad/s")
                    img,pen=frame_base(label(meta),text,fonts)
                    center=limits[tick]+[.08,0.,-.18]
                    for i,(track,title,row) in enumerate(zip(tracks,titles,rec,strict=True)):
                        x=40+940*i
                        state=min(tick,track["last"])
                        done=row["termination"] or "completed"
                        strict=f" | strict {row['strict_matched']}/{row['planned']}" if row.get("strict_matched") else ""
                        status=f"STOP {track['last']*.02:.2f} s · {done}" if state<tick else f"{done}{strict}"
                        pen.text((x,129),f"{title}   |   {status}",fill=FOREGROUND,font=fonts[1])
                        deco=decorations(meta,track,polygons,tick,state)
                        main.camera.lookat[:]=center
                        img.paste(Image.fromarray(_draw(main,track["pose"],state,(),shadows=True,decorate=deco,follow=False)),(x,171))
                        img.paste(Image.fromarray(_draw(side,track["pose"],state,(),shadows=True,decorate=deco,follow=False)),(x,795))
                    pen.text((42,1045),"Fixed side view   |   Cyan L / amber R   |   Outlines: committed target + actual sole   |   Dots: Newton tread contact",
                             fill=SECONDARY,font=fonts[2])
                    writer.write(np.asarray(img))
                    count+=1
            finally:
                main.renderer.close()
                side.renderer.close()
            print(f"对比视频已渲染 {case}｜seed={seed}",flush=True)
    return count


def select_events(events,data,selection):
    allowed={(x["case"],str(x["seed"])) for x in selection["video_cases"]}
    valid=[row for row in events if row["case"].startswith("D2") and row.get("actual_s")
           and int(row.get("expected_tread") or 0)>0
           and (row["case"],str(row["seed"])) in allowed
           and f"{row['policy']}:{row['case']}:{row['seed']}:info" in data
           and f"{row['policy']}:{row['case']}:{row['seed']}:event{row['event']}:frame" in data]
    chosen={}
    for policy in ("m75_j5500",selection["policy"]):
        pool=[e for e in valid if e["policy"]==policy]
        for outcome in ("0","1"):
            for direction in ("up","down"):
                candidates=[e for e in pool if e["strict_matched"]==outcome and f"_{direction}_" in e["case"]]
                if candidates:
                    event=max(candidates,key=lambda e:(("tilt" in e["reasons"] or "height" in e["reasons"])
                                    if outcome=="0" else (e["foot"]=="right"),
                                    abs(float(e["orientation_error_deg"]))))
                    chosen[policy,event["case"],event["seed"],event["event"]]=event
    return chosen.values()


def chart(pen,x,y,w,h,series,ix,threshold,unit,title,fonts):
    top=max(threshold*1.15,float(np.nanmax(np.abs(series)))*1.08,1e-6)
    coords=lambda i,v:(x+i*w/max(1,len(series)-1),y+h-np.clip(v/top,-1,1)*h)
    pen.text((x,y-32),f"{title}  {series[ix]:.1f} {unit}",font=fonts[1],fill=FOREGROUND)
    pen.line((x,y+h,x+w,y+h),fill="#7795a4",width=1)
    for lim in (threshold,):
        pen.line((coords(0,lim),coords(len(series)-1,lim)),fill="#c78558",width=2)
    points=[coords(i,abs(v)) for i,v in enumerate(series) if np.isfinite(v)]
    if len(points)>1:
        pen.line(points,fill="#8cd5eb",width=3)
    a,_=coords(ix,0)
    pen.line((a,y,a,y+h),fill="#e9eef1",width=2)


def diagnostic_video(path,robot,polygons,data,selection,events,fonts):
    meta={(x["case"],str(x["seed"])):x for x in selection["video_cases"]}
    chosen=list(select_events(events,data,selection))
    if not chosen:
        raise ValueError("诊断视频没有真实触地事件")
    count=0
    with VideoWriter(path,WIDTH,HEIGHT,FPS) as writer:
        for e in chosen:
            case,seed,policy=e["case"],e["seed"],e["policy"]
            scene_meta=meta[case,seed]
            track=read_track(data,policy,case,seed)
            prefix=f"{policy}:{case}:{seed}:event{e['event']}:"
            trace={k:data[prefix+k] for k in ("frame","target","sole","orientation_deg","height_mm","edge_force",
                                             "tread_force","area","scheduled_contact")}
            foot=int(e["foot"]=="right")
            plan=int(round(float(e["touch_s"])/.02))
            touch=int(round(float(e["actual_s"])/.02))
            camera=[]
            for size,azimuth in (((1060,539),127.),((740,539),90.)):
                s=_Scene(robot,azimuth,(0.,0.),size,model=terrain_model(robot,scene_meta["surface"],scene_meta["levels"]))
                style_view(s,side=azimuth==90.)
                s.camera.distance=.79 if azimuth!=90. else 1.32
                s.camera.elevation=-13. if azimuth!=90. else -4.
                s.camera.lookat[:]=trace["target"][len(trace["target"])//2]+[0.,0.,.13 if azimuth!=90. else .24]
                camera.append(s)
            outcome="PASS" if e["strict_matched"]=="1" else f"FAIL  {e['reasons']}"
            name="M7.5 J5500" if policy=="m75_j5500" else f"M7.6 J{selection['joint']}"
            try:
                for i,tick in enumerate(trace["frame"]):
                    stamp=(tick-touch)*20
                    text=(f"{name}  |  0.5x  |  {e['foot']} foot  |  seed {seed}  |  "
                          f"planned {plan*.02:.2f} s / Newton {touch*.02:.2f} s  |  {stamp:+.0f} ms")
                    img,pen=frame_base(label(scene_meta),text,fonts)
                    active="stance" if trace["scheduled_contact"][i] else "swing"
                    pen.text((42,124),f"{outcome}  |  Reference {active}  |  target tread {e['expected_tread']} / measured {e['contact_tread']}",
                             fill=FOREGROUND,font=fonts[1])
                    # 目标姿态固定使用严格评分的计划触地节点。
                    deco=decorations(scene_meta,track,polygons,plan,int(tick),foot_focus=foot)
                    for s,x in zip(camera,(42,1138),strict=True):
                        img.paste(Image.fromarray(_draw(s,track["pose"],int(tick),(),shadows=True,decorate=deco,follow=False)),(x,169))
                    pen.text((42,722),"Reference colored normal / actual white normal / Newton contact point",fill=SECONDARY,font=fonts[2])
                    pen.text((1138,722),"Fixed side view",fill=SECONDARY,font=fonts[2])
                    for k,values in enumerate(((trace["orientation_deg"],8.,"deg","SO(3) orientation"),
                                               (trace["height_mm"],9.,"mm","Height above target tread"),
                                               (trace["edge_force"],100.,"N","Newton riser force"))):
                        series,threshold,unit,title=values
                        chart(pen,42+630*k,805,566,143,series,i,threshold,unit,title,fonts)
                    pen.text((42,983),f"Target area {trace['area'][i]*100:.1f}% (min 90%)   |   Newton tread load {trace['tread_force'][i,int(e['expected_tread'])]:.0f} N"
                              "   |   Orange lines mark original evaluation limits",fill=FOREGROUND,font=fonts[2])
                    writer.write(np.asarray(img))
                    count+=1
            finally:
                for s in camera:
                    s.renderer.close()
    print(f"诊断视频覆盖 {len(chosen)} 次真实触地",flush=True)
    return count


def check_frames(path, count, diagnostic):
    """完整解码后再抽查两侧机器人画面及慢放图表的像素。"""
    for frame in (0,count//2,count-1):
        data=subprocess.check_output(["ffmpeg","-v","error","-ss",f"{frame/FPS:.3f}","-i",str(path),
                                      "-frames:v","1","-vf","scale=240:136","-f","rawvideo","-pix_fmt","rgb24","-"])
        image=np.frombuffer(data,dtype=np.uint8).reshape(136,240,3)
        regions=(image[24:84,7:126],image[24:84,146:232],image[103:122,6:233]) if diagnostic else (
            image[25:94,7:116],image[25:94,126:233],image[102:126,7:233])
        if any(float(a.astype(float).std(axis=(0,1)).mean())<5. for a in regions):
            raise ValueError(f"抽查帧的机器人画面或图表为空：{path.name} frame={frame}")


def render(args,cfg):
    del cfg
    root=args.output
    selection=json.loads((root/"selection.json").read_text())
    with (root/"final.csv").open() as f:
        trials=list(csv.DictReader(f))
    with (root/"final_touchdowns.csv").open() as f:
        events=list(csv.DictReader(f))
    robot=RobanModel()
    collision=CollisionDiagnostics(robot)
    geometry=SupportGeometry.from_collision(collision,NominalReference.from_model(robot,collision).sole_offset)
    fonts=(ImageFont.truetype(BOLD,38),ImageFont.truetype(BOLD,23),ImageFont.truetype(FONT,20))
    videos=root/"videos"
    videos.mkdir(exist_ok=True)
    with np.load(root/"final_rollouts.npz") as data, TemporaryDirectory(prefix=".m76_video_",dir=videos) as tmp:
        for name,renderer,rows in (("policy_comparison",policy_video,trials),("contact_diagnostics",diagnostic_video,events)):
            path=Path(tmp)/f"{name}.mp4"
            count=renderer(path,robot,geometry.local_polygons,data,selection,rows,fonts)
            _check_video(path,WIDTH,HEIGHT,count)
            check_frames(path,count,name=="contact_diagnostics")
            path.replace(videos/path.name)
            print(f"{name} 完整解码通过｜{count} 帧｜{count/FPS:.2f} s",flush=True)
