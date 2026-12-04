"""同帧比较原踏面与带边线、阴影、侧视的显示。"""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from .collision import CollisionDiagnostics
from .m37_video import BOLD, FONT, _Scene
from .m39_media import _check_video
from .m71_experiments import terrain_model
from .m71_media import _draw, _goals, _surface
from .root import NominalReference
from .support_geometry import SupportGeometry
from roban_newton_validation.media import VideoWriter


@dataclass(frozen=True)
class RenderStyle:
    azimuth: float = 124.
    elevation: float = -29.
    camera_distance: float = 1.95
    side_azimuth: float = 90.
    ambient: float = .52
    key_light: float = .83
    edge_color: tuple = (.96, .80, .41, 1.)
    tread_color: tuple = (.42, .55, .58, 1.)
    riser_color: tuple = (.19, .33, .39, 1.)
    shadows: bool = True


CHAPTERS = (
    ("step_up_03", "Upstairs / single 3 cm step"),
    ("step_down_03", "Downstairs / single 3 cm step"),
    ("stairs_up_05", "Upstairs / 3 × 5 cm"),
    ("stairs_down_05", "Downstairs / 3 × 5 cm"),
    ("uphill_5", "Uphill / 5° slope"),
)


def _lit(scene, style):
    model = scene.model
    model.vis.quality.shadowsize = 2048
    model.vis.map.shadowclip = 4.
    model.vis.headlight.ambient[:] = style.ambient
    model.vis.headlight.diffuse[:] = .42
    model.vis.headlight.specular[:] = .02
    ids = np.flatnonzero(model.geom_bodyid == 0)
    for j, i in enumerate(ids):
        model.geom_rgba[i] = style.tread_color
        if j%2:
            model.geom_rgba[i, :3] *= .93
    if model.nlight:
        model.light_pos[0] = (-1.4, -1.6, 2.8)
        model.light_dir[0] = (.38, .46, -.80)
        model.light_diffuse[0] = style.key_light
        model.light_ambient[0] = .12
        model.light_specular[0] = .06
        model.light_castshadow[0] = style.shadows


def _geom(view, type_, size, p, rgba):
    if view.ngeom >= view.maxgeom:
        return None
    shape = view.geoms[view.ngeom]
    view.ngeom += 1
    mujoco.mjv_initGeom(shape, type_, np.asarray(size, dtype=float), np.asarray(p, dtype=float),
                        np.eye(3).ravel(), np.asarray(rgba, dtype=np.float32))
    return shape


def _segment(view, start, end, width, color):
    shape = _geom(view, mujoco.mjtGeom.mjGEOM_CAPSULE, [0.,0.,0.], [0.,0.,0.], color)
    if shape is not None:
        mujoco.mjv_connector(shape, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(start), np.asarray(end))


def _decoration(view, data, style):
    surface, bounds = data["surface"], data["limits"]
    ox, oy, z0, dx, dy, tread, rise = surface
    if tread:
        for col in range(bounds[0]+1,bounds[1]+1):
            x = ox+col*tread
            one, two = z0+(col-1)*rise, z0+col*rise
            high, low = max(one,two), min(one,two)
            # 纯 MjvScene 覆盖层，原台阶数据及物理碰撞盒完全相同。
            _geom(view, mujoco.mjtGeom.mjGEOM_BOX, [.0004,.72,(high-low)/2],
                  [x+np.sign(rise)*-.00045,0.,(high+low)/2],style.riser_color)
            _segment(view,[x,-.72,high+.00055],[x,.72,high+.00055],.0014,style.edge_color)
    color = (.54,.66,.68,.42)
    def z(x,y):
        return _surface(x,y,surface,bounds)+.0004
    for x in np.arange(-.3,1.26,.10):
        _segment(view,[x,-.65,z(x,-.65)],[x,.65,z(x,.65)],.00058,color)
    for y in np.arange(-.6,.65,.10):
        # 跨阶线分格，阶沿使用实际断点。
        cuts = [-.32, 1.40] if not tread else [-.32, *(ox+i*tread for i in range(bounds[0]+1,bounds[1]+1)),1.40]
        for a,b in zip(cuts[:-1],cuts[1:]):
            ta,tb=a+1e-6,b-1e-6
            _segment(view,[ta,y,z(ta,y)],[tb,y,z(tb,y)],.00058,color)


def render(robot, bundle, output, style=RenderStyle()):
    from PIL import Image, ImageDraw, ImageFont

    original = CollisionDiagnostics(robot)
    geometry = SupportGeometry.from_collision(original, NominalReference.from_model(robot, original).sole_offset)
    export = output/"terrain_render_comparison.mp4"
    title, label, small = (ImageFont.truetype(BOLD, 42), ImageFont.truetype(BOLD, 24), ImageFont.truetype(FONT, 21))
    width,height=1920,1080
    count=0
    with TemporaryDirectory(dir=output,prefix=".render_") as tmp:
        path=Path(tmp)/export.name
        with VideoWriter(path,width,height,25) as writer:
            for section,(name, caption) in enumerate(CHAPTERS,1):
                data=bundle[name]
                goals=_goals(robot,data,geometry)
                sizes=((644,480),(1212,897),(644,383))
                views=[]
                for angle,size in zip((126.,style.azimuth,style.side_azimuth),sizes,strict=True):
                    scene=_Scene(robot,angle,(0.,0.),size,model=terrain_model(robot,data["surface"],data["limits"]))
                    views.append(scene)
                old,new,side=views
                old.camera.distance,old.camera.elevation=1.80,-25.
                new.camera.distance,new.camera.elevation=style.camera_distance,style.elevation
                side.camera.distance,side.camera.elevation=2.37,-6.
                side.camera.lookat[:]=np.mean(data["root_position"],axis=0)+[.09,0.,-.21]
                for v in (new,side):
                    _lit(v,style)
                deco=lambda v: _decoration(v,data,style)
                follow=data["root_position"][0].copy()
                try:
                    for i in range(0,len(data["time"]),2):
                        img=Image.new("RGB",(width,height),"#131f2b")
                        pen=ImageDraw.Draw(img)
                        pen.text((26,20),f"{section:02d}    {caption}",font=title,fill="#eaf3f6")
                        pen.text((26,77),"Same M7.1 trajectory / 1× real time",font=small,fill="#b7c9d3")
                        pen.text((26,117),"M7.1 · original render",font=label,fill="#eff5f6")
                        pen.text((682,117),"M7.2 · shaded treads and risers",font=label,fill="#eff5f6")
                        pen.text((26,642),"Fixed side view",font=label,fill="#eff5f6")
                        follow=.79*follow+.21*data["root_position"][i]
                        new.camera.lookat[:]=follow+[.10,0.,-.18]
                        img.paste(Image.fromarray(_draw(old,data,i,goals)), (26,150))
                        img.paste(Image.fromarray(_draw(new,data,i,goals,shadows=style.shadows,decorate=deco,follow=False)), (682,150))
                        img.paste(Image.fromarray(_draw(side,data,i,goals,shadows=style.shadows,decorate=deco,follow=False)), (26,671))
                        status="".join(s for s,b in zip("LR",data["contact"][i]) if b)
                        pen.text((1010,79),f"{data['time'][i]:.2f} s    ·    support {status:2}    ·    Root Z {data['root_position'][i,2]:.3f} m",
                                 font=small,fill="#bfd4da")
                        pen.text((735,1021),"Cyan / left sole     Amber / right sole     Gold / tread edge",font=small,fill="#eef0ee")
                        writer.write(np.asarray(img))
                        count+=1
                finally:
                    for v in views:
                        v.renderer.close()
        _check_video(path,width,height,count)
        path.replace(export)
    print(f"五章对比视频 {count} 帧，1920×1080，25 fps",flush=True)
