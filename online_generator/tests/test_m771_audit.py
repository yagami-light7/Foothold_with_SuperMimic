"""课程匹配、历史覆盖边界与提前触地计数。"""

from roban_motion.m771_audit import matches,phase_bounds,touchdown


def test_course_boundaries_and_phase():
    ref=dict(surface=(0.,0.,0.,0.,0.,.3,.02),levels=(0,2),profile=(),end=180,
             aims=((0,.1,0.,0.,10,30),(1,.4,0.,0.,40,60),(0,.7,0.,0.,70,90),
                   (1,.8,0.,0.,100,120),(0,.9,0.,0.,130,150)))
    cfg=dict(height_cm=[2,5],depth_cm=[25,40],levels=[2,3],variable=False)
    assert matches(dict(ref=ref,heights=(.02,.03),depths=(.25,.35)),cfg)
    assert not matches(dict(ref=ref,heights=(.02,.06),depths=(.25,.35)),cfg)
    assert phase_bounds(ref)==(0,10,40,60,70,120,150)


def test_timing_retains_unscored_and_early_end():
    events=[dict(case="D6_test",delay_s=d,strict_matched=s,reasons=r)
            for d,s,r in (("-.060","0","unload"),(".02","1",""),("","0","early_stop"))]
    row=touchdown(events,("D6",))[0]
    assert (row["planned"],row["timed"],row["strict"],row["early_stop"],row["early_60ms"])==(3,2,1,1,1)
    assert row["median_ms"]==-20.
