"""Approximate re-framed site layout for simulation only. Never export arm targets."""
from three_blocks import current,run,ROOT,np,json,mj
from front import Front,front_camera
from field_layout import fit,project
from PIL import Image

# Approximate visible top corners after the camera was moved.
TOPS=[[[768,511],[897,494],[942,580],[805,603]],
      [[660,270],[778,269],[790,340],[660,345]],
      [[862,831],[1025,799],[1085,927],[919,960]]]
RIM=[[260,472],[608,432],[757,801],[294,891]]


def site():
    a=fit(TOPS)
    r=project(np.linalg.inv(a['top_to_pixel']),RIM)*40
    ref=current()
    red=np.asarray(ref.xy['red_block'])
    xyz=red+np.array(a['red_blue_green'])*[-40,40]
    layout=dict(zip(['red_block','blue_block','green_block'],xyz.tolist()))
    layout['white_tray']=(red+r.mean(0)*[-1,1]).tolist()
    b=Front(layout_mm=layout,tray_width_mm=90)
    return b,r,layout


def main():
    b,r,layout=site()
    result,frames=run(b)
    result.update(source='lift-site/1797963833826260000/fixed.jpg',layout_mm=layout,
                  inferred_rim_edges_mm=np.linalg.norm(r-np.roll(r,-1,axis=0),axis=1).tolist(),
                  assumptions='Estimated coplanar tops and rim. Reported tray dimensions override inconsistent rim lengths. Assumed red +X at 170 mm. No support geometry or live startup.')
    print(result)
    (ROOT/'field/three-site.json').write_text(json.dumps(result,indent=2))
    d=b.reset()
    camera=front_camera()
    camera.azimuth=140
    camera.lookat[:]=[.26,0,.025]
    camera.distance=.51
    with mj.Renderer(b.m,360,540) as renderer:
        for i,q in enumerate(frames[1::2]):
            d.qpos[:]=q
            mj.mj_forward(b.m,d)
            renderer.update_scene(d,camera=camera)
            Image.fromarray(renderer.render()).save(ROOT/f'field/site-tray-{i+1}.png')


if __name__=='__main__':
    main()
