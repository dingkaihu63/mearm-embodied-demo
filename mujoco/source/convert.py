"""Convert selected MeArm V1.0 DXF profiles (centimetres) into 3 mm OBJ shells.
Geometry by MeArm.io under CC BY-SA 3.0. See README for attribution."""
import math, json, argparse
from pathlib import Path
import numpy as np
import ezdxf, mapbox_earcut
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

def load(path):
    d=ezdxf.readfile(path)
    if d.units!=5: raise ValueError('Expected the official cm DXF')
    box=next(iter(d.modelspace().query('LWPOLYLINE')))
    assert np.allclose(np.ptp(np.array(box.get_points('xy')),axis=0),[30,20],atol=.001)
    def curve(h):
        entity=d.entitydb[h]
        pts=np.array([(p.x*10,p.y*10) for p in entity.flattening(.0008,segments=3)])
        return pts
    def ctr(h):
        pts=curve(h)
        return (pts.max(axis=0)+pts.min(axis=0))/2
    return curve,ctr

def extrude(poly,path):
    poly=orient(poly,sign=1)
    starts=[0]
    loops=[]
    for ring in [poly.exterior,*poly.interiors]:
        v=np.asarray(ring.coords)[:-1]
        loops.append(v)
        starts.append(starts[-1]+len(v))
    xy=np.vstack(loops)
    tris=mapbox_earcut.triangulate_float64(xy,np.array(starts[1:],np.uint32)).reshape(-1,3)
    n=len(xy); faces=[]
    with path.open('w',encoding='ascii') as f:
        f.write('# MeArm.io V1.0, CC BY-SA 3.0. Units: metre. Plate 3 mm.\n')
        for z in (-.0015,.0015):
            for x,y in xy:
                f.write(f'v {x/1000:.9f} {y/1000:.9f} {z:.7f}\n')
        for a,b,c in tris:
            faces += [(c,b,a),(n+a,n+b,n+c)]
        for a,b in zip(starts,starts[1:]):
            for i in range(a,b):
                j=a if i+1==b else i+1
                faces += [(i,j,j+n),(i,j+n,i+n)]
        for a,b,c in faces:
            f.write(f'f {a+1} {b+1} {c+1}\n')
    from collections import Counter
    counts=Counter(tuple(sorted((i,j))) for tri in faces for i,j in zip(tri,[tri[1],tri[2],tri[0]]))
    assert all(v==2 for v in counts.values()),path
    return len(faces)

def build(src,out):
    curve,ctr=load(src)
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    data={}
    def make(name,outer,holes,origin=None,tip=None,rotate=0):
        pts=curve(outer)
        anchor=ctr(origin) if origin else (pts.min(0)+pts.max(0))/2
        phi=math.atan2(*(ctr(tip)-anchor)[::-1]) if tip else 0
        angle=phi-rotate*math.pi/180
        rot=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
        def shape(h):
            return (curve(h)-anchor)@rot
        poly=Polygon(shape(outer),[shape(h) for h in holes])
        if not poly.is_valid:
            from shapely.validation import explain_validity
            print('source issue',name,explain_validity(poly))
            fixed=poly.buffer(0)
            assert fixed.geom_type=='Polygon' and abs(poly.area-fixed.area)<.1, (name, poly.area,fixed.area)
            print('removed area delta mm2',round(abs(poly.area-fixed.area),8))
            poly=fixed
        poly=poly.simplify(.018,preserve_topology=True)
        faces=extrude(poly,out/(name+'.obj'))
        data[name]=dict(handle=outer,hole_handles=holes,faces=faces,area_mm2=round(poly.area,2),
            span_mm=round(float(np.linalg.norm(ctr(tip)-anchor)),4) if tip else None,
            bounds_mm=[round(x,3) for x in poly.bounds])
        print(name,data[name])
    make('link17','102',['103','104'],'103','104')
    make('link10','FD',['10B','101','FE'],'10B','FE')
    make('link16','144',['142','141','143'],'141','143')
    make('link13','79',['8D','8E','89'],'8D','89')
    make('parallel','163',['161','162'],'162','161')
    make('platform','7D',['7E','7F','80','81','82','83','84','85','13D','13E','13F','140'],rotate=90)
    make('finger28','148',['149'],'149',rotate=180)
    make('finger27','157',['156'],'156')
    make('crank','10C',['10E','10F'],'10E','10F')
    make('triangle','14A',['14B','14C','14D'],'14B','14C')
    (out/'measurements.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dxf',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    build(args.dxf,args.out)
