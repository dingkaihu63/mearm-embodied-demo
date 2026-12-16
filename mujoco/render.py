"""Encode a video from the MuJoCo renderer. Run after installing the optional dependencies."""
from pathlib import Path
import subprocess,sys,os,math
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import demo as s
mj=s.mj
W,H,FPS=1280,720,30
def ffmpeg_bin():
    if os.environ.get('FFMPEG_EXE'):return os.environ['FFMPEG_EXE']
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()
@lru_cache(None)
def font(size,bold=False):
    f='msyhbd.ttc' if bold else 'msyh.ttc'
    path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/f
    if not path.exists(): path=os.environ['MEARM_FONT']
    return ImageFont.truetype(str(path),size)
def xy(d,point):
    z=d.cam_xmat[0].reshape((3,3)).T@(point-d.cam_xpos[0])
    factor=H/2/math.tan(math.radians(33)/2)/-z[2]
    return int(W/2+z[0]*factor),int(H/2-z[1]*factor)+80
def paint(im,d,t):
    canvas=Image.new('RGB',(W,H+148),'#111f2a')
    canvas.paste(im,(0,80))
    g=ImageDraw.Draw(canvas)
    white='#f1f6fa'
    soft='#aec2d0'
    mint='#55e1c0'
    def label(pos,txt,sz=24,col=white,weight=False,anchor='lm'):
        g.text(pos,txt,fill=col,font=font(sz,weight),anchor=anchor)
    label((35,38),'MeArm',34,white,True)
    label((184,41),'V1.0',21,soft,True)
    g.line((270,23,270,57),fill='#446077',width=2)
    label((303,39),'MuJoCo  抓取仿真',26,white,True)
    phases=[(1.25,'01   对准方块'),(1.85,'02   夹紧'),(2.75,'03   提起'),(4.25,'04   转向 B 点'),(5.20,'05   放下'),(5.85,'06   松开'),(6.75,'07   撤回'),(7.2,'08   搬运完成')]
    label((1240,39),next(v for end,v in phases if t<=end),26,mint,True,'rm')
    for name,sg,color in [('A',-1,'#c8dbe7'),('B',1,mint)]:
        p=np.array([s.R*math.cos(s.B)+.033,sg*s.R*math.sin(s.B)+.009,.0002])
        x,y=xy(d,p)
        g.ellipse((x-17,y-17,x+17,y+17),fill='#192e40',outline=color,width=2)
        label((x,y-1),name,20,color,True,'mm')
    h=max(0,(d.body("block").xpos[2]-.01201)*1000)
    g.rectangle((0,800,W,803),fill='#2f4757')
    g.rectangle((0,800,int(W*min(1,t/7.05)),803),fill=mint)
    label((35,833),'方块抬升',21,soft)
    label((147,833),f'{h:4.1f} mm',25,'#ffb35b',True)
    label((452,833),'方块质量',21,soft)
    label((566,833),'8 g',24,white,True)
    label((1240,833),f'{t:4.2f} s    /    7.10 s',22,white,True,'rm')
    return canvas
def main():
    m,d=s.start()
    cmd=[str(ffmpeg_bin()),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H+148}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-preset','fast','-movflags','+faststart',str(s.D/'MeArm.mp4')]
    with mj.Renderer(m,height=H,width=W) as renderer,subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        idx=0
        def draw(m,d,i):
            nonlocal idx
            if i!=round(idx/FPS/m.opt.timestep): return
            renderer.update_scene(d,camera='overview')
            pic=paint(Image.fromarray(renderer.render()),d,i*m.opt.timestep)
            if idx==103: pic.save(s.D/'preview.png')
            enc.stdin.write(pic.tobytes())
            idx+=1
        metrics=s.run(False,draw,(m,d))
        enc.stdin.close()
        if enc.wait()!=0 or idx!=213: raise RuntimeError('Video encoding failed')
        print('Frames',idx,metrics)
if __name__=='__main__':
    main()
