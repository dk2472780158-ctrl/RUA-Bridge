"""Interactive goal selection on a saved scene, strictly offline."""
import tkinter as tk
from tkinter import ttk
from PIL import Image,ImageTk
from intent_demo import FIELD,detect,select


def show(folder):
    path=folder/'blue.jpg'
    with Image.open(path) as im:
        objects=detect(im)['objects']
        photo=ImageTk.PhotoImage(im.resize((864,486)))
    root.title('SO-101   /   实拍画面改令    ·    无电机控制')
    bar=ttk.Frame(root,padding=10)
    bar.pack(fill='x')
    cv=tk.Canvas(root,width=864,height=486,highlightthickness=0)
    cv.pack()
    cv.create_image(0,0,anchor='nw',image=photo)
    cv.photo=photo
    info=ttk.Label(root,padding=10)
    info.pack()
    def choose(k,name):
        cv.delete('selection')
        event=select(objects,k)
        if not event['visible']:
            info.config(text='目标或白盒不可见，已清除上一目标。')
            return
        for p,col in ((event['pixel'],'#ffe749'),(event['tray'],'#00e8d5')):
            x,y=[v*.45 for v in p]
            cv.create_oval(x-21,y-21,x+21,y+21,width=4,outline=col,tags='selection')
        info.config(text=f"当前目标   {name}   {event['pixel']} px       白盒   {event['tray']} px      ·      未发送动作")
    ttk.Label(bar,text='实拍快照  /  点击切换目标',font=('PingFang SC',16)).pack(side='left')
    for key,name in [('red','红块'),('blue','蓝块'),('green','绿块')]:
        ttk.Button(bar,text=name,command=lambda k=key,n=name:choose(k,n)).pack(side='left',padx=6)
    choose('blue','蓝块')


if __name__=='__main__':
    root=tk.Tk()
    show(max((FIELD/'intent').glob('*/blue.jpg'),key=lambda p:p.stat().st_mtime).parent)
    root.mainloop()
