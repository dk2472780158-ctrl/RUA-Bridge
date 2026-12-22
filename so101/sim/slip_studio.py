from recovery_studio import Compare,tk,MINT,GOLD,np
from slip import episode

class SlipStudio(Compare):
    heading='滑落恢复与重新观察'
    options=[('红块',['滑落','抓住','抓空']),('改抓',['蓝块','绿块']),
             ('对比',['沿用反馈','每次复查','转腕方向对照']),('观测',['延迟350ms','短暂遮挡','正常'])]
    note='左侧对照，右侧按需复查。显示仿真全景，遮挡仅作用于观测。转腕对照固定滑落，左右分别 +90° 和 −90°。通过表示最终恢复成功。'

    def load(self,event=None):
        self.stop()
        scene,goal,compare,signal=[w.current() for w in self.opts]
        biased=compare==2
        if biased:
            scene=0
            self.opts[0].current(0)
        self.opts[0].configure(state='disabled' if biased else 'readonly')
        self.runs=[]
        for i,mode in enumerate((['reuse','always','old_wrist'][compare],'active')):
            r,f=episode(self.b,self.renderer,mode,['slip','held','empty'][scene],
                        ['blue','green'][goal],['delay','occlusion','none'][signal],
                        y=-5 if biased else None)
            self.runs.append((r,f))
            title,_,_,summary=self.panels[i]
            label=('转腕 +90°' if biased else self.opts[2].get()) if not i else ('转腕 −90°' if biased else '按需复查')
            title.config(text=label+'   /   '+('通过' if r['success'] else '失败'),fg=MINT if r['success'] else GOLD)
            red='重抓抬起' if r['recovery_lifted'] else ('已滑落' if r['pre_switch_drop'] else '未滑落')
            wall='自碰撞' if r['self_contact'] else '碰盒壁' if r['finger_wall_phases'] else '指尖未碰壁'
            summary.config(text=f"{red}   ·   {wall}   ·   红块偏移 {r['red_drift_mm']:.1f} mm   ·   {r['duration_s']:.2f} s")
        self.at=round(r['switch_s']/self.b.dt)-1
        assert all(np.array_equal(a[2],b[2]) for a,b in zip(self.runs[0][1][:self.at+1],self.runs[1][1][:self.at+1]))
        self.last=max(len(f) for _,f in self.runs)-1
        self.scale.config(to=self.last)
        self.seek(self.at-140)

if __name__=='__main__':
    root=tk.Tk()
    SlipStudio(root)
    root.mainloop()
