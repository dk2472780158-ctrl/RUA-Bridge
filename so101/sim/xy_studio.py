"""Replay the same simulated slip under the original and two-axis policies."""
from recovery_studio import Compare,tk,MINT,GOLD
from recover_xy import calibrate,pair


class XYStudio(Compare):
    heading='滑落后重抓   /   单轴与双轴定位'
    options=[('起点 Y',['+5 mm','0 mm','−5 mm']),('改抓',['蓝块','绿块']),
             ('观测',['延迟 350 ms','正常']),('执行等待',['150 ms','5 ms','300 ms'])]
    note='两侧在改令前轨迹一致。红块滑落后，需重新夹起并放回原点 15 mm 内，再把新目标稳定放入白盒。此处使用仿真相机标定。'

    def load(self,event=None):
        self.stop()
        if not hasattr(self,'calibration'):
            self.calibration=calibrate(self.b,self.renderer)
        y,goal,signal,delay=(w.current() for w in self.opts)
        self.runs=pair(self.b,self.renderer,self.calibration['H'],['blue','green'][goal],
                       (0,[5,0,-5][y]),[.15,.005,.30][delay],
                       fault=['delay','none'][signal],replay=True)
        for i,(r,frames) in enumerate(self.runs):
            title,_,_,summary=self.panels[i]
            title.config(text=['单轴经验修正','双轴平面定位'][i]+'    /    '+('通过' if r['success'] else '失败'),
                         fg=MINT if r['success'] else GOLD)
            xy=r['correction_mm']
            shift=f"Y 修正 {xy[1]:+.1f} mm" if xy else "Y 修正 0 mm"
            summary.config(text=shift+f"   ·   最终偏移 {r['red_drift_mm']:.1f} mm   ·   "+
                           ('重抓提起' if r['recovery_lifted'] else '未提起'))
        self.at=round(self.runs[0][0]['switch_s']/self.b.dt)-1
        self.last=max(len(f) for _,f in self.runs)-1
        self.scale.config(to=self.last)
        self.seek(self.at-140)


if __name__=='__main__':
    root=tk.Tk()
    from field_bench import current
    XYStudio(root,scene=current())
    root.mainloop()
