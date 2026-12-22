"""Classify the 57-tick positive wrist roll only. No permission to chain moves."""
import math


class RollProgress:
    def __init__(self,start,goal):
        if goal-start!=57 or not 0<=start<goal<=4095:
            raise ValueError('Unexpected wrist trial')
        self.start,self.goal=start,goal
        self.best=start
        self.last_progress=0.
        self.previous=None
        self.tail=[]

    def update(self,t,x):
        if (not math.isfinite(t) or t<0 or type(x)!=int or
                (self.previous is not None and t<=self.previous)):
            raise ValueError('Invalid sample')
        if not self.start-4<=x<=self.goal+3:
            raise RuntimeError('Unexpected displacement')
        if t>1.8 or t-self.last_progress>.25:
            raise RuntimeError('Wrist timeout')
        if x>self.best+1:
            self.best=x
            self.last_progress=t
        if self.previous is not None and t-self.previous>.06:
            self.tail.clear()
        self.previous=t
        if x>=self.goal-2:
            return 'target_band'
        if x<self.goal-4:
            self.tail.clear()
            return None
        self.tail.append((t,x))
        if len(self.tail)>=6 and t-self.tail[0][0]>=.12:
            return 'near_target_stable'
        return None
