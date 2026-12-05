"""Causal image delivery and action FIFO, independent of any learned model."""
from collections import deque
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Packet:
    image: np.ndarray
    stamp: int


def damage(image, kind, level, rng):
    if kind == 'gaussian':
        return np.rint(np.clip(image.astype(float)+rng.normal(0,255*level,image.shape),0,255)).astype(np.uint8)
    if kind == 'blur' and level:
        from scipy.ndimage import gaussian_filter
        return np.rint(np.clip(gaussian_filter(image.astype(float), sigma=(level,level,0),
                                               mode='reflect',truncate=4.),0,255)).astype(np.uint8)
    if kind == 'occlusion':
        result=image.copy()
        height,width=image.shape[:2]
        side=round(np.sqrt(level)*min(height,width))
        top,left=(height-side)//2,(width-side)//2
        result[top:top+side,left:left+side]=0
        return result
    return image.copy()


class Interaction:
    def __init__(self, env, condition, level, seed, repeat):
        self.env,self.condition,self.level=env,condition,level
        self.rng=np.random.default_rng(100000+seed+10000*repeat)
        self.delay=int(level) if condition=='observation_delay' else 0
        self.action_delay=int(level) if condition=='action_delay' else 0
        self.frames=deque(maxlen=self.delay+1)
        self.queue=deque()
        self.packet=None
        self.time=0

    def reset(self):
        self.time=0
        self.frames.clear()
        self.queue=deque(np.zeros(self.env.action_dim,dtype=np.float32)
                         for _ in range(self.action_delay))
        frame=self.env.reset()
        self.frames.append(Packet(frame.copy(),0))
        self.packet=Packet(damage(frame,self.condition,self.level,self.rng),0)
        return self.packet

    def step(self, command):
        command=self.env.clip_action(command)
        self.queue.append(command.copy())
        applied=self.queue.popleft()
        image,reward,done=self.env.step(applied)
        self.time+=1
        self.frames.append(Packet(image.copy(),self.time))
        if self.condition=='observation_delay':
            self.packet=self.frames[0]
        elif self.condition=='dropout':
            if self.rng.random()>=self.level:
                self.packet=Packet(image.copy(),self.time)
        else:
            self.packet=Packet(damage(image,self.condition,self.level,self.rng),self.time)
        assert self.packet.stamp<=self.time
        return self.packet,reward,done,command,applied

    def close(self):
        self.env.env.close()
