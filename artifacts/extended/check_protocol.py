"""Independent golden-sequence checks, with no simulator/checkpoint required."""
from types import SimpleNamespace
import numpy as np
from interaction import Interaction, Packet, damage
from controller import Controller


class World:
    action_dim=2
    def __init__(self):
        self.env=self
        self.applied=[]
        self.time=0
    def reset(self):
        self.time=0
        return np.full((8,8,3),0,dtype=np.uint8)
    def clip_action(self,a):
        return np.clip(a,-1,1).astype(np.float32)
    def step(self,a):
        self.applied.append(np.array(a))
        self.time+=1
        return np.full((8,8,3),self.time,dtype=np.uint8),0.,False
    def close(self):
        pass


def test_delivery():
    for condition in ['clean','observation_delay','action_delay','dropout','gaussian','blur','occlusion']:
        channel=Interaction(World(),condition,0,100,0)
        packets=[channel.reset()]
        for _ in range(7):
            packets.append(channel.step([0,0])[0])
        assert [p.stamp for p in packets]==list(range(8)),condition
        assert [int(p.image[0,0,0]) for p in packets]==list(range(8)),condition
    channel=Interaction(World(),'observation_delay',2,100,0)
    stamps=[channel.reset().stamp]
    for _ in range(7):
        stamps.append(channel.step([0,0])[0].stamp)
    assert stamps==[0,0,0,1,2,3,4,5]
    assert channel.reset().stamp==0
    channel=Interaction(World(),'dropout',1,100,0)
    channel.reset()
    assert [channel.step([0,0])[0].stamp for _ in range(8)]==[0]*8
    channel=Interaction(World(),'action_delay',2,100,0)
    channel.reset()
    applied=[channel.step([v,0])[-1][0] for v in [.1,.2,.3,.4]]
    np.testing.assert_allclose(applied,[0,0,.1,.2])
    channel.reset()
    assert channel.step([.9,0])[-1][0]==0
    impulse=np.zeros((32,32,3),dtype=np.uint8)
    impulse[16,16,0]=255
    blurred=damage(impulse,'blur',1,np.random.default_rng(0))
    assert 0<blurred[16,16,0]<255 and blurred[16,15,0]>0
    assert np.count_nonzero(blurred[:,:,1:])==0,'Blur mixes color channels'
    solid=np.full((128,128,3),255,dtype=np.uint8)
    masked=damage(solid,'occlusion',.25,np.random.default_rng(0))
    assert np.mean(masked==0)==.25
    image=np.full((128,128,3),128,dtype=np.uint8)
    a=damage(image,'gaussian',.05,np.random.default_rng(100))
    b=damage(image,'gaussian',.05,np.random.default_rng(100))
    c=damage(image,'gaussian',.05,np.random.default_rng(101))
    assert np.array_equal(a,b) and not np.array_equal(a,c)
    assert abs(a.std()/255-.05)<.002


class ArithmeticBackend:
    """A perfect deterministic world: next state = current state + applied action."""
    def __init__(self):
        self.contexts=[]
        self.forecasts=[]
    def epsilon(self):
        return 0.
    def encode(self,image):
        return float(image[0,0,0])
    def combine(self,clean,epsilon):
        return clean
    def forecast(self,context,actions,seed):
        self.forecasts.append((list(context),np.asarray(actions).copy()))
        return context[-1]+actions[-1][0]
    def read_action(self,context,actions):
        self.contexts.append(list(context))
        return np.array([context[-1],0])


def test_prediction():
    backend=ArithmeticBackend()
    controller=Controller(backend,'forecast',100)
    # The true arithmetic path, driven by known commands, is [0,1,3,6].
    commands=[]
    delivered=[(0,0),(0,0),(0,0),(1,1)]
    expected=[0,1,3,6]
    for t,((stamp,value),truth) in enumerate(zip(delivered,expected)):
        action,metadata=controller.action(Packet(np.full((1,1,3),value),stamp),t,commands)
        assert action[0]==truth,(t,action,truth)
        assert metadata['received_stamp']<=t
        commands.append(np.array([t+1,0]))
    assert controller.calls==4,controller.calls  # 1, 1, then replay two steps after late correction.
    # A late measurement contradicts the old estimate and must replace it.
    action,_=controller.action(Packet(np.full((1,1,3),10),2),4,commands)
    assert action[0]==17,action  # observed s2=10, a2=3, a3=4.
    for mode in ['history','single_frame','forecast','timestamp_hold']:
        backend=ArithmeticBackend()
        controller=Controller(backend,mode,100)
        commands=[]
        for t in range(20):
            action,metadata=controller.action(Packet(np.full((1,1,3),t),t),t,commands)
            assert action[0]==t
            assert metadata['context_length']==(1 if mode=='single_frame' else min(t+1,16))
            commands.append(np.array([1,0]))
        assert controller.calls==0,'Fresh observations should not trigger prediction'
    hold=Controller(ArithmeticBackend(),'timestamp_hold',100)
    commands=[]
    for t in range(4):
        action,_=hold.action(Packet(np.zeros((1,1,3)),0),t,commands)
        assert action[0]==0,'Matched hold control must not advance its latent state'
        commands.append(np.array([t+1,0]))
    assert hold.calls==0
    try:
        Controller(ArithmeticBackend(),'forecast',100).action(Packet(np.zeros((1,1,3)),1),0,[])
    except AssertionError:
        pass
    else:
        raise AssertionError('Future frame accepted')
    # Long blackout exercises buffer pruning rather than only the warmup path.
    backend=ArithmeticBackend()
    controller=Controller(backend,'forecast',100)
    commands=[]
    for t in range(200):
        action,_=controller.action(Packet(np.zeros((1,1,3)),0),t,commands)
        assert action[0]==t
        commands.append(np.array([1,0]))
    assert len(controller.clean)<=65 and len(controller.epsilon)<=65


if __name__=='__main__':
    test_delivery()
    test_prediction()
    print('PASS: delivery timestamps, delay FIFO/reset, channel-wise blur, noise, mask, history ablation, causal prediction and late correction')
