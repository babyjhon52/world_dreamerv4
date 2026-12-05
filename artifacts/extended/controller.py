"""Frozen-policy history ablation and timestamp-aware latent prediction.

No simulator or true frame is available to this controller. Its only inputs
are delivered packets, their acquisition timestamps, and its own commands.
"""
class Controller:
    def __init__(self, backend, mode, seed, window=16):
        self.backend,self.mode,self.seed,self.window=backend,mode,seed,window
        self.raw={}
        self.clean={}
        self.epsilon={}
        self.last_observed=-1
        self.calls=0

    def action(self, packet, time, commands):
        assert packet.stamp<=time
        assert len(commands)==time
        self.epsilon[time]=self.backend.epsilon()
        if self.mode not in ['forecast','timestamp_hold']:
            latent=self.backend.encode(packet.image)
            self.raw[time]=self.backend.combine(latent,self.epsilon[time])
            start=time if self.mode=='single_frame' else max(0,time-self.window+1)
            context=[self.raw[i] for i in range(start,time+1)]
        else:
            assert packet.stamp>=self.last_observed, 'This protocol requires ordered delivery'
            if packet.stamp>self.last_observed:
                self.clean[packet.stamp]=self.backend.encode(packet.image)
                self.last_observed=packet.stamp
                first=packet.stamp+1
            else:
                first=time
            for target in range(first,time+1):
                begin=max(0,target-self.window+1)
                context=[self.backend.combine(self.clean[i],self.epsilon[i])
                         for i in range(begin,target)]
                # Includes the command that caused the transition to target.
                actions=commands[begin:target]
                assert len(context)==len(actions)>0
                prediction_seed=3000000+self.seed*1000000+time*1000+target
                if self.mode=='forecast':
                    self.clean[target]=self.backend.forecast(context,actions,prediction_seed)
                    self.calls+=1
                else:
                    self.clean[target]=self.clean[target-1]
            start=max(0,time-self.window+1)
            context=[self.backend.combine(self.clean[i],self.epsilon[i])
                     for i in range(start,time+1)]
        result=self.backend.read_action(context,commands[start:time])
        assert len(context)==len(commands[start:time])+1
        metadata=dict(context_length=len(context), observation_age=time-packet.stamp,
                      received_stamp=packet.stamp, forecast_calls=self.calls)
        for buffer in [self.raw,self.clean,self.epsilon]:
            for key in list(buffer):
                if key<time-max(64,self.window*2):
                    del buffer[key]
        return result,metadata
