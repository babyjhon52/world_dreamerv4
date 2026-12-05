"""Check real-policy compatibility and RNG isolation before long evaluations."""
import json
import numpy as np
from runner import Backend, assets, episode
from protocol import Job


def main():
    assets()
    backend=Backend()
    torch=backend.torch
    checks={}
    for policy in ['phase3','bc']:
        backend.select(policy)
        class LoggedEnv(backend.ev.DMCEnvWrapper):
            def __init__(self):
                super().__init__(seed=100,action_repeat=2)
                self.commands=[]
            def step(self,action):
                self.commands.append(self.clip_action(action).copy())
                return super().step(action)
        torch.manual_seed(100)
        env=LoggedEnv()
        reference,_=backend.ev.run_episode(env,backend.trainer,backend.cfg,is_random=False,
            readout='sample',device=backend.device,max_steps=20,success_threshold=1.,
            rng=np.random.default_rng(100),collect_frames=False)
        reference_commands=np.array(env.commands)
        env.env.close()
        actual=episode(backend,Job(policy,'history','clean',0,100),20)
        np.testing.assert_array_equal(actual['commands'],reference_commands)
        np.testing.assert_array_equal(actual['rewards'],reference.actual_rewards)
        checks[f'{policy}_reference_identity']=True
        if policy=='phase3':
            forecast=episode(backend,Job(policy,'forecast','clean',0,100),20)
            np.testing.assert_array_equal(forecast['commands'],actual['commands'])
            np.testing.assert_array_equal(forecast['rewards'],actual['rewards'])
            assert forecast['forecast_calls']==0
            checks['forecast_clean_identity']=True
            hold=episode(backend,Job(policy,'timestamp_hold','clean',0,100),20)
            np.testing.assert_array_equal(hold['commands'],actual['commands'])
            np.testing.assert_array_equal(hold['rewards'],actual['rewards'])
            assert hold['forecast_calls']==0
            checks['timestamp_hold_clean_identity']=True
    # A dynamics rollout must not advance the global policy/encoder RNG.
    backend.select('phase3')
    with torch.inference_mode():
        image=np.full((128,128,3),128,dtype=np.uint8)
        clean=backend.encode(image)
        z=backend.combine(clean,backend.epsilon())
        before=torch.get_rng_state().clone()
        predicted=backend.forecast([z],[np.array([.2,-.3],dtype=np.float32)],12345)
        assert torch.equal(before,torch.get_rng_state())
        assert predicted.shape==clean.shape and torch.isfinite(predicted).all()
    checks['prediction_rng_isolated']=True
    checks['prediction_shape_finite']=True
    print('PASS:', json.dumps(checks, indent=2), flush=True)


if __name__=='__main__':
    main()
