"""Run the preregistered extended study; completed episodes are atomic/resumable."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
CODE=Path(__file__).resolve().parent
REPO=ROOT/'sources/dreamer_v4_restored'
for key,value in dict(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        TORCHINDUCTOR_COMPILE_THREADS='1',WANDB_MODE='disabled',
        MUJOCO_GL='glfw' if sys.platform=='darwin' else 'osmesa',
        DREAMER_TMP_DIR=str(ROOT/'.cache/dreamer_tmp'),
        MPLCONFIGDIR=str(ROOT/'.cache/matplotlib')).items():
    if key == 'MUJOCO_GL':
        os.environ.setdefault(key, value)
    else:
        os.environ[key]=value

from protocol import Job, design, document, fingerprint
from interaction import Interaction
from controller import Controller


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def atomic(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=1)+'\n')
    temporary.replace(path)


def assets():
    manifest=json.loads((ROOT/'artifacts/restored_source.json').read_text())
    for name,digest in manifest['files'].items():
        assert sha(REPO/name)==digest, name
    weights=json.loads((ROOT/'artifacts/weights.json').read_text())
    for entry in weights['files']:
        path = ROOT/'weights/dreamer-v4'/entry['file']
        if not path.is_file() or sha(path) != entry['sha256']:
            raise SystemExit(f'Checkpoint missing or invalid: {entry["file"]}. Run python tools/fetch_weights.py.')
    return dict(source=manifest,weights_revision=weights['weights_revision'],weights=weights['files'])


class Backend:
    def __init__(self):
        sys.path.insert(0,str(REPO))
        import torch
        from dynamics import evaluate_env as ev
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.torch,self.ev=torch,ev
        weights=ROOT/'weights/dreamer-v4/ball_in_cup/corrected'
        options=ev.build_parser().parse_args(['--tokenizer-ckpt',str(weights/'tokenizer.pt'),
            '--phase2-ckpt',str(weights/'phase2/draw10_epoch40.pt'),
            '--phase3-ckpt',str(weights/'phase3/draw10_seed1_final.pt'),'--device','cpu'])
        self.trainer,self.cfg,self.device,_=ev.setup_world_model(options)
        self.policies={'bc':ev.snapshot_policy(self.trainer)}
        ev.load_policy_head(self.trainer,options.phase3_ckpt,self.device)
        self.policies['phase3']=ev.snapshot_policy(self.trainer)
        self.selected='phase3'
        self.signal=1-self.cfg.tau_ctx

    def select(self,policy):
        if policy!='random' and policy!=self.selected:
            self.ev.restore_policy_head(self.trainer,self.policies[policy])
            self.selected=policy

    def epsilon(self):
        return self.torch.randn(1,1,self.cfg.num_latent_tokens,self.cfg.latent_input_dim)

    def encode(self,image):
        x=self.ev.DMCEnvWrapper.preprocess(image)[None,None]
        return self.trainer.model.encode_frames(x)

    def combine(self,clean,epsilon):
        tau=self.torch.full((1,1,1,1),self.signal)
        return (1-tau)*epsilon+tau*clean

    def _inputs(self,context,actions):
        import numpy as np
        torch=self.torch
        z=torch.cat(context,dim=1)
        tau=torch.full((1,len(context)),self.signal)
        d=torch.full_like(tau,1/self.cfg.K_max)
        a=torch.from_numpy(np.stack(actions)).float()[None] if len(actions) else None
        return z,tau,d,a

    def read_action(self,context,actions):
        z,tau,d,a=self._inputs(context,actions)
        output=self.trainer.model(z,a,tau,d,use_agent_tokens=True)
        h=output.agent_out[:,-1]
        return self.trainer.policy_head.act(h,readout='sample').reshape(-1).float().numpy()

    def forecast(self,context,actions,seed):
        from imagination.rollout import denoise_one_frame
        z,tau,d,a=self._inputs(context,actions)
        # Prediction sampling must not shift the acting-policy random stream.
        with self.torch.random.fork_rng(devices=[]):
            self.torch.manual_seed(seed)
            clean,_=denoise_one_frame(self.trainer.model,z,tau,d,a,K=1)
        assert self.torch.isfinite(clean).all(), 'Nonfinite imagined latent'
        # The helper's agent state precedes its final denoising update. Recompute
        # acting features from the completed latent in read_action, not from h_new.
        return clean


def episode(backend,job,max_steps=0):
    import numpy as np
    backend.select(job.policy)
    backend.torch.manual_seed(job.seed)
    env=backend.ev.DMCEnvWrapper(seed=job.seed,action_repeat=2)
    channel=Interaction(env,job.condition,job.level,job.seed,job.repeat)
    controller=Controller(backend,job.mode,job.seed,window=backend.cfg.context_length)
    random=np.random.default_rng(job.seed)
    commands,applied,rewards,metadata=[],[],[],[]
    started=time.perf_counter()
    try:
        packet=channel.reset()
        with backend.torch.inference_mode():
            for t in range(max_steps or 500):
                if job.policy=='random':
                    command=random.uniform(env.action_spec.minimum,env.action_spec.maximum).astype(np.float32)
                    info=dict(context_length=0,received_stamp=packet.stamp,
                              observation_age=t-packet.stamp,forecast_calls=0)
                else:
                    command,info=controller.action(packet,t,commands)
                packet,reward,done,command,executed=channel.step(command)
                commands.append(command.copy())
                applied.append(executed.copy())
                rewards.append(float(reward))
                metadata.append(info)
                if done:
                    break
        result=dict(job=asdict(job),key=job.key,length=len(rewards),return_=sum(rewards),
            caught=any(r>0 for r in rewards),rewards=rewards,
            commands=np.asarray(commands).tolist(),executed_actions=np.asarray(applied).tolist(),
            delivery=metadata,forecast_calls=controller.calls,
            control_timestep=env.env.control_timestep(),decision_timestep=env.env.control_timestep()*2,
            wall_seconds=time.perf_counter()-started)
        assert result['length']==(max_steps or 500)
        assert 0<=result['return_']<=1000
        return result
    finally:
        channel.close()


BACKEND=None
OUTPUT=None
IDENTITY=None
MAX_STEPS=0


def initialize(output,identity,max_steps):
    global BACKEND,OUTPUT,IDENTITY,MAX_STEPS
    OUTPUT=Path(output)
    IDENTITY=identity
    MAX_STEPS=max_steps
    BACKEND=Backend()


def validate_record(record,job,identity,max_steps):
    import numpy as np
    assert record['identity']==identity and record['job']==asdict(job)
    assert record['length']==(max_steps or 500)
    assert len(record['rewards'])==len(record['delivery'])==record['length']
    assert len(record['commands'])==len(record['executed_actions'])==record['length']
    assert sum(record['rewards'])==record['return_']
    assert record['caught']==(record['return_']>0)
    assert 0<=record['return_']<=1000
    assert np.isfinite(record['commands']).all() and np.isfinite(record['executed_actions']).all()
    for t,row in enumerate(record['delivery']):
        assert 0<=row['received_stamp']<=t
        assert row['observation_age']==t-row['received_stamp']
        if job.mode=='single_frame':
            assert row['context_length']==1
    delay=int(job.level) if job.condition=='action_delay' else 0
    if delay:
        np.testing.assert_array_equal(record['executed_actions'][:delay],np.zeros((min(delay,record['length']),2)))
        np.testing.assert_array_equal(record['executed_actions'][delay:],record['commands'][:-delay])
    else:
        np.testing.assert_array_equal(record['executed_actions'],record['commands'])


def execute(spec):
    job=Job(**spec)
    path=OUTPUT/'episodes'/f'{job.key}.json'
    record=episode(BACKEND,job,MAX_STEPS)
    record['identity']=IDENTITY
    validate_record(record,job,IDENTITY,MAX_STEPS)
    atomic(path,record)
    return dict(key=job.key,return_=record['return_'],wall_seconds=record['wall_seconds'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/extended')
    parser.add_argument('--seeds',type=int,default=10)
    parser.add_argument('--seed-start',type=int,default=100)
    parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--max-steps',type=int,default=0)
    args=parser.parse_args()
    assert args.seeds>0 and args.repeats>0 and args.workers>0 and args.max_steps>=0
    output=args.output.resolve()
    (output/'episodes').mkdir(parents=True,exist_ok=True)
    spec=document(args.seeds,args.seed_start,args.repeats,args.max_steps)
    spec['assets']=assets()
    spec['code']={name:sha(CODE/name) for name in ['protocol.py','interaction.py','controller.py','runner.py']}
    spec['runtime']=dict(platform=platform.platform(),python=sys.version,
        packages={name:importlib.metadata.version(name) for name in
                  ['torch','numpy','scipy','mujoco','dm-control','pillow']})
    identity=fingerprint(spec)
    manifest=output/'protocol.json'
    if manifest.exists():
        assert fingerprint(json.loads(manifest.read_text()))==identity, 'Protocol/runtime changed; choose a new output'
    else:
        atomic(manifest,spec)
    all_jobs=[Job(**value) for value in spec['jobs']]
    assert len({j.key for j in all_jobs})==len(all_jobs)
    pending=[]
    for job in all_jobs:
        path=output/'episodes'/f'{job.key}.json'
        if path.exists():
            validate_record(json.loads(path.read_text()),job,identity,args.max_steps)
        else:
            pending.append(job)
    completed=len(all_jobs)-len(pending)
    started=time.perf_counter()
    status=dict(status='running',identity=identity,expected=len(all_jobs),completed=completed,
                workers=args.workers,started_at=datetime.now(timezone.utc).isoformat())
    atomic(output/'status.json',status)
    print(json.dumps(status),flush=True)
    try:
        if pending:
            with ProcessPoolExecutor(max_workers=args.workers,
                    mp_context=multiprocessing.get_context('spawn'),initializer=initialize,
                    initargs=(str(output),identity,args.max_steps)) as pool:
                futures={pool.submit(execute,asdict(job)):job for job in pending}
                try:
                    for future in as_completed(futures):
                        result=future.result()
                        completed+=1
                        status.update(completed=completed,last=result,wall_seconds=time.perf_counter()-started)
                        atomic(output/'status.json',status)
                        print(json.dumps(dict(completed=completed,total=len(all_jobs),**result)),flush=True)
                except BaseException:
                    for future in futures:
                        future.cancel()
                    pool.shutdown(wait=True,cancel_futures=True)
                    raise
        status.update(status='complete',completed=completed,finished_at=datetime.now(timezone.utc).isoformat())
        atomic(output/'status.json',status)
        assert completed==len(all_jobs)
    except BaseException:
        status.update(status='failed',error=traceback.format_exc())
        atomic(output/'status.json',status)
        raise


if __name__=='__main__':
    main()
