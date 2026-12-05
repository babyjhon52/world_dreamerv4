"""Validate the entire extended study, then produce clustered statistics."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from protocol import Job, fingerprint
from runner import ROOT, atomic, sha, validate_record


def interval(values):
    values=np.asarray(values,dtype=float)
    assert len(values)>1
    rng=np.random.default_rng(20261108)
    indices=rng.integers(0,len(values),size=(20000,len(values)))
    return np.quantile(values[indices].mean(axis=1),[.025,.975]).tolist()


def sign_flip(values):
    values=np.asarray(values,dtype=float)
    assert len(values)<=20,'Exact test budget exceeded'
    statistic=abs(values.mean())
    extreme=0
    for start in range(0,2**len(values),65536):
        indices=np.arange(start,min(start+65536,2**len(values)),dtype=np.uint64)
        signs=2*((indices[:,None]>>np.arange(len(values),dtype=np.uint64))&1).astype(float)-1
        extreme+=int(np.sum(np.abs((signs*values).mean(axis=1))>=statistic-1e-12))
    return extreme/(2**len(values))


def holm(pvalues):
    order=np.argsort(pvalues)
    adjusted=np.zeros(len(order))
    previous=0.
    for rank,index in enumerate(order):
        previous=max(previous,min(1.,(len(order)-rank)*pvalues[index]))
        adjusted[index]=previous
    return adjusted.tolist()


def group_key(policy,mode,condition,level):
    return f'{policy}/{mode}/{condition}/{level:g}'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'runs/extended')
    parser.add_argument('--technical-smoke',action='store_true',help='Validate and summarize a short technical run')
    args=parser.parse_args()
    folder=args.input.resolve()
    protocol=json.loads((folder/'protocol.json').read_text())
    status=json.loads((folder/'status.json').read_text())
    identity=fingerprint(protocol)
    assert status['status']=='complete' and status['identity']==identity
    technical=args.technical_smoke
    assert (protocol['max_steps']>0)==technical,'Short data requires --technical-smoke; full data forbids it'
    ci=lambda x: interval(x) if len(x)>1 else [float(np.mean(x))]*2
    expected=[Job(**spec) for spec in protocol['jobs']]
    assert len(expected)==protocol['expected_episodes']==status['completed']
    records=[]
    hashes={}
    for job in expected:
        path=folder/'episodes'/f'{job.key}.json'
        record=json.loads(path.read_text())
        validate_record(record,job,identity,protocol['max_steps'])
        hashes[path.name]=sha(path)
        records.append(record)
    assert len(list((folder/'episodes').glob('*.json')))==len(expected)
    atomic(folder/'episode_sha256.json',hashes)
    rows=[]
    grouped=defaultdict(lambda:defaultdict(list))
    for record in records:
        job=record['job']
        rewarded=[i for i,r in enumerate(record['rewards']) if r>0]
        row=dict(**job,key=record['key'],return_=record['return_'],caught=int(record['caught']),
            first_reward_decision=rewarded[0]+1 if rewarded else None,
            rewarded_inner_step_fraction=record['return_']/(2*record['length']),
            mean_observation_age=float(np.mean([x['observation_age'] for x in record['delivery']])),
            forecast_calls=record['forecast_calls'],wall_seconds=record['wall_seconds'])
        rows.append(row)
        key=group_key(job['policy'],job['mode'],job['condition'],job['level'])
        grouped[key][job['seed']].append(row)
    with (folder/'episodes.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means={key:{seed:float(np.mean([r['return_'] for r in subset]))
                for seed,subset in seeds.items()} for key,seeds in grouped.items()}
    summaries=[]
    for key,seeds in grouped.items():
        example=next(iter(seeds.values()))[0]
        policy,mode,condition,level=[example[name] for name in ['policy','mode','condition','level']]
        seed_ids=sorted(seeds)
        assert seed_ids==protocol['seeds']
        base_mode='history' if mode in ['forecast','timestamp_hold'] else mode
        baseline=means[group_key(policy,base_mode,'clean',0)]
        values=np.array([means[key][seed] for seed in seed_ids])
        delta=np.array([means[key][seed]-baseline[seed] for seed in seed_ids])
        catches=np.array([np.mean([r['caught'] for r in seeds[seed]]) for seed in seed_ids])
        summaries.append(dict(key=key,policy=policy,mode=mode,condition=condition,level=level,
            n_seeds=len(seed_ids),n_episodes=sum(len(r) for r in seeds.values()),
            seed_returns={str(seed):[r['return_'] for r in seeds[seed]] for seed in seed_ids},
            seed_means=values.tolist(),mean=float(values.mean()),sd_seed_mean=float(values.std(ddof=1)) if len(values)>1 else None,
            mean_ci95=ci(values),catch_rate=float(catches.mean()),catch_ci95=ci(catches),
            paired_delta=delta.tolist(),delta_mean=float(delta.mean()),delta_ci95=ci(delta),
            retention_ratio=float(values.mean()/np.mean(list(baseline.values())))
                if np.mean(list(baseline.values())) else None))
    atomic(folder/'summary.json',summaries)
    comparisons=[]
    families=[('single_minus_history','phase3','single_frame','phase3','history'),
              ('forecast_minus_history','phase3','forecast','phase3','history'),
              ('forecast_minus_timestamp_hold','phase3','forecast','phase3','timestamp_hold'),
              ('RL_minus_BC','phase3','history','bc','history')]
    for family,p1,m1,p0,m0 in families:
        current=[]
        for summary in summaries:
            if (summary['policy'],summary['mode'])!=(p1,m1):
                continue
            kind,level=summary['condition'],summary['level']
            left=means[summary['key']]
            right=means[group_key(p0,m0,kind,level)]
            differences=[left[seed]-right[seed] for seed in protocol['seeds']]
            current.append(dict(family=family,condition=kind,level=level,
                n_seeds=len(differences),paired_differences=differences,
                mean_difference=float(np.mean(differences)),ci95=ci(differences),
                p_sign_flip_exact=sign_flip(differences)))
        adjusted=holm([r['p_sign_flip_exact'] for r in current])
        for row,p in zip(current,adjusted):
            row['p_holm_within_family']=p
        comparisons.extend(current)
    # Primary robustness hypotheses control for the clean-history ablation loss.
    primary=[]
    for row in comparisons:
        kind,level=row['condition'],row['level']
        if row['family']=='single_minus_history' and kind!='clean':
            single=means[group_key('phase3','single_frame',kind,level)]
            history=means[group_key('phase3','history',kind,level)]
            clean_single=means[group_key('phase3','single_frame','clean',0)]
            clean_history=means[group_key('phase3','history','clean',0)]
            values=[single[s]-clean_single[s]-history[s]+clean_history[s] for s in protocol['seeds']]
            hypothesis='history_robustness_interaction'
        elif row['family']=='forecast_minus_timestamp_hold':
            values=row['paired_differences']
            hypothesis='learned_prediction_minus_hold'
        else:
            continue
        primary.append(dict(hypothesis=hypothesis,condition=kind,level=level,
            paired_differences=values,mean_difference=float(np.mean(values)),ci95=ci(values),
            p_sign_flip_exact=sign_flip(values)))
    assert len(primary)==24
    for row,p in zip(primary,holm([r['p_sign_flip_exact'] for r in primary])):
        row['p_holm_primary']=p
    atomic(folder/'primary_comparisons.json',primary)
    atomic(folder/'comparisons.json',comparisons)

    atomic(folder/('technical_validation.json' if technical else 'validation.json'),
        dict(identity=identity,episodes=len(records),all_full_length=not technical,
        all_reward_sums_valid=True,all_action_fifos_valid=True,
        all_delivery_timestamps_causal=True,seed_clustered=True))
    print('TECHNICAL SMOKE PASS:' if technical else 'FULL STUDY PASS:',len(records),
          'episodes validated; statistics written')


if __name__=='__main__':
    main()
