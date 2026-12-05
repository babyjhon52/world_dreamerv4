"""Validate the entire extended study, then produce clustered statistics and figures."""
import argparse
from collections import defaultdict
import csv
import itertools
import json
import os
from pathlib import Path
import sys
import numpy as np
from protocol import Job, LEVELS, fingerprint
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
    parser.add_argument('--technical-smoke',action='store_true',help='Renderer/QC on short data; never a full study')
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

    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    styles=[('phase3','history','RL с историей'),('bc','history','BC с историей'),
            ('phase3','single_frame','RL с одним кадром'),('phase3','forecast','RL с прогнозом'),
            ('phase3','timestamp_hold','RL с удержанием')]
    labels = {
        'observation_delay': ('Задержка кадра', 'Миллисекунды'),
        'dropout': ('Пропуск кадра', 'Вероятность'),
        'gaussian': ('Шум', 'σ в шкале [0, 1]'),
        'blur': ('Размытие', 'σ в пикселях'),
        'occlusion': ('Перекрытие', 'Доля площади'),
        'action_delay': ('Задержка команды', 'Миллисекунды'),
    }
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharey=True)
    indexed={s['key']:s for s in summaries}
    for ax,(kind,levels) in zip(axes.flat,LEVELS.items()):
        for policy,mode,label in styles:
            points=[]
            for level in [0]+levels:
                point=indexed.get(group_key(policy,'history' if mode in ['forecast','timestamp_hold'] and level==0 else mode,
                                            'clean' if level==0 else kind,level))
                if point is not None:
                    points.append((level,point))
            if len(points)<2:
                continue
            x=np.array([p[0] for p in points])
            y=np.array([p[1]['mean'] for p in points])
            low=np.array([p[1]['mean_ci95'][0] for p in points])
            high=np.array([p[1]['mean_ci95'][1] for p in points])
            ax.plot(x,y,'o-',label=label)
            ax.fill_between(x,low,high,alpha=.12)
        title, unit = labels[kind]
        ticks = [0]+levels
        if kind in ('observation_delay', 'action_delay'):
            tick_labels = [str(int(level*40)) for level in ticks]
        else:
            tick_labels = [f'{level:g}'.replace('.', ',') for level in ticks]
        ax.set_xticks(ticks, tick_labels)
        ax.set(title=title, xlabel=unit,
               ylim=(-1,2*protocol['max_steps']+1) if technical else (-20,1020))
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['bottom', 'left']].set_color('#9CA3AF')
        ax.tick_params(length=3, color='#9CA3AF')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#E5E7EB', linewidth=.6)
    fig.supylabel('Суммарная награда', x=.025)
    handles, names = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, names, ncols=len(names), loc='lower center', frameon=False,
               bbox_to_anchor=(.5, .012))
    if technical:
        fig.suptitle(f'Технический прогон, {protocol["max_steps"]} решений')
    fig.tight_layout(rect=(.035, .055, 1, .95 if technical else 1))
    figure='technical_robustness' if technical else 'robustness'
    fig.savefig(folder/f'{figure}.png',dpi=160)
    fig.savefig(folder/f'{figure}.svg')
    plt.close(fig)
    report=['# Расширенное исследование устойчивости Dreamer 4', '',
        f"**Серия завершена и проверена: {len(records)} полных эпизодов, "
        f"{len(protocol['seeds'])} episode seed на условие.**", '',
        'Независимая исправленная реализация, одна задача `ball_in_cup_catch`, '
        'одна пара BC/RL весов; дообучение отсутствовало. '
        'Это не воспроизведение оригинального Minecraft Dreamer 4.', '',
        'Проверены три уровня задержки кадров, пропусков, шума, размытия, '
        'центрального перекрытия и задержки команд. Методы: RL/history, '
        'BC/history, RL/single_frame; RL/forecast и RL/timestamp_hold — для пропусков и задержек кадров. '
        'Точный протокол: [PROTOCOL.md](../extended/PROTOCOL.md).', '',
        'Все задержки заданы в моделируемом времени среды, а не во времени '
        'вычислений CPU. Один шаг управления равен 40 мс среды.', '',
        'Основная метрика — реальная суммарная награда среды (максимум 1000). '
        'Для шумов/пропусков два повтора усреднены внутри seed; интервалы '
        f"ресэмплируют {len(protocol['seeds'])} seed, а не отдельные повторы или шаги. "
        'Ниже Δ сравнивается с собственным clean того же метода; '
        'для forecast и timestamp_hold clean совпадает с history и проверен отдельным тестом.', '',
        f'![Кривые устойчивости]({figure}.png)', '',
        '| Политика / режим | Нарушение | Уровень | Seed / эпизоды | Return mean [95% CI] | Δ к clean | Catch |',
        '|---|---|---:|---:|---:|---:|---:|']
    for s in summaries:
        report.append(f"| {s['policy']} / {s['mode']} | {s['condition']} | {s['level']:g} | "
            f"{s['n_seeds']} / {s['n_episodes']} | {s['mean']:.1f} "
            f"[{s['mean_ci95'][0]:.1f}; {s['mean_ci95'][1]:.1f}] | {s['delta_mean']:+.1f} | {s['catch_rate']:.0%} |")
    report+=['', '## Основные заранее заданные проверки', '',
        'Взаимодействие history_robustness_interaction: '
        '(single при нарушении − single clean) − (history при нарушении − history clean). '
        'Оно отделяет изменение устойчивости от потери качества при удалении истории '
        'уже на чистых кадрах. Отрицательная разница означает более сильное снижение '
        'относительно собственного clean у single_frame. Для learned_prediction_minus_hold '
        'положительная разница означает преимущество прогноза над согласованным '
        'удержанием при тех же временных метках. Коррекция Holm применяется '
        'совместно ко всем 24 основным проверкам (18 нарушений истории + 6 прогнозов).', '',
        '| Гипотеза | Нарушение | Уровень | Разница [95% CI] | p exact | p Holm primary |',
        '|---|---|---:|---:|---:|---:|']
    for c in primary:
        report.append(f"| {c['hypothesis']} | {c['condition']} | {c['level']:g} | "
            f"{c['mean_difference']:+.1f} [{c['ci95'][0]:+.1f}; {c['ci95'][1]:+.1f}] | "
            f"{c['p_sign_flip_exact']:.4f} | {c['p_holm_primary']:.4f} |")
    report+=['', '## Дополнительные парные сравнения', '',
        'Парная разница рассчитана после усреднения nuisance repeats по seed. '
        'Знак single−history показывает эффект удаления контекста; '
        'forecast−history — эффект выбранного timestamp-aware прогноза. '
        'Forecast−timestamp_hold сравнивает прогноз с удержанием состояния при '
        'одинаковой информации о временных метках и одинаковом исправлении истории. '
        'Точный sign-flip test предполагает обменяемость знаков парных различий '
        'при нулевой гипотезе. Holm применяется отдельно к каждой заранее '
        'заданной семье сравнений. Размеры эффекта и интервалы важнее одиночных p-value.', '',
        '| Сравнение | Нарушение | Уровень | Средняя парная разница [95% CI] | p exact | p Holm |',
        '|---|---|---:|---:|---:|---:|']
    for c in comparisons:
        report.append(f"| {c['family']} | {c['condition']} | {c['level']:g} | "
            f"{c['mean_difference']:+.1f} [{c['ci95'][0]:+.1f}; {c['ci95'][1]:+.1f}] | "
            f"{c['p_sign_flip_exact']:.4f} | {c['p_holm_within_family']:.4f} |")
    report+=['', '## Границы интерпретации', '',
        'Single-frame использует те же замороженные веса и может менять распределение '
        'входного контекста; это не независимо обученный агент без модели мира. '
        'Forecast — конкретная причинная процедура с известным возрастом кадра '
        'и K=1, а не свойство Dreamer 4 «из коробки». Ошибки прогноза могут '
        'ухудшать управление; отрицательный эффект сохраняется в отчёте. '
        'Одна пара весов и одна задача ограничивают обобщение, '
        'даже если отдельные сравнения проходят поправку на множественность.', '',
        'Артефакты: [episodes.csv](episodes.csv), [summary.json](summary.json), '
        '[comparisons.json](comparisons.json), [primary_comparisons.json](primary_comparisons.json), [protocol.json](protocol.json), '
        '[episode_sha256.json](episode_sha256.json), '
        '[проверки интеграции](../extended/integration_checks.json). '
        'Исходные действия, физически исполненные действия, временные метки '
        'и реальная награда каждого шага сохранены в `episodes/`.', '']
    if technical:
        report[0]='# Техническая проверка конвейера — не результаты исследования'
        report[2]=(f"**Только короткие эпизоды: {len(records)} × {protocol['max_steps']} решений, "
                   'один seed; график проверяет построение и не оценивает качество/устойчивость.**')
        report.insert(3,'\nПри одном seed интервалы вырождены; статистические числа ниже не интерпретируются.\n')
    (folder/('SMOKE_REPORT.md' if technical else 'REPORT.md')).write_text('\n'.join(report))
    atomic(folder/('technical_validation.json' if technical else 'validation.json'),
        dict(identity=identity,episodes=len(records),all_full_length=not technical,
        all_reward_sums_valid=True,all_action_fifos_valid=True,
        all_delivery_timestamps_causal=True,seed_clustered=True,final_report=not technical))
    print('TECHNICAL SMOKE PASS:' if technical else 'FULL STUDY PASS:',len(records),
          'episodes validated; statistics, report and plots written')


if __name__=='__main__':
    main()
