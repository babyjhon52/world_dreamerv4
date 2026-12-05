"""Replay recorded commands to obtain real simulator images; no model inference."""
import argparse
import json
import os
from pathlib import Path
import sys
import hashlib

ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/'runs/archive'
OUT=FOLDER/'visuals'
os.environ.setdefault('MUJOCO_GL', 'glfw' if sys.platform=='darwin' else 'osmesa')
os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/matplotlib')
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from dm_control import suite
from matplotlib import font_manager
from interaction import Interaction


class Env:
    def __init__(self,seed):
        self.env=suite.load('ball_in_cup','catch',task_kwargs={'random':seed})
        self.action_spec=self.env.action_spec()
        self.action_dim=2
    def clip_action(self,action):
        return np.clip(np.asarray(action,dtype=np.float32),self.action_spec.minimum,self.action_spec.maximum)
    def pixels(self):
        return self.env.physics.render(height=128,width=128,camera_id=0)
    def reset(self):
        self.env.reset()
        return self.pixels()
    def step(self,action):
        reward=0.
        for _ in range(2):
            step=self.env.step(self.clip_action(action))
            reward+=step.reward or 0.
            if step.last():
                break
        return self.pixels(),float(reward),step.last()


def load(policy,mode,condition,level,seed,repeat=0):
    path=FOLDER/'episodes'/f'{policy}_{mode}_{condition}_{level:g}_s{seed}_r{repeat}.json'
    record=json.loads(path.read_text())
    return path,record


def replay(record):
    j=record['job']
    channel=Interaction(Env(j['seed']),j['condition'],j['level'],j['seed'],j['repeat'])
    frames,stamps,rewards=[],[],[]
    try:
        packet=channel.reset()
        frames.append(packet.image.copy());stamps.append(packet.stamp)
        for command in record['commands']:
            packet,reward,done,_,executed=channel.step(command)
            frames.append(packet.image.copy());stamps.append(packet.stamp);rewards.append(reward)
        np.testing.assert_array_equal(rewards,record['rewards'])
        np.testing.assert_array_equal(stamps[:-1],[d['received_stamp'] for d in record['delivery']])
        return frames,stamps,np.cumsum([0]+rewards)
    finally:
        channel.close()


def main():
    global FOLDER, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=FOLDER)
    args = parser.parse_args()
    FOLDER = args.input
    OUT = FOLDER / 'visuals'
    OUT.mkdir(exist_ok=True)
    protocol=json.loads((FOLDER/'protocol.json').read_text())
    # Predetermined examples selected by explicit rules, not described as averages.
    photo_seed=next(seed for seed in protocol['seeds']
        if load('phase3','history','clean',0,seed)[1]['return_']>0
        and load('phase3','history','observation_delay',4,seed)[1]['return_']==0)
    gif_seed=next(seed for seed in protocol['seeds']
        if load('phase3','history','clean',0,seed)[1]['return_']>0
        and all(load('phase3','history','dropout',.25,seed,r)[1]['return_']==0 for r in [0,1])
        and all(load('phase3','forecast','dropout',.25,seed,r)[1]['return_']>0 for r in [0,1]))
    font_path=font_manager.findfont('DejaVu Sans')
    font=ImageFont.truetype(font_path,16)
    small=ImageFont.truetype(font_path,14)
    title=ImageFont.truetype(font_path,20)
    specs=[('history','clean',0,'Чистое наблюдение'),
           ('history','gaussian',.15,'Шум σ=0,15'),
           ('history','blur',2,'Размытие σ=2 px'),
           ('history','occlusion',.25,'Перекрытие 25%'),
           ('history','dropout',.5,'Пропуск 50% кадров'),
           ('history','observation_delay',4,'Задержка кадра 160 мс'),
           ('history','action_delay',4,'Задержка команды 160 мс'),
           ('forecast','observation_delay',4,'Кадр при режиме прогноза')]
    canvas=Image.new('RGB',(4*300,2*330+65),'white')
    draw=ImageDraw.Draw(canvas)
    draw.text((15,8),f'Реальные доставленные кадры: seed={photo_seed}, t=4,00 с среды',font=title,fill='black')
    draw.text((15,36),'Разные траектории. Прогноз работает в латентах; это не изображения предсказанного будущего.',font=small,fill='black')
    provenance=[]
    for index,(mode,kind,level,label) in enumerate(specs):
        path,record=load('phase3',mode,kind,level,photo_seed)
        frames,stamps,rewards=replay(record)
        x,y=(index%4)*300,(index//4)*330+65
        draw.text((x+10,y+4),label,font=font,fill='black')
        canvas.paste(Image.fromarray(frames[100]).resize((256,256),Image.Resampling.NEAREST),(x+20,y+30))
        draw.text((x+10,y+291),f"Возраст: {(100-stamps[100])*40} мс; R эпизода: {record['return_']:g}",font=small,fill='black')
        provenance.append(dict(key=record['key'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               rewards_replayed_exactly=True,snapshot_decision=100))
    canvas.save(OUT/'observations.png')

    comparisons=[('history','clean',0,'Без пропусков'),
                 ('history','dropout',.25,'Пропуски 25%: history'),
                 ('forecast','dropout',.25,'Пропуски 25%: forecast')]
    tracks=[]
    for mode,kind,level,label in comparisons:
        path,record=load('phase3',mode,kind,level,gif_seed)
        tracks.append((label,record,replay(record)))
        provenance.append(dict(key=record['key'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               rewards_replayed_exactly=True,gif=True))
    animation=[]
    for step in range(0,501,5):
        frame=Image.new('RGB',(3*280,350),'white');draw=ImageDraw.Draw(frame)
        draw.text((10,4),f'Пример seed={gif_seed}; t={step*.04:.2f} с. Доставленные кадры; отдельный случай.',font=font,fill='black')
        for column,(label,record,(frames,stamps,rewards)) in enumerate(tracks):
            x=column*280
            draw.text((x+8,32),label,font=small,fill='black')
            frame.paste(Image.fromarray(frames[step]).resize((256,256),Image.Resampling.NEAREST),(x+10,58))
            draw.text((x+8,320),f'Награда к этому моменту: {rewards[step]:g}',font=small,fill='black')
        animation.append(frame)
    animation[0].save(OUT/'dropout_comparison.gif',save_all=True,append_images=animation[1:],
                      duration=200,loop=0,optimize=False)
    animation[40].save(OUT/'dropout_comparison.png')
    (OUT/'provenance.json').write_text(json.dumps(dict(model_inference=False,
        source='Recorded commands replayed in the original simulator; delivered images shown',
        photo_seed=photo_seed,gif_seed=gif_seed,
        photo_selection='first seed with positive clean return and zero history return at observation delay=4',
        gif_selection='first clean-success seed with zero dropout=.25 history return and positive forecast return in both repeats',
        examples_are_not_population_effects=True,records=provenance),ensure_ascii=False,indent=2)+'\n')
    print('Replay images and GIF written; every replay reward sequence matched saved data.',flush=True)


if __name__=='__main__':
    main()
