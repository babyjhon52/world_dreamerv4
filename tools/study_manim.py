"""Manim scenes rendered from measured returns and decoded model frames."""
import json
import os
from pathlib import Path

from manim import (
    LEFT, RIGHT, UP, ImageMobject, Line, RoundedRectangle,
    Scene, Text,
)
from PIL import Image
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BG, CARD = '#101827', '#182438'
WHITE, MUTED = '#F0F6FF', '#A9BBD3'
CYAN, BLUE, ORANGE = '#63D6C6', '#76A9FF', '#FF9A82'


def label(value, size=26, color=WHITE, bold=False):
    return Text(value, font='Sans', font_size=size, color=color,
                weight='BOLD' if bold else 'NORMAL')


def panel(width, height, point):
    return RoundedRectangle(width=width, height=height, corner_radius=.18,
                            stroke_color='#2A3A54', fill_color=CARD,
                            fill_opacity=1, stroke_width=1.5).move_to(point)


def at(x, y):
    return x * RIGHT + y * UP


def heading(scene, eyebrow, title, subtitle):
    items = [
        label(eyebrow, 19, CYAN, True),
        label(title, 47, WHITE, True),
        label(subtitle, 21, MUTED),
    ]
    for item, y in zip(items, [3.47, 2.85, 2.22]):
        item.move_to(at(-6.48, y), aligned_edge=LEFT)
    scene.add(*items)


class StudyOverview(Scene):
    def construct(self):
        self.camera.background_color = BG
        heading(self, 'DREAMER 4  /  DM CONTROL', 'Устойчивость визуального агента',
                'Ball-in-Cup Catch  •  970 эпизодов  •  10 начальных состояний на условие')
        rows = {r['key']: r for r in json.loads((ROOT / 'results/extended/summary.json').read_text())}
        base = rows['phase3/history/clean/0']['mean']
        settings = [
            ('Задержка кадра', '160 мс', 'observation_delay/4'),
            ('Пропуск кадра', '50 %', 'dropout/0.5'),
            ('Шум', 'σ = 0,15', 'gaussian/0.15'),
            ('Размытие', 'σ = 2 px', 'blur/2'),
            ('Перекрытие', '50 %', 'occlusion/0.5'),
            ('Задержка команд', '160 мс', 'action_delay/4'),
        ]
        for index, (name, setting, key) in enumerate(settings):
            x = (-4.38, 0, 4.38)[index % 3]
            y = (1.05, -.74)[index // 3]
            mean = rows[f'phase3/history/{key}']['mean']
            ratio = mean / base
            color = ORANGE if ratio < .4 else BLUE if ratio < .7 else CYAN
            self.add(panel(4.12, 1.52, at(x, y)))
            self.add(label(name, 20, WHITE, True).move_to(at(x - 1.78, y + .42), aligned_edge=LEFT))
            self.add(label(setting, 18, MUTED).move_to(at(x + 1.76, y + .42), aligned_edge=RIGHT))
            self.add(label(f'{ratio:.0%}', 36, color, True).move_to(at(x - 1.78, y - .1), aligned_edge=LEFT))
            self.add(label(f'{mean:.1f} / {base:.1f}'.replace('.', ','), 18, MUTED).move_to(at(x + 1.76, y - .15), aligned_edge=RIGHT))
            origin = at(x - 1.78, y - .49)
            self.add(Line(origin, origin + 3.56 * RIGHT, stroke_width=6, color='#334862'))
            self.add(Line(origin, origin + 3.56 * ratio * RIGHT, stroke_width=6, color=color))
        self.add(label('Средняя награда RL с историей, доля от чистого режима', 19, MUTED)
                 .move_to(at(-6.44, -2.02), aligned_edge=LEFT))
        self.add(panel(12.88, 1.02, at(0, -2.92)))
        self.add(label('0 / 24', 33, CYAN, True).move_to(at(-6.15, -2.92), aligned_edge=LEFT))
        self.add(label('значимых сравнений после поправки Холма', 24, WHITE)
                 .move_to(at(-4.4, -2.92), aligned_edge=LEFT))
        self.wait(.1)


class Generation(Scene):
    case = 'typical'

    def construct(self):
        self.camera.background_color = BG
        folder = Path(os.environ.get('DREAMER_GENERATION_DIR', ROOT / 'results/generation'))
        data = json.loads((folder / 'examples.json').read_text())
        context = data['context_frames']
        seed = data['selected'][self.case]
        metrics = next(row for row in data['cases'] if row['seed'] == seed)
        title = 'Типичный прогноз' if self.case == 'typical' else 'Прогноз с наибольшей ошибкой'
        heading(self, 'DREAMER 4  /  ПРОГНОЗ БЕЗ НОВЫХ КАДРОВ', title,
                f'Seed {seed}  •  Вход: {context} кадра  •  Горизонт: {data["forecast_decisions"]} решений')
        axes = [(-4.3, 'Кадр из MuJoCo', CYAN), (0, 'Кадр из латента модели', BLUE),
                (4.3, 'Абсолютная ошибка ×4', ORANGE)]
        for x, name, color in axes:
            self.add(panel(4.1, 4.03, at(x, -.08)))
            self.add(label(name, 22, color, True).move_to(at(x, 1.62)))
        self.add(label(f'MAE прогноза  {metrics["rgb_mae"]:.4f}    /    '
                       f'MAE реконструкции  {metrics["reconstruction_rgb_mae"]:.4f}    /    '
                       f'MAE удержания  {metrics["last_frame_rgb_mae"]:.4f}', 21, MUTED)
                 .move_to(at(0, -3.48)))
        with np.load(folder / 'frames.npz') as data_file:
            frames = data_file[f'{self.case}_frames']
            prediction = data_file[f'{self.case}_prediction']
        def display(target, estimated, frame_text):
            err = (4 * np.abs(target.astype(np.int16) - estimated)).clip(0, 255).astype(np.uint8)
            images = []
            for (x, _, _), pixels in zip(axes, (target, estimated, err)):
                image = ImageMobject(pixels)
                image.set_resampling_algorithm(Image.Resampling.NEAREST)
                image.scale_to_fit_height(3.04).move_to(at(x, -.28))
                images.append(image)
            time = label(frame_text, 24, WHITE, True).move_to(at(0, -2.73))
            self.add(*images, time)
            return [*images, time]
        for k in range(context):
            card = display(frames[k], frames[k], f'Входной кадр {k + 1} из {context}')
            self.wait(.22)
            self.remove(*card)
        for k, image in enumerate(prediction):
            card = display(frames[context + k], image,
                           f'+{(k + 1) * data["decision_ms"]} мс  /  MAE кадра {metrics["rgb_mae_per_step"][k]:.4f}')
            self.wait(.17 if k < len(prediction) - 1 else .9)
            self.remove(*card)
        k = int(np.argmax(metrics['rgb_mae_per_step']))
        display(frames[context + k], prediction[k],
                f'Наибольшая ошибка кадра  /  +{(k + 1) * data["decision_ms"]} мс')
        self.wait(1.35)


class TypicalGeneration(Generation):
    case = 'typical'


class ErrorGeneration(Generation):
    case = 'error'
