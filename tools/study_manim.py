"""Manim scenes rendered from measured returns and decoded model frames."""
import json
import os
from pathlib import Path

from manim import (
    LEFT, RIGHT, UP, ImageMobject, RoundedRectangle,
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
                weight='SEMIBOLD' if bold else 'NORMAL')


def panel(width, height, point):
    return RoundedRectangle(width=width, height=height, corner_radius=.18,
                            stroke_color='#2A3A54', fill_color=CARD,
                            fill_opacity=1, stroke_width=1.5).move_to(point)


def at(x, y):
    return x * RIGHT + y * UP


def heading(scene, title, subtitle):
    scene.add(
        label(title, 47, WHITE, True).move_to(at(-6.48, 3.15), aligned_edge=LEFT),
        label(subtitle, 21, MUTED).move_to(at(-6.48, 2.47), aligned_edge=LEFT),
    )


class StudyOverview(Scene):
    def construct(self):
        self.camera.background_color = BG
        heading(self, 'Устойчивость Dreamer 4', '970 эпизодов Ball-in-Cup Catch')
        rows = {r['key']: r for r in json.loads((ROOT / 'results/extended/summary.json').read_text())}
        base = rows['phase3/history/clean/0']['mean']
        checks = json.loads((ROOT / 'results/extended/primary_comparisons.json').read_text())
        significant = sum(item['p_holm_primary'] <= .05 for item in checks)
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
            self.add(panel(4.12, 1.52, at(x, y)))
            self.add(label(name, 20, WHITE, True).move_to(at(x - 1.78, y + .42), aligned_edge=LEFT))
            self.add(label(setting, 18, MUTED).move_to(at(x + 1.76, y + .42), aligned_edge=RIGHT))
            self.add(label(f'{ratio:.0%}', 36, WHITE, True)
                     .move_to(at(x - 1.78, y - .18), aligned_edge=LEFT))
        baseline = f'{base:.1f}'.replace('.', ',')
        self.add(label(f'Доля чистой награды RL с историей ({baseline})', 19, MUTED)
                 .move_to(at(-6.48, -1.95), aligned_edge=LEFT))
        self.add(label(f'{significant} из {len(checks)} значимых сравнений после поправки Холма', 24, WHITE)
                 .move_to(at(-6.48, -2.91), aligned_edge=LEFT))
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
        heading(self, title, f'Seed {seed}, прогноз на {data["forecast_decisions"]} решений по {context} кадрам')
        axes = [(-4.3, 'MuJoCo', CYAN), (0, 'Прогноз', BLUE),
                (4.3, 'Абсолютная ошибка ×4', ORANGE)]
        for x, name, color in axes:
            self.add(panel(4.1, 4.03, at(x, -.08)))
            self.add(label(name, 22, color, True).move_to(at(x, 1.62)))
        scores = ', '.join(
            f'{term} {metrics[key]:.4f}'.replace('.', ',')
            for term, key in [('прогноз', 'rgb_mae'), ('реконструкция', 'reconstruction_rgb_mae'),
                              ('удержание', 'last_frame_rgb_mae')]
        )
        self.add(label(f'Средняя MAE: {scores}', 21, MUTED).move_to(at(0, -3.48)))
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
            error = f'{metrics["rgb_mae_per_step"][k]:.4f}'.replace('.', ',')
            card = display(frames[context + k], image,
                           f'Через {(k + 1) * data["decision_ms"]} мс, MAE {error}')
            self.wait(.17 if k < len(prediction) - 1 else .9)
            self.remove(*card)
        k = int(np.argmax(metrics['rgb_mae_per_step']))
        display(frames[context + k], prediction[k],
                f'Пик ошибки через {(k + 1) * data["decision_ms"]} мс')
        self.wait(1.35)


class TypicalGeneration(Generation):
    case = 'typical'


class ErrorGeneration(Generation):
    case = 'error'
