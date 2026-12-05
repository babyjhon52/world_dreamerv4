"""Render the published typical forecast with Manim."""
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


class TypicalGeneration(Scene):
    def construct(self):
        self.camera.background_color = BG
        folder = Path(os.environ.get('DREAMER_GENERATION_DIR', ROOT / 'runs/generation'))
        metrics = json.loads((folder / 'examples.json').read_text())
        context = metrics['context_frames']
        seed = metrics['seed']
        heading(self, 'Типичный прогноз', f'Seed {seed}, прогноз на {metrics["forecast_decisions"]} решений по {context} кадрам')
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
            frames = data_file['frames']
            prediction = data_file['prediction']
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
                           f'Через {(k + 1) * metrics["decision_ms"]} мс, MAE {error}')
            self.wait(.17 if k < len(prediction) - 1 else .9)
            self.remove(*card)
        k = int(np.argmax(metrics['rgb_mae_per_step']))
        display(frames[context + k], prediction[k],
                f'Пик ошибки через {(k + 1) * metrics["decision_ms"]} мс')
        self.wait(1.35)
