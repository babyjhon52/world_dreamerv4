"""Recreate the displayed forecast from the archived MuJoCo episode."""
import argparse
import json
from pathlib import Path

from runner import ROOT, Backend, assets
import numpy as np


CONTEXT = 4
HORIZON = 20
CONTEXT_END = 24


def replay_clip(backend, record):
    """Use recorded commands in MuJoCo to obtain the reference frames."""
    env = backend.ev.DMCEnvWrapper(seed=record['job']['seed'])
    try:
        frames = [env.reset()]
        for step, command in enumerate(record['commands'][:CONTEXT_END + HORIZON]):
            image, reward, _ = env.step(command)
            if reward != record['rewards'][step]:
                raise RuntimeError(f'Simulator replay differed at decision {step}')
            frames.append(image)
        return np.asarray(frames[CONTEXT_END - CONTEXT + 1:])
    finally:
        env.env.close()


def generate(backend, record):
    from dynamics.evaluate_agent import _decode_anchored

    torch = backend.torch
    observed_and_future = replay_clip(backend, record)
    seed = record['job']['seed']
    start = CONTEXT_END - CONTEXT + 1
    commands = np.asarray(record['commands'][start:CONTEXT_END + HORIZON], dtype=np.float32)
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(203000 + seed)
        observed = [backend.encode(image) for image in observed_and_future[:CONTEXT]]
        context = [backend.combine(latent, backend.epsilon()) for latent in observed]
        generated = []
        for offset in range(HORIZON):
            end = CONTEXT + offset
            begin = max(0, end - backend.cfg.context_length + 1)
            new = backend.forecast(context[begin:end], commands[begin:end], 304000 + seed * 100 + offset)
            generated.append(new)
            context.append(backend.combine(new, backend.epsilon()))
        # Ground truth is encoded only after the open-loop generation has completed.
        encoded_future = [backend.encode(image) for image in observed_and_future[CONTEXT:]]
        anchor = torch.cat(observed, dim=1)
        decoder_window = backend.trainer.tokenizer_cfg.seq_len
        anchor = anchor[:, -(min(CONTEXT, decoder_window - 1)):]
        def decode(tail):
            images = _decode_anchored(backend.trainer.tokenizer, anchor,
                                      torch.cat(tail, dim=1), chunk=decoder_window)[anchor.shape[1]:]
            return images.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).numpy()
        prediction = decode(generated)
        reconstruction = decode(encoded_future)
    return observed_and_future, prediction, reconstruction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'runs/archive')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/generation')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    assets()
    backend = Backend()
    selection = json.loads((ROOT / 'results/generation/examples.json').read_text())
    seed = selection['selected']['typical']
    published = next(case for case in selection['cases'] if case['seed'] == seed)
    key = published['record']
    record = json.loads((args.input / 'episodes' / f'{key}.json').read_text())

    frames, prediction, reconstruction = generate(backend, record)
    future = frames[CONTEXT:].astype(np.int16)
    error = np.abs(prediction.astype(np.int16) - future)
    metrics = {
        'seed': seed,
        'context_frames': CONTEXT,
        'forecast_decisions': HORIZON,
        'decision_ms': round(record['decision_timestep'] * 1000),
        'rgb_mae': float(error.mean() / 255),
        'reconstruction_rgb_mae': float(np.abs(reconstruction.astype(np.int16) - future).mean() / 255),
        'last_frame_rgb_mae': float(np.abs(future - frames[CONTEXT - 1]).mean() / 255),
        'rgb_mae_per_step': (error.mean(axis=(1, 2, 3)) / 255).tolist(),
    }
    np.savez_compressed(args.output / 'frames.npz', frames=frames, prediction=prediction)
    (args.output / 'examples.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(f'Seed {seed}: RGB MAE {metrics["rgb_mae"]:.4f}')


if __name__ == '__main__':
    main()
