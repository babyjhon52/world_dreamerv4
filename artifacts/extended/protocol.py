"""Frozen design for the extended evaluation (no training)."""
from dataclasses import asdict, dataclass
import hashlib
import json

LEVELS = {
    'observation_delay': [1, 2, 4],
    'dropout': [.1, .25, .5],
    'gaussian': [.05, .1, .15],
    'blur': [.5, 1., 2.],
    'occlusion': [.1, .25, .5],
    'action_delay': [1, 2, 4],
}


@dataclass(frozen=True)
class Job:
    policy: str
    mode: str
    condition: str
    level: float
    seed: int
    repeat: int = 0

    @property
    def key(self):
        return f'{self.policy}_{self.mode}_{self.condition}_{self.level:g}_s{self.seed}_r{self.repeat}'


def design(seed_count=10, seed_start=100, repeats=2):
    jobs = []
    grid = [('clean', 0)] + [(kind, level) for kind, levels in LEVELS.items() for level in levels]
    for seed in range(seed_start, seed_start+seed_count):
        for policy, mode in [('phase3', 'history'), ('bc', 'history'), ('phase3', 'single_frame')]:
            for condition, level in grid:
                for repeat in range(repeats if condition in ['gaussian', 'dropout'] else 1):
                    jobs.append(Job(policy, mode, condition, level, seed, repeat))
        # Timestamp-aware prediction is evaluated only for genuinely old/missing images.
        for mode in ['forecast','timestamp_hold']:
            for condition in ['observation_delay', 'dropout']:
                for level in LEVELS[condition]:
                    for repeat in range(repeats if condition == 'dropout' else 1):
                        jobs.append(Job('phase3', mode, condition, level, seed, repeat))
        # Image corruption cannot affect random actions, but command delay can.
        for condition, level in [('clean', 0)] + [('action_delay', x) for x in LEVELS['action_delay']]:
            jobs.append(Job('random', 'random', condition, level, seed))
    return jobs


def document(seed_count=10, seed_start=100, repeats=2, max_steps=0):
    jobs = design(seed_count, seed_start, repeats)
    return dict(version=1, task='ball_in_cup_catch', levels=LEVELS,
        seeds=list(range(seed_start,seed_start+seed_count)), nuisance_repeats=repeats,
        max_steps=max_steps, full_episode_decisions=500, action_repeat=2,
        forecast_denoising_steps=1, history_length=16, readout='sample',
        jobs=[asdict(job) for job in jobs], expected_episodes=len(jobs))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
