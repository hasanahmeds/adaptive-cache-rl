# The complete settings and factorial labels live here. Keep the comparison intact if you reduce the budget.
from dataclasses import dataclass, asdict
import hashlib, json

CONDITIONS = {'A': (False, 'shuffled'), 'B': (True, 'shuffled'),
              'C': (False, 'ordered'), 'D': (True, 'ordered')}
FAMILIES = ('stationary', 'shift', 'scan', 'combined')

@dataclass
class Config:
    profile: str = 'progress'
    capacity: int = 32
    catalog: int = 256
    short: int = 32
    long: int = 256
    train_steps: int = 100000
    seeds: tuple = (0, 1, 2)
    episode_length: int = 4000
    eval_length: int = 6000
    eval_traces_per_family: int = 5
    validation_traces_per_family: int = 2
    train_intervals: tuple = (800, 1200)
    train_scans: tuple = (32, 64)
    validation_intervals: tuple = (1000,)
    validation_scans: tuple = (48,)
    test_intervals: tuple = (600, 1600)
    test_scans: tuple = (96, 128)
    event_window: int = 256
    event_bin: int = 32
    rolling_window: int = 256
    learning_rate: float = 0.0003
    gamma: float = 0.99
    buffer_size: int = 50000
    learning_starts: int = 1000
    batch_size: int = 64
    train_freq: int = 4
    target_update_interval: int = 1000
    exploration_fraction: float = 0.3
    exploration_final_eps: float = 0.05
    hidden: tuple = (64, 64)
    device: str = 'cpu'
    torch_threads: int = 1
    checkpoint_every: int = 25000
    bootstrap_reps: int = 1000
    overhead_repeats: int = 3
    overhead_length: int = 2000

    def validate(self):
        assert 0 < self.capacity <= self.catalog and 0 < self.short <= self.long
        assert self.train_steps >= self.learning_starts + self.train_freq
        assert self.train_steps % self.train_freq == 0
        assert len(self.seeds) == len(set(self.seeds)) and len(self.seeds) >= 1
        assert all(0 <= s < 1000 for s in self.seeds)
        assert self.eval_traces_per_family > 0 and self.validation_traces_per_family > 0
        assert self.event_window > 0 and self.event_bin > 0
        assert set(self.train_intervals).isdisjoint(self.test_intervals)
        assert set(self.train_scans).isdisjoint(self.test_scans)
        for intervals, scans in [(self.train_intervals,self.train_scans),
                                  (self.validation_intervals,self.validation_scans),
                                  (self.test_intervals,self.test_scans)]:
            assert min(intervals) > 1
            assert 0 < min(scans) <= max(scans) <= min(intervals)//2
            assert max(scans) <= self.catalog - max(1,self.catalog//8)
        return self

    def asdict(self): return asdict(self)
    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.asdict(),sort_keys=True).encode()).hexdigest()[:16]

def configuration(profile='progress', device='cpu'):
    c=Config(profile=profile,device=device)
    if profile=='smoke':
        c.train_steps=4000; c.seeds=(0,); c.capacity=8; c.catalog=64
        c.short=8; c.long=64; c.episode_length=512; c.eval_length=1024
        c.eval_traces_per_family=2; c.validation_traces_per_family=1
        c.train_intervals=(128,192); c.train_scans=(8,16)
        c.validation_intervals=(160,); c.validation_scans=(12,)
        c.test_intervals=(112,224); c.test_scans=(24,32)
        c.event_window=64; c.event_bin=8; c.rolling_window=64
        c.learning_starts=128; c.buffer_size=4000; c.batch_size=32
        c.checkpoint_every=2000; c.bootstrap_reps=200; c.overhead_length=512
    elif profile=='extended':
        # Keep the original 30,000-request epsilon decay while extending training.
        c.train_steps=500000; c.seeds=(0,1,2)
        c.exploration_fraction=30000/c.train_steps
    elif profile=='full':
        c.train_steps=500000; c.seeds=(0,1,2,3,4)
        c.eval_length=12000; c.eval_traces_per_family=10
    elif profile!='progress': raise ValueError('Use smoke, progress, extended, or full')
    return c.validate()
