from dataclasses import dataclass

@dataclass
class TrainingConfig:
    learning_rate: float = 0.001
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995
    batch_size: int = 64
    gradient_clip: float = 1.0

    replay_buffer_size: int = 10000
    min_replay_size: int = 1000
    priority_alpha: float = 0.6
    priority_beta_start: float = 0.4
    priority_beta_frames: int = 100000

    target_update_frequency: int = 1000

    hidden_sizes: tuple = (256, 256)
    dropout_rate: float = 0.2
    use_batch_norm: bool = True

TRAINING_CONFIG = TrainingConfig()