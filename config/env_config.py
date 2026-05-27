from dataclasses import dataclass, field
from typing import Tuple, Optional

@dataclass
class EnvironmentConfig:

    map_width: int = 100
    map_height: int = 100

    max_timesteps: int = 500
    time_of_day: str = "day"

    initial_fires: int = 5
    initial_buried: int = 10
    fire_spread_rate: float = 0.1
    building_collapse_prob: float = 0.05

    rescue_success_rate: float = 0.9
    extinguish_success_rate: float = 0.85
    clear_success_rate: float = 0.95
    action_failure_rate: float = 0.1
    false_call_rate: float = 0.15

    max_agents_ambulance: int = 5
    max_agents_fire: int = 5
    max_agents_police: int = 3
    
    ambulance_capacity: int = 1
    fire_water_capacity: int = 100
    police_clear_power: int = 10

    rescue_proximity: float = 8.0
    extinguish_proximity: float = 8.0
    clear_proximity: float = 8.0
    agent_vision_range: float = 25.0
    agent_move_speed: float = 3.0

    civilian_death_penalty: float = -100.0
    building_destroyed_penalty: float = -50.0
    successful_rescue_reward: float = 200.0
    fire_extinguished_reward: float = 100.0
    road_cleared_reward: float = 50.0
    move_reward: float = 0.1
    near_target_reward: float = 1.0

    weight_lives_saved: float = 1.0
    weight_buildings_saved: float = 0.5
    weight_time_efficiency: float = 0.3
    weight_resource_usage: float = 0.2

    qmix_global_state_dim: int = 27
    qmix_embed_dim: int = 8
    qmix_mixer_hidden: int = 32
    qmix_lambda_urgency: float = 0.1

    gml_map_path: Optional[str] = None
    gml_scenario_path: Optional[str] = None

@dataclass  
class AgentConfig:
    vision_range: int = 15
    move_speed: int = 5
    communication_range: int = 30

    learning_rate: float = 0.001
    batch_size: int = 64
    gamma: float = 0.99  
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995

    hidden_layers: Tuple[int, ...] = (256, 192, 128)
    dropout_rate: float = 0.3
    use_batch_norm: bool = True


ENV_CONFIG = EnvironmentConfig()
AGENT_CONFIG = AgentConfig()