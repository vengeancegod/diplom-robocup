import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

@dataclass
class AgentMemory:
    states: List[np.ndarray]
    actions: List[int]
    rewards: List[float]
    next_states: List[np.ndarray]
    dones: List[bool]
    
    def add_experience(self, state, action, reward, next_state, done):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)

class BaseRescueAgent:
    def __init__(self, agent_id: str, agent_type: str):
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.memory = AgentMemory([], [], [], [], [])
    
    def get_action(self, observation, training: bool = False):
        raise NotImplementedError
    
    def train_step(self, batch_size: int = 32):
        raise NotImplementedError
    
    def save_model(self, path: str):
        raise NotImplementedError
    
    def load_model(self, path: str):
        raise NotImplementedError