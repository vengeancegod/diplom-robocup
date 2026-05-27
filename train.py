import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pandas as pd
from typing import Dict, List, Tuple, Optional
import pickle
from pathlib import Path
import json
from tqdm import tqdm

from models.neural_network import (
    create_rescue_agent_model, 
    PrioritizedReplayBuffer
)
from environment.rescue_env import RescueEnvironment, ObservationState
from environment.entities import ActionSpace, EntityType, RescueAction, Position
from config.env_config import ENV_CONFIG, AGENT_CONFIG

class StatePreprocessor:
    def __init__(self):
        self.feature_size = 50  
    
    def process_observation(self, obs: ObservationState) -> np.ndarray:
        features = []

        features.extend(obs.agent_position)
        features.append(obs.timestep / ENV_CONFIG.max_timesteps)

        if obs.visible_buildings:
            buildings_on_fire = sum(1 for b in obs.visible_buildings 
                                   if b['fire_intensity'] > 0)
            avg_fire_intensity = np.mean([b['fire_intensity'] 
                                         for b in obs.visible_buildings]) if obs.visible_buildings else 0
            closest_building_dist = min((b['distance'] for b in obs.visible_buildings), default=100)
            total_civilians_in_buildings = sum(b['civilians'] 
                                              for b in obs.visible_buildings)
            
            features.extend([
                buildings_on_fire / max(len(obs.visible_buildings), 1),
                avg_fire_intensity,
                closest_building_dist / 100.0,
                total_civilians_in_buildings / 10.0
            ])
        else:
            features.extend([0, 0, 1, 0])

        if obs.visible_civilians:
            critical_civilians = sum(1 for c in obs.visible_civilians 
                                    if c['health'] < 30)
            buried_civilians = sum(1 for c in obs.visible_civilians 
                                  if c['is_buried'])
            avg_health = np.mean([c['health'] for c in obs.visible_civilians]) if obs.visible_civilians else 100
            closest_civilian_dist = min((c['distance'] for c in obs.visible_civilians), default=100)
            
            features.extend([
                critical_civilians / max(len(obs.visible_civilians), 1),
                buried_civilians / max(len(obs.visible_civilians), 1),
                avg_health / 100.0,
                closest_civilian_dist / 100.0
            ])
        else:
            features.extend([0, 0, 1, 1])

        if obs.visible_roads:
            blocked_roads = sum(1 for r in obs.visible_roads if r['is_blocked'])
            avg_blockage = np.mean([r['blockage_level'] 
                                   for r in obs.visible_roads]) if obs.visible_roads else 0
            
            features.extend([
                blocked_roads / max(len(obs.visible_roads), 1),
                avg_blockage
            ])
        else:
            features.extend([0, 0])

        features.append(obs.agent_resources.get('water', 0) / 100.0)
        features.append(1.0 if obs.agent_resources.get('carrying') else 0.0)

        while len(features) < self.feature_size:
            features.append(0.0)
        
        return np.array(features[:self.feature_size], dtype=np.float32)

class DQNAgent:
    def __init__(self, 
                 state_dim: int,
                 action_dim: int,
                 agent_id: str,
                 agent_type: EntityType):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.agent_id = agent_id
        self.agent_type = agent_type

        self.gamma = AGENT_CONFIG.gamma
        self.epsilon = AGENT_CONFIG.epsilon_start
        self.epsilon_min = AGENT_CONFIG.epsilon_end
        self.epsilon_decay = AGENT_CONFIG.epsilon_decay
        self.learning_rate = AGENT_CONFIG.learning_rate

        self.model = create_rescue_agent_model(
            state_dim, 
            action_dim,
            model_type='dqn',
            use_attention=True
        )
        self.target_model = create_rescue_agent_model(
            state_dim,
            action_dim,
            model_type='dqn',
            use_attention=True
        )
        
        self.target_model.set_weights(self.model.get_weights())

        self.optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)

        self.memory = PrioritizedReplayBuffer(capacity=50000)

        self.training_step = 0
        self.losses = []
    
    def update_target_network(self):
        self.target_model.set_weights(self.model.get_weights())
    
    def get_action(self, state: np.ndarray, training: bool = True) -> int:
        if training and np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_dim)
        
        state = np.expand_dims(state, 0)
        q_values = self.model(state, training=False)
        return int(np.argmax(q_values[0]))
    
    def remember(self, state, action, reward, next_state, done):
        self.memory.add(state, action, reward, next_state, done)
    
    def train_step(self, batch_size: int = 64):
        if len(self.memory) < batch_size:
            return 0.0

        states, actions, rewards, next_states, dones, indices, weights = \
            self.memory.sample(batch_size)
        
        with tf.GradientTape() as tape:
            q_values = self.model(states, training=True)
            q_action = tf.reduce_sum(
                q_values * tf.one_hot(actions, self.action_dim),
                axis=1
            )

            next_q_values = self.model(next_states, training=False)
            best_actions = tf.argmax(next_q_values, axis=1)
            
            next_q_values_target = self.target_model(next_states, training=False)
            next_q_value = tf.reduce_sum(
                next_q_values_target * tf.one_hot(best_actions, self.action_dim),
                axis=1
            )

            target = rewards + (1 - dones) * self.gamma * next_q_value

            loss = tf.reduce_mean(
                weights * tf.keras.losses.huber(target, q_action)
            )
        
        gradients = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(
            zip(gradients, self.model.trainable_variables)
        )
        
        td_errors = np.abs(target.numpy() - q_action.numpy())
        self.memory.update_priorities(indices, td_errors + 1e-6)
        
        self.losses.append(float(loss))
        self.training_step += 1
        
        if self.training_step % 100 == 0:
            self.update_target_network()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return float(loss)
    
    def save(self, filepath: str):
        self.model.save_weights(filepath)

    def load(self, filepath: str):
        self.model.load_weights(filepath)
        self.update_target_network()

class MultiAgentTrainer:
    def __init__(self, env: RescueEnvironment):
        self.env = env
        self.preprocessor = StatePreprocessor()
        
        self.agents: Dict[str, DQNAgent] = {}
        state_dim = self.preprocessor.feature_size
        
        for agent_id, agent_entity in env.agents.items():
            action_space = ActionSpace.get_agent_actions(agent_entity.type)
            action_dim = len(action_space)
            
            self.agents[agent_id] = DQNAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                agent_id=agent_id,
                agent_type=agent_entity.type
            )
        
        self.episode_rewards = []
        self.episode_stats = []
    
    def _create_action(self, agent_id: str, action_idx: int) -> RescueAction:
        agent_entity = self.env.agents[agent_id]
        action_space = ActionSpace.get_agent_actions(agent_entity.type)
        action_type = action_space[action_idx]

        return RescueAction(
            action_type=action_type,
            target_id=None,
            target_position=None
        )
    
    def train_episode(self) -> Dict:
        self.env.reset()
        episode_reward = 0
        done = False
        
        observations = {
            agent_id: self.env.get_observation(agent_id)
            for agent_id in self.agents.keys()
        }
        
        states = {
            agent_id: self.preprocessor.process_observation(obs)
            for agent_id, obs in observations.items()
        }
        
        step = 0
        while not done and step < 100:
            actions = {}
            for agent_id, agent in self.agents.items():
                action_idx = agent.get_action(states[agent_id], training=True)
                actions[agent_id] = self._create_action(agent_id, action_idx)
            
            next_observations, reward, done = self.env.step(actions)
            episode_reward += reward
            
            next_states = {
                agent_id: self.preprocessor.process_observation(obs)
                for agent_id, obs in next_observations.items()
            }
            
            for agent_id, agent in self.agents.items():
                agent.remember(
                    states[agent_id],
                    list(actions.keys()).index(agent_id),
                    reward / len(self.agents),
                    next_states[agent_id],
                    done
                )
                
                agent.train_step(batch_size=32)
            
            states = next_states
            step += 1
        
        stats = self.env.get_statistics()
        self.episode_rewards.append(episode_reward)
        self.episode_stats.append(stats)
        
        return {
            'reward': episode_reward,
            'stats': stats,
            'epsilon': self.agents[list(self.agents.keys())[0]].epsilon
        }
    
    def train(self, num_episodes: int, save_interval: int = 100):
        print(f"Начало обучения на {num_episodes} эпизодов")
        
        for episode in tqdm(range(num_episodes)):
            result = self.train_episode()
            
            if (episode + 1) % 5 == 0:
                avg_reward = np.mean(self.episode_rewards[-5:]) if len(self.episode_rewards) >= 5 else result['reward']
                print(f"\nЭпизод {episode + 1}/{num_episodes}")
                print(f"Награда: {result['reward']:.2f}")
                print(f"Средняя награда (5 эп.): {avg_reward:.2f}")
                print(f"Epsilon: {result['epsilon']:.3f}")
                print(f"Статистика: {result['stats']}")
            
            if save_interval > 0 and (episode + 1) % save_interval == 0:
                self.save_models(f"models/checkpoint_ep{episode+1}")
        
        print("Обучение завершено!")
        return self.episode_rewards, self.episode_stats
    
    def save_models(self, directory: str):
        Path(directory).mkdir(parents=True, exist_ok=True)
        
        for agent_id, agent in self.agents.items():
            filepath = f"{directory}/{agent_id}.weights.h5"
            agent.save(filepath)
        
        with open(f"{directory}/training_stats.pkl", 'wb') as f:
            pickle.dump({
                'rewards': self.episode_rewards,
                'stats': self.episode_stats
            }, f)
    
    def load_models(self, directory: str):
        for agent_id, agent in self.agents.items():
            filepath = f"{directory}/{agent_id}.weights.h5"
            if Path(filepath).exists():
                agent.load(filepath)

def main():
    from config.env_config import EnvironmentConfig
    
    config = EnvironmentConfig(
        map_width=50,
        map_height=50,
        max_timesteps=100,
        initial_fires=2,
        initial_buried=4,
        max_agents_ambulance=2,
        max_agents_fire=1,
        max_agents_police=1,
        
        action_failure_rate=0.05,
        false_call_rate=0.05,
        rescue_success_rate=0.95,
        
        successful_rescue_reward=200.0,
        fire_extinguished_reward=100.0,
        road_cleared_reward=50.0
    )
    
    env = RescueEnvironment(config)
    trainer = MultiAgentTrainer(env)

    print("Начало обучения...")
    rewards, stats = trainer.train(
        num_episodes=20,
        save_interval=5
    )
    
    trainer.save_models("models/final")

    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(rewards)
    plt.title('Награда за эпизод')
    plt.xlabel('Эпизод')
    plt.ylabel('Награда')
    plt.grid(alpha=0.3)
    
    plt.subplot(1, 2, 2)
    lives_saved = [s.get('lives_saved', 0) for s in stats]
    plt.plot(lives_saved)
    plt.title('Спасенные жизни')
    plt.xlabel('Эпизод')
    plt.ylabel('Количество')
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=150)
    plt.show()
    
    print(f"\nОбучение завершено!")
    print(f"   • Средняя награда: {np.mean(rewards):.2f}")
    print(f"   • Спасено жизней: {sum(lives_saved)}")

if __name__ == "__main__":
    main()