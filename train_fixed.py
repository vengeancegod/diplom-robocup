import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from typing import Dict, List, Tuple
import pickle
from pathlib import Path
from tqdm import tqdm
import random

from models.neural_network import create_rescue_agent_model
from environment.rescue_env import RescueEnvironment, ObservationState
from environment.entities import ActionSpace, EntityType, RescueAction, Position
from config.env_config import EnvironmentConfig

class StatePreprocessor:
    def __init__(self):
        self.feature_size = 20
    
    def process_observation(self, obs: ObservationState) -> np.ndarray:
        features = []
        
        features.extend([obs.agent_position[0] / 50.0, obs.agent_position[1] / 50.0])

        if obs.visible_civilians:
            targetable = [c for c in obs.visible_civilians
                         if c['state'] in [2, 3] and c['health'] > 0]
            if targetable:
                closest = min(targetable, key=lambda x: x['distance'])
                features.extend([
                    1.0,  # есть цель
                    closest['distance'] / 50.0,
                    closest['health'] / 100.0,
                    1.0 if closest['is_buried'] else 0.0
                ])
            else:
                features.extend([0.0, 1.0, 1.0, 0.0])
        else:
            features.extend([0.0, 1.0, 1.0, 0.0])
        
        if obs.visible_buildings:
            burning = [b for b in obs.visible_buildings if b['fire_intensity'] > 0]
            if burning:
                closest = min(burning, key=lambda x: x['distance'])
                features.extend([
                    1.0,
                    closest['distance'] / 50.0,
                    closest['fire_intensity']
                ])
            else:
                features.extend([0.0, 1.0, 0.0])
        else:
            features.extend([0.0, 1.0, 0.0])
        
        features.append(obs.agent_resources.get('water', 0) / 100.0)
        features.append(1.0 if obs.agent_resources.get('carrying') else 0.0)
        
        features.append(obs.timestep / 100.0)
        
        return np.array(features, dtype=np.float32)

class SimpleDQNAgent:

    def __init__(self, state_dim: int, action_dim: int, agent_id: str):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.agent_id = agent_id
        
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.999
        self.learning_rate = 0.0005
        
        self.model = self._build_model()
        self.target_model = self._build_model()
        self.update_target_network()
        
        self.optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        
        self.memory = []
        self.memory_capacity = 10000
        
        self.training_step = 0
    
    def _build_model(self):
        model = keras.Sequential([
            keras.layers.Dense(64, activation='relu', input_shape=(self.state_dim,)),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(self.action_dim)
        ])
        return model
    
    def update_target_network(self):
        self.target_model.set_weights(self.model.get_weights())
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        if training and np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_dim)
        
        state = np.expand_dims(state, 0)
        q_values = self.model(state, training=False)
        return int(np.argmax(q_values[0]))
    
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
        if len(self.memory) > self.memory_capacity:
            self.memory.pop(0)
    
    def train_step(self, batch_size: int = 32):
        if len(self.memory) < batch_size:
            return None
        
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = np.array(states)
        actions = np.array(actions)
        rewards = np.array(rewards)
        next_states = np.array(next_states)
        dones = np.array(dones)
        
        with tf.GradientTape() as tape:
            q_values = self.model(states, training=True)
            q_action = tf.reduce_sum(
                q_values * tf.one_hot(actions, self.action_dim),
                axis=1
            )
            
            next_q_values = self.target_model(next_states, training=False)
            next_q_value = tf.reduce_max(next_q_values, axis=1)
            
            target = rewards + (1 - dones) * self.gamma * next_q_value

            loss = tf.reduce_mean(tf.square(target - q_action))
        
        gradients = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        
        self.training_step += 1
        
        if self.training_step % 50 == 0:
            self.update_target_network()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return float(loss)

class SimpleMultiAgentTrainer:
    def __init__(self, env: RescueEnvironment):
        self.env = env
        self.preprocessor = StatePreprocessor()
        
        self.agents: Dict[str, SimpleDQNAgent] = {}
        state_dim = 20
        
        for agent_id, agent_entity in env.agents.items():
            if agent_entity.type == EntityType.AMBULANCE:
                action_dim = 2
            elif agent_entity.type == EntityType.FIRE_BRIGADE:
                action_dim = 2
            elif agent_entity.type == EntityType.POLICE_FORCE:
                action_dim = 2
            else:
                action_dim = 2
            
            self.agents[agent_id] = SimpleDQNAgent(state_dim, action_dim, agent_id)
        
        self.episode_rewards = []
        self.episode_stats = []
    
    def _get_target_position(self, agent_id: str, obs: ObservationState) -> Tuple[float, float]:
        agent = self.env.agents[agent_id]
        
        if agent.type == EntityType.AMBULANCE and obs.visible_civilians:
            targetable = [c for c in obs.visible_civilians 
                         if c['state'] in [2, 3] and c['health'] > 0]
            if targetable:
                target = min(targetable, key=lambda x: x['distance'])
                return target['position']
        
        elif agent.type == EntityType.FIRE_BRIGADE and obs.visible_buildings:
            burning = [b for b in obs.visible_buildings if b['fire_intensity'] > 0]
            if burning:
                target = min(burning, key=lambda x: x['distance'])
                return target['position']
        
        elif agent.type == EntityType.POLICE_FORCE:
            return (25.0, 25.0)
        
        return (
            np.random.uniform(0, self.env.config.map_width),
            np.random.uniform(0, self.env.config.map_height)
        )
    
    def train_episode(self) -> Dict:
        self.env.reset()
        episode_reward = 0
        done = False
        
        observations = {aid: self.env.get_observation(aid) for aid in self.agents.keys()}
        states = {aid: self.preprocessor.process_observation(obs) for aid, obs in observations.items()}
        
        step = 0
        max_steps = 100
        
        while not done and step < max_steps:
            actions = {}
            
            for agent_id, agent in self.agents.items():
                action_idx = agent.select_action(states[agent_id], training=True)
                obs = observations[agent_id]
                
                if agent_id.startswith('ambulance'):
                    if action_idx == 0:
                        target_pos = self._get_target_position(agent_id, obs)
                        actions[agent_id] = RescueAction(
                            action_type=ActionSpace.MOVE,
                            target_position=Position(target_pos[0], target_pos[1])
                        )
                    else:
                        if obs.visible_civilians:
                            target = min(obs.visible_civilians, key=lambda x: x['distance'])
                            actions[agent_id] = RescueAction(
                                action_type=ActionSpace.RESCUE,
                                target_id=target['id']
                            )
                        else:
                            target_pos = self._get_target_position(agent_id, obs)
                            actions[agent_id] = RescueAction(
                                action_type=ActionSpace.MOVE,
                                target_position=Position(target_pos[0], target_pos[1])
                            )
                
                elif agent_id.startswith('fire'):
                    if action_idx == 0:
                        target_pos = self._get_target_position(agent_id, obs)
                        actions[agent_id] = RescueAction(
                            action_type=ActionSpace.MOVE,
                            target_position=Position(target_pos[0], target_pos[1])
                        )
                    else:
                        if obs.visible_buildings:
                            burning = [b for b in obs.visible_buildings if b['fire_intensity'] > 0]
                            if burning:
                                target = min(burning, key=lambda x: x['distance'])
                                actions[agent_id] = RescueAction(
                                    action_type=ActionSpace.EXTINGUISH,
                                    target_id=target['id']
                                )
                            else:
                                target_pos = self._get_target_position(agent_id, obs)
                                actions[agent_id] = RescueAction(
                                    action_type=ActionSpace.MOVE,
                                    target_position=Position(target_pos[0], target_pos[1])
                                )
                        else:
                            target_pos = self._get_target_position(agent_id, obs)
                            actions[agent_id] = RescueAction(
                                action_type=ActionSpace.MOVE,
                                target_position=Position(target_pos[0], target_pos[1])
                            )
                
                elif agent_id.startswith('police'):
                    if action_idx == 0:
                        target_pos = self._get_target_position(agent_id, obs)
                        actions[agent_id] = RescueAction(
                            action_type=ActionSpace.MOVE,
                            target_position=Position(target_pos[0], target_pos[1])
                        )
                    else:
                        if obs.visible_roads:
                            blocked = [r for r in obs.visible_roads if r['is_blocked']]
                            if blocked:
                                actions[agent_id] = RescueAction(
                                    action_type=ActionSpace.CLEAR,
                                    target_id=blocked[0]['id']
                                )
                            else:
                                target_pos = self._get_target_position(agent_id, obs)
                                actions[agent_id] = RescueAction(
                                    action_type=ActionSpace.MOVE,
                                    target_position=Position(target_pos[0], target_pos[1])
                                )
                        else:
                            target_pos = self._get_target_position(agent_id, obs)
                            actions[agent_id] = RescueAction(
                                action_type=ActionSpace.MOVE,
                                target_position=Position(target_pos[0], target_pos[1])
                            )
            
            next_observations, reward, done = self.env.step(actions)
            episode_reward += reward
            
            next_states = {aid: self.preprocessor.process_observation(obs)
                          for aid, obs in next_observations.items()}
            
            for agent_id, agent in self.agents.items():
                agent_reward = reward / len(self.agents)

                action_type = actions[agent_id].action_type
                if action_type == ActionSpace.RESCUE:
                    agent_reward += 5.0
                elif action_type == ActionSpace.EXTINGUISH:
                    agent_reward += 3.0
                elif action_type == ActionSpace.CLEAR:
                    agent_reward += 2.0
                
                action_idx = 0 if action_type == ActionSpace.MOVE else 1
                agent.remember(
                    states[agent_id],
                    action_idx,
                    agent_reward,
                    next_states[agent_id],
                    done
                )
                
                agent.train_step()
            
            states = next_states
            observations = next_observations
            step += 1
        
        stats = self.env.get_statistics()
        self.episode_rewards.append(episode_reward)
        self.episode_stats.append(stats)
        
        return {
            'reward': episode_reward,
            'stats': stats,
            'epsilon': self.agents[list(self.agents.keys())[0]].epsilon,
            'steps': step
        }
    
    def train(self, num_episodes: int = 100, save_interval: int = 20):
        print(f"Начало обучения на {num_episodes} эпизодов")
        
        for episode in tqdm(range(num_episodes)):
            result = self.train_episode()
            
            if (episode + 1) % 5 == 0:
                recent_rewards = self.episode_rewards[-5:] if len(self.episode_rewards) >= 5 else [result['reward']]
                avg_reward = np.mean(recent_rewards)
                
                print(f"\nЭпизод {episode + 1}/{num_episodes}")
                print(f"   Награда: {result['reward']:.1f} (средняя 5 эп.: {avg_reward:.1f})")
                print(f"   Спасено: {result['stats'].get('lives_saved', 0)}")
                print(f"   Погибло: {result['stats'].get('lives_lost', 0)}")
                print(f"   Epsilon: {result['epsilon']:.3f}")
            
            if save_interval > 0 and (episode + 1) % save_interval == 0:
                self.save_models(f"models/simple_checkpoint_ep{episode+1}")
        
        return self.episode_rewards, self.episode_stats
    
    def save_models(self, directory: str):
        Path(directory).mkdir(parents=True, exist_ok=True)
        
        for agent_id, agent in self.agents.items():
            filepath = f"{directory}/{agent_id}.weights.h5"
            agent.model.save_weights(filepath)
        
        with open(f"{directory}/training_stats.pkl", 'wb') as f:
            pickle.dump({
                'rewards': self.episode_rewards,
                'stats': self.episode_stats
            }, f)
        
        print(f"Модели сохранены в {directory}")

def test_simple_learning():
    config = EnvironmentConfig(
        map_width=50,
        map_height=50,
        max_timesteps=100,
        initial_fires=1,
        initial_buried=2,
        max_agents_ambulance=1,
        max_agents_fire=1,
        max_agents_police=0,

        action_failure_rate=0.01,
        false_call_rate=0.01,
        rescue_success_rate=0.95,
        
        successful_rescue_reward=100.0,
        fire_extinguished_reward=50.0,
        move_reward=0.5,
        near_target_reward=2.0
    )
    
    env = RescueEnvironment(config)
    trainer = SimpleMultiAgentTrainer(env)
    
    print("\nЗапуск тестового обучения (20 эпизодов)...")
    rewards, stats = trainer.train(num_episodes=20, save_interval=5)
    
    if len(rewards) > 0:
        print(f"\nРезультаты теста:")
        print(f"• Средняя награда: {np.mean(rewards):.2f}")
        print(f"• Лучшая награда: {np.max(rewards):.2f}")
        print(f"• Спасено жизней: {sum(s.get('lives_saved', 0) for s in stats)}")
    
    return trainer

if __name__ == "__main__":
    trainer = test_simple_learning()