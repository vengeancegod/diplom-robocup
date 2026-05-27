import numpy as np
import tensorflow as tf
from tensorflow import keras
from typing import Optional, Tuple
import random
from typing import Optional, Tuple, Dict
from .base_agent import BaseRescueAgent
from environment.entities import EntityType, RescueAction, ActionSpace, Position
from environment.rescue_env import ObservationState
from models.neural_network import create_rescue_agent_model, PrioritizedReplayBuffer
from models.preprocessor import StatePreprocessor, ObservationEncoder
from config.agent_config import TRAINING_CONFIG

class MLAgent(BaseRescueAgent):
    def __init__(self,
                 agent_id: str,
                 agent_type: EntityType,
                 state_dim: int = 50,
                 use_preprocessing: bool = True):
        super().__init__(agent_id, agent_type)
        
        self.state_dim = state_dim
        self.action_dim = len(self.get_available_actions())
        self.available_actions = self.get_available_actions()

        self.use_preprocessing = use_preprocessing
        if use_preprocessing:
            self.preprocessor = StatePreprocessor(state_dim)
            self.encoder = ObservationEncoder(state_dim, use_normalization=True)
        else:
            self.preprocessor = None
            self.encoder = None
    
    def preprocess_observation(self, observation: ObservationState) -> np.ndarray:
        if self.use_preprocessing:
            return self.encoder.encode(observation, update_stats=True)
        else:
            return np.zeros(self.state_dim, dtype=np.float32)
    
    def action_index_to_action(self, action_idx: int, observation: ObservationState) -> RescueAction:
        action_type = self.available_actions[action_idx]
        
        target_id = None
        target_position = None
        
        if action_type == ActionSpace.RESCUE and observation.visible_civilians:
            target = min(observation.visible_civilians, key=lambda c: c['distance'])
            target_id = target['id']
            target_position = Position(target['position'][0], target['position'][1])
        
        elif action_type == ActionSpace.EXTINGUISH and observation.visible_buildings:
            burning = [b for b in observation.visible_buildings if b['fire_intensity'] > 0]
            if burning:
                target = min(burning, key=lambda b: b['distance'])
                target_id = target['id']
                target_position = Position(target['position'][0], target['position'][1])
        
        elif action_type == ActionSpace.CLEAR and observation.visible_roads:
            blocked = [r for r in observation.visible_roads if r['is_blocked']]
            if blocked:
                target_id = blocked[0]['id']
        
        elif action_type == ActionSpace.MOVE:
            if observation.visible_civilians:
                target = min(observation.visible_civilians, key=lambda c: c['distance'])
                target_position = Position(target['position'][0], target['position'][1])
            elif observation.visible_buildings:
                target = min(observation.visible_buildings, key=lambda b: b['distance'])
                target_position = Position(target['position'][0], target['position'][1])
            else:
                target_position = Position(
                    observation.agent_position[0] + np.random.uniform(-10, 10),
                    observation.agent_position[1] + np.random.uniform(-10, 10)
                )
        
        return RescueAction(
            agent_id=self.agent_id,
            action_type=action_type,
            target_id=target_id,
            target_position=target_position
        )

class DQNAgent(MLAgent):
    def __init__(self,
                 agent_id: str,
                 agent_type: EntityType,
                 state_dim: int = 50,
                 learning_rate: float = None,
                 gamma: float = None,
                 epsilon_start: float = None,
                 epsilon_end: float = None,
                 epsilon_decay: float = None):
        super().__init__(agent_id, agent_type, state_dim)

        config = TRAINING_CONFIG
        self.learning_rate = learning_rate or config.learning_rate
        self.gamma = gamma or config.gamma
        self.epsilon = epsilon_start or config.epsilon_start
        self.epsilon_min = epsilon_end or config.epsilon_end
        self.epsilon_decay = epsilon_decay or config.epsilon_decay

        self.model = create_rescue_agent_model(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            model_type='dqn',
            use_attention=True
        )
        
        self.target_model = create_rescue_agent_model(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            model_type='dqn',
            use_attention=True
        )

        self.optimizer = keras.optimizers.Adam(
            learning_rate=self.learning_rate,
            clipnorm=config.gradient_clip
        )

        self.memory = PrioritizedReplayBuffer(
            capacity=config.replay_buffer_size,
            alpha=config.priority_alpha
        )

        self.update_target_network()

        self.training_step = 0
        self.episode_step = 0
        self.losses = []
    
    def update_target_network(self):
        self.target_model.set_weights(self.model.get_weights())
    
    def select_action(self, observation: ObservationState, training: bool = True) -> RescueAction:
        if training and np.random.random() < self.epsilon:
            action_idx = np.random.randint(0, self.action_dim)
        else:
            state = self.preprocess_observation(observation)
            state = np.expand_dims(state, 0)
            q_values = self.model(state, training=False)
            action_idx = int(np.argmax(q_values[0]))

        action = self.action_index_to_action(action_idx, observation)
        
        return action
    
    def remember(self, state, action_idx, reward, next_state, done):
        self.memory.add(state, action_idx, reward, next_state, done)
    
    def train_step(self, batch_size: int = None) -> Optional[float]:
        batch_size = batch_size or TRAINING_CONFIG.batch_size
        
        if len(self.memory) < TRAINING_CONFIG.min_replay_size:
            return None
 
        beta = min(1.0, TRAINING_CONFIG.priority_beta_start + 
                  self.training_step / TRAINING_CONFIG.priority_beta_frames)
        
        states, actions, rewards, next_states, dones, indices, weights = \
            self.memory.sample(batch_size, beta=beta)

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

        if self.training_step % TRAINING_CONFIG.target_update_frequency == 0:
            self.update_target_network()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return float(loss)
    
    def update(self, observation, action, reward, next_observation, done):
        state = self.preprocess_observation(observation)
        next_state = self.preprocess_observation(next_observation)

        action_idx = self.available_actions.index(action.action_type)

        self.remember(state, action_idx, reward, next_state, done)

        loss = self.train_step()
        self.add_to_memory(observation, action, reward)
        self.update_statistics(action, reward, success=action.success)
        
        self.episode_step += 1
        
        if done:
            self.reset_episode()
    
    def save_model(self, filepath: str):
        self.model.save_weights(filepath)

        import pickle
        params = {
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'stats': self.stats
        }
        with open(filepath + '_params.pkl', 'wb') as f:
            pickle.dump(params, f)
    
    def load_model(self, filepath: str):
        self.model.load_weights(filepath)
        self.update_target_network()

        import pickle
        try:
            with open(filepath + '_params.pkl', 'rb') as f:
                params = pickle.load(f)
            self.epsilon = params['epsilon']
            self.training_step = params['training_step']
            self.stats = params['stats']
        except FileNotFoundError:
            print(" Parameters file not found, using defaults")
    
    def get_q_values(self, observation: ObservationState) -> np.ndarray:
        state = self.preprocess_observation(observation)
        state = np.expand_dims(state, 0)
        q_values = self.model(state, training=False)
        return q_values[0].numpy()
    
    def get_best_action_explanation(self, observation: ObservationState) -> Tuple[str, float, Dict]:
        q_values = self.get_q_values(observation)
        best_action_idx = np.argmax(q_values)
        best_action_name = self.available_actions[best_action_idx]
        best_q_value = q_values[best_action_idx]
        
        all_q_values = {
            action: float(q_val) 
            for action, q_val in zip(self.available_actions, q_values)
        }
        
        return best_action_name, best_q_value, all_q_values