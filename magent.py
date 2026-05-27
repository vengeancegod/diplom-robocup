import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
from tqdm import tqdm
import random
import time
import os

from environment.rescue_env import RescueEnvironment, ObservationState
from environment.entities import ActionSpace, EntityType, RescueAction, Position, BuildingState, CivilianState
from config.env_config import EnvironmentConfig
from models.neural_network import PrioritizedReplayBuffer, soft_update

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings('ignore')

class AgentStateProcessor:

    STATE_DIM = 15

    def __init__(self, map_size: float = 40.0):
        self.map_size = map_size

    def process(self, obs: ObservationState, agent_type: EntityType) -> np.ndarray:
        features = []
        ms = self.map_size

        features.extend([obs.agent_position[0] / ms,
                          obs.agent_position[1] / ms])

        features.extend([
            1.0 if agent_type == EntityType.AMBULANCE    else 0.0,
            1.0 if agent_type == EntityType.FIRE_BRIGADE else 0.0,
            1.0 if agent_type == EntityType.POLICE_FORCE else 0.0,
        ])

        if obs.visible_civilians:
            closest = min(obs.visible_civilians, key=lambda c: c['distance'])
            needing = sum(1 for c in obs.visible_civilians
                          if c.get('health', 100) < 80 or c.get('is_buried', False))
            features.append(closest['distance'] / ms)
            features.append(closest['health'] / 100.0)
            features.append(needing / max(len(obs.visible_civilians), 1))
            features.append(min(len(obs.visible_civilians) / 5.0, 1.0))
        else:
            features.extend([1.0, 1.0, 0.0, 0.0])

        if obs.visible_buildings:
            burning = [b for b in obs.visible_buildings if b['fire_intensity'] > 0]
            if burning:
                cf = min(burning, key=lambda b: b['distance'])
                features.append(cf['distance'] / ms)
                features.append(cf['fire_intensity'])
            else:
                features.extend([1.0, 0.0])
            features.append(len(burning) / max(len(obs.visible_buildings), 1))
        else:
            features.extend([1.0, 0.0, 0.0])

        if obs.visible_roads:
            blocked = [r for r in obs.visible_roads if r['is_blocked']]
            features.append(len(blocked) / max(len(obs.visible_roads), 1))
            bd = min((r['distance'] for r in blocked), default=ms)
            features.append(bd / ms)
        else:
            features.extend([0.0, 1.0])

        if agent_type == EntityType.FIRE_BRIGADE:
            features.append(obs.agent_resources.get('water', 0) / 100.0)
        elif agent_type == EntityType.AMBULANCE:
            features.append(1.0 if obs.agent_resources.get('carrying') else 0.0)
        else:
            features.append(1.0)

        assert len(features) == self.STATE_DIM, \
            f"Expected {self.STATE_DIM} features, got {len(features)}"
        return np.array(features, dtype=np.float32)

class DQNAgent:

    def __init__(self, state_dim: int, action_dim: int, agent_id: str, agent_type: EntityType):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.agent_id = agent_id
        self.agent_type = agent_type

        self.gamma = 0.97
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.997
        self.learning_rate = 0.001

        self.model = self._build_model()
        self.target_model = self._build_model()
        self.target_model.set_weights(self.model.get_weights())

        self.optimizer = keras.optimizers.Adam(
            learning_rate=self.learning_rate, clipnorm=1.0)

        self.memory = PrioritizedReplayBuffer(capacity=5000)

        self.training_step = 0
        self.success_count = 0
        self.action_count = 0
        self.losses = []

    def _build_model(self):
        inputs = keras.Input(shape=(self.state_dim,))
        x = keras.layers.Dense(64, activation='relu')(inputs)
        x = keras.layers.Dense(64, activation='relu')(x)
        v = keras.layers.Dense(32, activation='relu')(x)
        v = keras.layers.Dense(1, name='value')(v)
        a = keras.layers.Dense(32, activation='relu')(x)
        a = keras.layers.Dense(self.action_dim, name='advantage')(a)
        q = v + (a - keras.ops.mean(a, axis=1, keepdims=True))
        return keras.Model(inputs, q)

    def get_action(self, state: np.ndarray, training: bool = True) -> int:
        self.action_count += 1
        if training and np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_dim)
        state_batch = np.expand_dims(state, 0)
        q_values = self.model(state_batch, training=False)
        return int(np.argmax(q_values[0]))

    def remember(self, state, action, reward, next_state, done):
        self.memory.add(state, action, reward, next_state, done)

    def train_step(self, batch_size: int = 64):
        if len(self.memory) < batch_size:
            return 0.0

        beta = min(1.0, 0.4 + self.training_step * 6e-4)
        states, actions, rewards, next_states, dones, indices, weights = \
            self.memory.sample(batch_size, beta=beta)

        with tf.GradientTape() as tape:
            q_values = self.model(states, training=True)
            q_action = tf.reduce_sum(
                q_values * tf.one_hot(actions, self.action_dim), axis=1)

            next_q_online = self.model(next_states, training=False)
            best_actions = tf.argmax(next_q_online, axis=1)
            next_q_target = self.target_model(next_states, training=False)
            next_q_value = tf.reduce_sum(
                next_q_target * tf.one_hot(best_actions, self.action_dim), axis=1)

            target = rewards + (1.0 - dones) * self.gamma * next_q_value
            loss = tf.reduce_mean(
                weights * tf.keras.losses.huber(target, q_action))

        gradients = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))

        td_signed = (target - q_action).numpy()
        td_errors = np.abs(td_signed)
        self.memory.update_priorities(indices, td_errors + 1e-6)

        soft_update(self.target_model, self.model, tau=0.01)

        self.training_step += 1
        self.losses.append(float(loss))
        self._last_td_mean = float(td_errors.mean())
        self._last_td_std  = float(td_signed.std())

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return float(loss)

class MultiAgentDQNTrainer:

    CURRICULUM_STAGES = [
        {'initial_buried': 1, 'initial_fires': 1},
        {'initial_buried': 2, 'initial_fires': 1},
        {'initial_buried': 2, 'initial_fires': 2},
        {'initial_buried': 3, 'initial_fires': 2},
        {'initial_buried': 4, 'initial_fires': 3},
    ]
    CURRICULUM_WINDOW = 10
    CURRICULUM_THRESHOLD = 0.7

    def __init__(self, gml_map_path: str = None, gml_scenario_path: str = None,
                 env_overrides: dict = None):
        overrides = env_overrides or {}
        self.config = EnvironmentConfig(
            map_width=overrides.get('map_width', 40),
            map_height=overrides.get('map_height', 40),
            max_timesteps=overrides.get('max_timesteps', 200),
            initial_fires=self.CURRICULUM_STAGES[0]['initial_fires'],
            initial_buried=self.CURRICULUM_STAGES[0]['initial_buried'],
            max_agents_ambulance=overrides.get('max_agents_ambulance', 1),
            max_agents_fire=overrides.get('max_agents_fire', 1),
            max_agents_police=overrides.get('max_agents_police', 1),
            fire_water_capacity=150,
            police_clear_power=35,
            action_failure_rate=0.02,
            false_call_rate=0.005,
            rescue_success_rate=0.95,
            extinguish_success_rate=0.9,
            clear_success_rate=0.9,
            fire_spread_rate=0.02,
            building_collapse_prob=0.01,
            successful_rescue_reward=200.0,
            fire_extinguished_reward=100.0,
            road_cleared_reward=50.0,
            move_reward=2.0,
            near_target_reward=3.0,
            gml_map_path=gml_map_path,
            gml_scenario_path=gml_scenario_path,
            rescue_proximity=overrides.get('rescue_proximity', 8.0),
            extinguish_proximity=overrides.get('extinguish_proximity', 8.0),
            clear_proximity=overrides.get('clear_proximity', 8.0),
            agent_vision_range=overrides.get('agent_vision_range', 25.0),
            agent_move_speed=overrides.get('agent_move_speed', 3.0),
        )

        self.env = RescueEnvironment(self.config)
        self.processor = AgentStateProcessor(map_size=float(self.config.map_width))

        self.shared_buffers = {
            EntityType.AMBULANCE:    PrioritizedReplayBuffer(capacity=10000),
            EntityType.FIRE_BRIGADE: PrioritizedReplayBuffer(capacity=10000),
            EntityType.POLICE_FORCE: PrioritizedReplayBuffer(capacity=10000),
        }

        self.role_models: Dict[EntityType, DQNAgent] = {}
        for atype in [EntityType.AMBULANCE, EntityType.FIRE_BRIGADE, EntityType.POLICE_FORCE]:
            action_space = ActionSpace.get_agent_actions(atype)
            role_agent = DQNAgent(
                state_dim=AgentStateProcessor.STATE_DIM,
                action_dim=len(action_space),
                agent_id=atype.value,
                agent_type=atype,
            )
            role_agent.memory = self.shared_buffers[atype]
            self.role_models[atype] = role_agent

        self.agents = {
            agent_id: self.role_models[agent_entity.type]
            for agent_id, agent_entity in self.env.agents.items()
        }

        self.episode_rewards = []
        self.episode_stats = []
        self.training_log = []
        self.current_stage = 0
        self._stage_window: list = []
    
    def _create_action(self, agent_id: str, action_idx: int, observation: ObservationState) -> RescueAction:
        agent_entity = self.env.agents[agent_id]
        action_space = ActionSpace.get_agent_actions(agent_entity.type)
        action_type = action_space[action_idx]
        target_id = None
        target_position = None
        
        if action_type == ActionSpace.MOVE:
            if agent_entity.type == EntityType.AMBULANCE and observation.visible_civilians:
                needing = [c for c in observation.visible_civilians
                           if c.get('is_buried', False) or c.get('health', 100) < 100]
                if needing:
                    target = min(needing, key=lambda x: x['distance'])
                    target_position = Position(target['position'][0], target['position'][1])
                else:
                    target_position = Position(
                        np.random.uniform(0, self.config.map_width),
                        np.random.uniform(0, self.config.map_height))
            elif agent_entity.type == EntityType.FIRE_BRIGADE and observation.visible_buildings:
                burning = [b for b in observation.visible_buildings if b['fire_intensity'] > 0]
                if burning:
                    target = min(burning, key=lambda x: x['distance'])
                    target_position = Position(target['position'][0], target['position'][1])
                else:
                    target_position = Position(
                        np.random.uniform(0, self.config.map_width),
                        np.random.uniform(0, self.config.map_height)
                    )
            elif agent_entity.type == EntityType.POLICE_FORCE and observation.visible_roads:
                blocked = [r for r in observation.visible_roads if r['is_blocked']]
                if blocked:
                    target = min(blocked, key=lambda x: x['distance'])
                    for road in self.env.roads.values():
                        if road.id == target['id']:
                            target_position = Position(
                                (road.start.x + road.end.x) / 2,
                                (road.start.y + road.end.y) / 2
                            )
                            break
                else:
                    target_position = Position(
                        np.random.uniform(0, self.config.map_width),
                        np.random.uniform(0, self.config.map_height)
                    )
            else:
                target_position = Position(
                    np.random.uniform(0, self.config.map_width),
                    np.random.uniform(0, self.config.map_height)
                )
        
        elif action_type == ActionSpace.RESCUE and observation.visible_civilians:
            target = min(observation.visible_civilians, key=lambda x: x['distance'])
            target_id = target['id']
        
        elif action_type == ActionSpace.EXTINGUISH and observation.visible_buildings:
            burning = [b for b in observation.visible_buildings if b['fire_intensity'] > 0]
            if burning:
                target = min(burning, key=lambda x: x['distance'])
                target_id = target['id']
        
        elif action_type == ActionSpace.CLEAR and observation.visible_roads:
            blocked = [r for r in observation.visible_roads if r['is_blocked']]
            if blocked:
                target = min(blocked, key=lambda x: x['distance'])
                target_id = target['id']
        
        return RescueAction(
            action_type=action_type,
            target_id=target_id,
            target_position=target_position
        )
    
    def _get_individual_reward(self, agent_id: str, action: RescueAction,
                               global_reward: float, success: bool) -> float:
        agent_entity = self.env.agents[agent_id]
        if success:
            if agent_entity.type == EntityType.AMBULANCE and action.action_type == ActionSpace.RESCUE:
                self.agents[agent_id].success_count += 1
            elif agent_entity.type == EntityType.FIRE_BRIGADE and action.action_type == ActionSpace.EXTINGUISH:
                self.agents[agent_id].success_count += 1
            elif agent_entity.type == EntityType.POLICE_FORCE and action.action_type == ActionSpace.CLEAR:
                self.agents[agent_id].success_count += 1
        return global_reward / max(len(self.agents), 1)
    
    def train_episode(self, episode_num: int) -> dict:
        self.env.reset()
        episode_reward = 0
        done = False
        episode_losses = []
        
        observations = {
            agent_id: self.env.get_observation(agent_id)
            for agent_id in self.agents.keys()
        }
        
        states = {
            agent_id: self.processor.process(obs, self.env.agents[agent_id].type)
            for agent_id, obs in observations.items()
        }
        
        step = 0
        early_completion_bonus = 0
        
        while not done and step < self.config.max_timesteps:
            actions = {}
            for agent_id, agent in self.agents.items():
                action_idx = agent.get_action(states[agent_id], training=True)
                actions[agent_id] = self._create_action(
                    agent_id, action_idx, observations[agent_id]
                )
            
            next_observations, reward, done = self.env.step(actions)
            episode_reward += reward
            
            next_states = {
                agent_id: self.processor.process(obs, self.env.agents[agent_id].type)
                for agent_id, obs in next_observations.items()
            }
            
            for agent_id, agent in self.agents.items():
                action_success = False
                action_type = actions[agent_id].action_type
                
                if action_type == ActionSpace.RESCUE and actions[agent_id].target_id:
                    if actions[agent_id].target_id in self.env.civilians:
                        civ = self.env.civilians[actions[agent_id].target_id]
                        if civ.state == CivilianState.HEALTHY:
                            action_success = True
                
                elif action_type == ActionSpace.EXTINGUISH and actions[agent_id].target_id:
                    if actions[agent_id].target_id in self.env.buildings:
                        bld = self.env.buildings[actions[agent_id].target_id]
                        if bld.state != BuildingState.BURNING:
                            action_success = True
                
                elif action_type == ActionSpace.CLEAR and actions[agent_id].target_id:
                    if actions[agent_id].target_id in self.env.roads:
                        road = self.env.roads[actions[agent_id].target_id]
                        if not road.is_blocked:
                            action_success = True
                
                individual_reward = self._get_individual_reward(
                    agent_id, actions[agent_id], reward, action_success
                )
                
                action_space = ActionSpace.get_agent_actions(self.env.agents[agent_id].type)
                action_idx = action_space.index(action_type) if action_type in action_space else 0
                
                agent.remember(
                    states[agent_id],
                    action_idx,
                    individual_reward,
                    next_states[agent_id],
                    done
                )

            if step % 3 == 0:
                for atype, role_agent in self.role_models.items():
                    loss = role_agent.train_step()
                    if loss > 0:
                        episode_losses.append(loss)
                        self.training_log.append({
                            'episode': episode_num,
                            'agent': atype.value,
                            'step': step,
                            'loss': loss,
                            'td_mean': getattr(role_agent, '_last_td_mean', 0.0),
                            'td_std':  getattr(role_agent, '_last_td_std', 0.0),
                            'epsilon': role_agent.epsilon
                        })
            
            states = next_states
            observations = next_observations
            step += 1
            
            stats = self.env.get_statistics()
            saved = stats.get('lives_saved', 0)
            fires = stats.get('fires_extinguished', 0)
            
            if saved >= self.config.initial_buried and fires >= self.config.initial_fires:
                done = True
                early_completion_bonus = (self.config.max_timesteps - step) * 3
                episode_reward += early_completion_bonus
                break
        
        stats = self.env.get_statistics()
        saved = stats.get('lives_saved', 0)
        if saved >= self.config.initial_buried:
            full_rescue_bonus = 50.0
            episode_reward += full_rescue_bonus
            print(f" ВСЕ гражданские спасены! Бонус: {full_rescue_bonus}")
        
        self.episode_rewards.append(episode_reward)
        self.episode_stats.append(stats)
        
        agent_success = {}
        for agent_id, agent in self.agents.items():
            if agent.action_count > 0:
                success_rate = agent.success_count / agent.action_count
                agent_success[agent_id] = success_rate
        
        return {
            'reward': episode_reward,
            'stats': stats,
            'steps': step,
            'agent_success': agent_success,
            'epsilon': {aid: a.epsilon for aid, a in self.agents.items()},
            'mean_loss': np.mean(episode_losses) if episode_losses else 0.0
        }
    
    def _update_curriculum(self, stats: dict) -> bool:
        buried_goal = self.CURRICULUM_STAGES[self.current_stage]['initial_buried']
        fires_goal  = self.CURRICULUM_STAGES[self.current_stage]['initial_fires']
        success = (stats.get('lives_saved', 0) >= buried_goal and
                   stats.get('fires_extinguished', 0) >= fires_goal)
        self._stage_window.append(float(success))
        if len(self._stage_window) > self.CURRICULUM_WINDOW:
            self._stage_window.pop(0)

        if (len(self._stage_window) >= self.CURRICULUM_WINDOW and
                np.mean(self._stage_window) >= self.CURRICULUM_THRESHOLD and
                self.current_stage < len(self.CURRICULUM_STAGES) - 1):
            self.current_stage += 1
            stage = self.CURRICULUM_STAGES[self.current_stage]
            self.config.initial_buried = stage['initial_buried']
            self.config.initial_fires  = stage['initial_fires']
            self._stage_window = []
            print(f"\n  Curriculum stage {self.current_stage}: "
                  f"buried={stage['initial_buried']}, fires={stage['initial_fires']}")
            return True
        return False

    def train(self, num_episodes: int = 40):
        print("MULTI-AGENT DQN TRAINING")
        print(f"  Agents : {len(self.agents)} ({', '.join(self.agents.keys())})")
        print(f"  Stage 0: buried={self.config.initial_buried}, "
              f"fires={self.config.initial_fires}")
        print(f"  Max steps: {self.config.max_timesteps}")

        start_time = time.time()

        pbar = tqdm(range(num_episodes), desc="IQL training", unit="ep")
        for episode in pbar:
            result = self.train_episode(episode)

            self._update_curriculum(result['stats'])

            stats = result['stats']
            avg_eps = float(np.mean([a.epsilon for a in self.agents.values()]))
            pbar.set_postfix({
                'stage':  self.current_stage,
                'reward': f"{result['reward']:.1f}",
                'loss':   f"{result['mean_loss']:.3f}",
                'saved':  f"{stats.get('lives_saved', 0)}/{self.config.initial_buried}",
                'eps':    f"{avg_eps:.2f}",
            })

            if (episode + 1) % 3 == 0:
                recent_rewards = (self.episode_rewards[-3:]
                                  if len(self.episode_rewards) >= 3
                                  else [result['reward']])
                avg_reward = np.mean(recent_rewards)

                tqdm.write(f"\n  Episode {episode + 1}/{num_episodes}  "
                           f"[stage {self.current_stage}]")
                tqdm.write(f"  reward={result['reward']:.1f}  avg3={avg_reward:.1f}  loss={result['mean_loss']:.4f}")
                tqdm.write(f"  saved={stats.get('lives_saved', 0)}/"
                           f"{self.config.initial_buried}  "
                           f"fires={stats.get('fires_extinguished', 0)}/"
                           f"{self.config.initial_fires}  "
                           f"roads={stats.get('roads_cleared', 0)}  "
                           f"steps={result['steps']}")

                for agent_id, agent in self.agents.items():
                    if agent.action_count > 0:
                        sr = agent.success_count / agent.action_count * 100
                        tqdm.write(f"  {agent_id}: actions={agent.action_count}, "
                                   f"success={sr:.1f}%, eps={agent.epsilon:.3f}")

            if (episode + 1) % 10 == 0:
                self.save_checkpoint(f"checkpoints/multi_agent_ep{episode+1}")
                self.save_loss_plot("training_loss_iql.png")
        
        elapsed_time = time.time() - start_time
        print("\nИТОГИ МНОГОАГЕНТНОГО ОБУЧЕНИЯ")
        
        if self.episode_rewards:
            print(f"Средняя награда: {np.mean(self.episode_rewards):.2f}")
            print(f"Лучшая награда: {np.max(self.episode_rewards):.2f}")
        
        total_saved = sum(s.get('lives_saved', 0) for s in self.episode_stats)
        total_fires = sum(s.get('fires_extinguished', 0) for s in self.episode_stats)
        total_roads = sum(s.get('roads_cleared', 0) for s in self.episode_stats)
        print(f"Всего спасено: {total_saved}/{num_episodes * self.config.initial_buried}")
        print(f"Всего потушено: {total_fires}/{num_episodes * self.config.initial_fires}")
        print(f"Всего дорог очищено: {total_roads}")
        
        print("\nСТАТИСТИКА АГЕНТОВ:")
        for agent_id, agent in self.agents.items():
            if agent.action_count > 0:
                success_rate = agent.success_count / agent.action_count * 100
                print(f"  {agent_id}: действия={agent.action_count}, успешность={success_rate:.1f}%, epsilon={agent.epsilon:.3f}")
        
        print(f"\nВремя обучения: {elapsed_time/60:.1f} минут")
        
        self.plot_results()
        self.save_checkpoint("models/multi_agent_final")
        
        return self.episode_rewards, self.episode_stats
    
    def pretrain_from_dataset(self, csv_path: str = 'data/robocup_15k.csv',
                               epochs: int = 5, batch_size: int = 128,
                               warmup_buffer: bool = True):
        from data_loader import load_bc_dataset, build_offline_transitions
        from environment.entities import EntityType
        import tensorflow as tf

        type_to_entity = {
            'Ambulance team': EntityType.AMBULANCE,
            'Fire brigade':   EntityType.FIRE_BRIGADE,
            'Police force':   EntityType.POLICE_FORCE,
        }


        bc_data = load_bc_dataset(csv_path, verbose=True)

        type_to_name = {EntityType.AMBULANCE:    'Ambulance team',
                        EntityType.FIRE_BRIGADE: 'Fire brigade',
                        EntityType.POLICE_FORCE: 'Police force'}

        for etype, dqn_agent in self.role_models.items():
            type_name = type_to_name[etype]

            states, actions = bc_data.get(type_name, (None, None))
            if states is None or len(states) == 0:
                print(f"  [!] Нет BC-данных для роли {etype.value}")
                continue

            valid = actions < dqn_agent.action_dim
            states  = states[valid]
            actions = actions[valid]

            print(f"\n  BC: роль {etype.value} ({type_name}) — "
                  f"{len(states)} примеров × {epochs} эпох")

            optimizer = tf.keras.optimizers.Adam(learning_rate=5e-4)
            idx = np.arange(len(states))

            for ep in range(epochs):
                np.random.shuffle(idx)
                total_loss = 0.0
                n_batches  = 0
                starts = list(range(0, len(idx), batch_size))
                bc_bar = tqdm(starts, desc=f"    Эпоха {ep+1}/{epochs}",
                              unit="batch", leave=False)
                for start in bc_bar:
                    batch_idx = idx[start:start + batch_size]
                    s_batch   = states[batch_idx]
                    a_batch   = actions[batch_idx]

                    with tf.GradientTape() as tape:
                        logits = dqn_agent.model(s_batch, training=True)
                        loss   = tf.reduce_mean(
                            tf.keras.losses.sparse_categorical_crossentropy(
                                a_batch, logits, from_logits=True))

                    grads = tape.gradient(loss, dqn_agent.model.trainable_variables)
                    optimizer.apply_gradients(
                        zip(grads, dqn_agent.model.trainable_variables))
                    total_loss += float(loss)
                    n_batches  += 1
                    bc_bar.set_postfix(loss=f"{total_loss/max(n_batches,1):.4f}")

                print(f"    Эпоха {ep+1}/{epochs}  loss={total_loss/max(n_batches,1):.4f}")

            dqn_agent.target_model.set_weights(dqn_agent.model.get_weights())

        if warmup_buffer:
            print("\n  Заполняем replay buffer из датасета (warm-start)...")
            transitions = build_offline_transitions(csv_path, verbose=True)

            for tr in transitions:
                etype     = type_to_entity.get(tr['type'])
                if etype is None:
                    continue
                buf = self.shared_buffers.get(etype)
                if buf is None:
                    continue
                buf.add(tr['state'], tr['action'], tr['reward'],
                        tr['next_state'], tr['done'])

            print(f"  Replay buffer заполнен.")
            for etype, buf in self.shared_buffers.items():
                print(f"    {etype.value}: {len(buf)} переходов")

        print("\nПредобучение завершено.")

    def save_loss_plot(self, png_path: str = "training_loss_iql.png"):
        if not self.training_log:
            return
        losses = [e['loss'] for e in self.training_log]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(losses, alpha=0.3, color='tab:blue', label='raw loss')
        if len(losses) > 10:
            smooth = np.convolve(losses, np.ones(10) / 10, mode='valid')
            ax.plot(range(len(smooth)), smooth, color='tab:blue', linewidth=2, label='MA-10')
        ax.set_title(f'IQL Loss (live, {len(losses)} steps)')
        ax.set_xlabel('Training step')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(png_path, dpi=120, bbox_inches='tight')
        plt.close(fig)

    def save_checkpoint(self, directory: str):
        Path(directory).mkdir(parents=True, exist_ok=True)
        for agent_id, agent in self.agents.items():
            agent.model.save_weights(f"{directory}/{agent_id}.weights.h5")
        with open(f"{directory}/training_data.pkl", 'wb') as f:
            pickle.dump({
                'episode_rewards': self.episode_rewards,
                'episode_stats': self.episode_stats,
                'config': {
                    'initial_buried': self.config.initial_buried,
                    'initial_fires': self.config.initial_fires,
                    'max_agents': {
                        'ambulance': self.config.max_agents_ambulance,
                        'fire': self.config.max_agents_fire,
                        'police': self.config.max_agents_police
                    }
                }
            }, f)
        
        print(f"Чекпоинт сохранен в {directory}")
    
    def plot_results(self):
        if len(self.episode_rewards) < 2:
            print("Недостаточно данных для визуализации")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        axes[0, 0].plot(self.episode_rewards, alpha=0.6)
        if len(self.episode_rewards) > 5:
            window = 5
            moving_avg = np.convolve(self.episode_rewards, np.ones(window)/window, mode='valid')
            axes[0, 0].plot(range(window-1, len(self.episode_rewards)), moving_avg, 'r-', linewidth=2)
        axes[0, 0].set_title('Награды за эпизод')
        axes[0, 0].set_xlabel('Эпизод')
        axes[0, 0].set_ylabel('Награда')
        axes[0, 0].grid(alpha=0.3)
        
        lives_saved = [s.get('lives_saved', 0) for s in self.episode_stats]
        axes[0, 1].plot(lives_saved, 'g-', alpha=0.6, marker='o', markersize=3)
        axes[0, 1].axhline(y=self.config.initial_buried, color='r', linestyle='--', alpha=0.5)
        axes[0, 1].set_title('Спасенные жизни за эпизод')
        axes[0, 1].set_xlabel('Эпизод')
        axes[0, 1].set_ylabel('Количество')
        axes[0, 1].grid(alpha=0.3)
        
        fires_extinguished = [s.get('fires_extinguished', 0) for s in self.episode_stats]
        axes[1, 0].plot(fires_extinguished, 'orange', alpha=0.6, marker='s', markersize=3)
        axes[1, 0].axhline(y=self.config.initial_fires, color='r', linestyle='--', alpha=0.5)
        axes[1, 0].set_title('Потущенные пожары')
        axes[1, 0].set_xlabel('Эпизод')
        axes[1, 0].set_ylabel('Количество')
        axes[1, 0].grid(alpha=0.3)
        
        efficiency = []
        for i, stats in enumerate(self.episode_stats):
            saved = stats.get('lives_saved', 0) / max(self.config.initial_buried, 1)
            fires = stats.get('fires_extinguished', 0) / max(self.config.initial_fires, 1)
            roads = stats.get('roads_cleared', 0) / max(i+1, 1) * 0.3
            eff = (saved + fires + roads) / 2.3
            efficiency.append(eff)
        
        axes[1, 1].plot(efficiency, 'purple', alpha=0.6, linewidth=2)
        axes[1, 1].axhline(y=0.8, color='g', linestyle='--', alpha=0.5)
        axes[1, 1].axhline(y=1.0, color='gold', linestyle='--', alpha=0.5)
        axes[1, 1].set_title('Общая эффективность')
        axes[1, 1].set_xlabel('Эпизод')
        axes[1, 1].set_ylabel('Эффективность')
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('multi_agent_training_results.png', dpi=150, bbox_inches='tight')
        plt.show()

def main():
    print("Скорая + Пожарный + Полиция учатся взаимодействовать")
    Path("checkpoints").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    trainer = MultiAgentDQNTrainer()
    rewards, stats = trainer.train(num_episodes=40)

    print(" ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    print("   • График: multi_agent_training_results.png")
    print("   • Модели: models/multi_agent_final/")

if __name__ == "__main__":
    main()