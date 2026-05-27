"""QMIX / RA-QMIX trainer."""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import pickle
import random
import time
import os
from tqdm import tqdm

from environment.rescue_env import RescueEnvironment, ObservationState
from environment.entities import ActionSpace, EntityType, RescueAction, Position, BuildingState, CivilianState
from config.env_config import EnvironmentConfig
from models.neural_network import soft_update
from models.qmix_network import StandardHyperMixer, RoleAwareAttentionMixer, RoleAwareAttentionMixerV2
from magent import AgentStateProcessor, DQNAgent

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings('ignore')

GLOBAL_STATE_DIM = 27
N_AGENTS = 3


@dataclass
class JointTransition:
    global_state: np.ndarray
    observations: Dict[str, np.ndarray]
    actions: Dict[str, int]
    reward: float
    next_global_state: np.ndarray
    next_observations: Dict[str, np.ndarray]
    done: bool


class JointReplayBuffer:

    def __init__(self, capacity: int = 20000):
        self.capacity = capacity
        self.buffer: List[JointTransition] = []
        self.position = 0

    def add(self, transition: JointTransition):
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> List[JointTransition]:
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self):
        return len(self.buffer)


class QMIXTrainer:

    CURRICULUM_STAGES = [
        {'initial_buried': 1, 'initial_fires': 1},
        {'initial_buried': 2, 'initial_fires': 1},
        {'initial_buried': 2, 'initial_fires': 2},
        {'initial_buried': 3, 'initial_fires': 2},
        {'initial_buried': 4, 'initial_fires': 3},
    ]
    CURRICULUM_WINDOW = 10
    CURRICULUM_THRESHOLD = 0.7

    def __init__(self, use_ra_attention: bool = True,
                 gml_map_path: str = None, gml_scenario_path: str = None,
                 env_overrides: dict = None, ra_version: int = 1):
        self.use_ra_attention = use_ra_attention
        self.ra_version = ra_version if use_ra_attention else 0
        self.needs_obs_in_mixer = (self.ra_version == 2)
        if use_ra_attention:
            algo_name = 'RA-QMIX-V2' if ra_version == 2 else 'RA-QMIX'
        else:
            algo_name = 'QMIX'
        self.algo_name = algo_name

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

        self.role_models: Dict[EntityType, DQNAgent] = {}
        for atype in [EntityType.AMBULANCE, EntityType.FIRE_BRIGADE, EntityType.POLICE_FORCE]:
            action_space = ActionSpace.get_agent_actions(atype)
            self.role_models[atype] = DQNAgent(
                state_dim=AgentStateProcessor.STATE_DIM,
                action_dim=len(action_space),
                agent_id=atype.value,
                agent_type=atype,
            )

        self.agents: Dict[str, DQNAgent] = {
            agent_id: self.role_models[agent_entity.type]
            for agent_id, agent_entity in self.env.agents.items()
        }
        self.agent_ids = list(self.agents.keys())
        self.n_agents = len(self.agent_ids)

        self.joint_buffer = JointReplayBuffer(capacity=20000)

        _role_map = {EntityType.AMBULANCE: 0, EntityType.FIRE_BRIGADE: 1, EntityType.POLICE_FORCE: 2}
        self.role_indices = [_role_map[self.env.agents[aid].type] for aid in self.agent_ids]

        if use_ra_attention and self.ra_version == 2:
            obs_dim = AgentStateProcessor.STATE_DIM
            self.mixer        = RoleAwareAttentionMixerV2(
                n_agents=self.n_agents, state_dim=GLOBAL_STATE_DIM,
                obs_dim=obs_dim,
                embed_dim=max(self.config.qmix_embed_dim, 16),
                hidden_dim=max(self.config.qmix_mixer_hidden, 64),
                mixing_hidden=self.config.qmix_mixer_hidden,
                role_indices=self.role_indices)
            self.target_mixer = RoleAwareAttentionMixerV2(
                n_agents=self.n_agents, state_dim=GLOBAL_STATE_DIM,
                obs_dim=obs_dim,
                embed_dim=max(self.config.qmix_embed_dim, 16),
                hidden_dim=max(self.config.qmix_mixer_hidden, 64),
                mixing_hidden=self.config.qmix_mixer_hidden,
                role_indices=self.role_indices)
        elif use_ra_attention:
            self.mixer        = RoleAwareAttentionMixer(
                n_agents=self.n_agents, state_dim=GLOBAL_STATE_DIM,
                embed_dim=self.config.qmix_embed_dim,
                hidden_dim=self.config.qmix_mixer_hidden,
                role_indices=self.role_indices)
            self.target_mixer = RoleAwareAttentionMixer(
                n_agents=self.n_agents, state_dim=GLOBAL_STATE_DIM,
                embed_dim=self.config.qmix_embed_dim,
                hidden_dim=self.config.qmix_mixer_hidden,
                role_indices=self.role_indices)
        else:
            self.mixer        = StandardHyperMixer(
                n_agents=self.n_agents, state_dim=GLOBAL_STATE_DIM,
                mixing_hidden=self.config.qmix_mixer_hidden)
            self.target_mixer = StandardHyperMixer(
                n_agents=self.n_agents, state_dim=GLOBAL_STATE_DIM,
                mixing_hidden=self.config.qmix_mixer_hidden)

        dummy_q = tf.zeros((1, self.n_agents))
        dummy_s = tf.zeros((1, GLOBAL_STATE_DIM))
        if self.needs_obs_in_mixer:
            dummy_o = tf.zeros((1, self.n_agents, AgentStateProcessor.STATE_DIM))
            self.mixer(dummy_q, dummy_s, agent_obs=dummy_o)
            self.target_mixer(dummy_q, dummy_s, agent_obs=dummy_o)
        else:
            self.mixer(dummy_q, dummy_s)
            self.target_mixer(dummy_q, dummy_s)
        self.target_mixer.set_weights(self.mixer.get_weights())

        self.optimizer = keras.optimizers.Adam(learning_rate=3e-4, clipnorm=1.0)
        self.gamma = 0.97

        self.reward_scale = 0.01

        for role_agent in self.role_models.values():
            role_agent.epsilon_decay = 0.9993

        self.training_step = 0
        self.episode_rewards: List[float] = []
        self.episode_stats: List[dict] = []
        self.training_log: List[dict] = []
        self.attention_log: List[np.ndarray] = []
        self.current_stage = 0
        self._stage_window: List[float] = []

    def _create_action(self, agent_id: str, action_idx: int,
                       observation: ObservationState) -> RescueAction:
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
                    t = min(needing, key=lambda x: x['distance'])
                    target_position = Position(t['position'][0], t['position'][1])
                else:
                    target_position = Position(
                        np.random.uniform(0, self.config.map_width),
                        np.random.uniform(0, self.config.map_height))
            elif agent_entity.type == EntityType.FIRE_BRIGADE and observation.visible_buildings:
                burning = [b for b in observation.visible_buildings if b['fire_intensity'] > 0]
                if burning:
                    t = min(burning, key=lambda x: x['distance'])
                    target_position = Position(t['position'][0], t['position'][1])
                else:
                    target_position = Position(
                        np.random.uniform(0, self.config.map_width),
                        np.random.uniform(0, self.config.map_height))
            elif agent_entity.type == EntityType.POLICE_FORCE and observation.visible_roads:
                blocked = [r for r in observation.visible_roads if r['is_blocked']]
                if blocked:
                    t = min(blocked, key=lambda x: x['distance'])
                    for road in self.env.roads.values():
                        if road.id == t['id']:
                            target_position = Position(
                                (road.start.x + road.end.x) / 2,
                                (road.start.y + road.end.y) / 2)
                            break
                else:
                    target_position = Position(
                        np.random.uniform(0, self.config.map_width),
                        np.random.uniform(0, self.config.map_height))
            else:
                target_position = Position(
                    np.random.uniform(0, self.config.map_width),
                    np.random.uniform(0, self.config.map_height))

        elif action_type == ActionSpace.RESCUE and observation.visible_civilians:
            target_id = min(observation.visible_civilians,
                            key=lambda x: x['distance'])['id']

        elif action_type == ActionSpace.EXTINGUISH and observation.visible_buildings:
            burning = [b for b in observation.visible_buildings if b['fire_intensity'] > 0]
            if burning:
                target_id = min(burning, key=lambda x: x['distance'])['id']

        elif action_type == ActionSpace.CLEAR and observation.visible_roads:
            blocked = [r for r in observation.visible_roads if r['is_blocked']]
            if blocked:
                target_id = min(blocked, key=lambda x: x['distance'])['id']

        return RescueAction(action_type=action_type,
                            target_id=target_id,
                            target_position=target_position)

    def _qmix_train_step(self, batch_size: int = 64) -> dict:
        if len(self.joint_buffer) < batch_size:
            return {'loss': 0.0, 'td_mean': 0.0, 'td_std': 0.0, 'weights': None}

        transitions = self.joint_buffer.sample(batch_size)

        global_states      = np.array([t.global_state      for t in transitions], dtype=np.float32)
        next_global_states = np.array([t.next_global_state for t in transitions], dtype=np.float32)
        rewards            = np.array([t.reward            for t in transitions], dtype=np.float32)
        dones              = np.array([t.done              for t in transitions], dtype=np.float32)

        obs_batch      = {aid: np.array([t.observations[aid]      for t in transitions], np.float32)
                          for aid in self.agent_ids}
        next_obs_batch = {aid: np.array([t.next_observations[aid] for t in transitions], np.float32)
                          for aid in self.agent_ids}
        act_batch      = {aid: np.array([t.actions[aid]           for t in transitions], np.int32)
                          for aid in self.agent_ids}

        all_vars = []
        for role_agent in self.role_models.values():
            all_vars.extend(role_agent.model.trainable_variables)
        all_vars.extend(self.mixer.trainable_variables)

        gs  = tf.constant(global_states)
        ngs = tf.constant(next_global_states)
        r   = tf.constant(rewards)
        d   = tf.constant(dones)

        if self.needs_obs_in_mixer:
            agent_obs_tensor      = tf.stack(
                [obs_batch[aid]      for aid in self.agent_ids], axis=1)
            next_agent_obs_tensor = tf.stack(
                [next_obs_batch[aid] for aid in self.agent_ids], axis=1)

        with tf.GradientTape() as tape:
            q_sel = []
            for aid in self.agent_ids:
                q_all = self.agents[aid].model(obs_batch[aid], training=True)
                a_oh  = tf.one_hot(act_batch[aid], self.agents[aid].action_dim)
                q_sel.append(tf.reduce_sum(q_all * a_oh, axis=1))
            q_tensor = tf.stack(q_sel, axis=1)

            if self.needs_obs_in_mixer:
                qtot, attn_weights = self.mixer(
                    q_tensor, gs, agent_obs=agent_obs_tensor, training=True)
            else:
                qtot, attn_weights = self.mixer(q_tensor, gs, training=True)

            q_tgt = []
            for aid in self.agent_ids:
                q_online_next  = self.agents[aid].model(next_obs_batch[aid], training=False)
                best_a         = tf.argmax(q_online_next, axis=1)
                q_target_next  = self.agents[aid].target_model(next_obs_batch[aid], training=False)
                best_a_oh      = tf.one_hot(best_a, self.agents[aid].action_dim)
                q_tgt.append(tf.reduce_sum(q_target_next * best_a_oh, axis=1))
            q_tgt_tensor = tf.stack(q_tgt, axis=1)

            if self.needs_obs_in_mixer:
                qtot_target, _ = self.target_mixer(
                    q_tgt_tensor, ngs, agent_obs=next_agent_obs_tensor, training=False)
            else:
                qtot_target, _ = self.target_mixer(q_tgt_tensor, ngs, training=False)

            y    = r[:, None] + self.gamma * qtot_target * (1.0 - d[:, None])
            td   = qtot - tf.stop_gradient(y)
            loss = tf.reduce_mean(tf.keras.losses.huber(tf.stop_gradient(y), qtot))

        grads = tape.gradient(loss, all_vars)
        grads, _ = tf.clip_by_global_norm(grads, 1.0)
        self.optimizer.apply_gradients(zip(grads, all_vars))

        for role_agent in self.role_models.values():
            soft_update(role_agent.target_model, role_agent.model, tau=0.005)
        soft_update(self.target_mixer, self.mixer, tau=0.005)

        for agent in self.role_models.values():
            if agent.epsilon > agent.epsilon_min:
                agent.epsilon *= agent.epsilon_decay

        self.training_step += 1

        return {
            'loss': float(loss),
            'td_mean': float(tf.reduce_mean(tf.abs(td))),
            'td_std':  float(tf.math.reduce_std(td)),
            'weights': attn_weights.numpy().mean(axis=0)
        }

    def train_episode(self, episode_num: int) -> dict:
        self.env.reset()
        episode_reward = 0.0
        done = False
        step_weights: List[np.ndarray] = []
        episode_losses: List[float] = []

        observations = {aid: self.env.get_observation(aid) for aid in self.agent_ids}
        states = {aid: self.processor.process(observations[aid], self.env.agents[aid].type)
                  for aid in self.agent_ids}

        step = 0
        early_completion_bonus = 0

        while not done and step < self.config.max_timesteps:
            global_state = self.env.get_global_state()

            action_indices = {aid: self.agents[aid].get_action(states[aid], training=True)
                              for aid in self.agent_ids}
            actions = {aid: self._create_action(aid, action_indices[aid], observations[aid])
                       for aid in self.agent_ids}

            next_observations, reward, done = self.env.step(actions)
            episode_reward += reward

            for aid, act in actions.items():
                success = False
                if act.target_id:
                    if act.action_type == ActionSpace.RESCUE and act.target_id in self.env.civilians:
                        if self.env.civilians[act.target_id].state == CivilianState.HEALTHY:
                            success = True
                    elif act.action_type == ActionSpace.EXTINGUISH and act.target_id in self.env.buildings:
                        if self.env.buildings[act.target_id].state != BuildingState.BURNING:
                            success = True
                    elif act.action_type == ActionSpace.CLEAR and act.target_id in self.env.roads:
                        if not self.env.roads[act.target_id].is_blocked:
                            success = True
                if success:
                    self.agents[aid].success_count += 1

            next_global_state = self.env.get_global_state()

            next_states = {
                aid: self.processor.process(next_observations[aid], self.env.agents[aid].type)
                for aid in self.agent_ids
            }

            self.joint_buffer.add(JointTransition(
                global_state=global_state,
                observations={aid: states[aid] for aid in self.agent_ids},
                actions=action_indices,
                reward=reward * self.reward_scale,
                next_global_state=next_global_state,
                next_observations={aid: next_states[aid] for aid in self.agent_ids},
                done=done,
            ))

            if step % 3 == 0:
                result = self._qmix_train_step(batch_size=64)
                if result['loss'] > 0:
                    episode_losses.append(result['loss'])
                    self.training_log.append({
                        'episode': episode_num,
                        'step': step,
                        'loss': result['loss'],
                        'td_mean': result.get('td_mean', 0.0),
                        'td_std':  result.get('td_std', 0.0),
                    })
                    if result['weights'] is not None:
                        step_weights.append(result['weights'])

            states = next_states
            observations = next_observations
            step += 1

            stats = self.env.get_statistics()
            if (stats.get('lives_saved', 0) >= self.config.initial_buried and
                    stats.get('fires_extinguished', 0) >= self.config.initial_fires):
                done = True
                early_completion_bonus = (self.config.max_timesteps - step) * 3
                episode_reward += early_completion_bonus
                break

        stats = self.env.get_statistics()
        if stats.get('lives_saved', 0) >= self.config.initial_buried:
            episode_reward += 50.0
            print(f" All civilians saved! Bonus +50")

        self.episode_rewards.append(episode_reward)
        self.episode_stats.append(stats)

        if step_weights:
            self.attention_log.append(np.mean(step_weights, axis=0))
        else:
            self.attention_log.append(np.ones(self.n_agents) / self.n_agents)

        agent_success = {aid: (self.agents[aid].success_count / max(self.agents[aid].action_count, 1))
                         for aid in self.agent_ids}

        return {
            'reward': episode_reward,
            'stats': stats,
            'steps': step,
            'agent_success': agent_success,
            'epsilon': {aid: self.agents[aid].epsilon for aid in self.agent_ids},
            'mean_loss': np.mean(episode_losses) if episode_losses else 0.0,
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
        print(f"{self.algo_name} TRAINING")
        print(f"  Agents : {self.agent_ids}")
        print(f"  Mixer  : {'RoleAwareAttentionMixer' if self.use_ra_attention else 'StandardHyperMixer'}")
        print(f"  Stage 0: buried={self.config.initial_buried}, fires={self.config.initial_fires}")

        start_time = time.time()

        pbar = tqdm(range(num_episodes), desc=f"{self.algo_name} training", unit="ep")
        for episode in pbar:
            result = self.train_episode(episode)
            self._update_curriculum(result['stats'])

            stats = result['stats']
            avg_eps = float(np.mean(list(result['epsilon'].values())))
            pbar.set_postfix({
                'stage':  self.current_stage,
                'reward': f"{result['reward']:.1f}",
                'loss':   f"{result['mean_loss']:.3f}",
                'saved':  f"{stats.get('lives_saved', 0)}/{self.config.initial_buried}",
                'eps':    f"{avg_eps:.2f}",
            })

            if (episode + 1) % 3 == 0:
                recent = self.episode_rewards[-3:] if len(self.episode_rewards) >= 3 else [result['reward']]
                avg = np.mean(recent)
                tqdm.write(f"\n  Episode {episode + 1}/{num_episodes}  [stage {self.current_stage}]")
                tqdm.write(f"  reward={result['reward']:.1f}  avg3={avg:.1f}  loss={result['mean_loss']:.4f}")
                tqdm.write(f"  saved={stats.get('lives_saved', 0)}/{self.config.initial_buried}  "
                           f"fires={stats.get('fires_extinguished', 0)}/{self.config.initial_fires}  "
                           f"roads={stats.get('roads_cleared', 0)}  steps={result['steps']}")
                for aid in self.agent_ids:
                    sr = result['agent_success'][aid] * 100
                    eps = result['epsilon'][aid]
                    tqdm.write(f"  {aid}: success={sr:.1f}%, eps={eps:.3f}")

                if self.use_ra_attention and self.attention_log:
                    w = self.attention_log[-1]
                    tqdm.write(f"  attn: amb={w[0]:.3f}, fire={w[1]:.3f}, police={w[2]:.3f}")

            if (episode + 1) % 10 == 0:
                self.save_checkpoint(f"checkpoints/{self.algo_name.lower()}_ep{episode+1}")
                self.save_loss_plot()

        elapsed = time.time() - start_time
        print(f"\n{self.algo_name} TRAINING COMPLETE")
        if self.episode_rewards:
            print(f"Mean reward  : {np.mean(self.episode_rewards):.2f}")
            print(f"Best reward  : {np.max(self.episode_rewards):.2f}")
        total_saved = sum(s.get('lives_saved', 0) for s in self.episode_stats)
        total_fires = sum(s.get('fires_extinguished', 0) for s in self.episode_stats)
        print(f"Total saved  : {total_saved}")
        print(f"Total fires  : {total_fires}")
        print(f"Time         : {elapsed/60:.1f} min")

        self.plot_results()
        self.save_checkpoint(f"models/{self.algo_name.lower()}_final")

        return self.episode_rewards, self.episode_stats

    def pretrain_from_dataset(self, csv_path: str = 'data/robocup_15k.csv',
                               epochs: int = 5, batch_size: int = 128,
                               warmup_buffer: bool = True):
        from data_loader import load_bc_dataset
        from environment.entities import EntityType
        import tensorflow as tf

        type_to_name = {
            EntityType.AMBULANCE:    'Ambulance team',
            EntityType.FIRE_BRIGADE: 'Fire brigade',
            EntityType.POLICE_FORCE: 'Police force',
        }

        print(f"\n{self.algo_name}: ПРЕДОБУЧЕНИЕ НА ДАТАСЕТЕ (BC)")

        bc_data = load_bc_dataset(csv_path, verbose=True)

        for etype, dqn_agent in self.role_models.items():
            type_name = type_to_name.get(etype, '')
            states, actions = bc_data.get(type_name, (None, None))
            if states is None or len(states) == 0:
                print(f"  [!] Нет BC-данных для роли {etype.value}")
                continue

            valid   = actions < dqn_agent.action_dim
            states  = states[valid]
            actions = actions[valid]

            print(f"\n  BC: роль {etype.value} ({type_name}) — "
                  f"{len(states)} примеров × {epochs} эпох")

            optimizer = tf.keras.optimizers.Adam(learning_rate=5e-4)
            idx = np.arange(len(states))

            for ep in range(epochs):
                np.random.shuffle(idx)
                total_loss, n_batches = 0.0, 0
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

        _ = warmup_buffer

        print("\nПредобучение завершено.")

    def save_loss_plot(self, png_path: str = None):
        if not self.training_log:
            return
        if png_path is None:
            png_path = f"training_loss_{self.algo_name.lower()}.png"
        losses = [e['loss'] for e in self.training_log]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(losses, alpha=0.3, color='tab:blue', label='raw loss')
        if len(losses) > 10:
            smooth = np.convolve(losses, np.ones(10) / 10, mode='valid')
            ax.plot(range(len(smooth)), smooth, color='tab:blue', linewidth=2, label='MA-10')
        ax.set_title(f'{self.algo_name} Loss (live, {len(losses)} steps)')
        ax.set_xlabel('Training step')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(png_path, dpi=120, bbox_inches='tight')
        plt.close(fig)

    def save_checkpoint(self, directory: str):
        Path(directory).mkdir(parents=True, exist_ok=True)
        for aid, agent in self.agents.items():
            agent.model.save_weights(f"{directory}/{aid}.weights.h5")
        self.mixer.save_weights(f"{directory}/mixer.weights.h5")
        with open(f"{directory}/training_data.pkl", 'wb') as f:
            pickle.dump({
                'algo': self.algo_name,
                'episode_rewards': self.episode_rewards,
                'episode_stats': self.episode_stats,
                'attention_log': self.attention_log,
            }, f)
        print(f"  Checkpoint saved: {directory}")

    def plot_results(self):
        if len(self.episode_rewards) < 2:
            return

        n_plots = 5 if self.use_ra_attention else 4
        fig, axes = plt.subplots(2 if n_plots <= 4 else 3, 2, figsize=(12, 10))
        axes = axes.flat

        axes[0].plot(self.episode_rewards, alpha=0.5, color='steelblue')
        if len(self.episode_rewards) > 5:
            ma = np.convolve(self.episode_rewards, np.ones(5)/5, mode='valid')
            axes[0].plot(range(4, len(self.episode_rewards)), ma, 'r-', linewidth=2)
        axes[0].set_title(f'{self.algo_name} Episode Reward')
        axes[0].set_xlabel('Episode'); axes[0].grid(alpha=0.3)

        lives = [s.get('lives_saved', 0) for s in self.episode_stats]
        axes[1].plot(lives, 'g-', alpha=0.6, marker='o', markersize=3)
        axes[1].axhline(y=self.config.initial_buried, color='r', linestyle='--', alpha=0.5)
        axes[1].set_title('Lives Saved'); axes[1].set_xlabel('Episode'); axes[1].grid(alpha=0.3)

        fires = [s.get('fires_extinguished', 0) for s in self.episode_stats]
        axes[2].plot(fires, color='orange', alpha=0.6, marker='s', markersize=3)
        axes[2].axhline(y=self.config.initial_fires, color='r', linestyle='--', alpha=0.5)
        axes[2].set_title('Fires Extinguished'); axes[2].set_xlabel('Episode'); axes[2].grid(alpha=0.3)

        if self.training_log:
            losses = [entry['loss'] for entry in self.training_log]
            axes[3].plot(losses, alpha=0.4, color='purple')
            if len(losses) > 10:
                ma_l = np.convolve(losses, np.ones(10)/10, mode='valid')
                axes[3].plot(range(9, len(losses)), ma_l, 'purple', linewidth=2)
            axes[3].set_title('Qtot Loss'); axes[3].set_xlabel('Train step'); axes[3].grid(alpha=0.3)

        if self.use_ra_attention and self.attention_log and n_plots >= 5:
            log = np.array(self.attention_log)
            ax = axes[4]
            ax.stackplot(range(len(log)), log[:, 0], log[:, 1], log[:, 2],
                         labels=['Ambulance', 'Fire Brigade', 'Police'],
                         colors=['crimson', 'darkorange', 'steelblue'], alpha=0.7)
            ax.set_title('Role Attention Weights')
            ax.set_xlabel('Episode'); ax.set_ylabel('Mean Weight')
            ax.legend(loc='upper right'); ax.grid(alpha=0.3)

        plt.tight_layout()
        fname = f"{self.algo_name.lower()}_training_results.png"
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        print(f"  Plot saved: {fname}")
        plt.show()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['qmix', 'ra_qmix'], default='ra_qmix')
    parser.add_argument('--episodes', type=int, default=40)
    args = parser.parse_args()

    Path("checkpoints").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    trainer = QMIXTrainer(use_ra_attention=(args.mode == 'ra_qmix'))
    trainer.train(num_episodes=args.episodes)


if __name__ == '__main__':
    main()
