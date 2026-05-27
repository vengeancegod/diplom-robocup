from typing import Dict, List, Optional, Callable
from dataclasses import dataclass
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path

from environment.rescue_env import RescueEnvironment
from environment.policies import CompositePolicy
from agents.base_agent import BaseRescueAgent
from config.env_config import EnvironmentConfig

@dataclass
class SimulationConfig:
    num_episodes: int = 100
    max_steps_per_episode: int = 500
    save_frequency: int = 10
    verbose: bool = True
    render: bool = False
    collect_statistics: bool = True
    save_trajectories: bool = False

class RescueSimulator:
    def __init__(self,
                 env: RescueEnvironment,
                 agents: Dict[str, BaseRescueAgent],
                 policy: CompositePolicy = None,
                 config: SimulationConfig = None):

        self.env = env
        self.agents = agents
        self.policy = policy or CompositePolicy()
        self.config = config or SimulationConfig()

        self.episode_rewards = []
        self.episode_stats = []
        self.trajectories = [] if self.config.save_trajectories else None

        self.callbacks = {
            'on_episode_start': [],
            'on_episode_end': [],
            'on_step': []
        }
    
    def register_callback(self, event: str, callback: Callable):
        if event in self.callbacks:
            self.callbacks[event].append(callback)
    
    def _trigger_callbacks(self, event: str, **kwargs):
        for callback in self.callbacks.get(event, []):
            callback(**kwargs)
    
    def run_episode(self, episode_num: int, training: bool = True) -> Dict:
        self._trigger_callbacks('on_episode_start', episode=episode_num)

        self.env.reset()

        for agent in self.agents.values():
            agent.reset_episode()
        
        done = False
        episode_reward = 0.0
        step = 0

        if self.config.save_trajectories:
            trajectory = {
                'episode': episode_num,
                'steps': []
            }

        observations = {
            agent_id: self.env.get_observation(agent_id)
            for agent_id in self.agents.keys()
        }

        while not done and step < self.config.max_steps_per_episode:
            actions = {}
            for agent_id, agent in self.agents.items():
                action = agent.select_action(observations[agent_id], training=training)
                actions[agent_id] = action

            next_observations, reward, done = self.env.step(actions)

            for agent_id, agent in self.agents.items():
                agent.update(
                    observations[agent_id],
                    actions[agent_id],
                    reward / len(self.agents),  
                    next_observations[agent_id],
                    done
                )

            if self.config.save_trajectories:
                step_data = {
                    'step': step,
                    'actions': {aid: a.action_type for aid, a in actions.items()},
                    'reward': reward,
                    'done': done
                }
                trajectory['steps'].append(step_data)
            
            self._trigger_callbacks('on_step', 
                                   step=step,
                                   observations=observations,
                                   actions=actions,
                                   reward=reward)
            
            observations = next_observations
            episode_reward += reward
            step += 1
        
        stats = self.env.get_statistics()
        stats['episode'] = episode_num
        stats['steps'] = step
        stats['reward'] = episode_reward
        stats['done'] = done

        policy_score = self.policy.evaluate_mission(stats)
        stats['policy_score'] = policy_score

        self.episode_rewards.append(episode_reward)
        self.episode_stats.append(stats)
        
        if self.config.save_trajectories:
            self.trajectories.append(trajectory)

        self._trigger_callbacks('on_episode_end', 
                               episode=episode_num,
                               stats=stats)
        
        return stats
    
    def run_simulation(self, training: bool = True) -> Dict:
        print(f"Запуск симуляции: {self.config.num_episodes} эпизодов")
        
        iterator = range(self.config.num_episodes)
        if self.config.verbose:
            iterator = tqdm(iterator, desc="Симуляция")
        
        for episode in iterator:
            stats = self.run_episode(episode, training=training)

            if self.config.verbose and (episode + 1) % self.config.save_frequency == 0:
                avg_reward = np.mean(self.episode_rewards[-self.config.save_frequency:])
                avg_lives_saved = np.mean([s['lives_saved'] for s in self.episode_stats[-self.config.save_frequency:]])
                
                print(f"\nЭпизод {episode + 1}/{self.config.num_episodes}")
                print(f"  Средняя награда: {avg_reward:.2f}")
                print(f"  Средние спасенные: {avg_lives_saved:.2f}")

        summary = self.get_summary_statistics()
        print(f"Всего эпизодов: {self.config.num_episodes}")
        print(f"Средняя награда: {summary['mean_reward']:.2f}")
        print(f"Средние спасенные: {summary['mean_lives_saved']:.2f}")
        print(f"Средняя успешность: {summary['success_rate']:.1%}")
        return summary
    
    def get_summary_statistics(self) -> Dict:
        if not self.episode_stats:
            return {}
        
        summary = {
            'num_episodes': len(self.episode_stats),
            'mean_reward': np.mean(self.episode_rewards),
            'std_reward': np.std(self.episode_rewards),
            'min_reward': np.min(self.episode_rewards),
            'max_reward': np.max(self.episode_rewards),
        }

        metrics = ['lives_saved', 'lives_lost', 'buildings_saved', 
                  'buildings_destroyed', 'fires_extinguished', 'roads_cleared']
        
        for metric in metrics:
            values = [s.get(metric, 0) for s in self.episode_stats]
            summary[f'mean_{metric}'] = np.mean(values)
            summary[f'std_{metric}'] = np.std(values)

        successes = sum(1 for s in self.episode_stats 
                       if s.get('lives_saved', 0) > s.get('lives_lost', 0))
        summary['success_rate'] = successes / len(self.episode_stats)

        summary['agent_stats'] = {
            agent_id: agent.get_statistics_summary()
            for agent_id, agent in self.agents.items()
        }
        
        return summary
    
    def save_results(self, directory: str):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        import pandas as pd
        df = pd.DataFrame(self.episode_stats)
        df.to_csv(path / 'episode_stats.csv', index=False)

        summary = self.get_summary_statistics()
        with open(path / 'summary.json', 'w') as f:
            summary_serializable = {
                k: float(v) if isinstance(v, (np.float32, np.float64)) else v
                for k, v in summary.items()
                if k != 'agent_stats'  
            }
            json.dump(summary_serializable, f, indent=2)

        if self.config.save_trajectories and self.trajectories:
            with open(path / 'trajectories.json', 'w') as f:
                json.dump(self.trajectories, f, indent=2)

    
    def load_results(self, directory: str):
        path = Path(directory)

        import pandas as pd
        df = pd.read_csv(path / 'episode_stats.csv')
        self.episode_stats = df.to_dict('records')
        self.episode_rewards = df['reward'].tolist()

        with open(path / 'summary.json', 'r') as f:
            summary = json.load(f)

        return summary
    
    def evaluate_agents(self, num_episodes: int = 100) -> Dict:
        original_num = self.config.num_episodes
        self.config.num_episodes = num_episodes

        summary = self.run_simulation(training=False)

        self.config.num_episodes = original_num
        
        return summary
    
    def compare_with_baseline(self, baseline_agents: Dict[str, BaseRescueAgent],  num_episodes: int = 100) -> Dict:

        current_summary = self.evaluate_agents(num_episodes)

        baseline_simulator = RescueSimulator(
            env=self.env,
            agents=baseline_agents,
            policy=self.policy,
            config=SimulationConfig(
                num_episodes=num_episodes,
                verbose=False
            )
        )
        baseline_summary = baseline_simulator.run_simulation(training=False)

        comparison = {
            'current': current_summary,
            'baseline': baseline_summary,
            'improvements': {}
        }
        
        metrics = ['mean_lives_saved', 'mean_reward', 'success_rate']
        for metric in metrics:
            current_val = current_summary.get(metric, 0)
            baseline_val = baseline_summary.get(metric, 0)
            improvement = ((current_val - baseline_val) / max(baseline_val, 1e-6)) * 100
            comparison['improvements'][metric] = improvement

        for metric, improvement in comparison['improvements'].items():
            print(f"  {metric}: {improvement:+.1f}%")
        
        return comparison