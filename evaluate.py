import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
import pandas as pd
from pathlib import Path
import json

from environment.rescue_env import RescueEnvironment
from train import MultiAgentTrainer, StatePreprocessor
from config.env_config import ENV_CONFIG

class PolicyEvaluator:

    def __init__(self, env: RescueEnvironment, trainer: MultiAgentTrainer):
        self.env = env
        self.trainer = trainer
        self.preprocessor = StatePreprocessor()

        self.metrics = {
            'lives_saved': [],
            'lives_lost': [],
            'buildings_saved': [],
            'buildings_destroyed': [],
            'fires_extinguished': [],
            'roads_cleared': [],
            'total_reward': [],
            'time_to_complete': [],
            'resource_efficiency': []
        }
    
    def evaluate_episode(self, render: bool = False) -> Dict:
        self.env.reset()
        done = False
        timestep = 0
        
        observations = {
            agent_id: self.env.get_observation(agent_id)
            for agent_id in self.trainer.agents.keys()
        }
        
        states = {
            agent_id: self.preprocessor.process_observation(obs)
            for agent_id, obs in observations.items()
        }
        
        episode_data = {
            'actions': [],
            'rewards': [],
            'states': []
        }
        
        while not done and timestep < ENV_CONFIG.max_timesteps:
            actions = {}
            for agent_id, agent in self.trainer.agents.items():
                action_idx = agent.get_action(states[agent_id], training=False)
                
                agent_entity = self.env.agents[agent_id]
                from environment.entities import ActionSpace
                action_space = ActionSpace.get_agent_actions(agent_entity.type)
                action_type = action_space[action_idx]
                
                from environment.entities import RescueAction
                actions[agent_id] = RescueAction(
                    action_type=action_type
                )

            next_observations, reward, done = self.env.step(actions)
             
            next_states = {
                agent_id: self.preprocessor.process_observation(obs)
                for agent_id, obs in next_observations.items()
            }

            episode_data['actions'].append(actions)
            episode_data['rewards'].append(reward)
            episode_data['states'].append(states)
            
            states = next_states
            timestep += 1
            
            if render:
                self._render_state()
        
        stats = self.env.get_statistics()
        stats['time_to_complete'] = timestep

        total_actions = sum(len(actions) for actions in episode_data['actions'])
        stats['resource_efficiency'] = stats['lives_saved'] / max(total_actions, 1)
        
        return stats, episode_data
    
    def evaluate_multiple_episodes(self, num_episodes: int = 100) -> pd.DataFrame:
        results = []
        
        print(f"Оценка на {num_episodes} эпизодах...")
        for i in range(num_episodes):
            stats, _ = self.evaluate_episode()
            results.append(stats)
            
            if (i + 1) % 10 == 0:
                print(f"Завершено {i + 1}/{num_episodes} эпизодов")
        
        df = pd.DataFrame(results)
        return df
    
    def compute_policy_score(self, stats: Dict) -> float:

        score = 0.0

        score += ENV_CONFIG.weight_lives_saved * stats['lives_saved'] * 100

        score -= ENV_CONFIG.weight_lives_saved * stats['lives_lost'] * 100

        score += ENV_CONFIG.weight_buildings_saved * stats['buildings_saved'] * 50
        score -= ENV_CONFIG.weight_buildings_saved * stats['buildings_destroyed'] * 50

        time_efficiency = 1.0 - (stats.get('time_to_complete', 500) / ENV_CONFIG.max_timesteps)
        score += ENV_CONFIG.weight_time_efficiency * time_efficiency * 50

        score += ENV_CONFIG.weight_resource_usage * stats.get('resource_efficiency', 0) * 30
        
        return score

class ResultVisualizer:
    def __init__(self, results_df: pd.DataFrame):
        self.results = results_df
        
    def plot_comprehensive_report(self, save_path: str = 'evaluation_report.png'):
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle('Комплексная оценка системы спасения', fontsize=16, fontweight='bold')

        axes[0, 0].hist(self.results['lives_saved'], bins=20, color='green', alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Распределение спасенных жизней')
        axes[0, 0].set_xlabel('Количество')
        axes[0, 0].set_ylabel('Частота')
        axes[0, 0].axvline(self.results['lives_saved'].mean(), color='red', linestyle='--', 
                          label=f'Среднее: {self.results["lives_saved"].mean():.1f}')
        axes[0, 0].legend()

        axes[0, 1].hist(self.results['lives_lost'], bins=20, color='red', alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Распределение погибших')
        axes[0, 1].set_xlabel('Количество')
        axes[0, 1].set_ylabel('Частота')

        x = np.arange(2)
        means = [self.results['buildings_saved'].mean(), self.results['buildings_destroyed'].mean()]
        stds = [self.results['buildings_saved'].std(), self.results['buildings_destroyed'].std()]
        axes[0, 2].bar(x, means, yerr=stds, color=['blue', 'orange'], alpha=0.7, capsize=5)
        axes[0, 2].set_xticks(x)
        axes[0, 2].set_xticklabels(['Сохранено', 'Уничтожено'])
        axes[0, 2].set_title('Здания')
        axes[0, 2].set_ylabel('Среднее количество')

        axes[1, 0].hist(self.results['total_reward'], bins=20, color='purple', alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('Распределение наград')
        axes[1, 0].set_xlabel('Награда')
        axes[1, 0].set_ylabel('Частота')

        axes[1, 1].hist(self.results['time_to_complete'], bins=20, color='teal', alpha=0.7, edgecolor='black')
        axes[1, 1].set_title('Время выполнения миссии')
        axes[1, 1].set_xlabel('Временные шаги')
        axes[1, 1].set_ylabel('Частота')

        axes[1, 2].scatter(self.results['lives_saved'], self.results['resource_efficiency'], 
                          alpha=0.5, c='green')
        axes[1, 2].set_title('Эффективность использования ресурсов')
        axes[1, 2].set_xlabel('Спасенные жизни')
        axes[1, 2].set_ylabel('Эффективность')

        corr_matrix = self.results[['lives_saved', 'lives_lost', 'buildings_saved', 
                                    'buildings_destroyed', 'total_reward']].corr()
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   ax=axes[2, 0], cbar_kws={'label': 'Корреляция'})
        axes[2, 0].set_title('Корреляция метрик')

        data_to_plot = [self.results['lives_saved'], self.results['lives_lost'],
                       self.results['fires_extinguished'], self.results['roads_cleared']]
        axes[2, 1].boxplot(data_to_plot, labels=['Спасено', 'Погибло', 'Пожары', 'Дороги'])
        axes[2, 1].set_title('Распределение ключевых метрик')
        axes[2, 1].set_ylabel('Количество')
        axes[2, 1].grid(axis='y', alpha=0.3)

        success_rate = (self.results['lives_saved'] > self.results['lives_lost']).mean() * 100
        axes[2, 2].pie([success_rate, 100 - success_rate],  labels=['Успешные миссии', 'Неудачные миссии'], colors=['green', 'red'], autopct='%1.1f%%', startangle=90)
        axes[2, 2].set_title(f'Успешность миссий ({success_rate:.1f}%)')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Отчет сохранен в {save_path}")
    
    def print_summary_statistics(self):
        print("\nСВОДНАЯ СТАТИСТИКА ОЦЕНКИ СИСТЕМЫ")
        
        metrics = ['lives_saved', 'lives_lost', 'buildings_saved',  'buildings_destroyed', 'fires_extinguished', 'roads_cleared', 'total_reward', 'time_to_complete']
        
        summary = self.results[metrics].describe()
        
        print("\nОсновные метрики:")
        print(summary.to_string())
        
        print(f"\nУспешность миссий:")
        success_rate = (self.results['lives_saved'] > self.results['lives_lost']).mean() * 100
        print(f"  - Процент успешных миссий: {success_rate:.2f}%")
        
        print(f"\nЭффективность:")
        avg_efficiency = self.results['resource_efficiency'].mean()
        print(f"  - Средняя эффективность ресурсов: {avg_efficiency:.4f}")
        
        avg_lives_per_episode = self.results['lives_saved'].mean()
        print(f"  - Среднее количество спасенных за эпизод: {avg_lives_per_episode:.2f}")
        

def compare_with_baseline(trained_results: pd.DataFrame, 
                          baseline_results: pd.DataFrame) -> None:
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Сравнение обученной модели с baseline', fontsize=14, fontweight='bold')
    
    metrics = ['lives_saved', 'lives_lost', 'buildings_saved',  'buildings_destroyed', 'total_reward', 'time_to_complete']
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx // 3, idx % 3]
        
        positions = [1, 2]
        data = [baseline_results[metric], trained_results[metric]]
        
        bp = ax.boxplot(data, positions=positions, widths=0.6,
                       patch_artist=True, labels=['Baseline', 'Trained'])

        bp['boxes'][0].set_facecolor('lightblue')
        bp['boxes'][1].set_facecolor('lightgreen')
        
        ax.set_title(metric.replace('_', ' ').title())
        ax.grid(axis='y', alpha=0.3)

        mean_baseline = baseline_results[metric].mean()
        mean_trained = trained_results[metric].mean()
        ax.plot([1, 2], [mean_baseline, mean_trained], 'ro-', linewidth=2, markersize=8)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\nСРАВНЕНИЕ С BASELINE")
    
    for metric in metrics:
        baseline_mean = baseline_results[metric].mean()
        trained_mean = trained_results[metric].mean()
        improvement = ((trained_mean - baseline_mean) / baseline_mean) * 100
        
        print(f"\n{metric}:")
        print(f"  Baseline: {baseline_mean:.2f}")
        print(f"  Trained:  {trained_mean:.2f}")
        print(f"  Улучшение: {improvement:+.2f}%")
    

def main():
    env = RescueEnvironment(ENV_CONFIG)

    trainer = MultiAgentTrainer(env)
    trainer.load_models("models/final")
    
    evaluator = PolicyEvaluator(env, trainer)
    results_df = evaluator.evaluate_multiple_episodes(num_episodes=100)

    results_df['policy_score'] = results_df.apply(
        lambda row: evaluator.compute_policy_score(row.to_dict()), 
        axis=1
    )

    visualizer = ResultVisualizer(results_df)
    visualizer.print_summary_statistics()
    visualizer.plot_comprehensive_report()

    results_df.to_csv('evaluation_results.csv', index=False)

if __name__ == "__main__":
    main()