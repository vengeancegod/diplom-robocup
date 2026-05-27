import os
import json
import pandas as pd
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
import numpy as np

from config.env_config import EnvironmentConfig, AgentConfig
from environment.rescue_env import RescueEnvironment
from train import MultiAgentTrainer
from evaluate import PolicyEvaluator, ResultVisualizer
from agents.heuristic_agent import evaluate_heuristic_baseline

class ExperimentRunner:

    def __init__(self, experiment_name: str):
        self.experiment_name = experiment_name
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = f"experiments/{experiment_name}_{self.timestamp}"

        Path(self.experiment_dir).mkdir(parents=True, exist_ok=True)
        Path(f"{self.experiment_dir}/models").mkdir(exist_ok=True)
        Path(f"{self.experiment_dir}/results").mkdir(exist_ok=True)
        Path(f"{self.experiment_dir}/plots").mkdir(exist_ok=True)
        
        self.results = {}
    
    def run_experiment(self, 
                      config: Dict,
                      num_train_episodes: int = 50,
                      num_eval_episodes: int = 100) -> Dict:

        exp_id = config['name']
        print(f"\nЗапуск эксперимента: {exp_id}")
        
        env_config = EnvironmentConfig(**config['env_params'])
        env = RescueEnvironment(env_config)

        print(f"Обучение модели ({num_train_episodes} эпизодов)...")
        trainer = MultiAgentTrainer(env)
        rewards, stats = trainer.train(
            num_episodes=num_train_episodes,
            save_interval=num_train_episodes // 5
        )
        
        model_path = f"{self.experiment_dir}/models/{exp_id}"
        trainer.save_models(model_path)
        print(f"Модель сохранена в {model_path}")
        
        print(f"Оценка модели ({num_eval_episodes} эпизодов)...")
        evaluator = PolicyEvaluator(env, trainer)
        eval_results = evaluator.evaluate_multiple_episodes(num_eval_episodes)
        
        results_path = f"{self.experiment_dir}/results/{exp_id}_results.csv"
        eval_results.to_csv(results_path, index=False)
        
        summary = {
            'experiment_id': exp_id,
            'config': config,
            'training_rewards': rewards,
            'training_stats': stats,
            'evaluation_summary': eval_results.describe().to_dict(),
            'mean_lives_saved': float(eval_results['lives_saved'].mean()),
            'mean_lives_lost': float(eval_results['lives_lost'].mean()),
            'mean_buildings_saved': float(eval_results['buildings_saved'].mean()),
            'mean_reward': float(eval_results['total_reward'].mean()),
            'success_rate': float((eval_results['lives_saved'] > eval_results['lives_lost']).mean())
        }
        
        self._plot_experiment_results(exp_id, rewards, eval_results)
        
        self.results[exp_id] = summary
        
        print(f"\nЭксперимент {exp_id} завершен!")
        print(f"Средние спасенные жизни: {summary['mean_lives_saved']:.2f}")
        print(f"Успешность: {summary['success_rate']*100:.1f}%")
        
        return summary
    
    def _plot_experiment_results(self, exp_id: str, rewards: List, eval_results: pd.DataFrame):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Результаты эксперимента: {exp_id}', fontsize=14, fontweight='bold')
        
        axes[0, 0].plot(rewards, alpha=0.3, color='blue')
        window = 20
        if len(rewards) > window:
            moving_avg = pd.Series(rewards).rolling(window=window).mean()
            axes[0, 0].plot(moving_avg, color='red', linewidth=2, label='Скользящее среднее')
        axes[0, 0].set_title('Кривая обучения')
        axes[0, 0].set_xlabel('Эпизод')
        axes[0, 0].set_ylabel('Награда')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        metrics_data = [
            eval_results['lives_saved'],
            eval_results['lives_lost'],
            eval_results['buildings_saved'],
            eval_results['buildings_destroyed']
        ]
        bp = axes[0, 1].boxplot(metrics_data, labels=['Спасено', 'Погибло', 
                                                       'Зданий\nсохранено', 'Зданий\nуничтожено'])
        axes[0, 1].set_title('Распределение метрик')
        axes[0, 1].set_ylabel('Количество')
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        success = eval_results['lives_saved'] > eval_results['lives_lost']
        success_rate = success.mean() * 100
        axes[1, 0].bar(['Успешные', 'Неудачные'], 
                      [success_rate, 100 - success_rate],
                      color=['green', 'red'], alpha=0.7)
        axes[1, 0].set_title('Успешность миссий')
        axes[1, 0].set_ylabel('Процент')
        axes[1, 0].set_ylim([0, 100])
        for i, v in enumerate([success_rate, 100 - success_rate]):
            axes[1, 0].text(i, v + 2, f'{v:.1f}%', ha='center', fontweight='bold')
        
        axes[1, 1].scatter(eval_results['lives_saved'],
                          eval_results['total_reward'],
                          alpha=0.5, c='purple')
        axes[1, 1].set_title('Спасенные жизни vs Награда')
        axes[1, 1].set_xlabel('Спасенные жизни')
        axes[1, 1].set_ylabel('Награда')
        
        z = np.polyfit(eval_results['lives_saved'], eval_results['total_reward'], 1)
        p = np.poly1d(z)
        axes[1, 1].plot(eval_results['lives_saved'], 
                       p(eval_results['lives_saved']), 
                       "r--", alpha=0.8, linewidth=2, label='Тренд')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{self.experiment_dir}/plots/{exp_id}_results.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def compare_experiments(self):
        if len(self.results) < 2:
            print("Недостаточно экспериментов для сравнения")
            return
        
        print("\nСравнение экспериментов")
        
        comparison_data = []
        for exp_id, summary in self.results.items():
            comparison_data.append({
                'Эксперимент': exp_id,
                'Спасено жизней': summary['mean_lives_saved'],
                'Погибло': summary['mean_lives_lost'],
                'Здания сохранены': summary['mean_buildings_saved'],
                'Награда': summary['mean_reward'],
                'Успешность %': summary['success_rate'] * 100
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))
        
        comparison_df.to_csv(f"{self.experiment_dir}/results/comparison.csv", index=False)

        self._plot_comparison(comparison_df)

        with open(f"{self.experiment_dir}/results/full_results.json", 'w') as f:
            json_results = {}
            for exp_id, summary in self.results.items():
                json_results[exp_id] = {
                    'config': summary['config'],
                    'mean_lives_saved': summary['mean_lives_saved'],
                    'mean_lives_lost': summary['mean_lives_lost'],
                    'mean_buildings_saved': summary['mean_buildings_saved'],
                    'mean_reward': summary['mean_reward'],
                    'success_rate': summary['success_rate']
                }
            json.dump(json_results, f, indent=2)
    
    def _plot_comparison(self, comparison_df: pd.DataFrame):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Сравнение экспериментов', fontsize=14, fontweight='bold')
        
        experiments = comparison_df['Эксперимент']
        x = np.arange(len(experiments))
        width = 0.35
        
        axes[0, 0].bar(x - width/2, comparison_df['Спасено жизней'],
                      width, label='Спасено', color='green', alpha=0.7)
        axes[0, 0].bar(x + width/2, comparison_df['Погибло'], 
                      width, label='Погибло', color='red', alpha=0.7)
        axes[0, 0].set_xlabel('Эксперимент')
        axes[0, 0].set_ylabel('Количество')
        axes[0, 0].set_title('Жизни: Спасено vs Погибло')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(experiments, rotation=45, ha='right')
        axes[0, 0].legend()
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        axes[0, 1].bar(experiments, comparison_df['Награда'], color='purple', alpha=0.7)
        axes[0, 1].set_xlabel('Эксперимент')
        axes[0, 1].set_ylabel('Средняя награда')
        axes[0, 1].set_title('Средняя награда')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        axes[1, 0].bar(experiments, comparison_df['Успешность %'],
                      color='blue', alpha=0.7)
        axes[1, 0].set_xlabel('Эксперимент')
        axes[1, 0].set_ylabel('Процент успеха')
        axes[1, 0].set_title('Успешность миссий')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].set_ylim([0, 100])
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        categories = ['Спасено', 'Здания', 'Награда', 'Успешность']

        norm_data = []
        for _, row in comparison_df.iterrows():
            norm_data.append([
                row['Спасено жизней'] / comparison_df['Спасено жизней'].max(),
                row['Здания сохранены'] / comparison_df['Здания сохранены'].max(),
                (row['Награда'] - comparison_df['Награда'].min()) / 
                    (comparison_df['Награда'].max() - comparison_df['Награда'].min() + 1e-6),
                row['Успешность %'] / 100
            ])
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        
        ax = plt.subplot(2, 2, 4, projection='polar')
        for i, (exp_name, data) in enumerate(zip(experiments, norm_data)):
            data += data[:1]
            ax.plot(angles, data, 'o-', linewidth=2, label=exp_name)
            ax.fill(angles, data, alpha=0.15)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.set_title('Многомерное сравнение', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(f"{self.experiment_dir}/plots/comparison.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()

EXPERIMENT_CONFIGS = {
    'baseline': {
        'name': 'baseline',
        'env_params': {
            'action_failure_rate': 0.0,
            'false_call_rate': 0.0,
            'initial_fires': 5,
            'initial_buried': 10
        }
    },
    'normal_difficulty': {
        'name': 'normal_difficulty',
        'env_params': {
            'action_failure_rate': 0.10,
            'false_call_rate': 0.15,
            'initial_fires': 5,
            'initial_buried': 10
        }
    },
    'high_difficulty': {
        'name': 'high_difficulty',
        'env_params': {
            'action_failure_rate': 0.20,
            'false_call_rate': 0.30,
            'initial_fires': 8,
            'initial_buried': 15
        }
    },
    'extreme_difficulty': {
        'name': 'extreme_difficulty',
        'env_params': {
            'action_failure_rate': 0.30,
            'false_call_rate': 0.40,
            'initial_fires': 10,
            'initial_buried': 20
        }
    }
}

def run_all_experiments():
    runner = ExperimentRunner("diploma_experiments")

    for exp_name, config in EXPERIMENT_CONFIGS.items():
        try:
            runner.run_experiment(
                config=config,
                num_train_episodes=50,
                num_eval_episodes=100
            )
        except Exception as e:
            print(f"Ошибка в эксперименте {exp_name}: {e}")
            continue
    
    runner.compare_experiments()
    
    print(f"\nВсе эксперименты завершены!")
    print(f"Результаты сохранены в: {runner.experiment_dir}")

def run_quick_test():
    runner = ExperimentRunner("quick_test")
    
    config = {
        'name': 'test',
        'env_params': {
            'action_failure_rate': 0.10,
            'false_call_rate': 0.15,
            'max_timesteps': 200
        }
    }
    
    runner.run_experiment(
        config=config,
        num_train_episodes=50,
        num_eval_episodes=20
    )
    
    print(f"\nТест завершен. Результаты в: {runner.experiment_dir}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        print("Запуск быстрого теста...")
        run_quick_test()
    else:
        print("Запуск всех экспериментов...")
        print("Это займет несколько часов. Для быстрого теста используйте: python run_experiments.py --test")
        
        response = input("\nПродолжить? (y/n): ")
        if response.lower() == 'y':
            run_all_experiments()
        else:
            print("Отменено пользователем")