import matplotlib
matplotlib.use('Agg')

import argparse
import json
import numpy as np
import random
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

from magent import MultiAgentDQNTrainer
from qmix_agent import QMIXTrainer

MAP_PRESETS = {
    'test': {
        'gml_map_path': 'maps/test/map.gml',
        'gml_scenario_path': 'maps/test/scenario.xml',
        'env_overrides': {
            'map_width': 40, 'map_height': 40,
            'max_agents_ambulance': 1, 'max_agents_fire': 1, 'max_agents_police': 1,
            'rescue_proximity': 8.0, 'extinguish_proximity': 8.0, 'clear_proximity': 8.0,
            'agent_vision_range': 25.0, 'agent_move_speed': 3.0,
        },
    },
    'kobe': {
        'gml_map_path': 'maps/kobe/map.gml',
        'gml_scenario_path': 'maps/kobe/scenario.xml',
        'env_overrides': {
            'map_width': 120, 'map_height': 120,
            'max_agents_ambulance': 3, 'max_agents_fire': 3, 'max_agents_police': 3,
            'max_timesteps': 300,
            'rescue_proximity': 20.0, 'extinguish_proximity': 20.0, 'clear_proximity': 20.0,
            'agent_vision_range': 60.0, 'agent_move_speed': 8.0,
        },
    },
}


def set_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)


def run_iql(num_episodes: int, seed: int, use_dataset: bool = False,
            dataset_path: str = 'data/robocup_15k.csv', bc_epochs: int = 5,
            gml_map_path: str = None, gml_scenario_path: str = None,
            env_overrides: dict = None):
    set_seed(seed)
    trainer = MultiAgentDQNTrainer(
        gml_map_path=gml_map_path, gml_scenario_path=gml_scenario_path,
        env_overrides=env_overrides)
    if use_dataset:
        trainer.pretrain_from_dataset(csv_path=dataset_path, epochs=bc_epochs)
    rewards, stats = trainer.train(num_episodes=num_episodes)
    return rewards, stats, trainer


def run_qmix(num_episodes: int, seed: int, use_dataset: bool = False,
             dataset_path: str = 'data/robocup_15k.csv', bc_epochs: int = 5,
             gml_map_path: str = None, gml_scenario_path: str = None,
             env_overrides: dict = None):
    set_seed(seed)
    trainer = QMIXTrainer(use_ra_attention=False,
                          gml_map_path=gml_map_path,
                          gml_scenario_path=gml_scenario_path,
                          env_overrides=env_overrides)
    if use_dataset:
        trainer.pretrain_from_dataset(csv_path=dataset_path, epochs=bc_epochs)
    rewards, stats = trainer.train(num_episodes=num_episodes)
    return rewards, stats, trainer


def run_ra_qmix(num_episodes: int, seed: int, use_dataset: bool = False,
                dataset_path: str = 'data/robocup_15k.csv', bc_epochs: int = 5,
                gml_map_path: str = None, gml_scenario_path: str = None,
                env_overrides: dict = None):
    set_seed(seed)
    trainer = QMIXTrainer(use_ra_attention=True, ra_version=1,
                          gml_map_path=gml_map_path,
                          gml_scenario_path=gml_scenario_path,
                          env_overrides=env_overrides)
    if use_dataset:
        trainer.pretrain_from_dataset(csv_path=dataset_path, epochs=bc_epochs)
    rewards, stats = trainer.train(num_episodes=num_episodes)
    return rewards, stats, trainer


def run_ra_qmix_v2(num_episodes: int, seed: int, use_dataset: bool = False,
                   dataset_path: str = 'data/robocup_15k.csv', bc_epochs: int = 5,
                   gml_map_path: str = None, gml_scenario_path: str = None,
                   env_overrides: dict = None):
    set_seed(seed)
    trainer = QMIXTrainer(use_ra_attention=True, ra_version=2,
                          gml_map_path=gml_map_path,
                          gml_scenario_path=gml_scenario_path,
                          env_overrides=env_overrides)
    if use_dataset:
        trainer.pretrain_from_dataset(csv_path=dataset_path, epochs=bc_epochs)
    rewards, stats = trainer.train(num_episodes=num_episodes)
    return rewards, stats, trainer


def print_table(results: dict, num_episodes: int):
    print("СРАВНЕНИЕ АЛГОРИТМОВ  (all episodes)")
    names = list(results.keys())
    col = "{:<30}" + ("{:>11}" * len(names))
    print(col.format("Metric", *names))

    metrics = [
        ('rewards',            'Avg Reward'),
        ('lives_saved',        'Avg Lives Saved'),
        ('fires_extinguished', 'Avg Fires Extinguished'),
        ('roads_cleared',      'Avg Roads Cleared'),
    ]
    for key, label in metrics:
        vals = []
        for rewards, stats, _ in results.values():
            if key == 'rewards':
                vals.append(f"{np.mean(rewards):.1f}")
            else:
                vals.append(f"{np.mean([s.get(key, 0) for s in stats]):.2f}")
        print(col.format(label, *vals))

    for key, label in [('rewards', 'Last-10 Avg Reward'),
                       ('lives_saved', 'Last-10 Lives Saved')]:
        vals = []
        for rewards, stats, _ in results.values():
            if key == 'rewards':
                tail = rewards[-10:] if len(rewards) >= 10 else rewards
                vals.append(f"{np.mean(tail):.1f}")
            else:
                tail = stats[-10:] if len(stats) >= 10 else stats
                vals.append(f"{np.mean([s.get(key, 0) for s in tail]):.2f}")
        print(col.format(label, *vals))



def plot_comparison(results: dict, num_episodes: int):
    colors = {'IQL': '#1f77b4', 'QMIX': '#ff7f0e', 'RA-QMIX': '#2ca02c'}
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for algo, (rewards, stats, _) in results.items():
        c = colors.get(algo, 'grey')

        axes[0, 0].plot(rewards, alpha=0.25, color=c)
        if len(rewards) >= 5:
            ma = np.convolve(rewards, np.ones(5)/5, mode='valid')
            axes[0, 0].plot(range(4, len(rewards)), ma, color=c, linewidth=2, label=algo)
        else:
            axes[0, 0].plot(rewards, color=c, linewidth=2, label=algo)

        lives = [s.get('lives_saved', 0) for s in stats]
        fires = [s.get('fires_extinguished', 0) for s in stats]
        roads = [s.get('roads_cleared', 0) for s in stats]

        axes[0, 1].plot(lives, color=c, alpha=0.8, linewidth=1.5, label=algo)
        axes[1, 0].plot(fires, color=c, alpha=0.8, linewidth=1.5, label=algo)
        axes[1, 1].plot(roads, color=c, alpha=0.8, linewidth=1.5, label=algo)

    axes[0, 0].set_title('Episode Reward (5-ep moving avg)')
    axes[0, 1].set_title('Lives Saved per Episode')
    axes[1, 0].set_title('Fires Extinguished per Episode')
    axes[1, 1].set_title('Roads Cleared per Episode')

    for ax in axes.flat:
        ax.set_xlabel('Episode')
        ax.legend(loc='upper left')
        ax.grid(alpha=0.3)

    plt.suptitle(
        f"IQL vs QMIX vs RA-QMIX — {num_episodes} episodes",
        fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('comparison_results.png', dpi=150, bbox_inches='tight')
    print("\nSaved: comparison_results.png")
    plt.show()


def plot_attention_weights(trainer: QMIXTrainer):
    if not hasattr(trainer, 'attention_log') or not trainer.attention_log:
        return
    log = np.array(trainer.attention_log)   # (episodes, n_agents)
    n_agents = log.shape[1]

    if n_agents % 3 == 0 and n_agents >= 3:
        k = n_agents // 3
        amb_w    = log[:, 0:k].sum(axis=1)
        fire_w   = log[:, k:2*k].sum(axis=1)
        police_w = log[:, 2*k:3*k].sum(axis=1)
    else:
        amb_w, fire_w, police_w = log[:, 0], log[:, 1] if n_agents > 1 else log[:, 0]*0, \
                                  log[:, 2] if n_agents > 2 else log[:, 0]*0

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.stackplot(
        range(len(log)),
        amb_w, fire_w, police_w,
        labels=['Ambulance (rescue urgency)',
                'Fire Brigade (fire urgency)',
                'Police (road urgency)'],
        colors=['#d62728', '#ff7f0e', '#1f77b4'],
        alpha=0.75,
    )
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Attention Weight per Role')
    ax.set_title(f'{trainer.algo_name}: Role Contribution Weights Over Training '
                 f'({n_agents} agents)')
    ax.legend(loc='upper right')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('role_attention_weights.png', dpi=150, bbox_inches='tight')
    print("Saved: role_attention_weights.png")
    plt.show()


def save_results_json(results: dict, filepath: str):
    json_data = {}
    for algo, (rewards, stats, trainer) in results.items():
        attn = getattr(trainer, 'attention_log', None)
        training_log = getattr(trainer, 'training_log', None)
        json_data[algo] = {
            'rewards': [float(r) for r in rewards],
            'stats':   [{k: (float(v) if isinstance(v, (int, float)) else v)
                         for k, v in s.items()} for s in stats],
            'attention': ([a.tolist() for a in attn] if attn else []),
            'training_log': training_log if training_log else [],
        }
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)
    print(f"\nРезультаты сохранены: {filepath}")


def main():
    parser = argparse.ArgumentParser(description='Compare IQL / QMIX / RA-QMIX')
    parser.add_argument('--episodes', type=int, default=40,
                        help='Number of training episodes per algorithm')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mode', default='all',
                        choices=['all', 'iql', 'qmix', 'ra_qmix', 'ra_qmix_v2'],
                        help='"all" runs IQL/QMIX/RA-QMIX; ra_qmix_v2 = improved mixer')
    parser.add_argument('--json-path', default='results_data.json',
                        help='Путь для сохранения JSON результатов (default: results_data.json)')
    parser.add_argument('--use-dataset', action='store_true',
                        help='Предобучение на robocup_15k.csv перед RL (BC + warm-start)')
    parser.add_argument('--dataset-path', default='data/robocup_15k.csv',
                        help='Путь к датасету (default: data/robocup_15k.csv)')
    parser.add_argument('--bc-epochs', type=int, default=5,
                        help='Эпох Behavioural Cloning (default: 5)')
    parser.add_argument('--map', default=None, choices=list(MAP_PRESETS.keys()),
                        help='Пресет карты: test (37 зданий, 3 агента) или kobe (757 зданий, 9 агентов)')
    parser.add_argument('--gml', action='store_true',
                        help='Использовать GML-карту RCRS (maps/test/map.gml) вместо случайной генерации')
    parser.add_argument('--gml-map', default='maps/test/map.gml',
                        help='Путь к map.gml (default: maps/test/map.gml)')
    parser.add_argument('--gml-scenario', default='maps/test/scenario.xml',
                        help='Путь к scenario.xml (default: maps/test/scenario.xml)')
    args = parser.parse_args()

    Path("checkpoints").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    results = {}

    if args.map:
        preset = MAP_PRESETS[args.map]
        gml_map_path = preset['gml_map_path']
        gml_scenario_path = preset['gml_scenario_path']
        env_overrides = preset['env_overrides']
        print(f"\n  Map preset: {args.map}  ({env_overrides['map_width']}x{env_overrides['map_height']}, "
              f"{env_overrides['max_agents_ambulance']+env_overrides['max_agents_fire']+env_overrides['max_agents_police']} agents)")
    elif args.gml:
        gml_map_path = args.gml_map
        gml_scenario_path = args.gml_scenario
        env_overrides = None
    else:
        gml_map_path = None
        gml_scenario_path = None
        env_overrides = None

    ds_kwargs = dict(use_dataset=args.use_dataset,
                     dataset_path=args.dataset_path,
                     bc_epochs=args.bc_epochs,
                     gml_map_path=gml_map_path,
                     gml_scenario_path=gml_scenario_path,
                     env_overrides=env_overrides)

    if args.mode in ('all', 'iql'):
        print("\nRUNNING: IQL (Independent DQN)")
        results['IQL'] = run_iql(args.episodes, args.seed, **ds_kwargs)

    if args.mode in ('all', 'qmix'):
        print("\nRUNNING: QMIX (Standard Mixing Network)")
        results['QMIX'] = run_qmix(args.episodes, args.seed, **ds_kwargs)

    if args.mode in ('all', 'ra_qmix'):
        print("\nRUNNING: RA-QMIX (Role-Aware Attention Mixing)")
        results['RA-QMIX'] = run_ra_qmix(args.episodes, args.seed, **ds_kwargs)

    if args.mode == 'ra_qmix_v2':
        print("\nRUNNING: RA-QMIX V2 (context-aware + non-linear)")
        results['RA-QMIX-V2'] = run_ra_qmix_v2(args.episodes, args.seed, **ds_kwargs)

    if len(results) > 1:
        print_table(results, args.episodes)
        plot_comparison(results, args.episodes)

    if 'RA-QMIX' in results:
        _, _, ra_trainer = results['RA-QMIX']
        plot_attention_weights(ra_trainer)

    if results:
        if args.mode != 'all':
            algo_filename = f'results_{args.mode}.json'
            save_results_json(results, algo_filename)
        save_results_json(results, args.json_path)


if __name__ == '__main__':
    main()
