from config.env_config import ENV_CONFIG
import pandas as pd
import numpy as np
from typing import Optional, List, Tuple
from environment.entities import (
    Agent, Building, Civilian, Road,
    EntityType, BuildingState, CivilianState,
    RescueAction, ActionSpace, Position
)
from environment.rescue_env import RescueEnvironment, ObservationState


class HeuristicAgent:
    def __init__(self, agent_id: str, agent_type: EntityType):
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.current_target = None

    def get_action(self, observation: ObservationState, env: RescueEnvironment) -> RescueAction:
        if self.agent_type == EntityType.AMBULANCE:
            return self._ambulance_heuristic(observation, env)
        elif self.agent_type == EntityType.FIRE_BRIGADE:
            return self._fire_brigade_heuristic(observation, env)
        elif self.agent_type == EntityType.POLICE_FORCE:
            return self._police_heuristic(observation, env)
        return RescueAction(action_type=ActionSpace.NONE)

    def _ambulance_heuristic(self, obs: ObservationState, env: RescueEnvironment) -> RescueAction:
        agent = env.agents[self.agent_id]

        if agent.carrying_civilian:
            return RescueAction(action_type=ActionSpace.NONE)

        civilians_by_priority = self._prioritize_civilians(obs.visible_civilians)
        if civilians_by_priority:
            target = civilians_by_priority[0]
            target_pos = Position(target['position'][0], target['position'][1])

            rescue_prox = getattr(env.config, 'rescue_proximity', 2.0)
            if target['distance'] < rescue_prox:
                return RescueAction(
                    action_type=ActionSpace.RESCUE,
                    target_id=target['id'],
                )
            return RescueAction(
                action_type=ActionSpace.MOVE,
                target_position=target_pos,
            )

        return self._patrol_action(obs, env)

    def _fire_brigade_heuristic(self, obs: ObservationState, env: RescueEnvironment) -> RescueAction:
        agent = env.agents[self.agent_id]

        if agent.water_capacity <= 0:
            agent.water_capacity = 100

        burning_buildings = [
            b for b in obs.visible_buildings if b['fire_intensity'] > 0
        ]
        if burning_buildings:
            burning_buildings.sort(
                key=lambda b: (b['fire_intensity'], b.get('civilians', 0)),
                reverse=True,
            )
            target = burning_buildings[0]
            target_pos = Position(target['position'][0], target['position'][1])

            extinguish_prox = getattr(env.config, 'extinguish_proximity', 3.0)
            if target['distance'] < extinguish_prox:
                return RescueAction(
                    action_type=ActionSpace.EXTINGUISH,
                    target_id=target['id'],
                )
            return RescueAction(
                action_type=ActionSpace.MOVE,
                target_position=target_pos,
            )

        return self._patrol_action(obs, env)

    def _police_heuristic(self, obs: ObservationState, env: RescueEnvironment) -> RescueAction:
        blocked_roads = [r for r in obs.visible_roads if r['is_blocked']]
        if blocked_roads:
            target = min(blocked_roads, key=lambda r: r['distance'])
            clear_prox = getattr(env.config, 'clear_proximity', 3.0)
            if target['distance'] < clear_prox:
                return RescueAction(
                    action_type=ActionSpace.CLEAR,
                    target_id=target['id'],
                )
            return RescueAction(
                action_type=ActionSpace.MOVE,
                target_position=Position(
                    target['position'][0], target['position'][1]
                ) if 'position' in target else None,
            )

        return self._patrol_action(obs, env)

    def _prioritize_civilians(self, civilians: List[dict]) -> List[dict]:
        if not civilians:
            return []

        def priority_score(civilian):
            score = 0
            if civilian['health'] < 30:
                score += 1000
            if civilian['is_buried']:
                score += 500
            elif civilian['health'] < 60:
                score += 300
            score -= civilian['distance']
            return score

        return sorted(civilians, key=priority_score, reverse=True)

    def _patrol_action(self, obs: ObservationState, env: RescueEnvironment) -> RescueAction:
        random_x = np.random.uniform(0, env.config.map_width)
        random_y = np.random.uniform(0, env.config.map_height)
        return RescueAction(
            action_type=ActionSpace.MOVE,
            target_position=Position(random_x, random_y),
        )


class HeuristicTeam:
    def __init__(self, env: RescueEnvironment):
        self.env = env
        self.agents = {}
        for agent_id, agent_entity in env.agents.items():
            self.agents[agent_id] = HeuristicAgent(agent_id, agent_entity.type)

    def get_actions(self, observations: dict) -> dict:
        return {
            agent_id: self.agents[agent_id].get_action(obs, self.env)
            for agent_id, obs in observations.items()
        }


def evaluate_heuristic_baseline(num_episodes: int = 100):
    results = []
    for episode in range(num_episodes):
        env = RescueEnvironment(ENV_CONFIG)
        team = HeuristicTeam(env)
        done = False
        timestep = 0
        while not done and timestep < ENV_CONFIG.max_timesteps:
            observations = {
                aid: env.get_observation(aid) for aid in env.agents.keys()
            }
            actions = team.get_actions(observations)
            _, _, done = env.step(actions)
            timestep += 1
        stats = env.get_statistics()
        stats['time_to_complete'] = timestep
        stats['resource_efficiency'] = stats['lives_saved'] / max(timestep, 1)
        results.append(stats)
        if (episode + 1) % 10 == 0:
            print(f"Завершено {episode + 1}/{num_episodes} эпизодов")

    results_df = pd.DataFrame(results)
    print("\nРЕЗУЛЬТАТЫ ЭВРИСТИЧЕСКОГО BASELINE")
    print(results_df.describe().to_string())
    results_df.to_csv('baseline_results.csv', index=False)
    return results_df


if __name__ == "__main__":
    baseline_results = evaluate_heuristic_baseline(num_episodes=100)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Результаты эвристического baseline', fontsize=14)
    metrics = ['lives_saved', 'lives_lost', 'buildings_saved',
               'buildings_destroyed', 'fires_extinguished', 'roads_cleared']
    for idx, metric in enumerate(metrics):
        ax = axes[idx // 3, idx % 3]
        ax.hist(baseline_results[metric], bins=15, color='skyblue',
                edgecolor='black', alpha=0.7)
        ax.set_title(metric.replace('_', ' ').title())
        ax.set_xlabel('Значение')
        ax.set_ylabel('Частота')
        ax.axvline(baseline_results[metric].mean(), color='red',
                   linestyle='--', linewidth=2, label='Среднее')
        ax.legend()
    plt.tight_layout()
    plt.savefig('baseline_visualization.png', dpi=300)
    plt.show()
