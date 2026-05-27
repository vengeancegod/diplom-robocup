import numpy as np
from environment.rescue_env import RescueEnvironment
from environment.entities import RescueAction, ActionSpace, Position
from config.env_config import EnvironmentConfig

config = EnvironmentConfig(
    map_width=50,
    map_height=50,
    max_timesteps=60,
    initial_fires=1,
    initial_buried=1,
    max_agents_ambulance=1,
    max_agents_fire=1,
    max_agents_police=0,
    fire_water_capacity=150,
    police_clear_power=35, 
    
    action_failure_rate=0.02,
    false_call_rate=0.002,
    rescue_success_rate=0.95,
    extinguish_success_rate=1.0,
    clear_success_rate=0.85,
    
    fire_spread_rate=0.02,
    building_collapse_prob=0.01,

    successful_rescue_reward=60.0,
    fire_extinguished_reward=40.0,
    road_cleared_reward=30.0, 
    move_reward=0.5,
    civilian_death_penalty=-2.0,
    building_destroyed_penalty=-1.0
)

print("ОТЛАДКА СРЕДЫ")

env = RescueEnvironment(config)

print(f"Гражданских: {len(env.civilians)}")
print(f"Горящих зданий: {sum(1 for b in env.buildings.values() if b.state.value == 2)}")

if len(env.civilians) > 0:
    civilian = list(env.civilians.values())[0]
    print(f"\nПервый гражданский:")
    print(f"  ID: {civilian.id}")
    print(f"  Позиция: ({civilian.position.x:.1f}, {civilian.position.y:.1f})")
    print(f"  Состояние: {civilian.state}")
    print(f"  Здоровье: {civilian.health}")
    print(f"  Под завалом: {civilian.is_buried}")
    
    print(f"\nТест деградации здоровья:")
    for i in range(10):
        civilian.update()
        print(f"  Шаг {i+1}: здоровье = {civilian.health:.1f}")
        if civilian.health <= 0:
            print(f"  УМЕР на шаге {i+1}!")
            break


agent_id = "ambulance_0"
agent = env.agents[agent_id]
civilian = list(env.civilians.values())[0]

print("\nТест 1: Движение к гражданскому")
action = RescueAction(
    action_type=ActionSpace.MOVE,
    target_position=Position(civilian.position.x, civilian.position.y)
)

for i in range(5):
    reward = env._execute_action(agent_id, action)
    print(f"  Шаг {i+1}: награда = {reward:.1f}, дистанция = {agent.position.distance_to(civilian.position):.1f}")
    if agent.position.distance_to(civilian.position) < 2:
        print(f"  Достиг цели на шаге {i+1}!")
        break

if agent.position.distance_to(civilian.position) < 5:
    print("\nТест 2: Спасение гражданского")
    action = RescueAction(
        action_type=ActionSpace.RESCUE,
        target_id=civilian.id
    )
    reward = env._execute_action(agent_id, action)
    print(f"  Награда за спасение: {reward:.1f}")
    print(f"  Состояние гражданского: {civilian.state}, здоровье: {civilian.health}")

print("ОТЛАДКА ЗАВЕРШЕНА")