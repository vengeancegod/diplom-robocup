from abc import ABC, abstractmethod
from typing import Dict, List, Tuple
import numpy as np
from dataclasses import dataclass

from environment.entities import (
    Building, Civilian, Road, Position,
    BuildingState, CivilianState
)
from config.env_config import EnvironmentConfig

@dataclass
class ScenarioConfig:
    name: str
    description: str
    difficulty: str  # 'easy', 'medium', 'hard', 'extreme'
    initial_fires: int
    initial_buried: int
    fire_spread_rate: float
    building_collapse_prob: float
    action_failure_rate: float
    false_call_rate: float

class BaseScenario(ABC):

    def __init__(self, config: ScenarioConfig):
        self.config = config
    
    @abstractmethod
    def setup_environment(self, env_config: EnvironmentConfig) -> Dict:
        pass
    
    def apply_to_env_config(self, env_config: EnvironmentConfig) -> EnvironmentConfig:
        env_config.initial_fires = self.config.initial_fires
        env_config.initial_buried = self.config.initial_buried
        env_config.fire_spread_rate = self.config.fire_spread_rate
        env_config.building_collapse_prob = self.config.building_collapse_prob
        env_config.action_failure_rate = self.config.action_failure_rate
        env_config.false_call_rate = self.config.false_call_rate
        
        return env_config

class SimpleRescueScenario(BaseScenario):
    def __init__(self):
        config = ScenarioConfig(
            name="simple_rescue",
            description="Простая спасательная операция с минимальными осложнениями",
            difficulty="easy",
            initial_fires=3,
            initial_buried=5,
            fire_spread_rate=0.05,
            building_collapse_prob=0.02,
            action_failure_rate=0.05,
            false_call_rate=0.05
        )
        super().__init__(config)
    
    def setup_environment(self, env_config: EnvironmentConfig) -> Dict:
        entities = {
            'buildings': [],
            'civilians': [],
            'roads': []
        }

        for i in range(10):
            pos = Position(
                env_config.map_width / 2 + np.random.uniform(-20, 20),
                env_config.map_height / 2 + np.random.uniform(-20, 20)
            )
            building = Building(
                id=f"building_{i}",
                position=pos,
                civilians_inside=np.random.randint(0, 3)
            )
            entities['buildings'].append(building)

        for i in range(5):
            building = np.random.choice(entities['buildings'])
            pos = Position(building.position.x, building.position.y)
            civilian = Civilian(
                id=f"civilian_{i}",
                position=pos,
                state=CivilianState.INJURED,
                is_buried=i < 2 
            )
            entities['civilians'].append(civilian)

        for i in range(5):
            start = Position(
                np.random.uniform(0, env_config.map_width),
                np.random.uniform(0, env_config.map_height)
            )
            end = Position(
                np.random.uniform(0, env_config.map_width),
                np.random.uniform(0, env_config.map_height)
            )
            road = Road(id=f"road_{i}", start=start, end=end)
            entities['roads'].append(road)
        
        return entities

class FireDisasterScenario(BaseScenario):
    def __init__(self):
        config = ScenarioConfig(
            name="fire_disaster",
            description="Крупный пожар с быстрым распространением",
            difficulty="hard",
            initial_fires=8,
            initial_buried=12,
            fire_spread_rate=0.15,
            building_collapse_prob=0.08,
            action_failure_rate=0.15,
            false_call_rate=0.20
        )
        super().__init__(config)
    
    def setup_environment(self, env_config: EnvironmentConfig) -> Dict:
        entities = {
            'buildings': [],
            'civilians': [],
            'roads': []
        }
        
        clusters = 3
        for cluster in range(clusters):
            center_x = np.random.uniform(20, env_config.map_width - 20)
            center_y = np.random.uniform(20, env_config.map_height - 20)
            
            for i in range(10):
                pos = Position(
                    center_x + np.random.uniform(-15, 15),
                    center_y + np.random.uniform(-15, 15)
                )
                building = Building(
                    id=f"building_c{cluster}_{i}",
                    position=pos,
                    civilians_inside=np.random.randint(0, 5),
                    fire_intensity=np.random.uniform(0.3, 0.7) if i < 3 else 0.0,
                    state=BuildingState.BURNING if i < 3 else BuildingState.INTACT
                )
                entities['buildings'].append(building)

        for i in range(12):
            burning_buildings = [b for b in entities['buildings'] if b.state == BuildingState.BURNING]
            if burning_buildings:
                building = np.random.choice(burning_buildings)
            else:
                building = np.random.choice(entities['buildings'])
            
            pos = Position(building.position.x, building.position.y)
            civilian = Civilian(
                id=f"civilian_{i}",
                position=pos,
                state=CivilianState.CRITICAL if i < 4 else CivilianState.INJURED,
                is_buried=np.random.random() < 0.4,
                health=np.random.uniform(20, 70),
                building_id=building.id
            )
            entities['civilians'].append(civilian)

        for i in range(15):
            start = Position(
                np.random.uniform(0, env_config.map_width),
                np.random.uniform(0, env_config.map_height)
            )
            end = Position(
                np.random.uniform(0, env_config.map_width),
                np.random.uniform(0, env_config.map_height)
            )
            road = Road(
                id=f"road_{i}",
                start=start,
                end=end,
                is_blocked=np.random.random() < 0.3,
                blockage_level=np.random.uniform(0.3, 0.8)
            )
            entities['roads'].append(road)
        
        return entities

class EarthquakeScenario(BaseScenario):

    def __init__(self):
        config = ScenarioConfig(
            name="earthquake",
            description="Последствия землетрясения - обрушения и завалы",
            difficulty="hard",
            initial_fires=5,
            initial_buried=20,
            fire_spread_rate=0.08,
            building_collapse_prob=0.15,
            action_failure_rate=0.20,
            false_call_rate=0.25
        )
        super().__init__(config)
    
    def setup_environment(self, env_config: EnvironmentConfig) -> Dict:
        entities = {
            'buildings': [],
            'civilians': [],
            'roads': []
        }

        for i in range(40):
            pos = Position(
                np.random.uniform(0, env_config.map_width),
                np.random.uniform(0, env_config.map_height)
            )

            damage_roll = np.random.random()
            if damage_roll < 0.3:
                state = BuildingState.COLLAPSED
                structural_damage = 1.0
            elif damage_roll < 0.5:
                state = BuildingState.DAMAGED
                structural_damage = np.random.uniform(0.5, 0.9)
            elif damage_roll < 0.7:
                state = BuildingState.BURNING
                structural_damage = np.random.uniform(0.3, 0.6)
            else:
                state = BuildingState.INTACT
                structural_damage = np.random.uniform(0.0, 0.3)
            
            building = Building(
                id=f"building_{i}",
                position=pos,
                state=state,
                structural_damage=structural_damage,
                civilians_inside=np.random.randint(0, 4),
                fire_intensity=np.random.uniform(0.2, 0.5) if state == BuildingState.BURNING else 0.0
            )
            entities['buildings'].append(building)

        for i in range(20):
            collapsed_buildings = [b for b in entities['buildings'] 
                                  if b.state == BuildingState.COLLAPSED]
            if collapsed_buildings:
                building = np.random.choice(collapsed_buildings)
            else:
                building = np.random.choice(entities['buildings'])
            
            pos = Position(building.position.x, building.position.y)
            civilian = Civilian(
                id=f"civilian_{i}",
                position=pos,
                state=CivilianState.BURIED,
                is_buried=True,
                health=np.random.uniform(10, 60),
                building_id=building.id,
                time_buried=np.random.randint(0, 10)
            )
            entities['civilians'].append(civilian)

        for i in range(25):
            start = Position(
                np.random.uniform(0, env_config.map_width),
                np.random.uniform(0, env_config.map_height)
            )
            end = Position(
                np.random.uniform(0, env_config.map_width),
                np.random.uniform(0, env_config.map_height)
            )
            road = Road(
                id=f"road_{i}",
                start=start,
                end=end,
                is_blocked=np.random.random() < 0.6,  
                blockage_level=np.random.uniform(0.5, 1.0)
            )
            entities['roads'].append(road)
        
        return entities

class ComplexDisasterScenario(BaseScenario):

    def __init__(self):
        config = ScenarioConfig(
            name="complex_disaster",
            description="Комплексная катастрофа с разными угрозами",
            difficulty="extreme",
            initial_fires=12,
            initial_buried=25,
            fire_spread_rate=0.20,
            building_collapse_prob=0.12,
            action_failure_rate=0.25,
            false_call_rate=0.35
        )
        super().__init__(config)
    
    def setup_environment(self, env_config: EnvironmentConfig) -> Dict:
        entities = {
            'buildings': [],
            'civilians': [],
            'roads': []
        }

        for i in range(50):
            pos = Position(
                np.random.uniform(0, env_config.map_width),
                np.random.uniform(0, env_config.map_height)
            )

            state_roll = np.random.random()
            if state_roll < 0.25:
                state = BuildingState.BURNING
                fire_intensity = np.random.uniform(0.4, 0.9)
            elif state_roll < 0.45:
                state = BuildingState.COLLAPSED
                fire_intensity = 0.0
            elif state_roll < 0.65:
                state = BuildingState.DAMAGED
                fire_intensity = np.random.uniform(0.0, 0.3)
            else:
                state = BuildingState.INTACT
                fire_intensity = 0.0
            
            building = Building(
                id=f"building_{i}",
                position=pos,
                state=state,
                fire_intensity=fire_intensity,
                structural_damage=np.random.uniform(0.2, 0.9),
                civilians_inside=np.random.randint(0, 6),
                is_accessible=np.random.random() > 0.3
            )
            entities['buildings'].append(building)

        for i in range(25):
            building = np.random.choice(entities['buildings'])
            pos = Position(building.position.x, building.position.y)

            health = np.random.uniform(5, 95)
            if health < 30:
                state = CivilianState.CRITICAL
            elif health < 60:
                state = CivilianState.INJURED
            else:
                state = CivilianState.HEALTHY
            
            civilian = Civilian(
                id=f"civilian_{i}",
                position=pos,
                state=state,
                health=health,
                is_buried=np.random.random() < 0.5,
                building_id=building.id,
                time_buried=np.random.randint(0, 15)
            )
            entities['civilians'].append(civilian)

        for i in range(30):
            start = Position(
                np.random.uniform(0, env_config.map_width),
                np.random.uniform(0, env_config.map_height)
            )
            end = Position(
                np.random.uniform(0, env_config.map_width),
                np.random.uniform(0, env_config.map_height)
            )
            road = Road(
                id=f"road_{i}",
                start=start,
                end=end,
                is_blocked=np.random.random() < 0.7,
                blockage_level=np.random.uniform(0.6, 1.0)
            )
            entities['roads'].append(road)
        
        return entities

class ScenarioGenerator:

    @staticmethod
    def generate_random_scenario(difficulty: str = "medium") -> BaseScenario:
        difficulty_params = {
            'easy': {
                'initial_fires': (2, 4),
                'initial_buried': (3, 8),
                'fire_spread_rate': (0.03, 0.08),
                'building_collapse_prob': (0.01, 0.04),
                'action_failure_rate': (0.02, 0.08),
                'false_call_rate': (0.02, 0.08)
            },
            'medium': {
                'initial_fires': (4, 8),
                'initial_buried': (8, 15),
                'fire_spread_rate': (0.08, 0.12),
                'building_collapse_prob': (0.04, 0.08),
                'action_failure_rate': (0.08, 0.15),
                'false_call_rate': (0.10, 0.20)
            },
            'hard': {
                'initial_fires': (8, 12),
                'initial_buried': (15, 22),
                'fire_spread_rate': (0.12, 0.18),
                'building_collapse_prob': (0.08, 0.12),
                'action_failure_rate': (0.15, 0.25),
                'false_call_rate': (0.20, 0.30)
            },
            'extreme': {
                'initial_fires': (12, 18),
                'initial_buried': (22, 30),
                'fire_spread_rate': (0.18, 0.25),
                'building_collapse_prob': (0.12, 0.18),
                'action_failure_rate': (0.25, 0.35),
                'false_call_rate': (0.30, 0.45)
            }
        }
        
        params = difficulty_params.get(difficulty, difficulty_params['medium'])
        
        config = ScenarioConfig(
            name=f"random_{difficulty}",
            description=f"Случайно сгенерированный сценарий ({difficulty})",
            difficulty=difficulty,
            initial_fires=np.random.randint(*params['initial_fires']),
            initial_buried=np.random.randint(*params['initial_buried']),
            fire_spread_rate=np.random.uniform(*params['fire_spread_rate']),
            building_collapse_prob=np.random.uniform(*params['building_collapse_prob']),
            action_failure_rate=np.random.uniform(*params['action_failure_rate']),
            false_call_rate=np.random.uniform(*params['false_call_rate'])
        )

        class RandomScenario(BaseScenario):
            def setup_environment(self, env_config):
                simple = SimpleRescueScenario()
                return simple.setup_environment(env_config)
        
        return RandomScenario(config)
    
    @staticmethod
    def get_predefined_scenarios() -> Dict[str, BaseScenario]:
        return {
            'simple_rescue': SimpleRescueScenario(),
            'fire_disaster': FireDisasterScenario(),
            'earthquake': EarthquakeScenario(),
            'complex_disaster': ComplexDisasterScenario()
        }
    
    @staticmethod
    def create_training_curriculum() -> List[BaseScenario]:
        return [
            SimpleRescueScenario(),
            ScenarioGenerator.generate_random_scenario('easy'),
            ScenarioGenerator.generate_random_scenario('medium'),
            FireDisasterScenario(),
            EarthquakeScenario(),
            ScenarioGenerator.generate_random_scenario('hard'),
            ComplexDisasterScenario(),
            ScenarioGenerator.generate_random_scenario('extreme')
        ]