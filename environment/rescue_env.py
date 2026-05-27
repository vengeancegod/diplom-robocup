import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import random

from .entities import (
    Agent, Building, Civilian, Road, Position,
    EntityType, BuildingState, CivilianState,
    RescueAction, ActionSpace
)
from config.env_config import EnvironmentConfig

class TempActionSpace:
    NONE = "none"
    MOVE = "move"
    RESCUE = "rescue"
    EXTINGUISH = "extinguish"
    CLEAR = "clear"
    TRANSPORT = "transport"

@dataclass
class ObservationState:
    agent_position: Tuple[float, float]
    visible_buildings: List[Dict]
    visible_civilians: List[Dict]
    visible_roads: List[Dict]
    agent_resources: Dict
    timestep: int

class RescueEnvironment:

    def __init__(self, config: EnvironmentConfig):
        self.config = config
        self.timestep = 0

        self.buildings: Dict[str, Building] = {}
        self.civilians: Dict[str, Civilian] = {}
        self.roads: Dict[str, Road] = {}
        self.agents: Dict[str, Agent] = {}

        self.stats = {
            'lives_saved': 0,
            'lives_lost': 0,
            'buildings_saved': 0,
            'buildings_destroyed': 0,
            'fires_extinguished': 0,
            'roads_cleared': 0,
            'total_reward': 0.0
        }
        
        self._initialize_environment()
    
    def _initialize_environment(self):
        if self.config.gml_map_path:
            self._initialize_from_gml()
        else:
            self._initialize_random()
        self._create_agents()

    def _initialize_from_gml(self):
        from .gml_loader import load_gml_map
        data = load_gml_map(
            self.config.gml_map_path,
            scenario_path=self.config.gml_scenario_path,
            map_width=self.config.map_width,
            map_height=self.config.map_height,
        )

        for building in data['buildings']:
            self.buildings[building.id] = building

        for b in self.buildings.values():
            b.civilians_inside = np.random.randint(0, 4)

        fire_buildings = random.sample(
            list(self.buildings.keys()),
            min(self.config.initial_fires, len(self.buildings))
        )
        for bid in fire_buildings:
            self.buildings[bid].state = BuildingState.BURNING
            self.buildings[bid].fire_intensity = np.random.uniform(0.3, 0.7)

        for road in data['roads']:
            road.is_blocked = np.random.random() < 0.2
            road.blockage_level = np.random.uniform(0.1, 1.0) if road.is_blocked else 0.0
            self.roads[road.id] = road

        civ_positions = data['civilian_locations']
        for i in range(min(self.config.initial_buried, 100)):
            if i < len(civ_positions):
                pos = civ_positions[i]
            else:
                building = random.choice(list(self.buildings.values()))
                pos = Position(
                    building.position.x + np.random.uniform(-2, 2),
                    building.position.y + np.random.uniform(-2, 2),
                )
            building = random.choice(list(self.buildings.values()))
            civilian = Civilian(
                id=f"civilian_{i}",
                position=pos,
                is_buried=np.random.random() < 0.5,
                state=CivilianState.INJURED if np.random.random() < 0.7
                      else CivilianState.BURIED,
                building_id=building.id,
            )
            self.civilians[civilian.id] = civilian

        self._gml_agent_spawns = data['agent_spawns']

    def _initialize_random(self):
        for i in range(30):
            pos = Position(
                np.random.uniform(0, self.config.map_width),
                np.random.uniform(0, self.config.map_height)
            )
            self.buildings[f"building_{i}"] = Building(
                id=f"building_{i}",
                position=pos,
                civilians_inside=np.random.randint(0, 5)
            )

        fire_buildings = random.sample(
            list(self.buildings.keys()),
            min(self.config.initial_fires, len(self.buildings))
        )
        for bid in fire_buildings:
            self.buildings[bid].state = BuildingState.BURNING
            self.buildings[bid].fire_intensity = np.random.uniform(0.3, 0.7)

        for i in range(min(self.config.initial_buried, 100)):
            building = random.choice(list(self.buildings.values()))
            pos = Position(
                building.position.x + np.random.uniform(-2, 2),
                building.position.y + np.random.uniform(-2, 2)
            )
            if pos.distance_to(building.position) > 10:
                pos = building.position
            civilian = Civilian(
                id=f"civilian_{i}",
                position=pos,
                is_buried=np.random.random() < 0.5,
                state=CivilianState.INJURED if np.random.random() < 0.7
                      else CivilianState.BURIED,
                building_id=building.id
            )
            self.civilians[civilian.id] = civilian

        for i in range(50):
            start = Position(
                np.random.uniform(0, self.config.map_width),
                np.random.uniform(0, self.config.map_height)
            )
            end = Position(
                start.x + np.random.uniform(-20, 20),
                start.y + np.random.uniform(-20, 20)
            )
            end.x = max(0, min(self.config.map_width, end.x))
            end.y = max(0, min(self.config.map_height, end.y))
            road = Road(
                id=f"road_{i}",
                start=start,
                end=end,
                is_blocked=np.random.random() < 0.2,
                blockage_level=np.random.uniform(0.1, 1.0) if np.random.random() < 0.2 else 0.0
            )
            self.roads[road.id] = road

        self._gml_agent_spawns = None
    
    def _create_agents(self):
        vision_range = getattr(self.config, 'agent_vision_range', 15.0)
        spawns = self._gml_agent_spawns or {}

        def _spawn_pos(role: str, idx: int) -> Position:
            role_spawns = spawns.get(role, [])
            if idx < len(role_spawns):
                return role_spawns[idx]
            return Position(
                np.random.uniform(0, self.config.map_width),
                np.random.uniform(0, self.config.map_height),
            )

        for i in range(self.config.max_agents_ambulance):
            self.agents[f"ambulance_{i}"] = Agent(
                id=f"ambulance_{i}",
                type=EntityType.AMBULANCE,
                position=_spawn_pos('ambulance', i),
                vision_range=vision_range,
            )

        for i in range(self.config.max_agents_fire):
            self.agents[f"fire_{i}"] = Agent(
                id=f"fire_{i}",
                type=EntityType.FIRE_BRIGADE,
                position=_spawn_pos('fire', i),
                vision_range=vision_range,
                water_capacity=self.config.fire_water_capacity,
            )

        for i in range(self.config.max_agents_police):
            self.agents[f"police_{i}"] = Agent(
                id=f"police_{i}",
                type=EntityType.POLICE_FORCE,
                position=_spawn_pos('police', i),
                vision_range=vision_range,
                clear_power=self.config.police_clear_power,
            )
    
    def get_observation(self, agent_id: str) -> ObservationState:
        if agent_id not in self.agents:
            raise ValueError(f"Агент {agent_id} не существует")
            
        agent = self.agents[agent_id]

        visible_buildings = []
        for building in self.buildings.values():
            dist = agent.position.distance_to(building.position)
            if dist <= agent.vision_range:
                visible_buildings.append({
                    'id': building.id,
                    'position': building.position.to_tuple(),
                    'state': building.state.value,
                    'fire_intensity': building.fire_intensity,
                    'distance': dist,
                    'civilians': building.civilians_inside
                })

        visible_civilians = []
        for civilian in self.civilians.values():
            dist = agent.position.distance_to(civilian.position)
            if dist <= agent.vision_range:
                visible_civilians.append({
                    'id': civilian.id,
                    'position': civilian.position.to_tuple(),
                    'state': civilian.state.value,
                    'health': civilian.health,
                    'is_buried': civilian.is_buried,
                    'distance': dist
                })

        visible_roads = []
        for road in self.roads.values():
            dist_start = agent.position.distance_to(road.start)
            dist_end = agent.position.distance_to(road.end)
            dist_to_segment = self._distance_to_line_segment(
                agent.position, road.start, road.end
            )
            if dist_to_segment <= agent.vision_range:
                visible_roads.append({
                    'id': road.id,
                    'is_blocked': road.is_blocked,
                    'blockage_level': road.blockage_level,
                    'distance': dist_to_segment
                })
        
        resources = {
            'water': getattr(agent, 'water_capacity', 0),
            'carrying': getattr(agent, 'carrying_civilian', None)
        }
        
        return ObservationState(
            agent_position=agent.position.to_tuple(),
            visible_buildings=visible_buildings,
            visible_civilians=visible_civilians,
            visible_roads=visible_roads,
            agent_resources=resources,
            timestep=self.timestep
        )
    
    def _distance_to_line_segment(self, point: Position, start: Position, end: Position) -> float:
        line_vec = Position(end.x - start.x, end.y - start.y)
        point_vec = Position(point.x - start.x, point.y - start.y)

        line_len_sq = line_vec.x**2 + line_vec.y**2
        
        if line_len_sq == 0:
            return point.distance_to(start)
        
        t = max(0, min(1, (point_vec.x * line_vec.x + point_vec.y * line_vec.y) / line_len_sq))

        projection = Position(
            start.x + t * line_vec.x,
            start.y + t * line_vec.y
        )
        
        return point.distance_to(projection)
    
    def step(self, actions: Dict[str, RescueAction]) -> Tuple[Dict, float, bool]:
        self.timestep += 1
        total_reward = 0.0

        for agent_id, action in actions.items():
            if agent_id in self.agents:
                reward = self._execute_action(agent_id, action)
                total_reward += reward
            else:
                print(f"Предупреждение: Агент {agent_id} не существует")

        total_reward += self._update_environment()

        done = self._check_termination()

        observations = {
            agent_id: self.get_observation(agent_id) 
            for agent_id in self.agents.keys()
        }
        
        self.stats['total_reward'] += total_reward
        
        return observations, total_reward, done
    
    def _execute_action(self, agent_id: str, action: RescueAction) -> float:
        agent = self.agents[agent_id]
        reward = 0.0

        if np.random.random() < self.config.action_failure_rate:
            action.success = False
            return -0.2

        if action.action_type == ActionSpace.MOVE:
            if action.target_position:
                move_speed = getattr(self.config, 'agent_move_speed', 3.0)
                old_x, old_y = agent.position.x, agent.position.y
                reached = agent.move_towards(action.target_position, move_speed)
                moved = ((agent.position.x - old_x) ** 2 +
                         (agent.position.y - old_y) ** 2) ** 0.5
                if moved < 0.5:
                    reward = -0.1
                elif reached:
                    reward = 5.0
                else:
                    reward = 0.5

        elif action.action_type == ActionSpace.RESCUE:
            reward = self._perform_rescue(agent, action.target_id)

        elif action.action_type == ActionSpace.EXTINGUISH:
            reward = self._perform_extinguish(agent, action.target_id)

        elif action.action_type == ActionSpace.CLEAR:
            reward = self._perform_clear(agent, action.target_id)

        elif action.action_type == ActionSpace.TRANSPORT:
            reward = self._perform_transport(agent, action.target_id)

        elif action.action_type == ActionSpace.NONE:
            reward = -0.01

        action.success = True
        return reward
    
    def _perform_rescue(self, agent: Agent, civilian_id: Optional[str]) -> float:
        if not civilian_id or civilian_id not in self.civilians:
            return -0.3

        civilian = self.civilians[civilian_id]

        if civilian.state == CivilianState.HEALTHY and not civilian.is_buried:
            return 0.0

        dist = agent.position.distance_to(civilian.position)
        rescue_prox = getattr(self.config, 'rescue_proximity', 5.0)

        if dist > rescue_prox:
            return 0.5

        if agent.type == EntityType.AMBULANCE:
            if np.random.random() < self.config.rescue_success_rate:
                civilian.is_buried = False
                
                if civilian.state == CivilianState.BURIED:
                    civilian.state = CivilianState.INJURED
                    reward = 30.0
                elif civilian.state == CivilianState.INJURED:
                    civilian.state = CivilianState.HEALTHY
                    civilian.health = 100.0
                    reward = self.config.successful_rescue_reward
                elif civilian.state == CivilianState.CRITICAL:
                    civilian.state = CivilianState.INJURED
                    civilian.health = 50.0
                    reward = 50.0
                else:
                    reward = 0.0
                
                if civilian.state == CivilianState.HEALTHY:
                    self.stats['lives_saved'] += 1
                else:
                    agent.carrying_civilian = civilian_id
                    
                print(f" СПАСЕНИЕ УСПЕШНО! Гражданский {civilian_id} состояние: {civilian.state}")
                return reward
        
        elif civilian.is_buried and agent.type in [EntityType.FIRE_BRIGADE, EntityType.POLICE_FORCE]:
            if np.random.random() < 0.7:
                civilian.is_buried = False
                civilian.state = CivilianState.INJURED
                print(f" ОСВОБОЖДЕНИЕ! Гражданский {civilian_id} освобожден из-под завалов")
                return 10.0

        return -0.3

    def _perform_extinguish(self, agent: Agent, building_id: Optional[str]) -> float:
        if not building_id or building_id not in self.buildings:
            return -0.3

        building = self.buildings[building_id]

        if agent.type != EntityType.FIRE_BRIGADE:
            return 0.0

        dist = agent.position.distance_to(building.position)
        ext_prox = getattr(self.config, 'extinguish_proximity', 5.0)

        if dist > ext_prox:
            return -0.3

        if getattr(agent, 'water_capacity', 0) <= 0:
            return -0.3

        if building.state != BuildingState.BURNING:
            return 0.0

        if np.random.random() < self.config.extinguish_success_rate:
            water_used = min(10, agent.water_capacity)
            building.fire_intensity = max(0, building.fire_intensity - 0.3 * (water_used / 10))
            agent.water_capacity -= water_used

            if building.fire_intensity <= 0:
                building.state = BuildingState.DAMAGED
                self.stats['fires_extinguished'] += 1
                self.stats['buildings_saved'] += 1
                print(f"ПОЖАР ПОТУШЕН! Здание {building_id}")
                return self.config.fire_extinguished_reward

            print(f" ИНТЕНСИВНОСТЬ ПОЖАРА УМЕНЬШЕНА! Здание {building_id}: {building.fire_intensity:.2f}")
            return 5.0

        return -0.3

    def _perform_clear(self, agent: Agent, road_id: Optional[str]) -> float:
        if not road_id or road_id not in self.roads:
            return -0.3

        road = self.roads[road_id]

        if agent.type != EntityType.POLICE_FORCE:
            return 0.0

        dist_to_segment = self._distance_to_line_segment(
            agent.position, road.start, road.end
        )

        clear_prox = getattr(self.config, 'clear_proximity', 5.0)
        if dist_to_segment > clear_prox:
            return -0.3

        if not road.is_blocked or road.blockage_level <= 0:
            return 0.0

        if np.random.random() < self.config.clear_success_rate:
            clear_amount = getattr(agent, 'clear_power', 10) / 100.0
            road.blockage_level = max(0, road.blockage_level - clear_amount)

            if road.blockage_level <= 0:
                road.is_blocked = False
                self.stats['roads_cleared'] += 1
                print(f"  ДОРОГА ОЧИЩЕНА! {road_id}")
                return self.config.road_cleared_reward

            print(f" УРОВЕНЬ ЗАВАЛА УМЕНЬШЕН! Дорога {road_id}: {road.blockage_level:.2f}")
            return 3.0

        return -0.3

    def _perform_transport(self, agent: Agent, target_id: Optional[str]) -> float:
        if not hasattr(agent, 'carrying_civilian') or not agent.carrying_civilian:
            return -1.0
        
        civilian_id = agent.carrying_civilian
        if civilian_id not in self.civilians:
            agent.carrying_civilian = None
            return -2.0
        
        civilian = self.civilians[civilian_id]
        
        safe_distance = 5.0

        is_near_border = (
            agent.position.x < safe_distance or 
            agent.position.x > self.config.map_width - safe_distance or
            agent.position.y < safe_distance or 
            agent.position.y > self.config.map_height - safe_distance
        )
        
        if is_near_border:
            self.stats['lives_saved'] += 1
            print(f" ГРАЖДАНСКИЙ ДОСТАВЛЕН В БЕЗОПАСНОСТЬ! {civilian_id}")
            
            del self.civilians[civilian_id]
            agent.carrying_civilian = None
            
            return 30.0

        return 0.1
    
    def _update_environment(self) -> float:
        penalty = 0.0

        for building in self.buildings.values():
            old_state = building.state

            building.update(
                self.config.fire_spread_rate * 0.1,
                self.config.building_collapse_prob * 0.1
            )

            if building.state == BuildingState.DESTROYED and old_state != BuildingState.DESTROYED:
                self.stats['buildings_destroyed'] += 1
                penalty += self.config.building_destroyed_penalty

                for civilian in self.civilians.values():
                    if civilian.building_id == building.id:
                        civilian.state = CivilianState.DEAD
                        civilian.health = 0.0

        civilians_to_remove = []
        for civilian_id, civilian in self.civilians.items():
            if civilian.is_buried:
                civilian.time_buried += 1
                civilian.health -= np.random.uniform(0.1, 0.3)
                if civilian.time_buried > 20:
                    civilian.state = CivilianState.CRITICAL

            elif civilian.state in [CivilianState.INJURED, CivilianState.CRITICAL]:
                health_loss = np.random.uniform(0.05, 0.15)
                if civilian.state == CivilianState.CRITICAL:
                    health_loss *= 2
                civilian.health -= health_loss

            if civilian.health <= 0 and civilian.state != CivilianState.DEAD:
                civilian.state = CivilianState.DEAD
                civilian.health = 0.0
                self.stats['lives_lost'] += 1
                penalty += self.config.civilian_death_penalty
                print(f"  Гражданский {civilian_id} умер")

                for agent in self.agents.values():
                    if hasattr(agent, 'carrying_civilian') and agent.carrying_civilian == civilian_id:
                        agent.carrying_civilian = None
                        print(f" Агент {agent.id} бросил умершего гражданского")
            
            if civilian.state == CivilianState.HEALTHY and not civilian.is_buried:
                being_carried = False
                for agent in self.agents.values():
                    if hasattr(agent, 'carrying_civilian') and agent.carrying_civilian == civilian_id:
                        being_carried = True
                        break
                
                if not being_carried:
                    civilians_to_remove.append(civilian_id)
        
        for civilian_id in civilians_to_remove:
            del self.civilians[civilian_id]
            print(f"Гражданский {civilian_id} эвакуирован")

        if np.random.random() < self.config.false_call_rate:
            self._generate_false_call()

        return penalty
    
    def _generate_false_call(self):
        pos = Position(
            np.random.uniform(0, self.config.map_width),
            np.random.uniform(0, self.config.map_height)
        )
        fake_id = f"fake_civilian_{self.timestep}"
        
        self.civilians[fake_id] = Civilian(
            id=fake_id,
            position=pos,
            state=CivilianState.HEALTHY,
            health=100.0,
            is_buried=False
        )
        print(f" ЛОЖНЫЙ ВЫЗОВ: {fake_id}")
    
    def _check_termination(self) -> bool:
        if self.timestep >= self.config.max_timesteps:
            print("Максимальное время достигнуто")
            return True

        active_civilians = sum(
            1 for c in self.civilians.values() 
            if c.state not in [CivilianState.DEAD, CivilianState.HEALTHY]
        )

        active_fires = sum(
            1 for b in self.buildings.values()
            if b.state == BuildingState.BURNING
        )
        
        if active_civilians == 0 and active_fires == 0:
            print("Все задачи выполнены!")
            return True

        return False
    
    def get_statistics(self) -> Dict:
        stats = self.stats.copy()
        stats.update({
            'current_timestep': self.timestep,
            'active_civilians': sum(
                1 for c in self.civilians.values() 
                if c.state not in [CivilianState.DEAD, CivilianState.HEALTHY]
            ),
            'active_fires': sum(
                1 for b in self.buildings.values()
                if b.state == BuildingState.BURNING
            ),
            'agents_alive': len(self.agents),
            'total_civilians': len(self.civilians),
            'success_rate': (stats['lives_saved'] / (stats['lives_saved'] + stats['lives_lost'])) 
                           if (stats['lives_saved'] + stats['lives_lost']) > 0 else 0.0
        })
        return stats
    
    def get_global_state(self) -> np.ndarray:
        s = np.zeros(27, dtype=np.float32)

        ib = max(self.config.initial_buried, 1)
        if_fires = max(self.config.initial_fires, 1)
        mw = self.config.map_width
        mh = self.config.map_height
        diag = max(float(np.sqrt(mw**2 + mh**2)), 1.0)

        s[0] = self.timestep / max(self.config.max_timesteps, 1)

        active_civs = [c for c in self.civilians.values()
                       if c.state not in [CivilianState.DEAD, CivilianState.HEALTHY]]
        s[1] = len(active_civs) / ib
        s[2] = self.stats['lives_saved'] / ib

        burning = [b for b in self.buildings.values()
                   if b.state == BuildingState.BURNING]
        s[3] = len(burning) / if_fires
        s[4] = self.stats['fires_extinguished'] / if_fires
        s[5] = float(np.mean([b.fire_intensity for b in burning])) if burning else 0.0

        total_roads = max(len(self.roads), 1)
        blocked_roads = [r for r in self.roads.values() if r.is_blocked]
        s[6] = len(blocked_roads) / total_roads

        s[7] = self.stats['lives_lost'] / ib
        n_buildings = max(len(self.buildings), 30)
        s[8] = self.stats['buildings_destroyed'] / n_buildings

        critical = sum(1 for c in self.civilians.values() if c.state == CivilianState.CRITICAL)
        s[9] = critical / ib

        agent_list = list(self.agents.values())
        ambulances = [a for a in agent_list if a.type == EntityType.AMBULANCE]
        fire_agents = [a for a in agent_list if a.type == EntityType.FIRE_BRIGADE]
        police_agents = [a for a in agent_list if a.type == EntityType.POLICE_FORCE]

        if ambulances:
            s[10] = float(np.mean([a.position.x / mw for a in ambulances]))
            s[11] = float(np.mean([a.position.y / mh for a in ambulances]))
            s[12] = sum(1.0 for a in ambulances if a.carrying_civilian) / len(ambulances)
            if active_civs:
                s[21] = min(
                    a.position.distance_to(c.position)
                    for a in ambulances for c in active_civs
                ) / diag
            else:
                s[21] = 1.0
        if active_civs:
            s[13] = 1.0 - (min(c.health for c in active_civs) / 100.0)

        if fire_agents:
            s[14] = float(np.mean([a.position.x / mw for a in fire_agents]))
            s[15] = float(np.mean([a.position.y / mh for a in fire_agents]))
            wc = max(self.config.fire_water_capacity, 1)
            s[16] = float(np.mean([a.water_capacity / wc for a in fire_agents]))
            if burning:
                s[22] = min(
                    a.position.distance_to(b.position)
                    for a in fire_agents for b in burning
                ) / diag
            else:
                s[22] = 1.0
        if burning:
            s[17] = float(max(b.fire_intensity for b in burning))

        if police_agents:
            s[18] = float(np.mean([a.position.x / mw for a in police_agents]))
            s[19] = float(np.mean([a.position.y / mh for a in police_agents]))
            if blocked_roads:
                s[23] = min(
                    a.position.distance_to(
                        Position((r.start.x + r.end.x) / 2,
                                 (r.start.y + r.end.y) / 2))
                    for a in police_agents for r in blocked_roads
                ) / diag
            else:
                s[23] = 1.0
        if blocked_roads:
            s[20] = float(np.mean([r.blockage_level for r in blocked_roads]))

        s[24] = critical / ib
        alive_civs = [c for c in self.civilians.values() if c.state != CivilianState.DEAD]
        s[25] = float(np.mean([c.health for c in alive_civs])) / 100.0 if alive_civs else 0.0

        s[26] = len(self.agents) / max(len(self.agents), 1)

        return s

    def reset(self):
        self.__init__(self.config)
        print("Среда сброшена")