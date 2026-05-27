from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple
import numpy as np

class EntityType(Enum):
    AMBULANCE = "ambulance"
    FIRE_BRIGADE = "fire_brigade"
    POLICE_FORCE = "police_force"

class BuildingState(Enum):
    INTACT = "intact"
    DAMAGED = "damaged"
    BURNING = "burning"
    COLLAPSED = "collapsed"
    DESTROYED = "destroyed"

class CivilianState(Enum):
    HEALTHY = "healthy"
    INJURED = "injured"
    CRITICAL = "critical"
    BURIED = "buried"
    DEAD = "dead"

class ActionSpace(Enum):
    MOVE = "move"
    RESCUE = "rescue"
    EXTINGUISH = "extinguish"
    CLEAR = "clear"
    NONE = "none"
    TRANSPORT = "transport"

    @classmethod
    def get_agent_actions(cls, agent_type):
        base_actions = [cls.MOVE, cls.NONE]

        if agent_type == EntityType.AMBULANCE:
            base_actions.insert(1, cls.RESCUE)
        elif agent_type == EntityType.FIRE_BRIGADE:
            base_actions.insert(1, cls.EXTINGUISH)
        elif agent_type == EntityType.POLICE_FORCE:
            base_actions.insert(1, cls.CLEAR)
        
        return base_actions

@dataclass
class Position:
    x: float
    y: float
    
    def distance_to(self, other: 'Position') -> float:
        return np.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)
    
    def to_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)

@dataclass
class RescueAction:
    action_type: ActionSpace
    target_id: Optional[str] = None
    target_position: Optional[Position] = None
    success: bool = True

@dataclass
class Agent:
    id: str
    type: EntityType
    position: Position
    vision_range: float = 15.0
    water_capacity: float = 0.0
    clear_power: float = 0.0
    carrying_civilian: Optional[str] = None
    is_active: bool = True

    def move_towards(self, target_position: Position, speed: float) -> bool:
        distance = self.position.distance_to(target_position)

        if distance <= speed:
            self.position = Position(target_position.x, target_position.y)
            return True

        dx = target_position.x - self.position.x
        dy = target_position.y - self.position.y

        self.position.x += (dx / distance) * speed
        self.position.y += (dy / distance) * speed
        return False

@dataclass
class Building:
    id: str
    position: Position
    state: BuildingState = BuildingState.INTACT
    fire_intensity: float = 0.0
    structural_damage: float = 0.0
    civilians_inside: int = 0
    is_accessible: bool = True
    
    def update(self, fire_spread_rate: float, collapse_prob: float):
        if self.state == BuildingState.BURNING:
            self.fire_intensity = min(1.0, self.fire_intensity + fire_spread_rate)
            self.structural_damage += fire_spread_rate * 0.5
            
            if self.structural_damage > 0.8 and np.random.random() < collapse_prob:
                self.state = BuildingState.COLLAPSED
            
            if self.fire_intensity >= 1.0 and self.structural_damage >= 1.0:
                self.state = BuildingState.DESTROYED
                self.civilians_inside = 0
        
        elif self.state == BuildingState.DAMAGED:
            if np.random.random() < collapse_prob * 0.5:
                self.state = BuildingState.DESTROYED

@dataclass
class Civilian:
    id: str
    position: Position
    state: CivilianState = CivilianState.HEALTHY
    health: float = 100.0
    is_buried: bool = False
    time_buried: int = 0
    building_id: Optional[str] = None
    
    def update(self):
        if self.is_buried:
            self.time_buried += 1
            self.health -= 2.0
            
            if self.health < 30:
                self.state = CivilianState.CRITICAL
            elif self.health < 60:
                self.state = CivilianState.INJURED
        
        elif self.state in [CivilianState.INJURED, CivilianState.CRITICAL]:
            self.health -= np.random.uniform(0.5, 2.0)
        
        if self.health <= 0:
            self.state = CivilianState.DEAD
            self.health = 0.0

@dataclass
class Road:
    id: str
    start: Position
    end: Position
    is_blocked: bool = False
    blockage_level: float = 0.0