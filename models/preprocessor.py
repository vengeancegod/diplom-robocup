import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque
import pickle

class StatePreprocessor:
    def __init__(self, feature_size: int = 50):
        self.feature_size = feature_size
        self.feature_names = self._initialize_feature_names()
    
    def _initialize_feature_names(self) -> List[str]:
        names = [
            'agent_x', 'agent_y', 'timestep_normalized',
            'buildings_on_fire_ratio', 'avg_fire_intensity', 'closest_building_dist', 'total_civilians_in_buildings',
            'critical_civilians_ratio', 'buried_civilians_ratio', 'avg_civilian_health', 'closest_civilian_dist',
            'blocked_roads_ratio', 'avg_blockage_level',
            'agent_water', 'agent_carrying'
        ]

        while len(names) < self.feature_size:
            names.append(f'feature_{len(names)}')
        return names[:self.feature_size]
    
    def process_observation(self, obs) -> np.ndarray:
        features = []

        features.extend(obs.agent_position)
        features.append(obs.timestep / 500.0)

        if obs.visible_buildings:
            buildings_on_fire = sum(1 for b in obs.visible_buildings if b['fire_intensity'] > 0)
            avg_fire = np.mean([b['fire_intensity'] for b in obs.visible_buildings])
            closest_building = min(b['distance'] for b in obs.visible_buildings)
            total_civilians = sum(b.get('civilians', 0) for b in obs.visible_buildings)
            
            features.extend([
                buildings_on_fire / max(len(obs.visible_buildings), 1),
                avg_fire,
                closest_building / 100.0,
                total_civilians / 10.0
            ])
        else:
            features.extend([0, 0, 1, 0])

        if obs.visible_civilians:
            critical = sum(1 for c in obs.visible_civilians if c['health'] < 30)
            buried = sum(1 for c in obs.visible_civilians if c['is_buried'])
            avg_health = np.mean([c['health'] for c in obs.visible_civilians])
            closest_civilian = min(c['distance'] for c in obs.visible_civilians)
            
            features.extend([
                critical / max(len(obs.visible_civilians), 1),
                buried / max(len(obs.visible_civilians), 1),
                avg_health / 100.0,
                closest_civilian / 100.0
            ])
        else:
            features.extend([0, 0, 1, 1])

        if obs.visible_roads:
            blocked = sum(1 for r in obs.visible_roads if r['is_blocked'])
            avg_blockage = np.mean([r['blockage_level'] for r in obs.visible_roads])
            
            features.extend([
                blocked / max(len(obs.visible_roads), 1),
                avg_blockage
            ])
        else:
            features.extend([0, 0])

        features.append(obs.agent_resources.get('water', 0) / 100.0)
        features.append(1.0 if obs.agent_resources.get('carrying') else 0.0)

        while len(features) < self.feature_size:
            features.append(0.0)
        
        return np.array(features[:self.feature_size], dtype=np.float32)
    
    def batch_process(self, observations: List) -> np.ndarray:
        return np.array([self.process_observation(obs) for obs in observations])

class ObservationEncoder:
    def __init__(self, feature_size: int = 50, use_normalization: bool = True):
        self.feature_size = feature_size
        self.use_normalization = use_normalization
        self.running_mean = np.zeros(feature_size)
        self.running_var = np.ones(feature_size)
        self.count = 0
        
        self.preprocessor = StatePreprocessor(feature_size)
    
    def encode(self, observation, update_stats: bool = True) -> np.ndarray:
        features = self.preprocessor.process_observation(observation)
        
        if self.use_normalization:
            if update_stats:
                self.count += 1
                delta = features - self.running_mean
                self.running_mean += delta / self.count
                self.running_var += delta * (features - self.running_mean)

            if self.count > 1:
                std = np.sqrt(self.running_var / (self.count - 1))
                std = np.maximum(std, 1e-8)
                features = (features - self.running_mean) / std
        
        return features
    
    def save_statistics(self, filepath: str):
        stats = {
            'mean': self.running_mean,
            'var': self.running_var,
            'count': self.count
        }
        with open(filepath, 'wb') as f:
            pickle.dump(stats, f)
    
    def load_statistics(self, filepath: str):
        with open(filepath, 'rb') as f:
            stats = pickle.load(f)
        self.running_mean = stats['mean']
        self.running_var = stats['var']
        self.count = stats['count']

class FeatureExtractor:

    @staticmethod
    def extract_spatial_features(observation) -> Dict[str, np.ndarray]:
        features = {}

        danger_map = np.zeros((32, 32))
        
        if hasattr(observation, 'visible_buildings'):
            for building in observation.visible_buildings:
                x, y = building['position']
                x_idx = int(np.clip((x + 50) / 100 * 32, 0, 31))
                y_idx = int(np.clip((y + 50) / 100 * 32, 0, 31))
                danger_map[x_idx, y_idx] += building.get('fire_intensity', 0)
        
        features['danger_map'] = danger_map

        civilian_map = np.zeros((32, 32))
        
        if hasattr(observation, 'visible_civilians'):
            for civilian in observation.visible_civilians:
                x, y = civilian['position']
                x_idx = int(np.clip((x + 50) / 100 * 32, 0, 31))
                y_idx = int(np.clip((y + 50) / 100 * 32, 0, 31))
                urgency = 1.0 - (civilian['health'] / 100.0)
                civilian_map[x_idx, y_idx] += urgency
        
        features['civilian_map'] = civilian_map
        
        return features
    
    @staticmethod
    def extract_temporal_features(observation_history: deque) -> np.ndarray:
        if len(observation_history) < 2:
            return np.zeros(10)
        
        features = []

        recent_obs = list(observation_history)[-5:]

        civilian_counts = [len(obs.visible_civilians) for obs in recent_obs]
        civilian_trend = civilian_counts[-1] - civilian_counts[0] if len(civilian_counts) > 1 else 0
        features.append(civilian_trend / 10.0)
 
        fire_counts = [sum(1 for b in obs.visible_buildings if b.get('fire_intensity', 0) > 0) 
                      for obs in recent_obs]
        fire_trend = fire_counts[-1] - fire_counts[0] if len(fire_counts) > 1 else 0
        features.append(fire_trend / 10.0)

        while len(features) < 10:
            features.append(0.0)
        
        return np.array(features[:10])
    
    @staticmethod
    def extract_contextual_features(observation, global_state: Dict) -> np.ndarray:
        features = []

        max_time = global_state.get('max_timesteps', 500)
        current_time = global_state.get('current_timestep', 0)
        progress = current_time / max_time
        features.append(progress)

        lives_saved = global_state.get('lives_saved', 0)
        lives_lost = global_state.get('lives_lost', 0)
        save_ratio = lives_saved / max(lives_saved + lives_lost, 1)
        features.append(save_ratio)

        total_agents = global_state.get('total_agents', 13)
        active_agents = global_state.get('active_agents', total_agents)
        team_efficiency = active_agents / total_agents
        features.append(team_efficiency)

        while len(features) < 10:
            features.append(0.0)
        
        return np.array(features[:10])

class DataNormalizer:
    def __init__(self, method: str = 'standard'):
        self.method = method
        self.fitted = False

        self.mean = None
        self.std = None
        self.min = None
        self.max = None
        self.median = None
        self.iqr = None
    
    def fit(self, data: np.ndarray):
        if self.method == 'standard':
            self.mean = np.mean(data, axis=0)
            self.std = np.std(data, axis=0) + 1e-8
        
        elif self.method == 'minmax':
            self.min = np.min(data, axis=0)
            self.max = np.max(data, axis=0)
            self.max = np.where(self.max == self.min, self.min + 1, self.max)
        
        elif self.method == 'robust':
            self.median = np.median(data, axis=0)
            q75, q25 = np.percentile(data, [75, 25], axis=0)
            self.iqr = q75 - q25 + 1e-8
        
        self.fitted = True
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Normalizer must be fitted before transform")
        
        if self.method == 'standard':
            return (data - self.mean) / self.std
        
        elif self.method == 'minmax':
            return (data - self.min) / (self.max - self.min)
        
        elif self.method == 'robust':
            return (data - self.median) / self.iqr
        
        return data
    
    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        self.fit(data)
        return self.transform(data)
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Normalizer must be fitted before inverse_transform")
        
        if self.method == 'standard':
            return data * self.std + self.mean
        
        elif self.method == 'minmax':
            return data * (self.max - self.min) + self.min
        
        elif self.method == 'robust':
            return data * self.iqr + self.median
        
        return data
    
    def save(self, filepath: str):
        params = {
            'method': self.method,
            'fitted': self.fitted,
            'mean': self.mean,
            'std': self.std,
            'min': self.min,
            'max': self.max,
            'median': self.median,
            'iqr': self.iqr
        }
        with open(filepath, 'wb') as f:
            pickle.dump(params, f)
    
    def load(self, filepath: str):
        with open(filepath, 'rb') as f:
            params = pickle.load(f)
        
        self.method = params['method']
        self.fitted = params['fitted']
        self.mean = params['mean']
        self.std = params['std']
        self.min = params['min']
        self.max = params['max']
        self.median = params['median']
        self.iqr = params['iqr']