import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Set
from pathlib import Path
import logging
import math
import random
import numpy as np
from scipy import stats
from collections import defaultdict

def compute_symmetric_uncertainty(x: torch.Tensor, 
                                   y: torch.Tensor,
                                   num_bins: int = 10) -> torch.Tensor:

    if x.dim() == 1:
        x = x.unsqueeze(1)
    
    scores = []
    for i in range(x.size(1)):
        score = _compute_su_single(x[:, i], y, num_bins)
        scores.append(score)
    
    return torch.tensor(scores)


def _compute_su_single(x: torch.Tensor, y: torch.Tensor, 
                        num_bins: int) -> float:
    # 离散化
    x_discrete = _discretize(x, num_bins)
    y_discrete = _discretize(y, num_bins)
    
    mi = _mutual_information(x_discrete, y_discrete)
    
    h_x = _entropy(x_discrete)
    h_y = _entropy(y_discrete)
    
    if h_x + h_y == 0:
        return 0.0
    
    su = 2 * mi / (h_x + h_y)
    return su.item()


def _discretize(tensor: torch.Tensor, num_bins: int) -> torch.Tensor:
    tensor = tensor.cpu().numpy()
    quantiles = np.linspace(0, 100, num_bins + 1)
    bins = np.percentile(tensor, quantiles)
    bins[0] = -np.inf
    bins[-1] = np.inf
    
    discretized = np.digitize(tensor, bins[1:-1])
    return torch.from_numpy(discretized)


def _entropy(labels: torch.Tensor) -> float:
    labels = labels.cpu().numpy()
    unique, counts = np.unique(labels, return_counts=True)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


def _mutual_information(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.cpu().numpy()
    y = y.cpu().numpy()
    
    joint = np.stack([x, y], axis=1)
    unique_joint, joint_counts = np.unique(joint, axis=0, return_counts=True)
    joint_probs = joint_counts / joint_counts.sum()
    
    unique_x, x_counts = np.unique(x, return_counts=True)
    unique_y, y_counts = np.unique(y, return_counts=True)
    x_probs = x_counts / x_counts.sum()
    y_probs = y_counts / y_counts.sum()
    
    mi = 0.0
    for i, x_val in enumerate(unique_x):
        for j, y_val in enumerate(unique_y):
            mask = (unique_joint[:, 0] == x_val) & (unique_joint[:, 1] == y_val)
            joint_prob = joint_probs[mask].sum()
            if joint_prob > 0 and x_probs[i] > 0 and y_probs[j] > 0:
                mi += joint_prob * np.log2(joint_prob / (x_probs[i] * y_probs[j]))
    
    return mi


class PSOAttributeSelector(nn.Module):
    """
    Attribute selector based on particle swarm optimization (PSO).
    """
    
    def __init__(self,
                 num_attributes: int,
                 max_selected: int = 20,
                 num_particles: int = 30,
                 max_iterations: int = 50,
                 inertia: float = 0.7,
                 cognitive_coeff: float = 1.5,
                 social_coeff: float = 2.0):
        super().__init__()
        
        self.num_attributes = num_attributes
        self.max_selected = max_selected 
        self.num_particles = num_particles
        self.max_iterations = max_iterations
        self.inertia = inertia
        self.c1 = cognitive_coeff
        self.c2 = social_coeff
        
        self._initialize_swarm()
        
        logger.info(f"PSOAttributeSelector: {num_attributes} attrs → up to {max_selected} selected, "
                   f"{num_particles} particles, {max_iterations} iterations")
    
    def _initialize_swarm(self):
        initial_selection_rate = self.max_selected / self.num_attributes
        
        self.positions = nn.Parameter(
            (torch.rand(self.num_particles, self.num_attributes) < initial_selection_rate).float(),
            requires_grad=False
        )
        self.velocities = nn.Parameter(
            torch.randn(self.num_particles, self.num_attributes) * 0.1,
            requires_grad=False
        )
        self.pbest_positions = nn.Parameter(
            self.positions.data.clone(),
            requires_grad=False
        )
        self.pbest_fitness = nn.Parameter(
            torch.full((self.num_particles,), float('-inf')),
            requires_grad=False
        )
        self.gbest_position = nn.Parameter(
            torch.zeros(self.num_attributes),
            requires_grad=False
        )
        self.gbest_fitness = nn.Parameter(
            torch.tensor(float('-inf')),
            requires_grad=False
        )
    
    def forward(self,
                attribute_features: torch.Tensor,
                image_features: torch.Tensor,
                labels: torch.Tensor,
                class_features: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        N_attr = attribute_features.size(0) if attribute_features.dim() > 1 else attribute_features.size(0)
        
        if N_attr <= self.max_selected:
            selected = torch.arange(N_attr)
            return selected, {
                'method': 'all',
                'num_candidates': N_attr,
                'num_selected': N_attr
            }
        

        if N_attr != self.num_attributes:
            self.num_attributes = N_attr
            self._initialize_swarm()
        

        attr_image_sim = self._compute_attribute_image_similarity(
            attribute_features, image_features
        )
        

        self._evaluate_particles(attr_image_sim, labels, class_features)
        

        for iteration in range(self.max_iterations):

            self._update_particles()
            

            self._evaluate_particles(attr_image_sim, labels, class_features)
            
            if iteration % 10 == 0:
                logger.debug(f"PSO iter {iteration}: best fitness = {self.gbest_fitness.item():.4f}")
        

        selected_indices = self._get_selected_attributes()
        
        selection_info = {
            'method': 'pso',
            'num_candidates': N_attr,
            'num_selected': len(selected_indices),
            'final_fitness': self.gbest_fitness.item(),
            'pbest_fitness': self.pbest_fitness.cpu().tolist()
        }
        
        return selected_indices, selection_info
    
    def _compute_attribute_image_similarity(self,
                                             attr_features: torch.Tensor,
                                             img_features: torch.Tensor) -> torch.Tensor:

        attr_norm = F.normalize(attr_features, p=2, dim=-1)
        img_norm = F.normalize(img_features, p=2, dim=-1)
        
        sim = torch.matmul(attr_norm, img_norm.t())
        
        return sim
    
    def _evaluate_particles(self,
                            attr_image_sim: torch.Tensor,
                            labels: torch.Tensor,
                            class_features: Optional[torch.Tensor]):
        for i in range(self.num_particles):

            selection = self.positions[i] > 0.5
            
            if selection.sum() == 0:
                fitness = 0.0
            else:
                fitness = self._compute_fitness(
                    attr_image_sim, labels, selection, class_features
                )
            
            if fitness > self.pbest_fitness[i]:
                self.pbest_fitness[i] = fitness
                self.pbest_positions[i] = self.positions[i].data.clone()
                
                if fitness > self.gbest_fitness:
                    self.gbest_fitness[0] = fitness
                    self.gbest_position = selection.float().data.clone()
    
    def _compute_fitness(self,
                         attr_image_sim: torch.Tensor,
                         labels: torch.Tensor,
                         selection: torch.Tensor,
                         class_features: Optional[torch.Tensor]) -> float:

        selected_sim = attr_image_sim[selection]  # [N_selected, N_sample]
        
        if selected_sim.size(0) == 0:
            return 0.0
        
        class_scores = []
        unique_labels = labels.unique()
        
        for label in unique_labels:
            mask = labels == label
            class_sim = selected_sim[:, mask].mean()
            class_scores.append(class_sim.item())
        
        fitness = max(class_scores)
        num_selected = selection.sum().item()
        
        if num_selected > self.max_selected:
            excess_ratio = num_selected / self.max_selected
            fitness *= (1.0 / (excess_ratio ** 2)) 
        else:

            sparsity_bonus = 1.0 + (self.max_selected - num_selected) * 0.02
            fitness *= min(sparsity_bonus, 1.1)  
        
        return fitness
    
    def _update_particles(self):

        r1 = torch.rand(self.num_particles, self.num_attributes, device=self.positions.device)
        r2 = torch.rand(self.num_particles, self.num_attributes, device=self.positions.device)
        
        cognitive = self.c1 * r1 * (self.pbest_positions - self.positions)
        social = self.c2 * r2 * (self.gbest_position.unsqueeze(0) - self.positions)
        
        self.velocities.data = (
            self.inertia * self.velocities.data + 
            cognitive + 
            social
        )
        
        sigmoid = torch.sigmoid(self.velocities.data)
        new_positions = (sigmoid > 0.5).float()
        
        for i in range(self.num_particles):
            num_selected = new_positions[i].sum().item()
            if num_selected > self.max_selected:
                excess = int(num_selected - self.max_selected)
                selected_indices = (new_positions[i] > 0).nonzero(as_tuple=True)[0]
                probs = sigmoid[i, selected_indices]
                _, top_excess = probs.topk(excess)
                to_remove = selected_indices[top_excess]
                new_positions[i, to_remove] = 0

        self.positions.data = new_positions
    
    def _get_selected_attributes(self) -> torch.Tensor:

        selection = self.gbest_position > 0.5
        indices = selection.nonzero(as_tuple=True)[0]
        
        if len(indices) > self.max_selected:
            probs = self.gbest_position[indices]
            _, top_idx = probs.topk(self.max_selected)
            indices = indices[top_idx]
        
        return indices

class AttributePoolManager(nn.Module):
    
    def __init__(self, deduplication_threshold: float = 0.9):
        super().__init__()
        
        self.deduplication_threshold = deduplication_threshold
        self.attribute_to_idx: Dict[str, int] = {}
        self.idx_to_attribute: Dict[int, str] = {}
        self.pool: List[str] = []
        self.feature_cache = {}
        
    def add_attributes(self, attributes: List[str], patch_id: str = "") -> Tuple[List[int], int]:

        new_indices = []
        
        for attr in attributes:
            attr_clean = attr.strip().lower()
            if not attr_clean:
                continue
            
            if attr_clean in self.attribute_to_idx:
                continue
            
            idx = len(self.pool)
            self.attribute_to_idx[attr_clean] = idx
            self.idx_to_attribute[idx] = attr
            self.pool.append(attr)
            new_indices.append(idx)
        
        return new_indices, len(self.pool)
    
    def build_feature_matrix(self,
                             text_encoder,
                             batch_size: int = 32) -> torch.Tensor:

        features = []
        
        for i in range(0, len(self.pool), batch_size):
            batch_attrs = self.pool[i:i + batch_size]
            batch_features = text_encoder(batch_attrs)
            features.append(batch_features)
        
        return torch.cat(features, dim=0)
    
    def deduplicate_by_similarity(self,
                                   features: torch.Tensor,
                                   threshold: Optional[float] = None) -> torch.Tensor:

        threshold = threshold or self.deduplication_threshold
        
        sim_matrix = torch.matmul(features, features.t())
        
        sim_matrix.fill_diagonal_(0)
        
        redundant_mask = sim_matrix > threshold
        
        keep_indices = []
        remove_set = set()
        
        for i in range(features.size(0)):
            if i in remove_set:
                continue
            
            keep_indices.append(i)
            
            similar = redundant_mask[i].nonzero(as_tuple=True)[0]
            for j in similar:
                if j > i:  
                    remove_set.add(j)
        
        return torch.tensor(keep_indices)
    
    def get_pool_size(self) -> int:
        return len(self.pool)


class EvolutionaryAttributeSelector(nn.Module):

    def __init__(self,
                 max_selected: int = 20,
                 pso_config: Optional[Dict] = None,
                 use_initial_filtering: bool = True,
                 filtering_ratio: float = 0.5):
        super().__init__()
        
        self.max_selected = max_selected
        self.use_initial_filtering = use_initial_filtering
        self.filtering_ratio = filtering_ratio
        
        self.pool_manager = AttributePoolManager()
        
        pso_config = pso_config or {
            'num_particles': 30,
            'max_iterations': 50,
            'inertia': 0.7,
            'cognitive_coeff': 1.5,
            'social_coeff': 2.0
        }
        
        self.pso_selector = None 
        
        self._cached_features = None
        self._cached_filtered_indices = None
        
    def build_pool_from_patches(self,
                                 patch_attributes: Dict[str, List[str]]) -> int:

        total_added = 0
        for patch_id, attrs in patch_attributes.items():
            added, _ = self.pool_manager.add_attributes(attrs, patch_id)
            total_added += len(added)
        
        logger.info(f"Built attribute pool with {self.pool_manager.get_pool_size()} unique attributes "
                   f"from {len(patch_attributes)} patches")
        
        return self.pool_manager.get_pool_size()
    
    def prepare_features(self,
                         text_encoder,
                         device: str = 'cuda') -> torch.Tensor:

        self._cached_features = self.pool_manager.build_feature_matrix(text_encoder)
        self._cached_features = self._cached_features.to(device)
        return self._cached_features
    
    def select_attributes(self,
                          image_features: torch.Tensor,
                          labels: torch.Tensor,
                          class_features: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:

        if self._cached_features is None:
            raise RuntimeError("Please call prepare_features() first")
        
        N_attr = self._cached_features.size(0)
        
        if self.pso_selector is None:
            self.pso_selector = PSOAttributeSelector(
                num_attributes=N_attr,
                max_selected=self.max_selected,
                **self.pso_config
            )
        
        if self.use_initial_filtering and self._cached_filtered_indices is None:
            su_scores = compute_symmetric_uncertainty(self._cached_features, labels)
            num_to_keep = int(N_attr * self.filtering_ratio)
            num_to_keep = max(num_to_keep, self.max_selected)
            
            _, self._cached_filtered_indices = su_scores.topk(num_to_keep)
        
        if self._cached_filtered_indices is not None:
            attr_features = self._cached_features[self._cached_filtered_indices]
        else:
            attr_features = self._cached_features
        
        selected_relative_indices, info = self.pso_selector(
            attr_features, image_features, labels, class_features
        )
        
        if self._cached_filtered_indices is not None:
            selected_indices = self._cached_filtered_indices[selected_relative_indices]
        else:
            selected_indices = selected_relative_indices
        
        info['total_pool_size'] = N_attr
        info['max_selected'] = self.max_selected
        
        return selected_indices, info
    
    def get_selected_attributes(self,
                                indices: torch.Tensor) -> List[str]:
        return [self.pool_manager.idx_to_attribute[int(i)] for i in indices]
    
    def reset(self):
        self.pool_manager = AttributePoolManager()
        self.pso_selector = None
        self._cached_features = None
        self._cached_filtered_indices = None
