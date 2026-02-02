
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import logging
import math
logger = logging.getLogger(__name__)
class HierarchicalAttention(nn.Module):

    
    def __init__(self, embed_dim: int = 768,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 num_levels: int = 3):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.head_dim = embed_dim // num_heads
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Level projection layers
        self.level_projections = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim) for _ in range(num_levels)
        ])
        
        # Output projection
        self.output_projection = nn.Linear(embed_dim * num_levels, embed_dim)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(embed_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, features: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                level_weights: Optional[torch.Tensor] = None) -> torch.Tensor:

        B, N, D = features.shape
        
        # Split features into levels
        level_size = N // self.num_levels
        levels = []
        
        for i in range(self.num_levels):
            start_idx = i * level_size
            end_idx = start_idx + level_size if i < self.num_levels - 1 else N
            level_features = features[:, start_idx:end_idx, :]
            projected = self.level_projections[i](level_features)
            levels.append(projected)
        
        # Concatenate level features
        concatenated = torch.cat(levels, dim=1)

        # Apply attention
        if attention_mask is not None:

            expanded_mask = attention_mask.expand(-1, self.num_levels).contiguous().view(B, -1)
        else:
            expanded_mask = None
        
        # Self-attention over all levels
        attended, attention_weights = self.attention(
            concatenated, concatenated, concatenated,
            key_padding_mask=expanded_mask
        )
        

        if level_weights is not None:
            level_weights = level_weights.unsqueeze(0).unsqueeze(-1)
            attended = attended * level_weights
        

        if attention_mask is not None:
            mask = expanded_mask.unsqueeze(-1).float()
            aggregated = (attended * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            aggregated = attended.mean(dim=1)
        

        output = self.layer_norm(features.mean(dim=1) + self.dropout(aggregated))
        
        return output
    
    def get_attention(self, features: torch.Tensor,
                      attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:

        B, N, D = features.shape
        
        # Split into levels
        level_size = N // self.num_levels
        levels = []
        
        for i in range(self.num_levels):
            start_idx = i * level_size
            end_idx = start_idx + level_size if i < self.num_levels - 1 else N
            level_features = features[:, start_idx:end_idx, :]
            projected = self.level_projections[i](level_features)
            levels.append(projected)
        
        concatenated = torch.cat(levels, dim=1)
        
        # Get attention weights without gradient
        with torch.no_grad():
            _, attention_weights = self.attention(
                concatenated, concatenated, concatenated
            )
        
        return attention_weights
class MultiScaleAttention(nn.Module):

    
    def __init__(self, embed_dim: int = 768,
                 num_heads: int = 8,
                 scales: List[int] = [1, 2, 4],
                 dropout: float = 0.1):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.scales = scales
        self.head_dim = embed_dim // num_heads
        
        self.scale_attentions = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )
            for _ in scales
        ])
        
        # Scale-specific queries
        self.scale_queries = nn.ParameterList([
            nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02) for _ in scales
        ])
        
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * len(scales), embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim)
        )
        
    def forward(self, patch_embeddings: torch.Tensor,
                patch_coords: Optional[torch.Tensor] = None
               ) -> Tuple[torch.Tensor, torch.Tensor]:

        B, N, D = patch_embeddings.shape
        scale_outputs = []
        all_attention_weights = []
        
        for i, scale in enumerate(self.scales):
            # Sample patches at this scale
            if scale > 1:
                indices = torch.arange(0, N, scale)
                sampled_embeddings = patch_embeddings[:, indices, :]
                sampled_coords = patch_coords[:, indices, :] if patch_coords is not None else None
            else:
                sampled_embeddings = patch_embeddings
                sampled_coords = patch_coords
            
            # Create query for this scale
            query = self.scale_queries[i].expand(B, -1, -1)
            
            # Cross-attention between query and patches
            attended, attention_weights = self.scale_attentions[i](
                query, sampled_embeddings, sampled_embeddings
            )
            
            scale_outputs.append(attended.squeeze(1))
            all_attention_weights.append(attention_weights)
        
        # Concatenate and fuse scale outputs
        concatenated = torch.cat(scale_outputs, dim=-1)
        output = self.fusion(concatenated)
        
        # Stack attention weights
        attention_weights = torch.stack(all_attention_weights, dim=1)
        
        return output, attention_weights
class AttentionRollout(nn.Module):

    
    def __init__(self, num_layers: int = 6, embed_dim: int = 768):
        super().__init__()
        
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        
        # Residual weights for attention propagation
        self.residual_weights = nn.Parameter(torch.ones(num_layers) / num_layers)
    
    def compute_rollout(self, attention_maps: List[torch.Tensor],
                        start_layer: int = 0) -> torch.Tensor:

        # Stack attention maps
        stacked_attn = torch.stack(attention_maps[start_layer:], dim=0)
        
        # Average over heads
        mean_attn = stacked_attn.mean(dim=2)
        
        # Apply residual connection weighting
        weights = torch.softmax(self.residual_weights[start_layer:], dim=0)
        weighted_attn = (mean_attn * weights.view(-1, 1, 1, 1)).sum(dim=0)
        
        identity = torch.eye(
            mean_attn.size(-1), 
            device=mean_attn.device
        ).unsqueeze(0).expand(mean_attn.size(0), -1, -1)
        
        rolled_out = identity + weighted_attn
        rolled_out = rolled_out / rolled_out.sum(dim=-1, keepdim=True)
        
        final_attention = rolled_out[-1]
        
        return final_attention
    
    def visualize_patch_attention(self, patch_embeddings: torch.Tensor,
                                   attention_maps: List[torch.Tensor],
                                   top_k: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:

        # Compute rollout attention
        rollout_attn = self.compute_rollout(attention_maps)
        
        if rollout_attn.size(0) > 1:

            patch_importance = rollout_attn.mean(dim=0)  # [N, N]

            importance = patch_importance.diag() if patch_importance.size(0) == patch_importance.size(1) else patch_importance[0]
        else:
            importance = rollout_attn[0].diag()
        

        top_k_indices = importance.topk(top_k).indices
        
        return top_k_indices, importance[top_k_indices]
class InterpretableAttention(nn.Module):

    
    def __init__(self, embed_dim: int = 768,
                 num_classes: int = 2,
                 num_heads: int = 8):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.num_heads = num_heads
        

        self.class_attention = nn.Linear(embed_dim, num_classes * num_heads)
        

        self.query_proj = nn.Linear(embed_dim, num_heads * embed_dim)
        

        self.key_proj = nn.Linear(embed_dim, num_heads * embed_dim)
        
    def forward(self, patch_embeddings: torch.Tensor,
                class_embeddings: torch.Tensor) -> Dict[str, torch.Tensor]:


        B, N, D = patch_embeddings.shape
        _, C, _ = class_embeddings.shape
        

        keys = self.key_proj(patch_embeddings)
        keys = keys.view(B, N, self.num_heads, D)
        

        queries = self.query_proj(class_embeddings)
        queries = queries.view(B, C, self.num_heads, D)
        

        attention_scores = torch.einsum('bchd,bndh->bchn', queries, keys) / math.sqrt(D)
        
        # Apply softmax over patches
        attention_maps = F.softmax(attention_scores, dim=2)
        

        importance = attention_maps.mean(dim=2)
        importance = importance.mean(dim=2) 

        weighted_patches = torch.einsum(
            'bchn,bnd->bchd', attention_maps, patch_embeddings
        )
        weighted_patches = weighted_patches.mean(dim=2)  
        
        return {
            'attention_maps': attention_maps, 
            'patch_importance': importance,    
            'weighted_patches': weighted_patches 
        }
    
    def generate_evidence(self, patch_embeddings: torch.Tensor,
                          attention_maps: torch.Tensor,
                          patch_coords: torch.Tensor,
                          top_k: int = 10) -> Dict:

        C, H, N = attention_maps.shape
        
        mean_attn = attention_maps.mean(dim=1)  # [C, N]
        
        evidence = {}
        
        for c in range(C):
            class_attn = mean_attn[c]
            
            top_indices = class_attn.topk(top_k).indices
            top_scores = class_attn[top_indices]
            top_coords = patch_coords[top_indices]
            
            evidence[f'class_{c}'] = {
                'patch_indices': top_indices.cpu().tolist(),
                'patch_coords': top_coords.cpu().tolist(),
                'attention_scores': top_scores.cpu().tolist(),
                'total_attention': class_attn.sum().item()
            }
        
        return evidence
