
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import logging
import math

logger = logging.getLogger(__name__)


class PatchEncoder(nn.Module):

    def __init__(self, embedding_dim: int = 768, 
                 output_dim: Optional[int] = None,
                 normalize: bool = True):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.output_dim = output_dim or embedding_dim
        self.normalize = normalize
        
        # Optional projection layer
        if self.output_dim != self.embedding_dim:
            self.projection = nn.Linear(embedding_dim, output_dim)
        else:
            self.projection = nn.Identity()
        
    def forward(self, patch_features: torch.Tensor) -> torch.Tensor:

        if self.normalize:
            patch_features = F.normalize(patch_features, p=2, dim=-1)
        
        embeddings = self.projection(patch_features)
        return embeddings


class SlideEncoder(nn.Module):
    
    def __init__(self, embed_dim: int = 768,
                 num_layers: int = 6,
                 num_heads: int = 12,
                 head_dim: int = 64,
                 hidden_dim: int = 3072,
                 dropout: float = 0.1,
                 max_patches: int = 10000):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.hidden_dim = hidden_dim
        self.max_patches = max_patches
        
        assert embed_dim == num_heads * head_dim, \
            f"embed_dim ({embed_dim}) must equal num_heads ({num_heads}) * head_dim ({head_dim})"
        
        self.positional_embedding = nn.Parameter(
            torch.randn(1, max_patches, embed_dim) * 0.02
        )
        
        self.coord_embedding = nn.Sequential(
            nn.Linear(2, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim)
        )
        
        # Transformer layers
        self.transformer = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim,
                dropout=dropout,
                batch_first=True
            )
            for _ in range(num_layers)
        ])
        
        # Layer normalization
        self.ln_post = nn.LayerNorm(embed_dim)
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"SlideEncoder initialized with {num_layers} layers, "
                   f"{num_heads} heads, {embed_dim}d embedding")
    
    def _init_weights(self) -> None:
        nn.init.normal_(self.positional_embedding, std=0.02)
        
        for layer in self.coord_embedding:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
    
    def _prepare_patches(self, patch_embeddings: torch.Tensor,
                         coords: Optional[torch.Tensor] = None) -> torch.Tensor:

        B, N, D = patch_embeddings.shape
        
        if N <= self.max_patches:
            pos_emb = self.positional_embedding[:, :N, :]
        else:
            pos_emb = self.positional_embedding[:, :self.max_patches, :]
            patch_embeddings = patch_embeddings[:, :self.max_patches, :]
            N = self.max_patches
        
        x = patch_embeddings + pos_emb
        
        if coords is not None:
            coords_normalized = coords.float() / 224.0
            coord_emb = self.coord_embedding(coords_normalized)
            x = x + coord_emb
        
        return x
    
    def forward(self, patch_embeddings: torch.Tensor,
                coords: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                return_all_layers: bool = False) -> torch.Tensor:

        x = self._prepare_patches(patch_embeddings, coords)
        
        all_outputs = [x]
        for layer in self.transformer:
            x = layer(x, src_key_padding_mask=attention_mask)
            all_outputs.append(x)
        
        x = self.ln_post(x)
        
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            x = x.mean(dim=1)
        
        if return_all_layers:
            return all_outputs
        return x


class TransformerEncoderLayer(nn.Module):
    
    def __init__(self, d_model: int, nhead: int, 
                 dim_feedforward: int = 2048,
                 dropout: float = 0.1,
                 activation: str = "gelu",
                 batch_first: bool = True):
        super().__init__()
        
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=batch_first
        )
        
        # FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        self.activation = F.relu if activation == "relu" else F.gelu
    
    def forward(self, src: torch.Tensor,
                src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:

        # Self-attention with pre-LN
        src2 = self.norm1(src)
        src2, _ = self.self_attn(
            src2, src2, src2,
            key_padding_mask=src_key_padding_mask
        )
        src = src + self.dropout1(src2)
        
        # FFN with pre-LN
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src2))))
        src = src + src2
        
        return src


class ImageEncoder(nn.Module):
    
    def __init__(self, conch_embedding_dim: int = 768,
                 slide_embed_dim: int = 768,
                 slide_num_layers: int = 6,
                 slide_num_heads: int = 12,
                 slide_head_dim: int = 64,
                 slide_hidden_dim: int = 3072,
                 dropout: float = 0.1):
        super().__init__()
        
        self.patch_encoder = PatchEncoder(
            embedding_dim=conch_embedding_dim,
            output_dim=slide_embed_dim
        )
        
        # Slide encoder
        self.slide_encoder = SlideEncoder(
            embed_dim=slide_embed_dim,
            num_layers=slide_num_layers,
            num_heads=slide_num_heads,
            head_dim=slide_head_dim,
            hidden_dim=slide_hidden_dim,
            dropout=dropout
        )
        
    def forward(self, patch_features: torch.Tensor,
                coords: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                return_patch_embeddings: bool = False) -> Dict[str, torch.Tensor]:

        # Encode patches
        patch_embeddings = self.patch_encoder(patch_features)
        
        # Encode slide
        slide_embedding = self.slide_encoder(
            patch_embeddings, coords, attention_mask
        )
        
        output = {'slide_embedding': slide_embedding}
        
        if return_patch_embeddings:
            output['patch_embeddings'] = patch_embeddings
        
        return output


class HierarchicalFeatureAggregator(nn.Module):

    def __init__(self, embed_dim: int = 768,
                 num_levels: int = 3,
                 aggregation_type: str = 'attention'):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_levels = num_levels
        self.aggregation_type = aggregation_type
        
        if aggregation_type == 'attention':
            self.attention = nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=8,
                batch_first=True
            )
            self.level_proj = nn.Linear(embed_dim, embed_dim)
        elif aggregation_type == 'learned':
            self.gate = nn.Linear(embed_dim * num_levels, num_levels)
    
    def forward(self, level_features: List[torch.Tensor]) -> torch.Tensor:

        if self.aggregation_type == 'mean':
            return torch.stack(level_features).mean(dim=0)
        
        elif self.aggregation_type == 'max':
            return torch.stack(level_features).max(dim=0)[0]
        
        elif self.aggregation_type == 'attention':
            # Project and concatenate level features
            projected = [self.level_proj(f) for f in level_features]
            concatenated = torch.cat(projected, dim=1)  # [B, L*D, D]
            
            # Self-attention over concatenated features
            aggregated, _ = self.attention(
                concatenated, concatenated, concatenated
            )
            
            return aggregated.mean(dim=1)
        
        elif self.aggregation_type == 'learned':
            concatenated = torch.cat(level_features, dim=-1)
            gates = torch.softmax(self.gate(concatenated), dim=-1)
            
            weighted = torch.stack(level_features, dim=-1)  # [B, D, L]
            return (weighted * gates.unsqueeze(0).unsqueeze(1)).sum(dim=-1)
        
        else:
            raise ValueError(f"Unknown aggregation type: {self.aggregation_type}")


class MultiScalePatchExtractor(nn.Module):
    
    def __init__(self, base_patch_size: int = 512,
                 scales: List[float] = [1.0, 0.5, 0.25],
                 stride_factor: float = 1.0):
        super().__init__()
        
        self.base_patch_size = base_patch_size
        self.scales = scales
        self.stride_factor = stride_factor
        
    def extract_multi_scale(self, wsi: torch.Tensor, 
                            scale_factors: Optional[List[float]] = None
                           ) -> Dict[float, torch.Tensor]:

        if scale_factors is None:
            scale_factors = self.scales
        
        patches = {}
        
        for scale in scale_factors:
            patch_size = int(self.base_patch_size * scale)
            stride = int(patch_size * self.stride_factor)
            
            # Extract patches using unfolding
            patches[scale] = self._extract_patches(
                wsi, patch_size, stride
            )
        
        return patches
    
    def _extract_patches(self, wsi: torch.Tensor,
                         patch_size: int, 
                         stride: int) -> torch.Tensor:

        # Unfold to get patches
        patches = F.unfold(
            wsi.unsqueeze(0),
            kernel_size=patch_size,
            stride=stride
        )
        
        B, C * P * P, N = patches.shape
        patches = patches.view(B, 3, patch_size, patch_size, N)
        
        patches = patches.permute(4, 1, 2, 3, 0).squeeze(-1)
        
        return patches
