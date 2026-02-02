import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import math
import logging

from .text_encoder import CLIPTextEncoder
from .image_encoder import SlideEncoder, PatchEncoder
from .evolution import PSOAttributeSelector, AttributePoolManager
from .attention import HierarchicalAttention

logger = logging.getLogger(__name__)


@dataclass
class EACLIPConfig:
    patch_size: int = 512
    patch_stride: int = 256
    conch_embedding_dim: int = 768
    
    # Slide encoder configuration
    slide_encoder_layers: int = 6
    slide_encoder_heads: int = 12
    slide_encoder_head_dim: int = 64 
    slide_encoder_embed_dim: int = 768 
    slide_encoder_hidden_dim: int = 3072
    
    # Text encoder configuration
    text_encoder_embed_dim: int = 512
    text_encoder_layers: int = 12
    text_encoder_heads: int = 8
    text_context_length: int = 77
    
    # Joint embedding space
    joint_embed_dim: int = 768 
    
    # Evolutionary attribute selection configuration
    pso_num_particles: int = 30
    pso_max_iterations: int = 100 
    pso_inertia: float = 0.7
    pso_c1: float = 1.5 
    pso_c2: float = 2.0
    feature_selection_threshold: float = 0.5
    
    # Training configuration
    temperature: float = 0.07
    learning_rate: float = 1e-4
    weight_decay: float = 0.01 
    
    # Misc
    dropout: float = 0.1  
    num_classes: int = 2  
    freeze_encoder: bool = True 


class ProjectionHead(nn.Module):
    
    def __init__(self, input_dim: int, output_dim: int, 
                 hidden_dim: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        
        hidden_dim = hidden_dim or output_dim * 2
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TracePath(nn.Module):
    
    def __init__(self, config: EACLIPConfig, num_classes: int = 2,
                 freeze_encoder: bool = True):
        super().__init__()
        
        self.config = config
        self.num_classes = num_classes
        self.freeze_encoder = freeze_encoder
        
        # Initialize encoders
        self.patch_encoder = PatchEncoder(
            embedding_dim=config.conch_embedding_dim
        )
        
        self.slide_encoder = SlideEncoder(
            embed_dim=config.slide_encoder_embed_dim,
            num_layers=config.slide_encoder_layers,
            num_heads=config.slide_encoder_heads,
            head_dim=config.slide_encoder_head_dim,
            hidden_dim=config.slide_encoder_hidden_dim,
            dropout=config.dropout
        )
        
        self.text_encoder = CLIPTextEncoder(
            embed_dim=config.text_encoder_embed_dim,
            context_length=config.text_context_length,
            transformer_layers=config.text_encoder_layers,
            num_heads=config.text_encoder_heads
        )
        
        self.image_projection = ProjectionHead(
            input_dim=config.slide_encoder_embed_dim,
            output_dim=config.joint_embed_dim,
            dropout=config.dropout
        )
        
        self.text_projection = ProjectionHead(
            input_dim=config.text_encoder_embed_dim,
            output_dim=config.joint_embed_dim,
            dropout=config.dropout
        )
        
        self.classifier = nn.Linear(config.joint_embed_dim, num_classes)
        
        self.attribute_selector = PSOAttributeSelector(
            num_attributes=config.joint_embed_dim,
            max_selected=20,
            num_particles=config.pso_num_particles,
            max_iterations=config.pso_max_iterations,
            inertia=config.pso_inertia,
            cognitive_coeff=config.pso_c1,
            social_coeff=config.pso_c2
        )
        
        self.pool_manager = None  # Lazily initialized

        self.hierarchical_attention = HierarchicalAttention(
            embed_dim=config.joint_embed_dim,
            num_heads=8,
            dropout=config.dropout
        )

        self.temperature = nn.Parameter(torch.ones([]) * math.log(1 / config.temperature))

        self._init_weights()
        
        if freeze_encoder:
            self._freeze_encoder()
            
        logger.info(f"EA-CLIP initialized with {self._count_parameters()} parameters")
    
    def _init_weights(self) -> None:
        """Initialize model weights using appropriate strategies."""
        for module in [self.image_projection, self.text_projection, self.classifier]:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
    
    def _freeze_encoder(self) -> None:
        for param in self.slide_encoder.parameters():
            param.requires_grad = False
        logger.info("Slide encoder frozen")
    
    def _count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def encode_image(self, patch_features: torch.Tensor, 
                     patch_coords: Optional[torch.Tensor] = None,
                     attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Encode image patches into slide-level representation.
        """
        # Apply patch-level encoding
        patch_embeddings = self.patch_encoder(patch_features)
        
        # Apply hierarchical slide encoding (TITAN-style)
        slide_embeddings = self.slide_encoder(
            patch_embeddings,
            coords=patch_coords,
            attention_mask=attention_mask
        )
        
        # Project to joint embedding space
        image_embeddings = self.image_projection(slide_embeddings)
        
        # Apply hierarchical attention for feature aggregation
        image_embeddings = self.hierarchical_attention(image_embeddings, attention_mask)
        
        # L2 normalize
        image_embeddings = F.normalize(image_embeddings, p=2, dim=-1)
        
        return image_embeddings
    
    def encode_text(self, texts: Union[str, List[str]], 
                    attributes: Optional[torch.Tensor] = None) -> torch.Tensor:

        if attributes is not None:
            # Use provided attribute features
            text_embeddings = self.text_projection(attributes)
        else:
            # Encode using CLIP text encoder
            text_embeddings = self.text_encoder(texts)
        
        # L2 normalize
        text_embeddings = F.normalize(text_embeddings, p=2, dim=-1)
        
        return text_embeddings
    
    def compute_similarity(self, image_embeddings: torch.Tensor,
                           text_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Compute similarity between image and text embeddings.
        """
        # Scale by temperature
        scaled_embeddings = image_embeddings / self.temperature.exp()
        
        # Compute cosine similarity
        similarity = torch.matmul(scaled_embeddings, text_embeddings.t())
        
        return similarity
    
    def forward(self, patch_features: torch.Tensor,
                texts: Union[str, List[str]],
                labels: Optional[torch.Tensor] = None,
                attributes: Optional[torch.Tensor] = None,
                patch_coords: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                return_embeddings: bool = False,
                use_evolution: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass of EA-CLIP model.
        
        """
        # Encode images
        image_embeddings = self.encode_image(
            patch_features, patch_coords, attention_mask
        )
        
        # Encode text/attributes
        text_embeddings = self.encode_text(texts, attributes)
        
        # Optional PSO-based attribute selection
        selection_info = None
        if use_evolution and labels is not None:
            text_embeddings, selection_info = self.evolutionary_selection(
                image_embeddings, text_embeddings, labels
            )
        
        similarity = self.compute_similarity(image_embeddings, text_embeddings)
        
        # Get classification logits
        logits = self.classifier(image_embeddings)

        loss = None
        if labels is not None:

            loss_fct = nn.CrossEntropyLoss()
            

            if selection_info is not None:

                contrastive_labels = torch.arange(
                    image_embeddings.size(0), 
                    device=image_embeddings.device
                )
            else:
                # Standard CLIP-style contrastive loss
                contrastive_labels = torch.arange(
                    image_embeddings.size(0), 
                    device=image_embeddings.device
                )
            
            contrastive_loss = loss_fct(similarity, contrastive_labels)
            
            # Classification loss
            class_loss = loss_fct(logits, labels)
            
            # Combined loss
            loss = contrastive_loss + class_loss
        
        output = {
            'logits': logits,
            'similarity': similarity,
            'loss': loss
        }
        
        if return_embeddings:
            output['image_embeddings'] = image_embeddings
            output['text_embeddings'] = text_embeddings
        
        if selection_info is not None:
            output['selection_info'] = selection_info
        
        return output
    
    def evolutionary_selection(self, image_embeddings: torch.Tensor,
                               text_embeddings: torch.Tensor,
                               labels: torch.Tensor) -> Tuple[torch.Tensor, Dict]:

        # PSO attribute selection
        selected_indices, selection_info = self.attribute_selector(
            text_embeddings,  # Attribute features [N, 768]
            image_embeddings,  # Image features [B, 768]
            labels  # Labels [B]
        )
        
        # Extract selected attribute embeddings
        selected_embeddings = text_embeddings[selected_indices]
        
        # Add selected indices to info
        selection_info['selected_indices'] = selected_indices.cpu().tolist()
        
        return selected_embeddings, selection_info
    
    def generate_interpretable_evidence(self, patch_features: torch.Tensor,
                                         texts: List[str],
                                         patch_coords: torch.Tensor,
                                         top_k: int = 10) -> Dict:
        # Encode patches and compute attention
        image_embeddings = self.encode_image(patch_features.unsqueeze(0), 
                                              patch_coords.unsqueeze(0))
        text_embeddings = self.encode_text(texts)
        
        # Compute similarity scores
        similarity = self.compute_similarity(image_embeddings, text_embeddings)
        
        # Get top-k patches by attention/importance
        patch_scores = similarity.squeeze()  # [N]
        top_patch_indices = patch_scores.topk(top_k).indices
        
        # Get corresponding text attributes
        top_attributes = [texts[i] for i in top_patch_indices]
        
        evidence = {
            'top_patch_indices': top_patch_indices.cpu().tolist(),
            'top_patch_coords': patch_coords[top_patch_indices].cpu().tolist(),
            'top_attributes': top_attributes,
            'patch_scores': patch_scores[top_patch_indices].cpu().tolist(),
            'classification_score': similarity.max().item()
        }
        
        return evidence
    
    def get_attention_weights(self, patch_features: torch.Tensor,
                               attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:

        patch_embeddings = self.patch_encoder(patch_features)
        slide_embeddings = self.slide_encoder(patch_embeddings)
        image_embeddings = self.image_projection(slide_embeddings)
        
        attention_weights = self.hierarchical_attention.get_attention(
            image_embeddings, attention_mask
        )
        
        return attention_weights
    
    def load_pretrained_weights(self, path: str, strict: bool = True) -> None:
        checkpoint = torch.load(path, map_location='cpu')
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        self.load_state_dict(state_dict, strict=strict)
        logger.info(f"Loaded pretrained weights from {path}")
