
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import logging
import math

logger = logging.getLogger(__name__)


class TextEncoder(nn.Module):
    def __init__(self, embed_dim: int = 512, context_length: int = 77):
        super().__init__()
        self.embed_dim = embed_dim
        self.context_length = context_length
        
    def forward(self, texts: Union[str, List[str]]) -> torch.Tensor:
        raise NotImplementedError
        
    def tokenize(self, texts: Union[str, List[str]]) -> torch.Tensor:
        raise NotImplementedError


class CLIPTextEncoder(TextEncoder):
    def __init__(self, embed_dim: int = 512, 
                 context_length: int = 77,
                 transformer_layers: int = 12,
                 num_heads: int = 8,
                 vocab_size: int = 49408,
                 causal_attention: bool = True,
                 load_pretrained: bool = True):
        super().__init__(embed_dim, context_length)
        
        self.transformer_layers = transformer_layers
        self.num_heads = num_heads
        self.vocab_size = vocab_size
        self.causal_attention = causal_attention
        self.head_dim = embed_dim // num_heads
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.positional_embedding = nn.Parameter(
            torch.empty(context_length, embed_dim)
        )
        self.transformer = nn.ModuleList([
            TransformerLayer(
                embed_dim=embed_dim,
                num_heads=num_heads,
                head_dim=self.head_dim,
                mlp_ratio=4.0,
                causal_attention=causal_attention
            )
            for _ in range(transformer_layers)
        ])
        self.ln_final = nn.LayerNorm(embed_dim)
        self.text_projection = nn.Linear(embed_dim, embed_dim)
        self._init_weights()

        if load_pretrained:
            self._load_pretrained_weights()
            
        logger.info(f"CLIPTextEncoder initialized with {embed_dim}d embedding, "
                   f"{transformer_layers} layers, {num_heads} heads")
    
    def _init_weights(self) -> None:

        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
    
    def _load_pretrained_weights(self) -> None:
        try:
            import clip
            clip_model, _ = clip.load("ViT-B/32", device='cpu')
            
            self.token_embedding.weight.data.copy_(
                clip_model.token_embedding.weight.data
            )
            
            self.positional_embedding.data.copy_(
                clip_model.positional_embedding.data
            )
            
            for i, layer in enumerate(self.transformer):
                clip_layer = clip_model.transformer.resblocks[i]
                layer.load_from_clip(clip_layer)
                
            self.ln_final.weight.data.copy_(clip_model.ln_final.weight.data)
            self.ln_final.bias.data.copy_(clip_model.ln_final.bias.data)
            
            self.text_projection.weight.data.copy_(
                clip_model.text_projection.data
            )
            
            logger.info("Loaded pretrained CLIP ViT-B/32 weights")
            
        except ImportError:
            logger.warning("Could not load pretrained CLIP weights. "
                         "Using random initialization.")
        except Exception as e:
            logger.warning(f"Error loading pretrained weights: {e}. "
                         "Using random initialization.")
    
    def tokenize(self, texts: Union[str, List[str]]) -> torch.Tensor:

        if isinstance(texts, str):
            texts = [texts]
            
        try:
            import clip
            tokens = clip.tokenize(texts, truncate=True)
            return tokens
        except ImportError:
            return self._basic_tokenize(texts)
    
    def _basic_tokenize(self, texts: List[str]) -> torch.Tensor:
        """Basic fallback tokenization."""
        import re
        
        special_tokens = {
            '<|startoftext|>': 49406,
            '<|endoftext|>': 49407
        }
        
        def simple_tokenize(text):
            text = text.lower().strip()
            words = re.findall(r'\b\w+\b', text)
            tokens = [special_tokens['<|startoftext|>']]
            for word in words:
                token_id = (hash(word) % (self.vocab_size - 10)) + 10
                tokens.append(token_id)
            tokens.append(special_tokens['<|endoftext|>'])
            return tokens
        
        all_tokens = [simple_tokenize(text) for text in texts]
        
        batch_tokens = torch.zeros(len(texts), self.context_length, 
                                    dtype=torch.long)
        for i, tokens in enumerate(all_tokens):
            length = min(len(tokens), self.context_length)
            batch_tokens[i, :length] = torch.tensor(tokens[:length])
        
        return batch_tokens
    
    def forward(self, texts: Union[str, List[str]], 
                return_all_layers: bool = False) -> torch.Tensor:

        if isinstance(texts, str):
            texts = [texts]
            
        tokens = self.tokenize(texts)
        B, L = tokens.shape
        
        x = self.token_embedding(tokens)
        
        x = x + self.positional_embedding[:L]
        
        all_outputs = [x]
        for layer in self.transformer:
            x = layer(x)
            all_outputs.append(x)
        
        x = self.ln_final(x)
        
        eot_indices = (tokens != 0).sum(dim=1) - 1
        text_embeddings = x[torch.arange(B), eot_indices]
        
        text_embeddings = self.text_projection(text_embeddings)
        
        if return_all_layers:
            return all_outputs
        return text_embeddings
    
    def encode_attribute(self, attribute: str) -> torch.Tensor:
        embedding = self([attribute])
        return embedding.squeeze(0)


class TransformerLayer(nn.Module):
    
    def __init__(self, embed_dim: int, num_heads: int, head_dim: int,
                 mlp_ratio: float = 4.0, causal_attention: bool = True,
                 dropout: float = 0.1):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.causal_attention = causal_attention
        
        
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )
        
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.ln_2 = nn.LayerNorm(embed_dim)
        
    def forward(self, x: torch.Tensor, 
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_norm = self.ln_1(x)
        if attention_mask is not None:
            if self.causal_attention:
                L = x.size(1)
                causal_mask = torch.triu(
                    torch.ones(L, L, dtype=torch.bool, device=x.device),
                    diagonal=1
                )
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                attention_mask = attention_mask & ~causal_mask.unsqueeze(0).unsqueeze(0)
        
        attn_output, _ = self.attn(
            x_norm, x_norm, x_norm,
            attn_mask=attention_mask if self.causal_attention else None,
            need_weights=False
        )
        
        x = x + attn_output
        # MLP
        x_norm = self.ln_2(x)
        x = x + self.mlp(x_norm)
        
        return x
    
    def load_from_clip(self, clip_layer: nn.Module) -> None:

        # Copy attention weights
        self.attn.in_proj_weight.data.copy_(
            clip_layer.attn.in_proj_weight.data
        )
        self.attn.in_proj_bias.data.copy_(
            clip_layer.attn.in_proj_bias.data
        )
        self.attn.out_proj.weight.data.copy_(
            clip_layer.attn.out_proj.weight.data
        )
        self.attn.out_proj.bias.data.copy_(
            clip_layer.attn.out_proj.bias.data
        )
        
        # Copy MLP weights
        self.mlp[0].weight.data.copy_(clip_layer.mlp[0].weight.data)
        self.mlp[0].bias.data.copy_(clip_layer.mlp[0].bias.data)
        self.mlp[3].weight.data.copy_(clip_layer.mlp[3].weight.data)
        self.mlp[3].bias.data.copy_(clip_layer.mlp[3].bias.data)
        
        # Copy layer norms
        self.ln_1.weight.data.copy_(clip_layer.ln_1.weight.data)
        self.ln_1.bias.data.copy_(clip_layer.ln_1.bias.data)
        self.ln_2.weight.data.copy_(clip_layer.ln_2.weight.data)
        self.ln_2.bias.data.copy_(clip_layer.ln_2.bias.data)


class AttributeEncoder(nn.Module):

    
    def __init__(self, text_encoder: CLIPTextEncoder, 
                 num_attributes: int = 10,
                 embedding_dim: int = 768):
        super().__init__()
        
        self.text_encoder = text_encoder
        self.num_attributes = num_attributes
        self.embedding_dim = embedding_dim
        
        # Projection for attribute pooling
        self.projection = nn.Linear(
            text_encoder.embed_dim, 
            embedding_dim
        )
        
    def forward(self, attributes: List[str]) -> torch.Tensor:

        embeddings = self.text_encoder(attributes)
        
        # Project to embedding space
        embeddings = self.projection(embeddings)
        
        return embeddings
    
    def encode_with_class_labels(self, attributes: Dict[str, List[str]]) -> Dict[str, torch.Tensor]:

        encoded = {}
        for class_name, attrs in attributes.items():
            encoded[class_name] = self(attrs)
        return encoded


class PathologyPromptEncoder(nn.Module):
    
    def __init__(self, text_encoder: CLIPTextEncoder,
                 num_classes: int = 2,
                 num_prompts: int = 4,
                 embedding_dim: int = 768):
        super().__init__()
        
        self.text_encoder = text_encoder
        self.num_classes = num_classes
        self.num_prompts = num_prompts
        self.embedding_dim = embedding_dim
        
        self.prompt_embeddings = nn.Parameter(
            torch.randn(num_classes, num_prompts, embedding_dim) * 0.02
        )
        
        # Prompt projection
        self.prompt_proj = nn.Linear(embedding_dim, text_encoder.embed_dim)
        
    def generate_class_prompts(self, class_names: List[str]) -> torch.Tensor:

        prompts = []
        for i, name in enumerate(class_names):
            class_prompts = []
            
            # Create template prompts
            templates = [
                f"A pathology slide showing {name} with",
                f"Morphological features of {name}:",
                f"Diagnostic characteristics of {name}:",
                f"Histopathological evidence for {name}:"
            ]
            
            for template in templates:
                template_emb = self.text_encoder([template + " {}"])
                
                # Combine with learnable prompts
                prompt_emb = template_emb + self.prompt_embeddings[i].mean(dim=0)
                class_prompts.append(prompt_emb)
            
            prompts.append(torch.stack(class_prompts))
        
        return torch.stack(prompts)
    
    def forward(self, class_names: List[str]) -> torch.Tensor:

        return self.generate_class_prompts(class_names)
