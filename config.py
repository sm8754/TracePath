from dataclasses import dataclass, field
from typing import List, Dict, Optional
import json

@dataclass
class EAPathConfig:

    patch_size: int = 512
    conch_embedding_dim: int = 768
    
    slide_encoder_embed_dim: int = 768
    slide_encoder_num_layers: int = 6
    slide_encoder_num_heads: int = 12
    slide_encoder_head_dim: int = 64
    slide_encoder_hidden_dim: int = 3072
    slide_encoder_dropout: float = 0.1
    slide_encoder_max_patches: int = 10000
    
    # Text encoder
    text_encoder_embed_dim: int = 512
    text_encoder_num_layers: int = 12
    text_encoder_num_heads: int = 8
    text_encoder_context_length: int = 77
    
    # Joint embedding space
    joint_embed_dim: int = 768
    num_classes: int = 7
    # PSO settings
    pso_num_particles: int = 20
    pso_max_iterations: int = 30
    pso_inertia: float = 0.7
    pso_c1: float = 1.5
    pso_c2: float = 2.0

    feature_selection_threshold: float = 0.5
    correlation_threshold: float = 0.9
    selection_ratio: float = 0.5
    
    # Optimization
    optimizer: str = "adamw"
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    
    scheduler: str = "cosine"
    scheduler_warmup_epochs: int = 5
    scheduler_min_lr: float = 1e-6
    epochs: int = 50
    batch_size: int = 8
    eval_interval: int = 1
    save_interval: int = 10
    contrastive_loss_weight: float = 1.0
    classification_loss_weight: float = 1.0
    temperature: float = 0.07

    features_dir: str = "data/features"
    attributes_dir: str = "data/attributes"
    csv_path: str = "data/dataset.csv"
    attribute_file: str = "refined_attributes.json"

    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    num_workers: int = 4
    pin_memory: bool = True
    experiment_name: Optional[str] = None
    output_dir: str = "experiments"
    log_dir: str = "logs"
    resume_path: Optional[str] = None
    seed: int = 42

    few_shot_n_shots: List[int] = field(default_factory=lambda: [2])
    few_shot_trials: int = 5
    retrieval_top_k: List[int] = field(default_factory=lambda: [10])
    evidence_top_k: int = 10
    
    def to_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items() 
                if not k.startswith('_')}
    
    def save(self, path: str) -> None:
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'EAPathConfig':
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(**data)

PRESETS = {
    "medium": EAPathConfig(
        epochs=50,
        batch_size=8,
        pso_num_particles=20,
        pso_max_iterations=30,
        num_workers=8
    ),
}


def get_config(preset: str = "medium", **kwargs) -> EAPathConfig:

    if preset in PRESETS:
        config = PRESETS[preset]
    else:
        config = EAPathConfig()
    
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
    
    return config
