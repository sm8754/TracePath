# TracePath: Traceable Transparent Pathological Evidence Generation Foundation Model for Rare Cancer Diagnosis

 ![Overview](./figs/Overview.png)

## Abstract

 Histopathological examination remains the gold standard for cancer diagnosis. Rare cancers, characterized by low prevalence and clinical heterogeneity, pose substantial challenges to diagnostic consistency and timely decision-making. Vision-Language models, which align images with category labes or retrieving generated captions, are often black-box systems that provide limited diagnostic evidence, introduce bias, and fail to uncover the causal relationships between multidimensional diagnostic cues. Here, we present TracePath, a traceable pathological evidence generation framework that integrates disease-specific morphological summary to construct a transparent evidence chain for rare cancer analysis. In multicenter cohorts encompassing 7,069 whole-slide images (WSIs) across 33 rare subtypes, TracePath demostrated trustworthy and generalizable performance, achieving 92% accuracy with an average improvement of over 12%. TracePath advances pathology diagnosis by providing transparent, evidence-level interpretability, thus facilitating clinical trust and readsiness for clinical deployment.



## Quick Start

### 1. Setup
```bash
# Clone and install
git clone https://github.com/sm8754/TracePath.git

cd TracePath-main

# Create environment
conda create -n tracepath python=3.9
conda activate tracepath

# Install dependencies
pip install -r requirements.txt

# Openslide
OpenSlide is a library to read slides. See the installation guide at https://github.com/openslide/openslide.
```

### 2. Prepare Data
```bash
data/
├── dataset.csv           
├── features/          # slide-level feature files (.pt)
└── attributes/        # attribute files or JSONs
```

> Datasets related to this paper can be available from the following sources:
- TCGA (https://portal.gdc.cancer.gov)
- TCIA (https://www.cancerimagingarchive.net/)
- EBRAINS (https://doi.org/10.25493/WQ48-ZGX).


> We adapted the Contrastive Language-Image Pretraining (CLIP) framework to construct representation architecture. The CLIP framework at [this link](https://github.com/OpenAI/CLIP).

> Following [TITAN](https://github.com/mahmoodlab/TITAN), we used [CLAM](https://github.com/mahmoodlab/CLAM) to segment tissue from WSIs. Patch features were extracted at 20× magnification using the pretrained [CONCH model](https://github.com/mahmoodlab/CONCH).

### 3. Generate Attributes
```python
from data.attribute_generator import PathologyAttributeGenerator, PathologyAttributeConfig

config = PathologyAttributeConfig()
generator = PathologyAttributeGenerator(config)

disease_names = ["IDC", "ILC", "DCIS", "Normal"]
attributes = generator.generate_initial_attributes(disease_names)
refined = generator.refine_attributes(attributes)
```

## Train and Evaluate

#### Run the following to start the train process.
```python
cd TracePath-main

python train.py --csv_path your_csv_path --attributes_path your_attributes_path --device cuda
```

#### Run the following to start the test or evaluation process.

```python
from config import EAPathConfig

config = EAPathConfig(
    slide_encoder_num_layers=6,    # Feature layers
    slide_encoder_num_heads=12,    # Attention heads
    joint_embed_dim=768,           # Embedding dim
    learning_rate=1e-4,
    epochs=50,
    batch_size=8,
    pso_num_particles=20,
    pso_max_iterations=30,
    num_classes=7,  # Breast cancer subtypes
)
```

## Performance (Part)

| Dataset              | Accuracy |
|----------------------|----------|
| Brain                | 0.830    |
| Breast               | 0.905    |
| Soft Tissue & Bone   | 0.929    |
| Uterine Sarcoma      | 0.857    |
| Kidney               | 0.975    |
| Thyroid              | 0.946    |
| Stomach              | 0.957    |
| Breast (Internal)    | 0.932    |
| Liver (Internal)     | 0.966    |

> ![Additional Results](./figs/Interpretable.png)