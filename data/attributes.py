
import json
import os
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


PATHOLOGY_PROMPTS = {}

@dataclass
class PathologyAttributeConfig:

    # Output paths
    attributes_dir: str = "data/attributes"
    initial_attributes_file: str = "initial_attributes.json"
    refined_attributes_file: str = "refined_attributes.json"
    evolved_attributes_file: str = "evolved_attributes.json"
    
    # Generation settings
    attributes_per_class: int = 10  
    min_attributes_per_class: int = 5  
    max_attributes_per_class: int = 20 

    evolution_rounds: int = 3  
    selection_threshold: float = 0.5 
    
    # API settings
    gpt_model_vision: str = "gpt-4-vision-preview"
    gpt_model_text: str = "gpt-4o"
    max_tokens: int = 500
    temperature: float = 0.7

class PathologyAttributeGenerator:

    def __init__(self, 
                 config: Optional[PathologyAttributeConfig] = None,
                 api_key: Optional[str] = None):
        
        self.config = config or PathologyAttributeConfig()
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')

        if self.api_key:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key)
            except ImportError:
                logger.warning("OpenAI package not installed. Using placeholder attributes.")
                self.client = None
        else:
            logger.warning("No API key provided. Using placeholder attributes.")
            self.client = None

        os.makedirs(
            os.path.join(self.config.attributes_dir, self.config.initial_attributes_file).rsplit('/', 1)[0],
            exist_ok=True
        )
    
    def generate_initial_attributes(self,
                                    disease_names: List[str],
                                    patch_images: Optional[Dict[str, List[str]]] = None
                                   ) -> Dict[str, List[str]]:

        attributes = {}
        
        for disease in disease_names:
            logger.info(f"Generating initial attributes for: {disease}")
            
            if patch_images and disease in patch_images and self.client:
                attrs = self._generate_with_images(
                    disease, 
                    patch_images[disease]
                )
            else:
                attrs = self._generate_from_name(disease)
            
            attributes[disease] = attrs
            logger.info(f"  Generated {len(attrs)} attributes")
        
        output_path = os.path.join(
            self.config.attributes_dir, 
            self.config.initial_attributes_file
        )
        self._save_attributes(attributes, output_path)
        
        return attributes
    
    def _generate_with_images(self, 
                              disease: str,
                              image_paths: List[str]) -> List[str]:

        return self._generate_from_name(disease)
    
    def _generate_from_name(self, disease: str) -> List[str]:
        prompt = PATHOLOGY_PROMPTS["initial_generation"].format(
            disease_name=disease
        )
        
        if self.client:
            try:
                response = self.client.chat.completions.create(
                    model=self.config.gpt_model_text,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature
                )
                
                content = response.choices[0].message.content
                attrs = self._parse_json_response(content)
                return attrs if attrs else self._fallback_attributes(disease)
            except Exception as e:
                logger.error(f"Error generating attributes: {e}")
                return self._fallback_attributes(disease)
        else:
            return self._fallback_attributes(disease)
    
    def _parse_json_response(self, response: str) -> List[str]:
        import re
        try:
            match = re.search(r'\[.*?\]', response, re.DOTALL)
            if match:
                attrs = json.loads(match.group())
                if isinstance(attrs, list):
                    return [str(a).strip() for a in attrs if a]
            return []
        except json.JSONDecodeError:
            lines = response.strip().split('\n')
            attrs = []
            for line in lines:
                line = line.strip().strip('- ').strip('"').strip("'")
                if line and len(line) > 2:
                    attrs.append(line)
            return attrs
    
    def _fallback_attributes(self, disease: str) -> List[str]:
        common_attributes = {
            "breast_cancer": [
                "cellular pleomorphism",
                "nuclear hyperchromasia",
                "abnormal nuclear size",
                "irregular gland formation",
                "desmoplastic stromal response",
                "necrotic regions",
                "high nuclear-cytoplasmic ratio",
                "mitotic figures",
                "cribriform architecture",
                "papillary structures"
            ],
            "lung_cancer": [
                "squamous differentiation",
                "keratin pearls",
                "intercellular bridges",
                "pleomorphic cells",
                "necrotic zones",
                "vascular invasion",
                "alveolar space filling",
                "stromal invasion",
                "atypical mitoses",
                "cellular crowding"
            ],
            "colorectal_cancer": [
                "glandular architecture distortion",
                "cribriform pattern",
                "dirty necrosis",
                "back-to-back glands",
                "nuclear stratification",
                "loss of polarity",
                " desmoplastic reaction",
                "muscle invasion",
                "signet ring cells",
                "mucin production"
            ]
        }
        
        # Return matching or generic
        disease_lower = disease.lower()
        for key, attrs in common_attributes.items():
            if key in disease_lower:
                return attrs[:self.config.attributes_per_class]
        
        # Generic fallback
        return [
            "cellular atypia",
            "nuclear enlargement",
            "hyperchromasia",
            "architectural distortion",
            "increased mitotic activity",
            "pleomorphic nuclei",
            "abnormal tissue architecture",
            "cytological atypia",
            "stromal changes",
            "inflammatory infiltrate"
        ][:self.config.attributes_per_class]
    
    def refine_attributes(self,
                         raw_attributes: Dict[str, List[str]]) -> Dict[str, List[str]]:
        refined = {}
        
        for disease, attrs in raw_attributes.items():
            logger.info(f"Refining attributes for: {disease}")
            
            if self.client and len(attrs) > 0:
                # Join attributes for refinement
                descriptions = "\n".join([f"- {a}" for a in attrs])
                prompt = PATHOLOGY_PROMPTS["refinement"].format(
                    descriptions=descriptions
                )
                
                try:
                    response = self.client.chat.completions.create(
                        model=self.config.gpt_model_text,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=self.config.max_tokens,
                        temperature=0.5
                    )
                    
                    refined_attrs = self._parse_json_response(
                        response.choices[0].message.content
                    )
                    refined_attrs = refined_attrs or attrs
                except Exception as e:
                    logger.error(f"Refinement error: {e}")
                    refined_attrs = attrs
            else:
                refined_attrs = attrs
            
            # Ensure within bounds
            refined_attrs = refined_attrs[
                :self.config.max_attributes_per_class
            ]
            if len(refined_attrs) < self.config.min_attributes_per_class:
                refined_attrs = refined_attrs + self._fallback_attributes(disease)[
                    :self.config.min_attributes_per_class - len(refined_attrs)
                ]
            
            refined[disease] = refined_attrs
            logger.info(f"  Refined to {len(refined_attrs)} attributes")
        
        # Save refined attributes
        output_path = os.path.join(
            self.config.attributes_dir,
            self.config.refined_attributes_file
        )
        self._save_attributes(refined, output_path)
        
        return refined
    
    def evolve_attributes(self,
                         attributes: Dict[str, List[str]],
                         similarity_scores: Dict[str, float],
                         disease_names: List[str]) -> Dict[str, List[str]]:

        evolved = {}
        
        for disease in disease_names:
            logger.info(f"Evolving attributes for: {disease}")
            
            current_attrs = attributes.get(disease, [])
            current_score = similarity_scores.get(disease, 0.5)
            
            # Select top attributes by score
            top_attrs = current_attrs[:self.config.attributes_per_class // 2]
            
            if self.client:
                prompt = PATHOLOGY_PROMPTS["evolution"].format(
                    disease_name=disease,
                    current_attributes=top_attrs,
                    score=current_score
                )
                
                try:
                    response = self.client.chat.completions.create(
                        model=self.config.gpt_model_text,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=self.config.max_tokens,
                        temperature=0.8
                    )
                    
                    new_attrs = self._parse_json_response(
                        response.choices[0].message.content
                    )
                    
                    # Combine and deduplicate
                    combined = list(set(top_attrs + new_attrs))
                    evolved[disease] = combined[:self.config.max_attributes_per_class]
                    
                except Exception as e:
                    logger.error(f"Evolution error: {e}")
                    evolved[disease] = current_attrs
            else:
                evolved[disease] = current_attrs
            
            logger.info(f"  Evolved to {len(evolved[disease])} attributes")
        
        # Save evolved attributes
        output_path = os.path.join(
            self.config.attributes_dir,
            self.config.evolved_attributes_file
        )
        self._save_attributes(evolved, output_path)
        
        return evolved
    
    def _save_attributes(self, attributes: Dict[str, List[str]], 
                         path: str) -> None:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(attributes, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved attributes to {path}")
    
    def load_attributes(self, path: str) -> Dict[str, List[str]]:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def create_attribute_prompts(self,
                                 attributes: Dict[str, List[str]]
                                ) -> Dict[str, List[str]]:

        prompts = {}
        
        for disease, attrs in attributes.items():
            disease_prompts = []
            
            for attr in attrs:
                # Create various prompt templates
                templates = [
                    f"a histopathology image showing {attr}",
                    f"tissue with {attr}",
                    f"cells exhibiting {attr}",
                    f"pathology characterized by {attr}",
                    f"histological feature: {attr}"
                ]
                disease_prompts.extend(templates)
            
            prompts[disease] = disease_prompts
        
        return prompts


def generate_pathology_prompts(disease_name: str,
                                attributes: List[str],
                                num_prompts: int = 5) -> List[str]:

    base_templates = [
        "a histopathology slide of {disease} showing {attr}",
        "{attr} is visible in this {disease} tissue",
        "pathology image demonstrating {attr}",
        "{disease} with characteristic {attr}",
        "microscopic view of {disease} exhibiting {attr}",
        "tissue section from {disease} displaying {attr}",
        "diagnostic feature: {attr} in {disease}",
        "histological pattern of {attr} seen in {disease}"
    ]
    
    prompts = []
    for attr in attributes:
        for template in base_templates[:num_prompts]:
            prompts.append(
                template.format(disease=disease_name, attr=attr)
            )
    
    return prompts


# Example usage
if __name__ == "__main__":
    config = PathologyAttributeConfig()
    generator = PathologyAttributeGenerator(config)
    
    disease_names = [
        "Invasive Ductal Carcinoma",
        "Invasive Lobular Carcinoma",
        "Ductal Carcinoma In Situ",
        "Lobular Carcinoma In Situ",
        "Mixed Histology Carcinoma"
    ]
    
    # Generate initial attributes
    attributes = generator.generate_initial_attributes(disease_names)
    
    # Refine attributes
    refined = generator.refine_attributes(attributes)
    
    # Create CLIP prompts
    prompts = generator.create_attribute_prompts(refined)
    
    print("Generated attributes:")
    for disease, attrs in refined.items():
        print(f"\n{disease}:")
        for attr in attrs:
            print(f"  - {attr}")
