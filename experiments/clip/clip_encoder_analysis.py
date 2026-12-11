from pathlib import Path

import torch
from torchvision import datasets
from transformers import CLIPModel, CLIPProcessor
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

model_name = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(model_name)
model = CLIPModel.from_pretrained(model_name)
model.eval()

# Load MNIST image
dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=None)

image, actual_label = dataset[0]

descriptions = [
    "A handwritten digit 7",
    "A handwritten digit 1",
    "A photograph of a cat",
]

inputs = processor(text=descriptions, images=image, return_tensors="pt", padding=True)

with torch.inference_mode():

    # Run the vision encoder independently
    vision_output = model.vision_model(pixel_values=inputs["pixel_values"])

    # Run the text encoder independently
    text_output = model.text_model(
        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
    )

    # Extract hidden representations
    vision_hidden = vision_output.last_hidden_state
    
    # Separate CLS token and image patch representations
    cls_token = vision_hidden[:, 0, :]
    patch_tokens = vision_hidden[:, 1:, :]

    print("\nVISION REPRESENTATION ANALYSIS")

    print("CLS token shape:", cls_token.shape)
    print("Patch tokens shape:", patch_tokens.shape)

    print("\nAverage patch representation magnitude:")
    print(patch_tokens.norm(dim=-1).mean().item())

    print("\nCLS representation magnitude:")
    print(cls_token.norm(dim=-1).item())

    # Compare two patch representations
    patch_similarity = F.cosine_similarity(
        patch_tokens[:, 0, :],
        patch_tokens[:, 1, :],
        dim=-1
    )

    print("\nCosine similarity between first two patches:")
    print(patch_similarity.item())
    
    vision_pooled = vision_output.pooler_output

    text_hidden = text_output.last_hidden_state
    text_pooled = text_output.pooler_output

    # Project both representations into shared space
    projected_image = model.visual_projection(vision_pooled)
    projected_text = model.text_projection(text_pooled)
    # Run the complete CLIP forward pass
    full_output = model(**inputs)

    # Normalise our manually projected embeddings
    projected_image_normalised = F.normalize(projected_image, dim=1)

    projected_text_normalised = F.normalize(projected_text, dim=1)
