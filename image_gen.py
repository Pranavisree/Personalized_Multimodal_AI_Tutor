from diffusers import StableDiffusionPipeline
import torch


def get_image_generator():
    model_id = "runwayml/stable-diffusion-v1-5"
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32
    )
    pipe = pipe.to("cpu")
    return pipe


def generate_diagram(pipe, prompt):
    image = pipe(prompt).images[0]
    return image
