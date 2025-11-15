import os
import hpsv2
from sd_pipeline import DiffusionPipeline

# Get benchmark prompts (<style> = all, anime, concept-art, paintings, photo)
all_prompts = hpsv2.benchmark_prompts('all') 


print("Input prompts:", all_prompts)
# prompts = ['A mouse is chasing a cat'] # TODO Mouse is chasing a cat
prompt_ids = sd_pipeline.tokenizer(
    prompts,
    return_tensors="pt",
    padding="max_length",
    truncation=True,
    max_length=sd_pipeline.tokenizer.model_max_length,
).input_ids.to('cuda')

prompt_embeds = self.sd_pipeline.text_encoder(prompt_ids)[0]

# Iterate over the benchmark prompts to generate images
for style, prompts in all_prompts.items():
    for idx, prompt in enumerate(prompts):
        image = sd_pipeline(
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=sample_neg_prompt_embeds,
                num_inference_steps=50,
                guidance_scale=1,
                eta=self.config.sample_eta,
                output_type="pt",
            )
        # TextToImageModel is the model you want to evaluate
        image.save(os.path.join("<image_path>", style, f"{idx:05d}.jpg")) 
        # <image_path> is the folder path to store generated images, as the input of hpsv2.evaluate().

