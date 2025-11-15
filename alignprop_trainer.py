import os
import textwrap
import random
from collections import defaultdict
from typing import Any, Callable, List, Optional, Tuple, Union
from warnings import warn
import time
import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from aesthetic_scorer import AestheticScorerDiff
from mllm_scorer import PixtralScore, PixtralCaptionScore
from accelerate.utils import ProjectConfiguration, set_seed
from transformers import is_wandb_available
# import hpsv2
# from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer
import torchvision
from sdxl_pipeline import DiffusionPipeline
from config.alignprop_config import AlignPropConfig
from trl.trainer import BaseTrainer
from torchvision.transforms import ToPILImage

import psutil
import gc
from datetime import datetime


if is_wandb_available():
    import wandb

logger = get_logger(__name__)

class MemoryMonitor:
    def __init__(self, log_dir="./logs/memory"):
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, f"memory_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        
    def log_memory(self, step_name: str):
        try:
            gpu_allocated = torch.cuda.memory_allocated() / 1024**2
            gpu_reserved = torch.cuda.memory_reserved() / 1024**2
            ram_used = psutil.Process().memory_info().rss / 1024**2
            
            log_msg = (f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {step_name}\n"
                      f"GPU Allocated: {gpu_allocated:.2f}MB\n"
                      f"GPU Reserved: {gpu_reserved:.2f}MB\n"
                      f"RAM Used: {ram_used:.2f}MB\n")
            
            # Log to file immediately
            with open(self.log_file, 'a') as f:
                f.write(log_msg)
            
            # Also print to console
            logger.info(log_msg)
            
            return gpu_allocated, gpu_reserved, ram_used
        except Exception as e:
            logger.error(f"Error in memory logging: {str(e)}")
            return None


def hps_loss_fn(inference_dtype=None, device=None):
    model_name = "ViT-H-14"
    model, preprocess_train, preprocess_val = create_model_and_transforms(
        model_name,
        'laion2B-s32B-b79K',
        precision=inference_dtype,
        device=device,
        jit=False,
        force_quick_gelu=False,
        force_custom_text=False,
        force_patch_dropout=False,
        force_image_size=None,
        pretrained_image=False,
        image_mean=None,
        image_std=None,
        light_augmentation=True,
        aug_cfg={},
        output_dict=True,
        with_score_predictor=False,
        with_region_predictor=False
    )    
    
    tokenizer = get_tokenizer(model_name)
    
    link = "https://huggingface.co/spaces/xswu/HPSv2/resolve/main/HPS_v2_compressed.pt"
    import os
    import requests
    from tqdm import tqdm

    # Create the directory if it doesn't exist
    os.makedirs(os.path.expanduser('~/.cache/hpsv2'), exist_ok=True)
    checkpoint_path = f"{os.path.expanduser('~')}/.cache/hpsv2/HPS_v2_compressed.pt"

    # Download the file if it doesn't exist
    if not os.path.exists(checkpoint_path):
        response = requests.get(link, stream=True)
        total_size = int(response.headers.get('content-length', 0))

        with open(checkpoint_path, 'wb') as file, tqdm(
            desc="Downloading HPS_v2_compressed.pt",
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as progress_bar:
            for data in response.iter_content(chunk_size=1024):
                size = file.write(data)
                progress_bar.update(size)
    
    
    # force download of model via score
    hpsv2.score([], "")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    tokenizer = get_tokenizer(model_name)
    model = model.to(device, dtype=inference_dtype)
    model.eval()

    target_size =  224
    normalize = torchvision.transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                                std=[0.26862954, 0.26130258, 0.27577711])
        
    def loss_fn(im_pix, prompts):    
        im_pix = ((im_pix / 2) + 0.5).clamp(0, 1) 
        x_var = torchvision.transforms.Resize(target_size)(im_pix)
        x_var = normalize(x_var).to(im_pix.dtype)        
        caption = tokenizer(prompts)
        caption = caption.to(device)
        outputs = model(x_var, caption)
        image_features, text_features = outputs["image_features"], outputs["text_features"]
        logits = image_features @ text_features.T
        scores = torch.diagonal(logits)
        loss = 1.0 - scores
        print("HPS Rewards: ", scores)
        return  loss, scores
    
    return loss_fn
    

def aesthetic_loss_fn(aesthetic_target=None,
                     grad_scale=0,
                     device=None,
                     accelerator=None,
                     torch_dtype=None):
    
    target_size = 224
    normalize = torchvision.transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                                std=[0.26862954, 0.26130258, 0.27577711])
    scorer = AestheticScorerDiff(dtype=torch_dtype).to(device, dtype=torch_dtype)
    scorer.requires_grad_(False)
    target_size = 224
    def loss_fn(im_pix_un):
        im_pix = ((im_pix_un / 2) + 0.5).clamp(0, 1) 
        im_pix = torchvision.transforms.Resize(target_size)(im_pix)
        im_pix = normalize(im_pix).to(im_pix_un.dtype)
        rewards = scorer(im_pix)
        if aesthetic_target is None: # default maximization
            loss = -1 * rewards
        else:
            # using L1 to keep on same scale
            loss = abs(rewards - aesthetic_target) # 0 < loss < 10
            
        print("Loss : ", loss*grad_scale, "Rewards: ", rewards)
        return loss * grad_scale, rewards
    return loss_fn

def multimodal_alignment_loss_fn():

    pixtral = PixtralScore(dtype=torch.float16)
    
    def loss_fn(captions, images):
        # Get logits
        predicted_logits = pixtral(captions, images)
        
        # Create target tensor of "good" tokens
        batch_size = images.shape[0]
        target_tokens = torch.full(
            (1,), # Hard coded to 1
            pixtral.good_token_id, 
            device=predicted_logits.device
        )
        
        # Compute loss
        loss_fct = torch.nn.CrossEntropyLoss()
        # import pdb
        # pdb.set_trace()
        loss = loss_fct(predicted_logits, target_tokens)
        
        # Calculate probabilities for logging
        with torch.no_grad():
            probs = torch.softmax(predicted_logits, dim=-1)
            good_probs = probs[:, pixtral.good_token_id]
            print(f'good_probs: {good_probs}')
        print(f'loss: {loss}')
        return loss, good_probs

    return loss_fn

def multimodal_alignment_loss_fn_v2():
    # TODO: Handle batching 
    pixtral = PixtralScore(dtype=torch.float16)
    
    def loss_fn(captions, images):
        # Get logits
        predicted_logits = pixtral(captions, images)
        
        # Create target tensor of "good" tokens
        batch_size = images.shape[0]
        target_tokens = torch.full(
            (1,), # Hard coded to 1
            pixtral.five_token_id, 
            device=predicted_logits.device
        )
        
        # Compute loss
        loss_fct = torch.nn.CrossEntropyLoss()
        # import pdb
        # pdb.set_trace()
        loss = loss_fct(predicted_logits, target_tokens)
        
        # Calculate probabilities for logging
        with torch.no_grad():
            probs = torch.softmax(predicted_logits, dim=-1)
            five_token_probs = probs[:, pixtral.five_token_id]
            print(f'five_token_probs: {five_token_probs}')
        print(f'loss: {loss}')
        return loss, five_token_probs

    return loss_fn


def caption_loss_fn():
    # TODO: handle batching, the rest of the model won't work for more than 1 image
    pixtral = PixtralCaptionScore(dtype=torch.float16)
    
    def loss_fn(captions, images):
        # Get logits and target tokens
        logits, target_tokens = pixtral(captions, images)
        
        # Reshape logits for cross entropy
        logits = logits.view(-1, logits.size(-1))
        target_tokens = target_tokens.view(-1)
        
        # Compute loss
        loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(logits, target_tokens)
        
        # Calculate perplexity for logging
        with torch.no_grad():
            perplexity = torch.exp(loss)
        print(f'loss: {loss}, perplexity: {perplexity}')
        return loss, perplexity

    return loss_fn

class AlignPropTrainer(BaseTrainer):
    """
    The AlignPropTrainer uses Deep Diffusion Policy Optimization to optimise diffusion models.
    Note, this trainer is heavily inspired by the work here: https://github.com/mihirp1998/AlignProp/
    As of now only Stable Diffusion based pipelines are supported

    Attributes:
        config (`AlignPropConfig`):
            Configuration object for AlignPropTrainer. Check the documentation of `PPOConfig` for more details.
        reward_function (`Callable[[torch.Tensor, Tuple[str], Tuple[Any]], torch.Tensor]`):
            Reward function to be used
        prompt_function (`Callable[[], Tuple[str, Any]]`):
            Function to generate prompts to guide model
        sd_pipeline (`DiffusionPipeline`):
            Stable Diffusion pipeline to be used for training.
        image_samples_hook (`Optional[Callable[[Any, Any, Any], Any]]`):
            Hook to be called to log images
    """

    _tag_names = ["trl", "alignprop"]

    def __init__(
        self,
        config: AlignPropConfig,
        prompt_function: Callable[[], Tuple[str, Any]],
        sd_pipeline: DiffusionPipeline,
        image_samples_hook: Optional[Callable[[Any, Any, Any], Any]] = None,
    ):
        if image_samples_hook is None:
            warn("No image_samples_hook provided; no images will be logged")

        self.prompt_fn = prompt_function
        
        self.config = config
        self.image_samples_callback = image_samples_hook

        with open('assets/multi_obj.txt', 'r') as f:
            self.all_prompts = tuple(line.strip() for line in f.readlines())
            
  

        self.eval_prompts = tuple(random.sample(list(self.all_prompts), config.train_batch_size))

        accelerator_project_config = ProjectConfiguration(**self.config.project_kwargs)

        if self.config.resume_from:
            self.config.resume_from = os.path.normpath(os.path.expanduser(self.config.resume_from))
            if "checkpoint_" not in os.path.basename(self.config.resume_from):
                # get the most recent checkpoint in this directory
                checkpoints = list(
                    filter(
                        lambda x: "checkpoint_" in x,
                        os.listdir(self.config.resume_from),
                    )
                )
                if len(checkpoints) == 0:
                    raise ValueError(f"No checkpoints found in {self.config.resume_from}")
                checkpoint_numbers = sorted([int(x.split("_")[-1]) for x in checkpoints])
                self.config.resume_from = os.path.join(
                    self.config.resume_from,
                    f"checkpoint_{checkpoint_numbers[-1]}",
                )

                accelerator_project_config.iteration = checkpoint_numbers[-1] + 1

        self.accelerator = Accelerator(
            log_with=self.config.log_with,
            mixed_precision=self.config.mixed_precision,
            project_config=accelerator_project_config,
            # we always accumulate gradients across timesteps; we want config.train.gradient_accumulation_steps to be the
            # number of *samples* we accumulate across, so we need to multiply by the number of training timesteps to get
            # the total number of optimizer steps to accumulate across.
            gradient_accumulation_steps=self.config.train_gradient_accumulation_steps,
            **self.config.accelerator_kwargs,
        )

        is_using_tensorboard = config.log_with is not None and config.log_with == "tensorboard"
        config_dict = config.to_dict()
        config_dict['checkpoints_dir'] = self.config.project_kwargs['project_dir']

        if self.accelerator.is_main_process:
            if 'wandb' not in self.config.tracker_kwargs:
                self.config.tracker_kwargs['wandb'] = {}

            if hasattr(self.config, 'wandb_run_name') and self.config.wandb_run_name is not None:
                self.config.tracker_kwargs['wandb']['name'] = self.config.wandb_run_name

            self.accelerator.init_trackers(
                self.config.tracker_project_name,
                config=dict(alignprop_trainer_config=config_dict)
                if not is_using_tensorboard
                else config.to_dict(),
                init_kwargs=self.config.tracker_kwargs,
            )

        logger.info(f"\n{config}")

        set_seed(self.config.seed, device_specific=True)

        self.sd_pipeline = sd_pipeline

        self.sd_pipeline.set_progress_bar_config(
            position=1,
            disable=not self.accelerator.is_local_main_process,
            leave=False,
            desc="Timestep",
            dynamic_ncols=True,
        )

        # For mixed precision training we cast all non-trainable weights (vae, non-lora text_encoder and non-lora unet) to half-precision
        # as these weights are only used for inference, keeping weights in full precision is not required.
        if self.accelerator.mixed_precision == "fp16":
            inference_dtype = torch.float16
        elif self.accelerator.mixed_precision == "bf16":
            inference_dtype = torch.bfloat16
        else:
            inference_dtype = torch.float32

        self.sd_pipeline.vae.to(self.accelerator.device, dtype=inference_dtype)
        self.sd_pipeline.text_encoder.to(self.accelerator.device, dtype=inference_dtype)
        self.sd_pipeline.unet.to(self.accelerator.device, dtype=inference_dtype)

        trainable_layers = self.sd_pipeline.get_trainable_layers()

        self.accelerator.register_save_state_pre_hook(self._save_model_hook)
        self.accelerator.register_load_state_pre_hook(self._load_model_hook)

        # Enable TF32 for faster training on Ampere GPUs,
        # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
        if self.config.allow_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True

        self.optimizer = self._setup_optimizer(
            trainable_layers.parameters() if not isinstance(trainable_layers, list) else trainable_layers
        )

        self.neg_prompt_embed = self.sd_pipeline.text_encoder(
            self.sd_pipeline.tokenizer(
                [""] if self.config.negative_prompts is None else self.config.negative_prompts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.sd_pipeline.tokenizer.model_max_length,
            ).input_ids.to(self.accelerator.device)
        )[0]

        # NOTE: for some reason, autocast is necessary for non-lora training but for lora training it isn't necessary and it uses
        # more memory
        self.autocast = self.sd_pipeline.autocast or self.accelerator.autocast

        if hasattr(self.sd_pipeline, "use_lora") and self.sd_pipeline.use_lora:
            unet, self.optimizer = self.accelerator.prepare(trainable_layers, self.optimizer)
            self.trainable_layers = list(filter(lambda p: p.requires_grad, unet.parameters()))
        else:
            self.trainable_layers, self.optimizer = self.accelerator.prepare(trainable_layers, self.optimizer)
        
        # self.hps_scorer = hps_loss_fn(inference_dtype, self.accelerator.device)

        if self.config.reward_fn=='hps':
            self.loss_fn = self.hps_scorer
        elif self.config.reward_fn=='aesthetic': # easthetic
            self.loss_fn = aesthetic_loss_fn(grad_scale=self.config.grad_scale,
                                        aesthetic_target=self.config.aesthetic_target,
                                        accelerator = self.accelerator,
                                        torch_dtype = inference_dtype,
                                        device = self.accelerator.device)
        elif self.config.reward_fn == 'multimodal_alignment':
            self.loss_fn = multimodal_alignment_loss_fn()
        elif self.config.reward_fn == 'caption':
            self.loss_fn = caption_loss_fn()
        elif self.config.reward_fn == 'multimodal_alignment_v2':
            self.loss_fn = multimodal_alignment_loss_fn_v2()
        if config.resume_from:
            logger.info(f"Resuming from {config.resume_from}")
            self.accelerator.load_state(config.resume_from)
            self.first_epoch = int(config.resume_from.split("_")[-1]) + 1
        else:
            self.first_epoch = 0
        
        self.eval_prompts, self.eval_prompt_metadata = zip(*[self.prompt_fn() for _ in range(config.train_batch_size)])
        self.eval_prompts = ('A mouse chasing a cat', 'Mouse chasing a cat', 'A cat chasing a mouse')
        print("Eval prompts:", self.eval_prompts)


    def step(self, epoch: int, global_step: int):
        """
        Perform a single step of training.

        Args:
            epoch (int): The current epoch.
            global_step (int): The current global step.

        Side Effects:
            - Model weights are updated
            - Logs the statistics to the accelerator trackers.
            - If `self.image_samples_callback` is not None, it will be called with the prompt_image_pairs, global_step, and the accelerator tracker.

        Returns:
            global_step (int): The updated global step.
        """
        info = defaultdict(list)
        print(f"Epoch: {epoch}, Global Step: {global_step}")

        self.sd_pipeline.unet.train()
        from tqdm import tqdm

        progress_bar = tqdm(
            range(self.config.train_gradient_accumulation_steps),
            desc=f"Epoch {epoch}",
            disable=not self.accelerator.is_local_main_process
        )

        # train_gradient_accumulation_steps
        for acc_step in progress_bar:
            with self.accelerator.accumulate(self.sd_pipeline.unet), self.autocast(), torch.enable_grad():
                prompt_image_pairs = self._generate_samples(
                    batch_size=self.config.train_batch_size,
                )

                            # Calculate HPS rewards only on the last accumulation step
                # if acc_step == self.config.train_gradient_accumulation_steps - 1:
                #     _, hps_rewards = self.hps_scorer(prompt_image_pairs["images"], prompt_image_pairs["prompts"])
                #     hps_rewards_vis = self.accelerator.gather(hps_rewards).detach().cpu().numpy()
                #     info["hps_reward_mean"].append(hps_rewards_vis.mean())
                #     info["hps_reward_std"].append(hps_rewards_vis.std())
            

                if "hps" in self.config.reward_fn:
                    loss, rewards = self.loss_fn(prompt_image_pairs["images"], prompt_image_pairs["prompts"])
                elif self.config.reward_fn == 'aesthetic':
                    loss, rewards = self.loss_fn(prompt_image_pairs["images"])
                elif self.config.reward_fn == 'multimodal_alignment':
                    loss, rewards = self.loss_fn(prompt_image_pairs["prompts"], prompt_image_pairs["images"])
                elif self.config.reward_fn == 'caption':
                    loss, rewards = self.loss_fn(prompt_image_pairs["prompts"], prompt_image_pairs["images"])
                    # _, hps_rewards = self.hps_scorer(prompt_image_pairs["images"], prompt_image_pairs["prompts"])
                elif self.config.reward_fn == 'multimodal_alignment_v2':
                    loss, rewards = self.loss_fn(prompt_image_pairs["prompts"], prompt_image_pairs["images"])
                else:
                    raise ValueError(f"Unsupported reward function: {self.config.reward_fn}")

                rewards_vis = self.accelerator.gather(rewards).detach().cpu().numpy()
                loss =  loss.mean()


                loss = loss * self.config.loss_coeff
                
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(
                        self.trainable_layers.parameters()
                        if not isinstance(self.trainable_layers, list)
                        else self.trainable_layers,
                        self.config.train_max_grad_norm,
                    )

                self.optimizer.step()
                self.optimizer.zero_grad()
            
            info["reward_mean"].append(rewards_vis.mean())
            info["reward_std"].append(rewards_vis.std())
            info["loss"].append(loss.item())

            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        
        # Checks if the accelerator has performed an optimization step behind the scenes
        if self.accelerator.sync_gradients:
            # log training-related stuff
            info = {k: torch.mean(torch.tensor(v)) for k, v in info.items()}
            info.update({"epoch": epoch})
            self.accelerator.log(info, step=global_step)
            global_step += 1
            info = defaultdict(list)
        else:
            raise ValueError(
                "Optimization step should have been performed by this point. Please check calculated gradient accumulation settings."
            )
        # Logs generated images
        if self.image_samples_callback is not None and global_step % self.config.log_image_freq == 0 and self.accelerator.is_main_process:
            print("Logging images")
            # Fix the random seed for reproducibility
            torch.manual_seed(self.config.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.config.seed)
            prompt_image_pairs_eval = self._generate_samples(
                    batch_size=self.config.train_batch_size, with_grad=False, prompts=self.eval_prompts
                )
            self.image_samples_callback(prompt_image_pairs_eval, global_step, self.accelerator.trackers[0])
            seed = random.randint(0, 100)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)            

        if epoch != 0 and epoch % self.config.save_freq == 0:
            print("Saving checkpoint")
            self.accelerator.save_state()
        print("Step Done")
        return global_step
    
    # def step(self, epoch: int, global_step: int):
    #     # """
    #     # Perform a complete epoch of training.
    #     # """
    #     info = defaultdict(list)
    #     print(f"Epoch: {epoch}, Global Step: {global_step}")
        
    #     # Calculate number of batches for the full dataset
    #     num_batches = len(self.all_prompts) // self.config.train_batch_size
    #     print(f"Processing {num_batches} batches for {len(self.all_prompts)} prompts")
        
    #     # # Shuffle prompts at the start of each epoch
    #     # random.shuffle(self.all_prompts)
        
    #     self.sd_pipeline.unet.train()
    #     from tqdm import tqdm
    #     progress_bar = tqdm(
    #         range(num_batches),
    #         desc=f"Epoch {epoch}",
    #         disable=not self.accelerator.is_local_main_process
    #     )
    #     # Iterate over all batches in the dataset
    #     for batch_idx in progress_bar:
    #         # Get current batch of prompts
            
            
    #         # for _ in range(self.config.train_gradient_accumulation_steps):
    #         start_idx = batch_idx * self.config.train_batch_size
    #         end_idx = start_idx + self.config.train_batch_size
    #         current_prompts = self.all_prompts[start_idx:end_idx]
            
    #         with self.accelerator.accumulate(self.sd_pipeline.unet), torch.enable_grad():
    #             prompt_image_pairs = self._generate_samples(
    #                 batch_size=self.config.train_batch_size,
    #                 prompts=current_prompts
    #             )
                
    #             if "hps" in self.config.reward_fn:
    #                 loss, rewards = self.loss_fn(prompt_image_pairs["images"], prompt_image_pairs["prompts"])
    #             elif self.config.reward_fn == 'aesthetic':
    #                 loss, rewards = self.loss_fn(prompt_image_pairs["images"])
    #             elif self.config.reward_fn == 'multimodal_alignment':
    #                 loss, rewards = self.loss_fn(prompt_image_pairs["prompts"], prompt_image_pairs["images"])
    #                 _, hps_rewards = self.hps_scorer(prompt_image_pairs["images"], prompt_image_pairs["prompts"])
    #             elif self.config.reward_fn == 'caption':
    #                 loss, rewards = self.loss_fn(prompt_image_pairs["prompts"], prompt_image_pairs["images"])
    #                 _, hps_rewards = self.hps_scorer(prompt_image_pairs["images"], prompt_image_pairs["prompts"])
    #             elif self.config.reward_fn == 'multimodal_alignment_v2':
    #                 loss, rewards = self.loss_fn(prompt_image_pairs["prompts"], prompt_image_pairs["images"])
    #             else:
    #                 raise ValueError(f"Unsupported reward function: {self.config.reward_fn}")

    #             rewards_vis = self.accelerator.gather(rewards).detach().cpu().numpy()
    #             hps_rewards_vis = self.accelerator.gather(hps_rewards).detach().cpu().numpy()
    #             loss = loss.mean()
    #             loss = loss * self.config.loss_coeff
                
    #             self.accelerator.backward(loss)

    #             if self.accelerator.sync_gradients:
    #                 self.accelerator.clip_grad_norm_(
    #                     self.trainable_layers.parameters()
    #                     if not isinstance(self.trainable_layers, list)
    #                     else self.trainable_layers,
    #                     self.config.train_max_grad_norm,
    #                 )

    #             self.optimizer.step()
    #             self.optimizer.zero_grad()
    #             accumulated_loss = 0
        
    #         info["reward_mean"].append(rewards_vis.mean())
    #         info["reward_std"].append(rewards_vis.std())
    #         info["loss"].append(loss.item())
    #         info["hps_reward_mean"].append(hps_rewards_vis.mean())
    #         info["hps_reward_std"].append(hps_rewards_vis.std())



                
    #         # Log after parameter updates
    #         if batch_idx % 10 == 0:
    #                 print(f"Processed batch {batch_idx}/{num_batches}")

            
    #         # Checks if the accelerator has performed an optimization step behind the scenes
    #         if self.accelerator.sync_gradients:
    #             info = {k: torch.mean(torch.tensor(v)) for k, v in info.items()}
    #             info.update({"epoch": epoch, "batch": batch_idx})
    #             self.accelerator.log(info, step=global_step)
    #             global_step += 1
    #             info = defaultdict(list)
           
                    
    #             # Logs generated images
    #             if self.image_samples_callback is not None and global_step % self.config.log_image_freq == 0 and self.accelerator.is_main_process:
    #                 print("Logging images")
    #                 torch.manual_seed(self.config.seed)
    #                 if torch.cuda.is_available():
    #                     torch.cuda.manual_seed_all(self.config.seed)
    #                 prompt_image_pairs_eval = self._generate_samples(
    #                         batch_size=self.config.train_batch_size, with_grad=False, prompts=self.eval_prompts
    #                     )
    #                 self.image_samples_callback(prompt_image_pairs_eval, global_step, self.accelerator.trackers[0])
    #                 seed = random.randint(0, 100)
    #                 torch.manual_seed(seed)
    #                 if torch.cuda.is_available():
    #                     torch.cuda.manual_seed_all(seed)            

    #     if epoch != 0 and epoch % self.config.save_freq == 0:
    #         print("Saving checkpoint")
    #         self.accelerator.save_state()
        
    #     print("Epoch Done")
    #     return global_step


    def _setup_optimizer(self, trainable_layers_parameters):
        if self.config.train_use_8bit_adam:
            import bitsandbytes

            optimizer_cls = bitsandbytes.optim.AdamW8bit
        else:
            optimizer_cls = torch.optim.AdamW

        return optimizer_cls(
            trainable_layers_parameters,
            lr=self.config.train_learning_rate,
            betas=(self.config.train_adam_beta1, self.config.train_adam_beta2),
            weight_decay=self.config.train_adam_weight_decay,
            eps=self.config.train_adam_epsilon,
        )

    def _save_model_hook(self, models, weights, output_dir):
        self.sd_pipeline.save_checkpoint(models, weights, output_dir)
        weights.pop()  # ensures that accelerate doesn't try to handle saving of the model

    def _load_model_hook(self, models, input_dir):
        self.sd_pipeline.load_checkpoint(models, input_dir)
        models.pop()  # ensures that accelerate doesn't try to handle loading of the model

    def _generate_samples(self, batch_size, with_grad=True, prompts=None):
        """
        Generate samples from the model

        Args:
            batch_size (int): Batch size to use for sampling
            with_grad (bool): Whether the generated RGBs should have gradients attached to it.

        Returns:
            prompt_image_pairs (Dict[Any])
        """
        prompt_image_pairs = {}
        if with_grad == False:
            sample_neg_prompt_embeds = self.neg_prompt_embed.repeat(3, 1, 1) # TODO: CHANGED TO 1 FROM 4 for mouse chating cat experment
        else:
            sample_neg_prompt_embeds = self.neg_prompt_embed.repeat(batch_size, 1, 1)

        if prompts is None:
            prompts, prompt_metadata = zip(*[self.prompt_fn() for _ in range(batch_size)])
            # print("Prompts:", prompts)
            # print("Prompt metadata:", prompt_metadata)
        else:
            prompt_metadata = [{} for _ in range(batch_size)]

        print("Input prompts:", prompts)
        # prompts = ['A mouse is chasing a cat'] # TODO Mouse is chasing a cat
        prompt_ids = self.sd_pipeline.tokenizer(
            prompts,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.sd_pipeline.tokenizer.model_max_length,
        ).input_ids.to(self.accelerator.device)

        prompt_embeds = self.sd_pipeline.text_encoder(prompt_ids)[0]

        if with_grad:
            sd_output = self.sd_pipeline.rgb_with_grad(
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=sample_neg_prompt_embeds,
                num_inference_steps=self.config.sample_num_steps,
                guidance_scale=self.config.sample_guidance_scale,
                eta=self.config.sample_eta,
                backprop_strategy=self.config.backprop_strategy,
                backprop_kwargs=self.config.backprop_kwargs[self.config.backprop_strategy],
                output_type="pt",
            )
        else:
            sd_output = self.sd_pipeline(
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=sample_neg_prompt_embeds,
                num_inference_steps=self.config.sample_num_steps,
                guidance_scale=self.config.sample_guidance_scale,
                eta=self.config.sample_eta,
                output_type="pt",
            )

        images = sd_output.images

        prompt_image_pairs["images"] = images
        prompt_image_pairs["prompts"] = prompts
        prompt_image_pairs["prompt_metadata"] = prompt_metadata

        return prompt_image_pairs

    def train(self, epochs: Optional[int] = None):
        """
        Train the model for a given number of epochs
        """
        global_step = 0
        if epochs is None:
            epochs = self.config.num_epochs
        for epoch in range(self.first_epoch, epochs):
            global_step = self.step(epoch, global_step)

    def _save_pretrained(self, save_directory):
        self.sd_pipeline.save_pretrained(save_directory)
        self.create_model_card()
