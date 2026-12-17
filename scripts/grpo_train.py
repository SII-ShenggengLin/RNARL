#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Distributed GRPO Training Script with ESM-2 Integration
Usage: 
    torchrun --nproc_per_node=2 --master_port=49515 grpo_train.py > grpo_train.txt 2>&1 & disown
"""

import os
import copy
import random
import time
import logging
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import GradScaler, autocast
from transformers import AutoTokenizer, EsmModel

from utils import (
    Tokenizer,
    ActorModel_encoder_esm2,
    RewardModel_encoder,
    LengthAwareDistributedSampler_human
)

# Configuration Constants
class Config:
    """Central configuration class for training parameters and paths."""
    # Environment Settings
    RANDOM_SEED = 42
    CUDA_VISIBLE_DEVICES = "0,1"
    NCCL_SOCKET_IFNAME = 'lo'
    NCCL_DEBUG = "ERROR"

    # Model Architecture
    D_MODEL = 768
    NUM_ENCODER_LAYERS = 8
    NHEAD = 8
    DIM_FEEDFORWARD = 1536  # 768 * 2
    DROPOUT = 0.3
    NUM_EXPERTS = 6
    TOP_K_EXPERTS = 2
    ESM2_DIM = 1280

    # Training Parameters
    NUM_EPOCHS = 12
    BATCH_SIZE = 2
    BASE_LEARNING_RATE = 2.0e-5
    NUM_WORKERS = 8
    MAX_SEQ_LENGTH = 1310
    # Train only on proteins longer than this many amino acids (0 keeps all of them)
    MIN_TRAIN_PROTEIN_LENGTH = 0

    # GRPO Hyperparameters
    GROUP_SIZE = 16
    KL_COEFFICIENT = 0.01
    CLIP_EPSILON = 0.2
    POLICY_UPDATE_INTERVAL = 50

    # Path Configuration
    DATA_PATHS = {
        'train': '../example_data/example_train.csv',
        'val': '../example_data/example_val.csv',
        'test': '../example_data/example_test.csv'
    }
    MODEL_PATHS = {
        'esm2': "./esm2_model_t33_650M_UR50D",
        'actor': "./actor.pt",
        'reward': "./reward.pt",
        'output_prefix': "./actor_grpo_"
    }

# Logging Configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] [%(name)s] %(message)s'
)
logger = logging.getLogger(__name__)

def configure_environment(config):
    """Set up environment variables and random seeds."""
    os.environ['PYTHONHASHSEED'] = str(config.RANDOM_SEED)
    os.environ['CUDA_VISIBLE_DEVICES'] = config.CUDA_VISIBLE_DEVICES
    os.environ['NCCL_SOCKET_IFNAME'] = config.NCCL_SOCKET_IFNAME
    os.environ['NCCL_DEBUG'] = config.NCCL_DEBUG
    set_seed(config.RANDOM_SEED)

def set_seed(seed_value):
    """Initialize random generators for reproducibility."""
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)

def initialize_distributed():
    """Set up distributed training environment."""
    try:
        local_rank = int(os.environ['LOCAL_RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        rank = int(os.environ['RANK'])
    except KeyError:
        logger.warning("DDP environment variables not found. Using single-process mode.")
        return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    torch.distributed.init_process_group(backend='nccl', init_method='env://')
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    logger.info(f"Initialized DDP: Rank {rank}/{world_size} (Local {local_rank})")
    return rank, world_size, device

# Data Processing
def read_proteins_from_csv(file_path, tokenizer, max_length, min_length=0):
    """Load one copy of every protein longer than min_length and encode it"""
    data = pd.read_csv(file_path, usecols=['Protein_Sequence', 'Protein_Length'])
    data['Protein_Length'] = pd.to_numeric(data['Protein_Length'], errors='coerce')
    data = data.dropna(subset=['Protein_Length'])
    data['Protein_Length'] = data['Protein_Length'].astype(int)
    data = data[data['Protein_Length'] > min_length].drop_duplicates(subset=['Protein_Sequence'])
    
    protein_sequences = data['Protein_Sequence'].tolist()
    encoded_sequences = [tokenizer.encode_pro(seq, max_length) for seq in protein_sequences]
    
    return encoded_sequences, protein_sequences, data['Protein_Length'].tolist()

def load_and_preprocess_data(config):
    """Load and preprocess the protein sequences of every data split."""
    tokenizer = Tokenizer()
    datasets = {}
    
    for split, path in config.DATA_PATHS.items():
        # Only the training set is restricted to long proteins
        min_length = config.MIN_TRAIN_PROTEIN_LENGTH if split == 'train' else 0
        datasets[split] = ProteinDataset(
            *read_proteins_from_csv(path, tokenizer, config.MAX_SEQ_LENGTH, min_length)
        )
    
    if len(datasets['train']) == 0:
        raise ValueError(
            f"No protein longer than {config.MIN_TRAIN_PROTEIN_LENGTH} aa in "
            f"{config.DATA_PATHS['train']}: lower Config.MIN_TRAIN_PROTEIN_LENGTH"
        )
    
    return datasets

class ProteinDataset(Dataset):
    """Dataset for protein sequence processing."""
    def __init__(self, encoded_sequences, raw_sequences, protein_lengths):
        self.encoded_sequences = encoded_sequences
        self.raw_sequences = raw_sequences
        self.protein_lengths = protein_lengths

    def __len__(self):
        return len(self.raw_sequences)

    def __getitem__(self, idx):
        return self.encoded_sequences[idx], self.raw_sequences[idx]

def collate_protein_batch(batch, tokenizer):
    """Batch processing with dynamic padding."""
    encoded_seqs, raw_seqs = zip(*batch)
    max_len = max(len(seq) for seq in encoded_seqs)
    padded_seqs = [tokenizer.pad(seq, max_len) for seq in encoded_seqs]
    return torch.tensor(padded_seqs, dtype=torch.long), raw_seqs

def create_distributed_loaders(datasets, config, tokenizer, rank, world_size):
    """Create data loaders, sharded over the processes when several were launched."""
    train_sampler = val_sampler = test_sampler = None
    shuffle_train = True
    
    # With several processes the samplers shard the datasets
    if world_size > 1:
        shuffle_train = False
        train_sampler = LengthAwareDistributedSampler_human(
            datasets['train'], datasets['train'].protein_lengths, 1.0, world_size, rank
        )
        val_sampler = DistributedSampler(datasets['val'], num_replicas=world_size, 
                                         rank=rank, shuffle=False)
        test_sampler = DistributedSampler(datasets['test'], num_replicas=world_size, 
                                          rank=rank, shuffle=False)
    
    loader_args = {
        'batch_size': config.BATCH_SIZE,
        'collate_fn': lambda b: collate_protein_batch(b, tokenizer),
        'num_workers': config.NUM_WORKERS,
        'pin_memory': True,
        'persistent_workers': config.NUM_WORKERS > 0
    }
    
    loaders = {
        'train': DataLoader(datasets['train'], sampler=train_sampler, 
                            shuffle=shuffle_train, **loader_args),
        'val': DataLoader(datasets['val'], sampler=val_sampler, shuffle=False, **loader_args),
        'test': DataLoader(datasets['test'], sampler=test_sampler, shuffle=False, **loader_args)
    }
    
    if rank == 0:
        logger.info(
            f"Data loaders created. Proteins (train/val/test): "
            f"{len(datasets['train'])}/{len(datasets['val'])}/{len(datasets['test'])}. "
            f"Train steps per epoch: {len(loaders['train'])}"
        )
        if len(loaders['train']) == 0:
            logger.warning("No training batches: the training set is smaller than the number of processes")
    
    return loaders, train_sampler

# Sequence Generation
def compute_log_probs(sampled_outputs, actor_model=None, pro_tensors=None, 
                      esm_embeddings=None, logits=None):
    """
    Log-probability of every sampled token.
    The samples are re-scored with actor_model, one row per group member, 
    unless the logits of an earlier forward pass are given.
    """
    batch_size, group_size, seq_len = sampled_outputs.shape
    
    if logits is None:
        expanded_proteins = pro_tensors.unsqueeze(1).expand(batch_size, group_size, -1)
        expanded_embeddings = esm_embeddings.unsqueeze(1).expand(
            batch_size, group_size, *esm_embeddings.shape[1:]
        )
        logits, _, _ = actor_model(
            expanded_proteins.reshape(batch_size * group_size, -1), 
            expanded_embeddings.reshape(batch_size * group_size, *esm_embeddings.shape[1:])
        )
    else:
        logits = logits.unsqueeze(1).expand(batch_size, group_size, seq_len, logits.shape[-1])
    
    logits = logits.reshape(batch_size * group_size, seq_len, -1)
    log_probs = F.log_softmax(logits, dim=-1)
    chosen_log_probs = log_probs.gather(
        dim=2, index=sampled_outputs.reshape(-1, seq_len, 1).long()
    ).squeeze(-1)
    
    return chosen_log_probs.view(batch_size, group_size, seq_len)

def save_model(actor, output_prefix, epoch):
    """Save the actor checkpoint of the current epoch."""
    save_path = f"{output_prefix}epoch{epoch+1}.pt"
    torch.save(actor.state_dict(), save_path)
    logger.info(f"Saved model checkpoint to {save_path}")

class GRPOTrainer:
    """Main training handler for GRPO algorithm."""
    def __init__(self, config, device, rank, world_size):
        self.config = config
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.global_step = 0
        self.use_amp = device.type == 'cuda'
        
        # Initialize components
        self.tokenizer = Tokenizer()
        self.esm_tokenizer, self.esm_model = self.load_esm_model()
        self.actor, self.reward_model = self.initialize_models()
        self.optimizer = optim.AdamW(self.actor.parameters(), lr=config.BASE_LEARNING_RATE)
        self.scaler = GradScaler(enabled=self.use_amp)
    
    @property
    def actor_module(self):
        """Actor model without the DDP wrapper"""
        return self.actor.module if isinstance(self.actor, DDP) else self.actor
    
    def autocast(self):
        """Mixed precision context, disabled on CPUs"""
        return autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp)
    
    def load_esm_model(self):
        """Load and configure ESM-2 model."""
        if self.rank == 0:
            logger.info("Loading ESM-2 model...")
        tokenizer = AutoTokenizer.from_pretrained(self.config.MODEL_PATHS['esm2'])
        model = EsmModel.from_pretrained(self.config.MODEL_PATHS['esm2']).to(self.device)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        return tokenizer, model
    
    def initialize_models(self):
        """Initialize the actor from its pretrained weights, the frozen reward model, 
        and the reference and old policy copies of the actor."""
        # Actor Model: the policy, starting from the actor trained by actor_train.py
        actor = ActorModel_encoder_esm2(
            vocab_size=len(self.tokenizer.tokens),
            d_model=self.config.D_MODEL,
            nhead=self.config.NHEAD,
            num_encoder_layers=self.config.NUM_ENCODER_LAYERS,
            dim_feedforward=self.config.DIM_FEEDFORWARD,
            esm2_dim=self.config.ESM2_DIM,
            dropout=self.config.DROPOUT,
            num_experts=self.config.NUM_EXPERTS,
            top_k_experts=self.config.TOP_K_EXPERTS,
            device=self.device
        ).to(self.device)
        try:
            actor.load_state_dict(
                torch.load(self.config.MODEL_PATHS['actor'], map_location=self.device, weights_only=True)
            )
            if self.rank == 0:
                logger.info(f"Loaded actor weights from {self.config.MODEL_PATHS['actor']}")
        except FileNotFoundError:
            if self.rank == 0:
                logger.warning(f"Actor weights not found at {self.config.MODEL_PATHS['actor']}. Training from scratch.")
        
        # Reward Model: frozen, trained by reward_train.py
        reward_model = RewardModel_encoder(
            len(self.tokenizer.tokens),
            self.config.D_MODEL,
            self.config.NHEAD,
            self.config.NUM_ENCODER_LAYERS,
            self.config.DIM_FEEDFORWARD,
            self.config.DROPOUT,
            self.config.NUM_EXPERTS,
            self.config.TOP_K_EXPERTS,
            self.device
        ).to(self.device)
        try:
            reward_model.load_state_dict(
                torch.load(self.config.MODEL_PATHS['reward'], map_location=self.device, weights_only=True)
            )
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Reward model weights not found at {self.config.MODEL_PATHS['reward']}. "
                "Run reward_train.py first."
            ) from e
        reward_model.eval()
        for param in reward_model.parameters():
            param.requires_grad = False
        
        # Reference policy: fixed copy of the pretrained actor (target of the KL penalty)
        self.reference_model = copy.deepcopy(actor).eval()
        for param in self.reference_model.parameters():
            param.requires_grad = False
        
        # Old policy: copy used for sampling, synchronized with the actor periodically
        self.old_policy = copy.deepcopy(actor).eval()
        for param in self.old_policy.parameters():
            param.requires_grad = False
        
        # Wrap the actor with DDP only when several processes were launched
        if self.world_size > 1:
            actor = DDP(actor, device_ids=[self.rank], output_device=self.rank, 
                        find_unused_parameters=False)
        
        return actor, reward_model
    
    def train_epoch(self, train_loader, epoch):
        """Main training loop for one epoch."""
        self.actor.train()
        metrics = {'loss': 0.0, 'policy_loss': 0.0, 'kl_div': 0.0, 'reward': 0.0}
        num_batches = 0
        
        for batch_idx, (pro_tensors, pro_seqs) in enumerate(train_loader):
            pro_tensors = pro_tensors.to(self.device)
            if pro_tensors.size(0) == 0:
                continue
            
            # Update old policy periodically (the reference policy stays fixed)
            if self.global_step > 0 and self.global_step % self.config.POLICY_UPDATE_INTERVAL == 0:
                self.update_old_policy()
            
            # Forward pass through ESM-2
            esm_embeddings = self.get_esm_embeddings(pro_seqs)
            
            # Sampling and reward calculation
            samples, old_logits = self.sample_actions(pro_tensors, esm_embeddings)
            rewards = self.calculate_rewards(samples)
            advantages = self.compute_advantages(rewards)
            
            # Policy optimization step
            loss_components = self.policy_optimization_step(
                pro_tensors, esm_embeddings, samples, old_logits, advantages
            )
            loss_components['reward'] = rewards.mean().item()
            
            # Update metrics
            for key in metrics:
                metrics[key] += loss_components[key]
            num_batches += 1
            self.global_step += 1
            
            # Log intermediate results
            if batch_idx % 50 == 0 and self.rank == 0:
                self.log_batch_stats(epoch, batch_idx, loss_components)
        
        # Normalize metrics and return
        return {k: v/max(num_batches, 1) for k, v in metrics.items()}
    
    def update_old_policy(self):
        """Synchronize the old policy with the current actor"""
        self.old_policy.load_state_dict(self.actor_module.state_dict())
        self.old_policy.eval()
    
    def get_esm_embeddings(self, pro_seqs):
        """Extract ESM-2 protein features"""
        with torch.no_grad():
            inputs = self.esm_tokenizer(
                pro_seqs, return_tensors="pt", padding=True, truncation=True, 
                max_length=self.config.MAX_SEQ_LENGTH
            ).to(self.device)
            with self.autocast():
                return self.esm_model(**inputs).last_hidden_state.float()
    
    def sample_actions(self, pro_tensors, esm_embeddings, model=None):
        """Draw GROUP_SIZE codon sequences per protein (from the old policy by default)"""
        group_size = self.config.GROUP_SIZE
        model = self.old_policy if model is None else model
        
        with torch.no_grad(), self.autocast():
            logits, _, _ = model(pro_tensors, esm_embeddings)
            probs = F.softmax(logits, dim=-1)
            
            # One multinomial draw per group member and position
            batch_size, seq_len, vocab_size = probs.shape
            merged_probs = probs.unsqueeze(1).expand(batch_size, group_size, seq_len, vocab_size)
            flat_samples = torch.multinomial(
                merged_probs.reshape(-1, vocab_size) + 1.0e-8, num_samples=1
            ).squeeze(-1)
            
            return flat_samples.view(batch_size, group_size, seq_len), logits
    
    def calculate_rewards(self, samples):
        """Score every sampled sequence with the frozen reward model"""
        batch_size, group_size, seq_len = samples.shape
        
        self.reward_model.eval()
        with torch.no_grad(), self.autocast():
            rewards_flat, _, _ = self.reward_model(samples.reshape(-1, seq_len))
        
        return rewards_flat.view(batch_size, group_size).float()
    
    def compute_advantages(self, rewards):
        """Normalize the rewards within each group"""
        mean_reward = rewards.mean(dim=1, keepdim=True)
        std_reward = rewards.std(dim=1, keepdim=True) + 1.0e-6
        
        return ((rewards - mean_reward) / std_reward).float()
    
    def policy_optimization_step(self, pro_tensors, esm_embeddings, samples, old_logits, advantages):
        """Calculate and optimize policy loss components."""
        self.actor.train()
        self.optimizer.zero_grad(set_to_none=True)
        
        # Sampled tokens equal to the padding index are excluded from both losses
        valid_tokens_mask = (samples != self.tokenizer.padding_idx).float()
        
        with self.autocast():
            # Old policy log probabilities, from the logits cached while sampling
            with torch.no_grad():
                old_log_probs = compute_log_probs(samples, logits=old_logits.float())
            
            # Current policy log probabilities
            new_log_probs = self.calculate_log_probs(pro_tensors, esm_embeddings, samples)
            
            # Policy loss components
            policy_loss = self.calculate_policy_loss(
                new_log_probs, old_log_probs, advantages, valid_tokens_mask
            )
            
            # KL divergence penalty against the fixed reference policy
            with torch.no_grad():
                ref_log_probs = compute_log_probs(
                    samples, self.reference_model, pro_tensors, esm_embeddings
                ).float()
            kl_loss = self.calculate_kl_divergence(new_log_probs, ref_log_probs, valid_tokens_mask)
            total_loss = policy_loss + self.config.KL_COEFFICIENT * kl_loss
        
        # Backpropagation
        self.scaler.scale(total_loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        return {
            'loss': total_loss.item(),
            'policy_loss': policy_loss.item(),
            'kl_div': kl_loss.item()
        }
    
    def calculate_log_probs(self, pro_tensors, esm_embeddings, samples):
        """Log-probabilities of the samples under the current actor (gradients flow)"""
        # Through the DDP wrapper, so that the gradients are averaged over all processes
        return compute_log_probs(samples, self.actor, pro_tensors, esm_embeddings)
    
    @staticmethod
    def masked_mean(values, mask):
        """Mean over the masked positions"""
        return (values * mask).sum() / mask.sum().clamp(min=1.0)
    
    def calculate_policy_loss(self, new_log_probs, old_log_probs, advantages, valid_tokens_mask):
        """Clipped PPO surrogate loss, averaged over the sampled tokens"""
        ratio = torch.exp(new_log_probs - old_log_probs)
        advantages_expanded = advantages.unsqueeze(-1).expand_as(ratio)
        
        surr1 = ratio * advantages_expanded
        surr2 = torch.clamp(ratio, 1.0 - self.config.CLIP_EPSILON, 
                            1.0 + self.config.CLIP_EPSILON) * advantages_expanded
        
        return self.masked_mean(-torch.min(surr1, surr2), valid_tokens_mask)
    
    def calculate_kl_divergence(self, new_log_probs, ref_log_probs, valid_tokens_mask):
        """Non-negative KL estimator (r - 1 - log r) of the actor against the fixed reference policy"""
        log_ratio = new_log_probs - ref_log_probs
        ratio = torch.exp(log_ratio)
        
        return self.masked_mean(ratio - 1.0 - log_ratio, valid_tokens_mask)
    
    def log_batch_stats(self, epoch, batch_idx, metrics):
        """Log the losses of the current batch"""
        logger.info(
            f"Epoch {epoch+1}/{self.config.NUM_EPOCHS}, Batch {batch_idx+1}: "
            f"Loss: {metrics['loss']:.4f}, Policy Loss: {metrics['policy_loss']:.4f}, "
            f"KL Div: {metrics['kl_div']:.4f}, Reward: {metrics['reward']:.4f}"
        )
    
    def evaluate(self, data_loader, split_name):
        """Evaluate model performance on a given dataset split."""
        if self.rank != 0:
            return 0.0  # Only evaluate on rank 0
        
        self.actor_module.eval()
        total_reward, total_samples = 0.0, 0
        
        for pro_tensors, pro_seqs in data_loader:
            pro_tensors = pro_tensors.to(self.device)
            
            esm_embeddings = self.get_esm_embeddings(pro_seqs)
            samples, _ = self.sample_actions(pro_tensors, esm_embeddings, model=self.actor_module)
            rewards = self.calculate_rewards(samples)
            
            total_reward += rewards.mean().item() * pro_tensors.size(0)
            total_samples += pro_tensors.size(0)
        
        avg_reward = total_reward / total_samples if total_samples > 0 else 0.0
        logger.info(f"{split_name} reward: {avg_reward:.6f}")
        
        return avg_reward

def main():
    """Main execution flow for distributed GRPO training."""
    config = Config()
    configure_environment(config)
    rank, world_size, device = initialize_distributed()
    
    if rank == 0:
        logger.info(f"Global batch size: {config.BATCH_SIZE * world_size}")
        start_time = time.time()
    
    try:
        # Initialize trainer and data loaders
        trainer = GRPOTrainer(config, device, rank, world_size)
        datasets = load_and_preprocess_data(config)
        loaders, train_sampler = create_distributed_loaders(
            datasets, config, trainer.tokenizer, rank, world_size
        )
        
        # Training loop
        for epoch in range(config.NUM_EPOCHS):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)  # Update sampler
            
            train_metrics = trainer.train_epoch(loaders['train'], epoch)
            
            # Validation
            val_reward = trainer.evaluate(loaders['val'], 'validation')
            test_reward = trainer.evaluate(loaders['test'], 'test')
            
            # Logging and model saving
            if rank == 0:
                logger.info(f"Epoch {epoch+1} Summary:")
                logger.info(f"Train Loss: {train_metrics['loss']:.4f} "
                            f"(Policy: {train_metrics['policy_loss']:.4f}, "
                            f"KL: {train_metrics['kl_div']:.4f}), "
                            f"Train Reward: {train_metrics['reward']:.4f}")
                logger.info(f"Validation Reward: {val_reward:.4f}")
                logger.info(f"Test Reward: {test_reward:.4f}")
                save_model(trainer.actor_module, config.MODEL_PATHS['output_prefix'], epoch)
            
            # Keep the ranks in step before the next epoch (rank 0 evaluates and saves alone)
            if world_size > 1:
                torch.distributed.barrier()
        
        if rank == 0:
            logger.info(f"Training completed in {(time.time() - start_time)/3600:.2f} hours")
    
    except Exception:
        logger.exception("Training failed")
        raise
    
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

if __name__ == "__main__":
    main()
