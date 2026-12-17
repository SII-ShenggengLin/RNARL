#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Inference script for generating mRNA (CDS) sequences from protein sequences with a trained actor model.
Uses greedy decoding over codon logits with ESM-2 protein features, on a single GPU.
Usage: 
    python get_testdata_modelOutput_esm2.py > get_testdata_modelOutput_esm2.txt 2>&1 & disown
"""

import os
import torch
import pandas as pd
import random
import numpy as np
from torch.utils.data import DataLoader, Dataset

from utils import (
    Tokenizer,
    ActorModel_encoder_esm2
)
from transformers import AutoTokenizer, EsmModel

# Environment Configuration
def setup_env():
    """Set environment variables for reproducibility and single-GPU inference"""
    os.environ['PYTHONHASHSEED'] = str(42)
    # Inference needs a single GPU; an exported CUDA_VISIBLE_DEVICES selects it
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

def set_seed(seed=42):
    """Initialize random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# Data Processing
def read_test_data(file_path):
    """Load protein sequences from the test CSV, keeping the first occurrence of each sequence"""
    data = pd.read_csv(file_path)
    
    # Use Protein_ID if available, otherwise generate default IDs
    if 'Protein_ID' in data.columns:
        protein_ids = data['Protein_ID'].tolist()
    else:
        protein_ids = [f"protein_{i}" for i in range(len(data))]
    protein_sequences = data['Protein_Sequence'].tolist()
    
    # Deduplicate sequences while preserving order
    seen = set()
    unique_ids, unique_sequences, unique_lengths = [], [], []
    
    for pid, seq in zip(protein_ids, protein_sequences):
        if seq not in seen:
            seen.add(seq)
            unique_ids.append(pid)
            unique_sequences.append(seq)
            unique_lengths.append(len(seq))
    
    return unique_ids, unique_sequences, unique_lengths

def preprocess_data(protein_sequences, tokenizer, max_length):
    """Encode protein sequences for model input"""
    return [tokenizer.encode_pro(seq, max_length) for seq in protein_sequences]

# Dataset Classes
class InferenceDataset(Dataset):
    """Custom dataset for protein-to-mRNA inference"""
    def __init__(self, protein_ids, protein_sequences, protein_lengths, encoded_proteins):
        self.protein_ids = protein_ids
        self.protein_sequences = protein_sequences
        self.protein_lengths = protein_lengths
        self.encoded_proteins = encoded_proteins

    def __len__(self):
        return len(self.encoded_proteins)

    def __getitem__(self, idx):
        return {
            'protein_id': self.protein_ids[idx],
            'protein_sequence': self.protein_sequences[idx],
            'protein_length': self.protein_lengths[idx],
            'encoded_protein': self.encoded_proteins[idx]
        }

def collate_fn(batch, tokenizer):
    """Batch processing with dynamic padding"""
    encoded_proteins = [item['encoded_protein'] for item in batch]
    max_length = max(len(seq) for seq in encoded_proteins)
    padded_proteins = [tokenizer.pad(seq, max_length) for seq in encoded_proteins]
    
    return {
        'protein_ids': [item['protein_id'] for item in batch],
        'protein_sequences': [item['protein_sequence'] for item in batch],
        'protein_lengths': [item['protein_length'] for item in batch],
        'src': torch.tensor(padded_proteins)
    }

# Inference Components
def get_esm2_features(pro_seqs, esm2_model, esm2_tokenizer, max_seq_length, device):
    """Extract ESM-2 protein features (same procedure as actor_train.py)"""
    inputs = esm2_tokenizer(
        pro_seqs, 
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_seq_length
    ).to(device)
    return esm2_model(**inputs).last_hidden_state

def decode_rna_sequences(outputs, tokenizer, protein_lengths):
    """Decode codon logits into RNA sequences with greedy (argmax) decoding"""
    pred_tokens = outputs.argmax(dim=-1).cpu().numpy()
    
    # Position 0 is [START] and the last position of each sequence is [END]; the ones in between hold one codon each
    return [
        tokenizer.decode(pred_tokens[i][1:min(protein_length, len(pred_tokens[i]) - 2) + 1]) 
        for i, protein_length in enumerate(protein_lengths)
    ]

# Main Inference Flow
def main():
    # Environment setup
    setup_env()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    
    # Model configuration
    config = {
        'd_model': 768,
        'nhead': 8,
        'num_encoder_layers': 8,
        'dim_feedforward': 1536,
        'dropout': 0.3,
        'num_experts': 6,
        'top_k_experts': 2,
        'max_seq_length': 1310,
        'esm2_dim': 1280,
        'batch_size': 70
    }
    
    # Path configuration
    esm2_path = "./esm2_model_t33_650M_UR50D"
    model_path = "./actor_grpo_epoch12.pt"  # GRPO checkpoint saved by grpo_train.py
    test_file = "../example_data/example_test.csv"
    output_file = "./example_test_generated_rna_sequences.csv"
    
    # Initialize ESM-2 and tokenizer
    esm2_tokenizer = AutoTokenizer.from_pretrained(esm2_path, local_files_only=True)
    esm2_model = EsmModel.from_pretrained(esm2_path, local_files_only=True).to(device).eval()
    tokenizer = Tokenizer()
    
    # Load actor model
    print("Loading model...")
    model = ActorModel_encoder_esm2(
        vocab_size=len(tokenizer.tokens),
        **{k: config[k] for k in ['d_model', 'nhead', 'num_encoder_layers',
                                'dim_feedforward', 'esm2_dim', 'dropout', 
                                'num_experts', 'top_k_experts']},
        device=device
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    # Data loading
    print("Reading test data...")
    protein_ids, protein_sequences, protein_lengths = read_test_data(test_file)
    
    # Proteins longer than max_seq_length - 2 (room for [START] and [END]) are truncated
    max_protein_length = config['max_seq_length'] - 2
    num_truncated = sum(length > max_protein_length for length in protein_lengths)
    if num_truncated:
        print(f"Warning: {num_truncated} protein(s) longer than {max_protein_length} aa will be truncated")
    
    encoded_proteins = preprocess_data(protein_sequences, tokenizer, config['max_seq_length'])
    
    # Create dataset and loader
    test_dataset = InferenceDataset(protein_ids, protein_sequences, protein_lengths, encoded_proteins)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        collate_fn=lambda batch: collate_fn(batch, tokenizer),
        num_workers=4,
        pin_memory=True
    )
    
    # Generate RNA sequences
    print("Generating RNA sequences...")
    all_protein_ids, all_protein_sequences, all_protein_lengths = [], [], []
    all_rna_sequences, all_rna_lengths = [], []
    
    with torch.no_grad():
        for batch in test_loader:
            src = batch['src'].to(device)
            
            esm2_features = get_esm2_features(
                batch['protein_sequences'], esm2_model, esm2_tokenizer,
                config['max_seq_length'], device
            )
            
            # Model inference
            outputs, _, _ = model(src, esm2_features)
            
            # Decode RNA sequences
            rna_sequences = decode_rna_sequences(outputs, tokenizer, batch['protein_lengths'])
            
            # Collect results
            all_protein_ids.extend(batch['protein_ids'])
            all_protein_sequences.extend(batch['protein_sequences'])
            all_protein_lengths.extend(batch['protein_lengths'])
            all_rna_sequences.extend(rna_sequences)
            all_rna_lengths.extend(len(seq) for seq in rna_sequences)
    
    # Save results
    print("Saving results...")
    results_df = pd.DataFrame({
        "Protein_ID": all_protein_ids,
        "Protein_Sequence": all_protein_sequences,
        "Protein_Length": all_protein_lengths,
        "CDS_Sequence": all_rna_sequences,
        "CDS_Length": all_rna_lengths
    })
    results_df.to_csv(output_file, index=False)
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    main()
