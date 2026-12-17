
# RNARL: reinforcement learning-driven unified generative framework for multi-objective RNA codon design


<div align="center">
  <img src="https://github.com/ShenggengLin/RNARL/raw/main/pictures/logo.png" alt="logo"/>
</div>

A PyTorch implementation of reinforcement learning-based RNA design with MoE architecture and ESM-2 integration.

<p align="center">
  <a href="https://github.com/ShenggengLin/RNARL"><img src="https://img.shields.io/badge/GitHub-Code-4A90E2?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"></a>
  <a href="https://colab.research.google.com/drive/1Z_t_Lt9CjqA0aygoNcdRzrThF1MOGBRb"><img src="https://img.shields.io/badge/Colab-Notebook-e2006a?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Colab"></a>

</p>

## Features

- 🧬 Transformer-based architecture with Mixture-of-Experts (MoE)
- 🔥 Distributed training support
- 🤖 Integrated with ESM-2 protein language model
- 📈 GRPO (Group-wise Relative Policy Optimization) algorithm
- 🚀 Multi-GPU training support



## Installation

1. Clone repository:
```bash
git clone https://github.com/ShenggengLin/RNARL.git
cd RNARL
```

2. Create conda environment:
```bash
conda env create -f environment.yml
conda activate RNARL
```

3. Download ESM-2 model (the scripts load it from the `scripts/` folder):
```bash
cd scripts
mkdir esm2_model_t33_650M_UR50D

Download the esm2_model_t33_650M model weights and corresponding tokenizer to this folder.
cd ..
```

## Project Structure
```
RNARL/
├── example_data               # The example datasets are in this folder
	├── example_train.csv
	├── example_val.csv
	├── example_test.csv
	└── human_codon_usage_relative_frequency.csv  # Codon usage table for the CAI metric
├── scripts               # The code files are in this folder
	├── actor_train.py          # Actor model training
	├── reward_train.py         # Reward model training
	├── grpo_train.py           # GRPO policy optimization
	├── transformer_encoder_MoE.py  # MoE transformer implementation
	├── utils.py                # Dataset and model utilities
	├── get_testdata_modelOutput_esm2.py          # Inference: generate mRNA sequences from proteins
	└── get_testdata_modelOutput_RNAFeature.py    # RNA features of generated sequences
├── pictures               
├── environment.yml         # Conda environment configuration
└── README.md
```



## Script Descriptions

### 1. Actor Model Training (`actor_train.py`)

**Function**:  
Trains a protein-to-mRNA translation model using:
- Transformer with Mixture-of-Experts (MoE) architecture
- ESM-2 protein language model integration
- Distributed training support

**Key Features**:
- Input: Protein sequences
- Output: mRNA sequence logits with codon constraints
- Uses length-aware sampling for sequence length balancing
- Implements MoE with orthogonal regularization

**Data Requirements**:
```csv
Protein_Sequence,CDS_Sequence,Protein_Length
MSTSK...,ATGGTG...,125
```

**Usage**

```
torchrun --nproc_per_node=2 --master_port=49514 actor_train.py
```

**Key Parameters**

```
{
    'd_model': 768,          # Transformer dimension
    'num_experts': 6,        # MoE experts count
    'top_k_experts': 2,      # Active experts per token
    'esm2_dim': 1280,        # ESM-2 feature dimension
    'batch_size': 32,        # Per-GPU batch size
    'entropy_weight': 1.0    # MoE router entropy regularization
}
```
**Output**

- Saved model: `./actor.pt`



### 2. Reward Model Training (`actor_train.py`)

**Function**:  
Trains a quality prediction model for mRNA sequences evaluating:
- Thermodynamic stability (MFE)
- Translation efficiency (CAI)


**Architecture**:
- MoE-enhanced Transformer encoder
- Multi-objective reward combination


**Data Requirements**:
```csv
CDS_Sequence,CDS_Length,CDS_MFE,CDS_CAI
ATGGTG...,300,-125.5,0.87
```

**Usage**

```
torchrun --nproc_per_node=2 --master_port=49516 reward_train.py
```

**Key Parameters**

```
{
    'mfe_weight': 2.0,       # MFE loss coefficient
    'cai_weight': 1.0,       # CAI loss coefficient
    'target_cai': 0.8,       # CAI optimization target
    'ortho_weight': 1000.0   # MoE orthogonal loss weight
}
```
**Output**

- Saved model: `./reward.pt`

### 3. GRPO Training (grpo_train.py)

** Function:**
Performs policy optimization using:

- Group-wise Relative Policy Optimization (GRPO)
- Pretrained actor and reward models
- Stabilized policy updates

**Input**: `./actor.pt` and `./reward.pt`, saved by the two previous stages

** Key Advantages:** 

- ✅ Better sample efficiency
- ✅ Improved training stability
- ✅ Adaptive entropy control

** Configuration: ** 

```
{
    'group_size': 16,        # Experience sharing group size
    'kl_coefficient': 0.01,  # KL divergence penalty
    'policy_update_interval': 50,  # Old policy sync frequency
    'min_train_protein_length': 0  # Train only on proteins longer than this (aa)
}
```

**Usage**

```
torchrun --nproc_per_node=2 --master_port=49515 grpo_train.py
```

Without `torchrun` the script runs on a single GPU: `python grpo_train.py`.

**Output**

- Saved model: `./actor_grpo_epoch{}.pt`

### 4. Inference (`get_testdata_modelOutput_esm2.py`)

**Function**:  
Generates mRNA (CDS) sequences for the proteins of a test set with a trained actor model:
- ESM-2 protein features
- Greedy (argmax) decoding over codons
- Runs on a single GPU; duplicate protein sequences are generated once

**Data Requirements**:
```csv
Protein_ID,Protein_Sequence,Protein_Length
NP_001369653.1,MAVFNQKSVSDMIKEFRKNW...,459
```

**Usage**

```
python get_testdata_modelOutput_esm2.py
```

**Key Parameters**

```
{
    'batch_size': 70,         # Inference batch size
    'max_seq_length': 1310    # Proteins longer than 1308 aa are truncated
}
```

Edit the paths at the top of `main()` to select the checkpoint (`./actor_grpo_epoch{}.pt` or `./actor.pt`), the test file and the output file.

**Output**

- CSV file: `./example_test_generated_rna_sequences.csv` with columns `Protein_ID`, `Protein_Sequence`, `Protein_Length`, `CDS_Sequence`, `CDS_Length`


### 5. RNA Feature Computation (`get_testdata_modelOutput_RNAFeature.py`)

**Function**:  
Computes the RNA features of every generated CDS sequence:
- Secondary structure and minimum free energy (MFE), predicted with LinearFold
- Codon adaptation index (CAI), from a species codon usage table
- GC content and unpaired-base ratio

**Requirements**:
- LinearFold (https://github.com/LinearFold/LinearFold) built in `scripts/`, i.e. `scripts/LinearFold-master/linearfold`
- Codon usage table `example_data/human_codon_usage_relative_frequency.csv` (columns: codon, amino acid, relative frequency)

**Usage**

```
python get_testdata_modelOutput_RNAFeature.py
```

**Output**

- CSV file: `./example_test_generated_rna_sequences_feature.csv`
- Columns: `Protein_ID`, `Protein_Sequence`, `Protein_Length`, `CDS_Sequence`, `CDS_Length`, `CDS_Structure`, `CDS_MFE`, `CDS_CAI`, `GC_Content`, `RNA_unpaired`

## Workflow Diagram

<div align="center">
  <img src="https://github.com/ShenggengLin/RNARL/raw/main/pictures/workflowDiagram.png" alt="Workflow Diagram" width="70%"/>
</div>

## Configuration

Edit the training parameters in each script's configuration (`config` dictionary or `Config` class):
- Batch size
- Learning rate
- Model dimensions
- MoE experts configuration
- Training epochs

On a single GPU, launch the training scripts with `torchrun --nproc_per_node=1` (`grpo_train.py` also runs with plain `python`).

## Dataset Preparation

1. Prepare CSV files with columns:
   - Protein_Sequence
   - CDS_Sequence
   - CDS_Length
   - CDS_MFE
   - CDS_CAI
   - Protein_Length

2. Store datasets in `example_data/` directory:
```
example_data/
├── example_train.csv
├── example_val.csv
└── example_test.csv
```

##  Hardware Recommendations 

| Component |  Recommended       |
|-----------|-------------------|
| GPUs      |  2x A100 80GB      |
| CPU       |  32 cores          |
| Memory    |  256GB DDR4        |
| Storage   |  RAID0 NVMe        |



## Web Interface

To enhance accessibility and promote the use of the RNARL framework, a user-friendly web interface was developed and hosted on [Google Colab](https://colab.research.google.com/drive/1Z_t_Lt9CjqA0aygoNcdRzrThF1MOGBRb). This interface is designed to require no environment setup or programming knowledge, enabling users to readily input protein sequences and obtain generated and optimized RNA sequences. The platform supports both the optimization of RNA sequences corresponding to a single protein and the high-throughput optimization for multiple proteins simultaneously through the upload of CSV files. Additionally, users can select different species or RNA types to perform targeted optimization based on their specific needs.

## License

License: This source code is released under the MIT License.
