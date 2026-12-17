#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
RNA feature computation script for generated mRNA sequences.
Reads the CSV written by get_testdata_modelOutput_esm2.py and adds, for every CDS, the secondary 
structure and MFE (LinearFold), CAI, GC content and unpaired ratio. The output keeps the 
CDS_Sequence/CDS_Length/CDS_MFE/CDS_CAI columns read by reward_train.py.

Requirements:
    LinearFold (https://github.com/LinearFold/LinearFold) and a species codon usage table, 
    see the paths in main().

Usage: 
    nohup python get_testdata_modelOutput_RNAFeature.py &>> get_testdata_modelOutput_RNAFeature.txt &
"""

import os
import re
import math
import time
import subprocess

import pandas as pd

from utils import BiologicalMappings

# RNA Feature Calculation Utilities
def split_rna_into_codons(rna_sequence):
    """Split an RNA sequence into codons (T is accepted and read as U)"""
    rna_sequence = rna_sequence.upper().replace('T', 'U')
    
    # Check that the sequence only contains valid RNA bases
    if not all(base in 'AUGC' for base in rna_sequence):
        raise ValueError("RNA sequence contains invalid bases")
    
    return [rna_sequence[i:i+3] for i in range(0, len(rna_sequence), 3)]

def geometric_mean(numbers):
    """Geometric mean of positive numbers (evaluated in log space to avoid underflow)"""
    if not numbers:
        return None
    
    if any(x <= 0 for x in numbers):
        raise ValueError("Geometric mean requires positive numbers")
    
    return math.exp(sum(math.log(x) for x in numbers) / len(numbers))

def load_codon_cai(codon_usage_file):
    """
    Convert a codon usage table (codon, amino acid, relative frequency) into 
    codon adaptation index weights: freq(codon) / max frequency over the codons of its amino acid
    """
    codon_usage = pd.read_csv(codon_usage_file).values.tolist()
    relative_frequency = {row[0]: row[2] for row in codon_usage}
    amino_acid_to_codon = BiologicalMappings.get_amino_acid_to_codon()
    
    max_frequency = {
        amino_acid: max(relative_frequency[codon] for codon in codons)
        for amino_acid, codons in amino_acid_to_codon.items()
    }
    
    return {row[0]: row[2] / max_frequency[row[1]] for row in codon_usage}

def calculate_cai(rna_sequence, codon_cai):
    """Codon adaptation index: geometric mean of the per-codon weights"""
    return geometric_mean([codon_cai[codon] for codon in split_rna_into_codons(rna_sequence)])

def calculate_gc_content(sequence):
    """GC content of an RNA sequence"""
    sequence = sequence.upper()
    
    return (sequence.count('G') + sequence.count('C')) / len(sequence) if sequence else 0.0

def calculate_rna_unpaired(structure):
    """Fraction of unpaired bases ('.') in a dot-bracket structure"""
    return structure.count('.') / len(structure) if structure else 0.0

def fold_sequence(linearfold_bin, cds_sequence):
    """Fold a CDS sequence with LinearFold (Vienna parameters)"""
    process = subprocess.run([linearfold_bin, "-V"],
                             input=cds_sequence,
                             stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE,
                             text=True,
                             check=True)
    lastline = process.stdout.splitlines()[-1]
    
    # LinearFold prints "<structure> (<mfe>)" on the last line
    structure = lastline.split(" ")[0]
    mfe = float(re.search(r'-?\d+(\.\d+)?', lastline).group())
    
    return structure, mfe

OUTPUT_COLUMNS = [
    "Protein_ID", "Protein_Sequence", "Protein_Length",
    "CDS_Sequence", "CDS_Length", "CDS_Structure",
    "CDS_MFE", "CDS_CAI", "GC_Content", "RNA_unpaired"
]

def compute_rna_features(record, linearfold_bin, codon_cai):
    """Compute structure and sequence features for one generated CDS record"""
    protein_id, _, _, cds_sequence, cds_length = record[:5]
    
    structure, mfe = fold_sequence(linearfold_bin, cds_sequence)
    if len(structure) != cds_length:
        print(f"Warning: structure length {len(structure)} differs from CDS_Length {cds_length} for {protein_id}")
    
    return record[:5] + [
        structure, 
        mfe, 
        calculate_cai(cds_sequence, codon_cai),
        calculate_gc_content(cds_sequence), 
        calculate_rna_unpaired(structure)
    ]

# Main Feature Computation Flow
def main():
    start_time = time.time()
    
    # Path configuration
    input_file = "./example_test_generated_rna_sequences.csv"  # Output of get_testdata_modelOutput_esm2.py
    output_file = "./example_test_generated_rna_sequences_feature.csv"
    codon_usage_file = "../example_data/human_codon_usage_relative_frequency.csv"
    linearfold_bin = "./LinearFold-master/linearfold"
    
    # Check inputs and the LinearFold executable before the run
    for path in (input_file, codon_usage_file):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required file not found: {path}")
    if not os.access(linearfold_bin, os.X_OK):
        raise FileNotFoundError(f"LinearFold executable not found or not executable: {linearfold_bin}")
    
    # Load data and codon adaptation index weights
    data = pd.read_csv(input_file).values.tolist()
    codon_cai = load_codon_cai(codon_usage_file)
    
    # Compute features
    print(f"Computing RNA features for {len(data)} sequences...")
    out_data = []
    for record in data:
        try:
            out_data.append(compute_rna_features(record, linearfold_bin, codon_cai))
        except Exception as e:
            # Keep the record with empty features so the output stays aligned with the input
            print(f"Warning: feature computation failed for {record[0]} ({e})")
            out_data.append(record[:5] + [float('nan')] * 5)
    
    # Save results
    results_df = pd.DataFrame(out_data, columns=OUTPUT_COLUMNS)
    results_df.to_csv(output_file, index=False)
    print(f"Results saved to {output_file}")
    print(f"Completed in {(time.time() - start_time)/3600:.2f} hours")

if __name__ == "__main__":
    main()
