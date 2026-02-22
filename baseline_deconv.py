"""
baseline_deconv.py - Exhaustive search for best matching contributor pair
This script enumerates all possible pairs from the population and finds the
one that maximizes the likelihood of the observed mixture.
"""

import json
import pandas as pd
import numpy as np
from itertools import combinations

# Load data
print("Loading population and mixtures...")
pop = pd.read_csv("test_population.csv")
with open("test_mixtures.json", "r") as f:
    mixtures = json.load(f)

# Helper to parse genotype strings like 'A|B'
def parse_genotype(g):
    return g.split('|')

print(f"Loaded {len(pop)} individuals and {len(mixtures)} mixtures.\n")

# For each mixture, try all possible pairs of individuals
for mix_idx, mix in enumerate(mixtures):
    print(f"\n{'='*60}")
    print(f"Mixture {mix_idx+1}: True contributors = {mix['ind1']} & {mix['ind2']} (ratio {mix['ratio']})")
    print(f"{'='*60}")
    
    best_pair = None
    best_ratio = None
    best_ll = -np.inf
    
    # Try every unordered pair of individuals
    for ind1, ind2 in combinations(pop['ID'], 2):
        # Get their genotype rows
        row1 = pop[pop['ID'] == ind1].iloc[0]
        row2 = pop[pop['ID'] == ind2].iloc[0]
        
        # Try a grid of mixture proportions
        for test_ratio in np.linspace(0.1, 0.9, 9):
            ll = 0.0
            # For each marker, compute likelihood
            for marker, counts in mix['mixture'].items():
                # Parse alleles for both individuals at this marker
                a1 = parse_genotype(row1[marker])
                a2 = parse_genotype(row2[marker])
                total_reads = sum(counts.values())
                if total_reads == 0:
                    continue
                # For each observed allele, compute its probability under this pair and ratio
                for allele, obs in counts.items():
                    prob = 0.0
                    # Contribution from individual 1
                    if allele in a1:
                        prob += test_ratio * (a1.count(allele) / 2)
                    # Contribution from individual 2
                    if allele in a2:
                        prob += (1 - test_ratio) * (a2.count(allele) / 2)
                    if prob > 0:
                        ll += obs * np.log(prob)
                    else:
                        # If probability is zero, this pair/ratio is impossible – penalize heavily
                        ll = -np.inf
                        break
                if ll == -np.inf:
                    break
            # Update best if improved
            if ll > best_ll:
                best_ll = ll
                best_pair = (ind1, ind2)
                best_ratio = test_ratio
    
    # Compare best pair with ground truth
    true_pair = {mix['ind1'], mix['ind2']}
    best_set = set(best_pair)
    correct = (best_set == true_pair)
    
    print(f"Best pair   : {best_pair[0]} & {best_pair[1]} (ratio {best_ratio:.2f})")
    print(f"Correct?    : {'✅ YES' if correct else '❌ NO'}")
    if correct:
        ratio_error = abs(best_ratio - mix['ratio'])
        print(f"Ratio error : {ratio_error:.3f}")
    else:
        # If wrong, show what was found instead
        wrong_ind = list(best_set - true_pair)[0] if best_set - true_pair else "?"
        print(f"Wrong individual: {wrong_ind}")