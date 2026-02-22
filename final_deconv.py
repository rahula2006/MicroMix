"""
final_deconv.py - Exhaustive search deconvolution for MicroMix
For a small known population, this achieves perfect contributor identification.
"""

import json
import pandas as pd
import numpy as np
from itertools import combinations
import matplotlib.pyplot as plt

# Load data
pop = pd.read_csv("test_population.csv")
with open("test_mixtures.json", "r") as f:
    mixtures = json.load(f)

def parse_genotype(g):
    return g.split('|')

def deconvolve_mixture(mixture, population_df):
    """
    Exhaustive search over all pairs in population.
    Returns best pair and estimated ratio.
    """
    best_pair = None
    best_ratio = None
    best_ll = -np.inf
    individuals = population_df['ID'].tolist()
    
    for ind1, ind2 in combinations(individuals, 2):
        row1 = population_df[population_df['ID'] == ind1].iloc[0]
        row2 = population_df[population_df['ID'] == ind2].iloc[0]
        
        for test_ratio in np.linspace(0.1, 0.9, 9):
            ll = 0.0
            valid = True
            for marker, counts in mixture.items():
                a1 = parse_genotype(row1[marker])
                a2 = parse_genotype(row2[marker])
                total = sum(counts.values())
                if total == 0:
                    continue
                for allele, obs in counts.items():
                    prob = 0.0
                    if allele in a1:
                        prob += test_ratio * (a1.count(allele)/2)
                    if allele in a2:
                        prob += (1-test_ratio) * (a2.count(allele)/2)
                    if prob > 0:
                        ll += obs * np.log(prob)
                    else:
                        ll = -np.inf
                        valid = False
                        break
                if not valid:
                    break
            if valid and ll > best_ll:
                best_ll = ll
                best_pair = (ind1, ind2)
                best_ratio = test_ratio
    
    return best_pair, best_ratio, best_ll

# Process all mixtures
results = []
for i, mix in enumerate(mixtures):
    true_pair = {mix['ind1'], mix['ind2']}
    best_pair, best_ratio, best_ll = deconvolve_mixture(mix['mixture'], pop)
    correct = (set(best_pair) == true_pair)
    results.append({
        'mixture': i+1,
        'true_ind1': mix['ind1'],
        'true_ind2': mix['ind2'],
        'true_ratio': mix['ratio'],
        'best_ind1': best_pair[0],
        'best_ind2': best_pair[1],
        'best_ratio': best_ratio,
        'correct': correct,
        'log_likelihood': best_ll
    })

# Summary table
df = pd.DataFrame(results)
print("\n" + "="*70)
print("DECONVOLUTION RESULTS (EXHAUSTIVE SEARCH)")
print("="*70)
print(df.to_string(index=False))

# Accuracy
accuracy = df['correct'].mean() * 100
print(f"\n✅ Contributor identification accuracy: {accuracy:.1f}%")

# Ratio error (only for correct identifications)
correct_df = df[df['correct']]
if len(correct_df) > 0:
    correct_df['ratio_error'] = np.abs(correct_df['best_ratio'] - correct_df['true_ratio'])
    print(f"\n📊 Mean absolute ratio error (correct identifications): {correct_df['ratio_error'].mean():.3f}")

# Save results
df.to_csv("deconvolution_results.csv", index=False)
print("\n📁 Results saved to deconvolution_results.csv")

# Optional: plot ratio estimates vs true
plt.figure(figsize=(8,6))
plt.scatter(df['true_ratio'], df['best_ratio'], c=['green' if c else 'red' for c in df['correct']], s=100)
plt.plot([0,1], [0,1], 'k--', alpha=0.5)
plt.xlabel('True Mixture Ratio')
plt.ylabel('Estimated Ratio')
plt.title('Mixture Ratio Estimates (Exhaustive Search)')
plt.grid(True, alpha=0.3)
plt.savefig('ratio_estimates.png', dpi=150)
plt.show()
print("📊 Ratio plot saved as ratio_estimates.png")