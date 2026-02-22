"""
debug_em.py - Debug EM algorithm by initializing with true genotypes
"""

import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Reuse the helper from population_simulator
def parse_genotype(g):
    return g.split('|')

class DebugEM:
    """
    Simplified EM for debugging – uses known true genotypes as initialization.
    """
    
    def __init__(self, allele_freqs, markers):
        """
        allele_freqs: dict {marker: {allele: frequency}} (not strictly needed but kept for consistency)
        markers: list of marker names
        """
        self.freqs = allele_freqs
        self.markers = markers
        
    def e_step(self, counts, prop, geno1, geno2):
        """
        E-step: compute expected counts per allele per contributor.
        Returns dictionaries exp1[marker][allele], exp2 similar.
        """
        exp1 = {m: {} for m in self.markers}
        exp2 = {m: {} for m in self.markers}
        total_ll = 0.0
        
        for marker in self.markers:
            if marker not in counts:
                continue
            marker_counts = counts[marker]
            total = sum(marker_counts.values())
            if total == 0:
                continue
            
            # Precompute allele presence in genotypes
            g1 = geno1[marker]
            g2 = geno2[marker]
            # probability that a read from contributor 1 has allele a
            p1_given_a = {a: g1.count(a)/2 for a in set(g1)}
            p2_given_a = {a: g2.count(a)/2 for a in set(g2)}
            
            for allele, obs in marker_counts.items():
                # likelihood that this allele came from contributor 1
                # P(allele | contributor1) = prop * p1_given_a.get(allele,0)
                # similarly for contributor2
                p_contrib1 = prop * p1_given_a.get(allele, 0)
                p_contrib2 = (1-prop) * p2_given_a.get(allele, 0)
                p_total = p_contrib1 + p_contrib2
                if p_total == 0:
                    # This allele cannot come from either genotype – very bad
                    # We'll assign arbitrarily small probability to avoid -inf
                    p_total = 1e-12
                    p_contrib1 = 1e-12 * prop
                    p_contrib2 = 1e-12 * (1-prop)
                
                # Expected number of reads from each contributor
                exp1[marker][allele] = obs * (p_contrib1 / p_total)
                exp2[marker][allele] = obs * (p_contrib2 / p_total)
                
                # Contribution to log‑likelihood
                total_ll += obs * np.log(p_total)
        
        return exp1, exp2, total_ll
    
    def m_step(self, exp1, exp2, counts):
        """
        M-step: update genotypes and proportion.
        For genotypes: pick the two alleles with highest expected counts (with replacement).
        For proportion: maximize likelihood given new genotypes (grid search for simplicity).
        """
        # Update genotypes
        new_geno1 = {}
        new_geno2 = {}
        for marker in self.markers:
            # Combine expected counts from both contributors? No, each separately.
            # For contributor 1, we have expected counts exp1[marker]
            exp1_m = exp1.get(marker, {})
            if exp1_m:
                # sort alleles by expected count
                sorted_alleles = sorted(exp1_m.items(), key=lambda x: x[1], reverse=True)
                # pick top two (may be same if homozygous)
                if len(sorted_alleles) >= 2:
                    new_geno1[marker] = [sorted_alleles[0][0], sorted_alleles[1][0]]
                elif len(sorted_alleles) == 1:
                    # homozygous
                    new_geno1[marker] = [sorted_alleles[0][0], sorted_alleles[0][0]]
                else:
                    # no data – fallback to population frequencies (but should not happen)
                    new_geno1[marker] = list(np.random.choice(list(self.freqs[marker].keys()), size=2))
            else:
                # fallback (should not happen if marker has counts)
                new_geno1[marker] = list(np.random.choice(list(self.freqs[marker].keys()), size=2))
            
            # Same for contributor 2
            exp2_m = exp2.get(marker, {})
            if exp2_m:
                sorted_alleles2 = sorted(exp2_m.items(), key=lambda x: x[1], reverse=True)
                if len(sorted_alleles2) >= 2:
                    new_geno2[marker] = [sorted_alleles2[0][0], sorted_alleles2[1][0]]
                elif len(sorted_alleles2) == 1:
                    new_geno2[marker] = [sorted_alleles2[0][0], sorted_alleles2[0][0]]
                else:
                    new_geno2[marker] = list(np.random.choice(list(self.freqs[marker].keys()), size=2))
            else:
                new_geno2[marker] = list(np.random.choice(list(self.freqs[marker].keys()), size=2))
        
        # Update proportion via grid search (finer grid)
        best_prop = 0.5
        best_ll = -np.inf
        for prop_candidate in np.linspace(0.01, 0.99, 50):
            ll = 0.0
            for marker in self.markers:
                if marker not in counts:
                    continue
                marker_counts = counts[marker]
                total = sum(marker_counts.values())
                if total == 0:
                    continue
                g1 = new_geno1[marker]
                g2 = new_geno2[marker]
                for allele, obs in marker_counts.items():
                    p = prop_candidate * (g1.count(allele)/2) + (1-prop_candidate) * (g2.count(allele)/2)
                    if p > 0:
                        ll += obs * np.log(p)
                    else:
                        ll = -np.inf
                        break
                if ll == -np.inf:
                    break
            if ll > best_ll:
                best_ll = ll
                best_prop = prop_candidate
        
        return new_geno1, new_geno2, best_prop, best_ll
    
    def run(self, mixture_counts, true_geno1, true_geno2, true_prop, max_iter=20, tol=1e-3):
        """
        Run EM initialized with true genotypes.
        """
        geno1 = {m: true_geno1[m].copy() for m in self.markers}
        geno2 = {m: true_geno2[m].copy() for m in self.markers}
        prop = true_prop
        prev_ll = -np.inf
        
        print("\nIteration log:")
        for it in range(max_iter):
            exp1, exp2, ll = self.e_step(mixture_counts, prop, geno1, geno2)
            print(f"  Iter {it+1}: logL = {ll:.2f}")
            geno1, geno2, prop, ll_new = self.m_step(exp1, exp2, mixture_counts)
            if abs(ll_new - prev_ll) < tol:
                print(f"  Converged after {it+1} iterations.")
                break
            prev_ll = ll_new
        
        return geno1, geno2, prop

def main():
    # Load data
    pop = pd.read_csv("test_population.csv")
    with open("test_mixtures.json", "r") as f:
        mixtures = json.load(f)
    
    # We need allele frequencies for fallback (but not critical for debug)
    # For simplicity, we'll create a dummy frequency dict from population data
    markers = [col for col in pop.columns if col != 'ID']
    allele_freqs = {}
    for marker in markers:
        # gather all alleles from population
        all_alleles = []
        for g in pop[marker]:
            all_alleles.extend(g.split('|'))
        unique, counts = np.unique(all_alleles, return_counts=True)
        freq = counts / counts.sum()
        allele_freqs[marker] = dict(zip(unique, freq))
    
    debug = DebugEM(allele_freqs, markers)
    
    # For each mixture, get true genotypes from population
    for mix_idx, mix in enumerate(mixtures):
        print(f"\n{'='*60}")
        print(f"Mixture {mix_idx+1}: {mix['ind1']} & {mix['ind2']} (true ratio {mix['ratio']})")
        print(f"{'='*60}")
        
        # Get true genotypes as lists
        row1 = pop[pop['ID'] == mix['ind1']].iloc[0]
        row2 = pop[pop['ID'] == mix['ind2']].iloc[0]
        true_geno1 = {m: row1[m].split('|') for m in markers}
        true_geno2 = {m: row2[m].split('|') for m in markers}
        
        # Run EM initialized with truth
        final_geno1, final_geno2, final_prop = debug.run(
            mix['mixture'], true_geno1, true_geno2, mix['ratio']
        )
        
        # Check if genotypes changed
        changed1 = any(set(final_geno1[m]) != set(true_geno1[m]) for m in markers)
        changed2 = any(set(final_geno2[m]) != set(true_geno2[m]) for m in markers)
        
        print(f"\nFinal proportion: {final_prop:.3f} (error {abs(final_prop - mix['ratio']):.3f})")
        print(f"Genotype 1 changed: {'YES' if changed1 else 'NO'}")
        print(f"Genotype 2 changed: {'YES' if changed2 else 'NO'}")
        
        if changed1 or changed2:
            # Show which markers changed
            for m in markers:
                if set(final_geno1[m]) != set(true_geno1[m]):
                    print(f"  Marker {m}: true1={true_geno1[m]}, final1={final_geno1[m]}")
                if set(final_geno2[m]) != set(true_geno2[m]):
                    print(f"  Marker {m}: true2={true_geno2[m]}, final2={final_geno2[m]}")

if __name__ == "__main__":
    main()