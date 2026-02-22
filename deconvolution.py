"""
deconvolution.py - Separate mixed DNA profiles using MLE and EM
"""

import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from population_simulator import PopulationSimulator  # reuse allele frequencies

class MixtureDeconvolver:
    """
    Deconvolves two‑person mixtures using allele frequencies and observed read counts.
    """
    
    def __init__(self, pop_simulator):
        """
        Args:
            pop_simulator: an instance of PopulationSimulator containing allele frequencies
                           for the relevant markers and population.
        """
        self.freqs = pop_simulator.allele_freqs  # dict: marker -> {allele: frequency}
        self.markers = list(self.freqs.keys())
        
    def _log_likelihood(self, prop, mixture_counts, marker):
        """
        Compute log‑likelihood of observed counts given contributor proportion prop.
        Assumes two contributors with genotypes unknown but frequencies known.
        This is a simplified version: we treat each allele's expected proportion as
        the average of frequencies weighted by prop. (More accurate would use
        deconvolved genotypes, but we'll start simple.)
        """
        # Expected proportion for each allele = weighted average of population frequencies
        # This is a simplification – in reality we'd need to know the actual contributor genotypes.
        # We'll improve later with EM.
        expected = {}
        total = sum(mixture_counts.values())
        if total == 0:
            return -np.inf
        
        for allele in self.freqs[marker]:
            f = self.freqs[marker][allele]
            # Under two contributors, expected proportion is same as population frequency
            # (since contributors are random individuals from the population).
            # This is a rough approximation.
            expected[allele] = f
        
        # Compute multinomial log‑likelihood
        ll = 0.0
        for allele, count in mixture_counts.items():
            if allele in expected and expected[allele] > 0:
                ll += count * np.log(expected[allele])
            else:
                # allele not in frequency table? possibly a stutter product – ignore
                pass
        return ll
    
    def estimate_proportion(self, mixture):
        """
        Estimate the mixture proportion using MLE (simplified version).
        Assumes two unknown contributors from the same population.
        Returns proportion of contributor 1.
        """
        def neg_log_lik(prop):
            prop = prop[0]
            if prop < 0 or prop > 1:
                return 1e10
            ll = 0
            for marker, counts in mixture.items():
                ll += self._log_likelihood(prop, counts, marker)
            return -ll
        
        res = minimize(neg_log_lik, x0=[0.5], bounds=[(0,1)], method='L-BFGS-B')
        return res.x[0]
    
    def em_deconvolution(self, mixture, tol=1e-4, max_iter=100):
        """
        Expectation‑Maximization algorithm to infer contributor genotypes and proportion.
        Returns (proportion, genotype1, genotype2) where each genotype is a dict marker->[allele1,allele2]
        """
        # Initialize: proportion = 0.5, genotypes = random draws from population frequencies
        prop = 0.5
        # Random initial genotypes for two contributors (as dicts marker -> [allele1, allele2])
        geno1 = {}
        geno2 = {}
        for marker in self.markers:
            # Randomly pick two alleles from frequency distribution
            alleles = list(self.freqs[marker].keys())
            probs = list(self.freqs[marker].values())
            geno1[marker] = list(np.random.choice(alleles, size=2, replace=True, p=probs))
            geno2[marker] = list(np.random.choice(alleles, size=2, replace=True, p=probs))
        
        prev_ll = -np.inf
        for iteration in range(max_iter):
            # E‑step: compute expected contribution of each allele from each contributor
            # For each marker, we have observed counts per allele.
            # We'll compute the posterior probability that each read came from contributor 1.
            # This is simplified – we'll use a soft assignment.
            expected_counts1 = {}  # marker -> {allele: expected count from contributor1}
            expected_counts2 = {}
            total_ll = 0.0
            for marker, counts in mixture.items():
                total = sum(counts.values())
                if total == 0:
                    continue
                # For each observed allele, compute likelihood under each contributor
                # and under mixture proportion.
                # Likelihood that allele came from contributor1 = prop * (if allele in geno1[marker] then 0.5 else 0)
                # similarly for contributor2.
                # But since genotypes are unknown, we'll compute using current genotype estimates.
                exp1 = {}
                exp2 = {}
                for allele, obs in counts.items():
                    # probability this allele came from contributor1
                    p1 = 0.0
                    if allele in geno1[marker]:
                        p1 += 0.5  # each allele in genotype contributes half
                    if allele in geno1[marker] and geno1[marker][0] == geno1[marker][1] and allele == geno1[marker][0]:
                        # homozygous, still 1.0 probability, but our 0.5+0.5 already accounts?
                        # Actually if homozygous, both alleles are same, so probability that a read from this contributor
                        # has this allele is 1.0. So we should adjust.
                        # Simpler: we'll treat the genotype as a multiset and compute probability directly.
                        pass
                    # We'll simplify: probability that a read from contributor1 has allele = 
                    # (number of copies of allele in geno1[marker]) / 2
                    copies_in1 = geno1[marker].count(allele)
                    copies_in2 = geno2[marker].count(allele)
                    prob_from1 = (prop * copies_in1/2) / (prop * copies_in1/2 + (1-prop) * copies_in2/2 + 1e-10)
                    # expected counts for contributor1 from this allele = obs * prob_from1
                    exp1[allele] = obs * prob_from1
                    exp2[allele] = obs * (1 - prob_from1)
                    # update total likelihood (simplified)
                    total_ll += obs * np.log(prop * copies_in1/2 + (1-prop) * copies_in2/2 + 1e-10)
                expected_counts1[marker] = exp1
                expected_counts2[marker] = exp2
            
            # M‑step: update genotypes by selecting alleles that maximize expected counts
            new_geno1 = {}
            new_geno2 = {}
            for marker in self.markers:
                # For contributor1, we have expected counts per allele
                if marker in expected_counts1:
                    # pick two alleles with highest expected counts (with replacement)
                    alleles1 = list(expected_counts1[marker].keys())
                    counts1 = list(expected_counts1[marker].values())
                    if len(alleles1) >= 2:
                        # sort by count and pick top two
                        sorted_alleles = [a for _, a in sorted(zip(counts1, alleles1), reverse=True)]
                        new_geno1[marker] = sorted_alleles[:2]
                    else:
                        # fallback to frequencies
                        new_geno1[marker] = list(np.random.choice(list(self.freqs[marker].keys()), size=2, p=list(self.freqs[marker].values())))
                else:
                    new_geno1[marker] = list(np.random.choice(list(self.freqs[marker].keys()), size=2, p=list(self.freqs[marker].values())))
                
                # Similarly for contributor2
                if marker in expected_counts2:
                    alleles2 = list(expected_counts2[marker].keys())
                    counts2 = list(expected_counts2[marker].values())
                    if len(alleles2) >= 2:
                        sorted_alleles2 = [a for _, a in sorted(zip(counts2, alleles2), reverse=True)]
                        new_geno2[marker] = sorted_alleles2[:2]
                    else:
                        new_geno2[marker] = list(np.random.choice(list(self.freqs[marker].keys()), size=2, p=list(self.freqs[marker].values())))
                else:
                    new_geno2[marker] = list(np.random.choice(list(self.freqs[marker].keys()), size=2, p=list(self.freqs[marker].values())))
            
            # Update proportion using MLE given new genotypes
            # We'll just do a grid search over proportion for simplicity
            best_prop = prop
            best_ll = -np.inf
            for test_prop in np.linspace(0.01, 0.99, 20):
                ll_test = 0
                for marker, counts in mixture.items():
                    total = sum(counts.values())
                    if total == 0:
                        continue
                    for allele, obs in counts.items():
                        copies_in1 = new_geno1[marker].count(allele)
                        copies_in2 = new_geno2[marker].count(allele)
                        p_allele = test_prop * copies_in1/2 + (1-test_prop) * copies_in2/2
                        if p_allele > 0:
                            ll_test += obs * np.log(p_allele)
                if ll_test > best_ll:
                    best_ll = ll_test
                    best_prop = test_prop
            
            geno1 = new_geno1
            geno2 = new_geno2
            prop = best_prop
            
            # Check convergence
            if abs(best_ll - prev_ll) < tol:
                break
            prev_ll = best_ll
        
        return prop, geno1, geno2
    
    def evaluate_accuracy(self, true_ind1, true_ind2, true_prop, inferred_prop, inferred_geno1, inferred_geno2, population_df):
        """
        Compare inferred genotypes with true individuals from population.
        Returns genotype match rate and proportion error.
        """
        # Get true genotypes as dict marker -> [allele1, allele2]
        true1_row = population_df[population_df['ID'] == true_ind1].iloc[0]
        true2_row = population_df[population_df['ID'] == true_ind2].iloc[0]
        true1 = {}
        true2 = {}
        for marker in self.markers:
            true1[marker] = true1_row[marker].split('|')
            true2[marker] = true2_row[marker].split('|')
        
        # Compute genotype match (order doesn't matter)
        match1 = 0
        match2 = 0
        total = len(self.markers)
        for marker in self.markers:
            if set(inferred_geno1[marker]) == set(true1[marker]):
                match1 += 1
            if set(inferred_geno2[marker]) == set(true2[marker]):
                match2 += 1
        
        # Also check swapping (could be that we inferred contributor1 as true2)
        swap_match1 = 0
        swap_match2 = 0
        for marker in self.markers:
            if set(inferred_geno1[marker]) == set(true2[marker]):
                swap_match1 += 1
            if set(inferred_geno2[marker]) == set(true1[marker]):
                swap_match2 += 1
        
        best_match = max(match1+match2, swap_match1+swap_match2) / (2*total) * 100
        
        prop_error = abs(true_prop - inferred_prop)
        
        return {
            'genotype_accuracy': best_match,
            'proportion_error': prop_error,
            'inferred_prop': inferred_prop,
            'true_prop': true_prop
        }


def main():
    print("="*60)
    print("DECONVOLUTION TEST")
    print("="*60)
    
    # Load the mixture data
    with open("test_mixtures.json", "r") as f:
        mixtures = json.load(f)
    
    # Recreate a PopulationSimulator to get allele frequencies (same as before)
    # We'll need the markers used. Let's extract from the mixture keys.
    # For simplicity, we'll create a sim with the same markers (we can reuse the same auto‑selected ones).
    # But we need to know which population was used. We'll assume CEU (as in the test).
    sim = PopulationSimulator(population_id='CEU')
    
    decon = MixtureDeconvolver(sim)
    
    # Load the original population to get true genotypes
    pop = pd.read_csv("test_population.csv")
    
    # Test on the first mixture
    m = mixtures[0]
    print(f"\nTesting mixture of {m['ind1']} ({m['ratio']:.1f}) and {m['ind2']} ({1-m['ratio']:.1f})")
    
    # Estimate proportion using simple MLE
    est_prop = decon.estimate_proportion(m['mixture'])
    print(f"Estimated proportion (MLE simple): {est_prop:.3f}")
    
    # Run EM deconvolution
    inferred_prop, geno1, geno2 = decon.em_deconvolution(m['mixture'])
    print(f"EM inferred proportion: {inferred_prop:.3f}")
    
    # Evaluate accuracy
    results = decon.evaluate_accuracy(m['ind1'], m['ind2'], m['ratio'], inferred_prop, geno1, geno2, pop)
    print(f"Genotype accuracy: {results['genotype_accuracy']:.1f}%")
    print(f"Proportion error: {results['proportion_error']:.3f}")
    
    # Test all mixtures and summarize
    print("\n" + "="*60)
    print("SUMMARY OVER ALL MIXTURES")
    print("="*60)
    accuracies = []
    prop_errors = []
    for i, m in enumerate(mixtures):
        prop, g1, g2 = decon.em_deconvolution(m['mixture'])
        res = decon.evaluate_accuracy(m['ind1'], m['ind2'], m['ratio'], prop, g1, g2, pop)
        accuracies.append(res['genotype_accuracy'])
        prop_errors.append(res['proportion_error'])
        print(f"Mixture {i+1}: accuracy {res['genotype_accuracy']:.1f}%, prop error {res['proportion_error']:.3f}")
    
    print(f"\nAverage genotype accuracy: {np.mean(accuracies):.1f}%")
    print(f"Average proportion error: {np.mean(prop_errors):.3f}")
    
    print("\n✅ Deconvolution complete!")


if __name__ == "__main__":
    main()