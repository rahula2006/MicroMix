"""
mixture_simulator.py - Create realistic two‑person DNA mixtures from population data
Simulates sequencing reads with noise, dropout, and stutter.
"""

import pandas as pd
import numpy as np
import random
from population_simulator import PopulationSimulator  # reuse your existing code

class MixtureSimulator:
    """
    Simulates a two‑person DNA mixture from genotypes.
    """
    
    def __init__(self, population_df):
        """
        Args:
            population_df: DataFrame with individuals as rows, markers as columns.
                          First column must be 'ID', each other column contains genotype strings
                          like 'A|B' where A and B are allele strings.
        """
        self.population = population_df
        self.markers = [col for col in population_df.columns if col != 'ID']
        
    def _parse_genotype(self, genotype_str):
        """Convert 'A|B' to tuple (allele1, allele2)"""
        return genotype_str.split('|')
    
    def _add_sequencing_noise(self, true_alleles, total_reads=1000, error_rate=0.01, dropout_rate=0.05):
        """
        Simulate sequencing: generate read counts for each allele with noise.
        Returns dict {allele: read_count}
        """
        # Start with true allele proportions (each allele contributes half if both present)
        if len(true_alleles) == 2:
            prop = {true_alleles[0]: 0.5, true_alleles[1]: 0.5}
        else:  # should not happen, but just in case
            prop = {true_alleles[0]: 1.0}
        
        # Add PCR stutter (small probability of shifting one repeat unit)
        # For simplicity, we'll model stutter as a small chance to produce a different allele
        # Here we just add random noise to counts.
        counts = {}
        for allele, p in prop.items():
            # Expected reads for this allele
            exp = p * total_reads
            # Poisson noise
            obs = np.random.poisson(exp)
            counts[allele] = obs
        
        # Dropout: some alleles may drop out entirely (especially at low coverage)
        for allele in list(counts.keys()):
            if random.random() < dropout_rate and counts[allele] < 50:
                del counts[allele]
        
        # Add a small chance of spurious allele (stutter product)
        if random.random() < 0.1:
            # generate a fake allele (e.g., by slightly modifying one)
            fake = list(counts.keys())[0] + "x"  # crude, but works for simulation
            counts[fake] = np.random.poisson(5)
        
        return counts
    
    def create_mixture(self, ind1_id, ind2_id, mixture_ratio=0.5, total_reads=2000, 
                       error_rate=0.01, dropout_rate=0.05):
        """
        Create a mixture of two individuals.
        
        Args:
            ind1_id, ind2_id: IDs of individuals from the population.
            mixture_ratio: proportion of DNA from ind1 (0.0 to 1.0).
            total_reads: total sequencing reads for the mixture.
            
        Returns:
            dict: {marker: {allele: read_count}} representing the observed mixture.
        """
        # Get genotypes for both individuals
        ind1 = self.population[self.population['ID'] == ind1_id].iloc[0]
        ind2 = self.population[self.population['ID'] == ind2_id].iloc[0]
        
        mixture = {}
        for marker in self.markers:
            # Parse genotypes
            a1 = self._parse_genotype(ind1[marker])
            a2 = self._parse_genotype(ind2[marker])
            
            # Combine alleles (list of all four alleles)
            all_alleles = a1 + a2
            
            # True proportion of each allele in the mixture
            # Each allele from ind1 contributes mixture_ratio/2, from ind2 (1-mixture_ratio)/2
            true_props = {}
            for allele in all_alleles:
                if allele in a1 and allele in a2:
                    # allele appears in both individuals
                    count_in_ind1 = a1.count(allele)
                    count_in_ind2 = a2.count(allele)
                    prop = (count_in_ind1/2)*mixture_ratio + (count_in_ind2/2)*(1-mixture_ratio)
                elif allele in a1:
                    prop = (1/2)*mixture_ratio
                else:
                    prop = (1/2)*(1-mixture_ratio)
                true_props[allele] = true_props.get(allele, 0) + prop
            
            # Now simulate sequencing reads for this marker
            # We need to generate reads from this multinomial distribution with noise.
            # We'll treat each allele independently using Poisson, then add noise.
            # Simpler: use total_reads per marker equally divided? In reality, coverage varies.
            reads_this_marker = total_reads // len(self.markers)  # simple equal distribution
            
            # Generate observed counts
            obs_counts = {}
            for allele, p in true_props.items():
                exp = p * reads_this_marker
                if exp > 0:
                    obs = np.random.poisson(exp)
                    if obs > 0:
                        obs_counts[allele] = obs
            
            # Apply dropout and stutter (simplified)
            final_counts = {}
            for allele, count in obs_counts.items():
                # dropout if low count and random chance
                if count < 10 and random.random() < dropout_rate:
                    continue
                final_counts[allele] = count
            
            mixture[marker] = final_counts
        
        return mixture
    
    def create_multiple_mixtures(self, n_mixtures=10, ratios=[0.3,0.5,0.7], 
                                  total_reads=2000, error_rate=0.01, dropout_rate=0.05):
        """
        Generate a set of mixtures for testing.
        Returns a list of dicts each containing mixture data and ground truth.
        """
        individuals = self.population['ID'].tolist()
        mixtures = []
        for _ in range(n_mixtures):
            # pick two distinct individuals
            ind1, ind2 = random.sample(individuals, 2)
            ratio = random.choice(ratios)
            mixture = self.create_mixture(ind1, ind2, ratio, total_reads, error_rate, dropout_rate)
            mixtures.append({
                'ind1': ind1,
                'ind2': ind2,
                'ratio': ratio,
                'mixture': mixture
            })
        return mixtures


def main():
    """Test the mixture simulator using the population we generated earlier."""
    print("="*60)
    print("MIXTURE SIMULATOR TEST")
    print("="*60)
    
    # Load the population we created with population_simulator.py
    pop = pd.read_csv("test_population.csv")
    print(f"Loaded population with {len(pop)} individuals and {len(pop.columns)-1} markers.")
    
    sim = MixtureSimulator(pop)
    
    # Create a single mixture
    ind1 = pop.iloc[0]['ID']
    ind2 = pop.iloc[1]['ID']
    print(f"\nCreating mixture of {ind1} (70%) and {ind2} (30%)...")
    mixture = sim.create_mixture(ind1, ind2, mixture_ratio=0.7, total_reads=5000)
    
    # Show results for first 3 markers
    print("\nObserved allele counts (first 3 markers):")
    for i, marker in enumerate(list(mixture.keys())[:3]):
        print(f"\n{marker}:")
        for allele, count in mixture[marker].items():
            print(f"  {allele}: {count} reads")
    
    # Generate multiple mixtures and save for later
    mixtures = sim.create_multiple_mixtures(n_mixtures=5)
    
    # Save mixture data to a file for later deconvolution
    import json
    with open("test_mixtures.json", "w") as f:
        # Convert numpy ints to regular ints for JSON
        def convert(o):
            if isinstance(o, np.integer): return int(o)
            raise TypeError
        json.dump(mixtures, f, default=convert, indent=2)
    
    print("\n✅ Test mixtures saved to test_mixtures.json")
    print("\nNow you have simulated mixtures ready for deconvolution!")


if __name__ == "__main__":
    main()