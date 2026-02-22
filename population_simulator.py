"""
population_simulator.py - Generate synthetic individuals from real allele frequencies
Uses MicroHapDB data to create a virtual population for mixture simulations
"""

import microhapdb
import pandas as pd
import numpy as np
import random

class PopulationSimulator:
    """
    Generates synthetic individuals based on allele frequencies from MicroHapDB.
    """
    
    def __init__(self, marker_list=None, population_id='CEU'):
        """
        Initialize with a set of markers and a reference population.
        
        Args:
            marker_list: list of marker names (e.g., ['mh01USC-1pA', 'mh02USC-2pC'])
                        If None, selects markers with Ae > 2.0 for informativeness.
            population_id: population code (e.g., 'CEU', 'YRI', 'GBR')
        """
        self.population = population_id
        self.markers = self._select_markers(marker_list)
        self.allele_freqs = self._load_frequencies()
        
    def _select_markers(self, marker_list):
        """Select markers: either provided list or pick informative ones."""
        if marker_list is not None:
            # Verify all markers exist
            available = set(microhapdb.markers['Name'])
            for m in marker_list:
                if m not in available:
                    raise ValueError(f"Marker {m} not found in database")
            return marker_list
        else:
            # Choose markers with Ae > 2.0 (high diversity)
            markers_df = microhapdb.markers[microhapdb.markers['Ae'] > 2.0]
            # Take first 10 for manageable simulation (you can increase later)
            selected = markers_df['Name'].head(10).tolist()
            print(f"Auto-selected {len(selected)} informative markers:\n{selected}")
            return selected
    
    def _load_frequencies(self):
        """
        For each marker, extract allele frequencies for the chosen population.
        Returns a dict: {marker_name: {allele: frequency}}
        """
        freq_dict = {}
        for marker in self.markers:
            # Get frequencies for this marker and population
            freqs = microhapdb.frequencies[
                (microhapdb.frequencies.Marker == marker) &
                (microhapdb.frequencies.Population == self.population)
            ]
            if freqs.empty:
                # Fallback to first available population
                alt_freqs = microhapdb.frequencies[microhapdb.frequencies.Marker == marker]
                if alt_freqs.empty:
                    raise ValueError(f"No frequency data for marker {marker}")
                # Use the first population
                alt_pop = alt_freqs.iloc[0]['Population']
                freqs = microhapdb.frequencies[
                    (microhapdb.frequencies.Marker == marker) &
                    (microhapdb.frequencies.Population == alt_pop)
                ]
                print(f"Warning: Population {self.population} not found for {marker}, using {alt_pop} instead.")
            
            # Store as dictionary of allele -> frequency
            freq_dict[marker] = dict(zip(freqs['Allele'], freqs['Frequency']))
            
            # Ensure frequencies sum to 1 (they should, but rounding errors)
            total = sum(freq_dict[marker].values())
            if abs(total - 1.0) > 1e-6:
                # Normalize
                for k in freq_dict[marker]:
                    freq_dict[marker][k] /= total
                    
        return freq_dict
    
    def generate_individual(self, individual_id=None):
        """
        Generate a single individual's genotype for all markers.
        Each marker genotype is two alleles sampled independently according to frequencies.
        """
        if individual_id is None:
            individual_id = f"Ind_{random.randint(1000,9999)}"
        
        genotype = {'ID': individual_id}
        for marker, freq in self.allele_freqs.items():
            alleles = list(freq.keys())
            probs = list(freq.values())
            # Sample two alleles independently (Hardy‑Weinberg)
            a1 = random.choices(alleles, weights=probs)[0]
            a2 = random.choices(alleles, weights=probs)[0]
            genotype[marker] = f"{a1}|{a2}"  # store as genotype string
        return genotype
    
    def generate_population(self, n_individuals=100):
        """
        Generate a population of individuals.
        Returns a pandas DataFrame with columns: ID, marker1_genotype, marker2_genotype, ...
        """
        population = []
        for i in range(n_individuals):
            ind = self.generate_individual(f"Ind_{i+1:04d}")
            population.append(ind)
        return pd.DataFrame(population)


def main():
    """Test the population simulator."""
    print("="*60)
    print("POPULATION SIMULATOR TEST")
    print("="*60)
    
    # Create a simulator with default settings (CEU population, auto-selected markers)
    sim = PopulationSimulator()
    
    print(f"\nUsing population: {sim.population}")
    print(f"Number of markers: {len(sim.markers)}")
    
    # Show allele frequencies for the first marker
    first_marker = sim.markers[0]
    print(f"\nAllele frequencies for {first_marker}:")
    freqs = sim.allele_freqs[first_marker]
    for allele, freq in sorted(freqs.items(), key=lambda x: -x[1])[:5]:  # top 5
        print(f"  {allele}: {freq:.4f}")
    
    # Generate a few individuals
    print("\nSample individuals:")
    pop = sim.generate_population(n_individuals=5)
    print(pop.to_string(index=False))
    
    # Save to CSV for later use
    pop.to_csv("test_population.csv", index=False)
    print("\n✅ Test population saved to test_population.csv")


if __name__ == "__main__":
    main()