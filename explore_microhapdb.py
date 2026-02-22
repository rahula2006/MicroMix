"""
explore_microhapdb.py - First look at microhaplotype data
Based on MicroHapDB Python API examples 
"""

import microhapdb
import pandas as pd

# Display basic info about the database
print("="*60)
print("MICROHAPDB OVERVIEW")
print("="*60)

# The database is stored in Pandas DataFrames 
print(f"\n📊 Markers table: {microhapdb.markers.shape[0]} markers, {microhapdb.markers.shape[1]} columns")
print(f"📊 Populations table: {microhapdb.populations.shape[0]} populations")
print(f"📊 Frequencies table: {microhapdb.frequencies.shape[0]} allele frequency entries")

# Look at the first few markers
print("\n" + "="*60)
print("SAMPLE MARKERS (first 5)")
print("="*60)
print(microhapdb.markers[['Name', 'Chrom', 'Ae', 'Source']].head())

# Explore populations
print("\n" + "="*60)
print("POPULATIONS AVAILABLE")
print("="*60)
print(microhapdb.populations[['ID', 'Name', 'Source']].head(10))

# Check allele frequencies for a specific marker
print("\n" + "="*60)
print("ALLELE FREQUENCIES FOR MARKER: mh02USC-2pC")
print("="*60)

# Find the marker ID first
marker = microhapdb.Marker.from_id("mh02USC-2pC")
print(f"\nMarker: {marker}")

# Get frequencies for this marker
freqs = microhapdb.frequencies[microhapdb.frequencies.Marker == "mh02USC-2pC"]
print(f"\nAllele frequencies across {len(freqs.Population.unique())} populations")
print(freqs[['Population', 'Allele', 'Frequency']].head(10))

# Example: Query markers from a specific publication 
print("\n" + "="*60)
print("MARKERS FROM A SPECIFIC PUBLICATION")
print("="*60)

panel = microhapdb.Marker.table_from_query("Source == '10.1016/j.fsigen.2019.102213'")
print(f"Found {len(panel)} markers from this paper")
print(panel[['Name', 'Chrom', 'Ae']].head())

print("\n✅ Exploration complete! You're ready to start building MicroMix.")