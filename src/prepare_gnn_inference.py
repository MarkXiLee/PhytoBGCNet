import os

# Fix potentially invalid OMP_NUM_THREADS environment variable
if "OMP_NUM_THREADS" in os.environ:
    try:
        int(os.environ["OMP_NUM_THREADS"])
    except ValueError:
        os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import pandas as pd
import re

def parse_args():
    parser = argparse.ArgumentParser(description="Prepare dataset for GNN inference by merging ESM-2 predictions with GFF3 coordinates")
    parser.add_argument("--esm2_csv", type=str, required=True, help="Input CSV from ESM-2 inference (e.g., proteome_predictions.csv)")
    parser.add_argument("--gff3_file", type=str, required=True, help="Input GFF3 file containing gene coordinates")
    parser.add_argument("--output_csv", type=str, default="gnn_inference_ready.csv", help="Output merged CSV ready for GNN inference")
    parser.add_argument("--id_attribute", type=str, default="ID", help="The attribute in GFF3 column 9 to match with ProteinID (e.g., ID, Name, locus_tag)")
    return parser.parse_args()

def extract_attribute(attr_string, key):
    """Extract a specific key's value from the GFF3 attribute column (column 9)."""
    # GFF3 format is usually key=value;key=value or key "value";
    # E.g., ID=gene1;Name=gene1 OR ID "gene1";
    match = re.search(rf'{key}[= ]"?([^;"]+)"?', attr_string)
    if match:
        return match.group(1)
    return None

def parse_gff3(gff_path, id_attribute):
    print(f"Parsing GFF file: {gff_path}...")
    records = []
    with open(gff_path, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) < 9:
                continue
                
            contig_id = parts[0]
            feature_type = parts[2]
            start = int(parts[3])
            end = int(parts[4])
            strand = parts[6]
            attributes = parts[8]
            
            # We typically look for CDS, mRNA, or gene features
            if feature_type.lower() in ['cds', 'mrna', 'gene', 'protein', 'transcript']:
                protein_id = extract_attribute(attributes, id_attribute)
                # For NCBI GFFs (like GCF_...), protein_id is often stored in "protein_id", "Name", or "product"
                if not protein_id:
                    protein_id = extract_attribute(attributes, "protein_id")
                if not protein_id:
                    protein_id = extract_attribute(attributes, "Name")
                if not protein_id:
                    protein_id = extract_attribute(attributes, "locus_tag")
                    
                if protein_id:
                    records.append({
                        "ProteinID": protein_id,
                        "Contig_ID": contig_id,
                        "Start": start,
                        "End": end,
                        "Strand": strand
                    })
    
    # Remove duplicates (e.g., if a gene has multiple CDS, we take the min start and max end)
    df = pd.DataFrame(records)
    if not df.empty:
        # Aggregate to gene level if there are multiple exons/CDS with the same ProteinID
        df = df.groupby(['ProteinID', 'Contig_ID', 'Strand']).agg({'Start': 'min', 'End': 'max'}).reset_index()
    
    print(f"Extracted {len(df)} unique features from GFF3.")
    return df

def main():
    args = parse_args()
    
    # 1. Load ESM-2 predictions
    print(f"Loading ESM-2 predictions from {args.esm2_csv}...")
    esm2_df = pd.read_csv(args.esm2_csv)
    # Ensure ID column is named ProteinID for merging
    if 'id' in esm2_df.columns and 'ProteinID' not in esm2_df.columns:
        esm2_df = esm2_df.rename(columns={'id': 'ProteinID'})
    
    # 2. Parse GFF3
    gff3_df = parse_gff3(args.gff3_file, args.id_attribute)
    
    if gff3_df.empty:
        print("Error: Could not extract any valid features from GFF3. Please check your GFF3 format and --id_attribute.")
        return
        
    # 3. Merge data
    print("Merging ESM-2 predictions with GFF3 coordinates...")
    # Clean up IDs (sometimes FASTA IDs have extra version numbers like .1 that GFF3 doesn't have)
    # We do a left merge to keep all ESM-2 predictions, but drop those without coordinates
    merged_df = pd.merge(esm2_df, gff3_df, on='ProteinID', how='inner')
    
    missing = len(esm2_df) - len(merged_df)
    if missing > 0:
        print(f"Warning: {missing} proteins from ESM-2 predictions were not found in the GFF3 file.")
        print("This is usually due to ID mismatches between the FASTA and GFF3 files.")
        
    # 4. Save ready dataset
    merged_df.to_csv(args.output_csv, index=False)
    print(f"Successfully generated GNN inference dataset: {args.output_csv} ({len(merged_df)} records)")

if __name__ == "__main__":
    main()
