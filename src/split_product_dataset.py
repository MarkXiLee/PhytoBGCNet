import argparse
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def parse_args():
    parser = argparse.ArgumentParser(description="Split product dataset by species for train/val/test")
    parser.add_argument("--metadata_path", type=str, default="dataset_stage3_product_type_v1/metadata.csv")
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--train_size", type=float, default=0.7)
    parser.add_argument("--val_size", type=float, default=0.15)
    parser.add_argument("--test_size", type=float, default=0.15)
    parser.add_argument("--group_col", type=str, default="species")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    total = args.train_size + args.val_size + args.test_size
    if abs(total - 1.0) > 1e-8:
        raise ValueError("train_size + val_size + test_size must equal 1.0")

    metadata = pd.read_csv(args.metadata_path)
    if args.group_col not in metadata.columns:
        raise ValueError(f"Group column {args.group_col} not found in metadata")

    metadata = metadata.copy()
    metadata["split"] = "unassigned"

    splitter_1 = GroupShuffleSplit(n_splits=1, train_size=args.train_size, random_state=args.seed)
    train_idx, temp_idx = next(splitter_1.split(metadata, groups=metadata[args.group_col]))
    train_df = metadata.iloc[train_idx].copy()
    temp_df = metadata.iloc[temp_idx].copy()

    relative_val_size = args.val_size / (args.val_size + args.test_size)
    splitter_2 = GroupShuffleSplit(n_splits=1, train_size=relative_val_size, random_state=args.seed)
    val_idx, test_idx = next(splitter_2.split(temp_df, groups=temp_df[args.group_col]))

    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    merged = pd.concat([train_df, val_df, test_df], axis=0).sort_index()
    output_path = args.output_path or args.metadata_path
    merged.to_csv(output_path, index=False)

    print("Split completed.")
    print(merged["split"].value_counts())


if __name__ == "__main__":
    main()
