import pandas as pd
import argparse
import sys
import random
import numpy as np


def stratified_sampler(input_file, output_file, seed,
                       train_count, train_tumor_pct,
                       val_count, val_tumor_pct,
                       meta_val_count, meta_val_tumor_pct,
                       test_count, test_tumor_pct):
    """
    Sample fixed counts for TRAIN/VALIDATION/META-VALIDATION/TEST.
    - Sample TRAIN, VALIDATION, and META-VALIDATION from the input TRAIN split.
    - Sample TEST directly from the input TEST split.
    - Optional tumor_pct parameters allow controlling tumor percentage per split (0-100).
      If None, the split follows the source distribution.
    - Default priority: META-VALIDATION → VALIDATION → TRAIN (when tumor_pct specified)
    - Splits without tumor_pct specified get lowest priority.
    """
    # Set seeds for reproducibility
    random.seed(seed)
    np.random.seed(seed)

    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print(f"Error: The file '{input_file}' was not found.", file=sys.stderr)
        sys.exit(1)

    # --- Data Cleaning ---
    # Rename the 'tumor?' column for easier access
    if 'tumor?' in df.columns:
        df.rename(columns={'tumor?': 'tumor'}, inplace=True)
    elif 'tumor' not in df.columns:
        print("Error: 'tumor?' or 'tumor' column not found in the CSV.", file=sys.stderr)
        sys.exit(1)

    # Ensure the 'tumor' column is numeric for proper filtering
    df['tumor'] = pd.to_numeric(df['tumor'], errors='coerce').fillna(0).astype(int)

    # Check for 'ct phase' column
    if 'ct phase' not in df.columns:
        print("Error: 'ct phase' column not found in the CSV.", file=sys.stderr)
        sys.exit(1)

    # --- Original Distribution (per split) ---
    print("--- Original Data Distribution ---")
    if 'split' not in df.columns:
        print("Error: 'split' column not found.", file=sys.stderr)
        sys.exit(1)
    split_counts = df['split'].value_counts()
    print("\nCounts per split:")
    print(split_counts)
    print("\nTumor counts per split:")
    tumor_split_counts = df.groupby(['split', 'tumor']).size().unstack(fill_value=0)
    print(tumor_split_counts)
    print("\nCT phase counts overall:")
    print(df['ct phase'].value_counts())
    print("\nCT phase counts per split:")
    print(df.groupby(['split', 'ct phase']).size().unstack(fill_value=0))
    print("-" * 35)

    # --- Validate availability ---
    # Replace previous per-split required loop to account for VAL and META-VAL from TRAIN
    available_train = (df['split'] == 'TRAIN').sum()
    available_test = (df['split'] == 'TEST').sum()

    if (train_count + val_count + meta_val_count) > available_train:
        print(f"Error: Requested TRAIN ({train_count}) + VALIDATION ({val_count}) + META-VALIDATION ({meta_val_count}) exceeds available TRAIN rows ({available_train}).", file=sys.stderr)
        sys.exit(1)
    if test_count > available_test:
        print(f"Error: Requested {test_count} TEST rows but only {available_test} available.", file=sys.stderr)
        sys.exit(1)
    if available_train == 0 and (train_count + val_count + meta_val_count) > 0:
        print("Error: No rows with split 'TRAIN' found.", file=sys.stderr)
        sys.exit(1)
    if available_test == 0 and test_count > 0:
        print("Error: No rows with split 'TEST' found.", file=sys.stderr)
        sys.exit(1)

    def _allocate_counts_by_phase(df_split, n):
        phase_counts = df_split['ct phase'].value_counts()
        total = phase_counts.sum()
        # Raw expected
        raw = (phase_counts / total) * n
        floors = raw.apply(int)
        remainder = n - floors.sum()
        # Distribute remainder by largest fractional parts
        frac = (raw - floors).sort_values(ascending=False)
        for phase in frac.index[:remainder]:
            floors[phase] += 1
        return floors  # Series indexed by 'ct phase' summing to n

    def sample_split(df_split, n, tumor_pct=None, split_name=""):
        """
        Sample n rows from df_split.

        Args:
            df_split: DataFrame to sample from
            n: Number of samples to draw
            tumor_pct: Optional percentage (0-100) of tumor samples. If None, uses source distribution
            split_name: Name of split for informative messages
        """
        if n <= 0 or df_split.empty:
            return pd.DataFrame(columns=df_split.columns)

        # Determine target counts per ct phase
        phase_targets = _allocate_counts_by_phase(df_split, n)

        sampled_parts = []
        rng_state = seed  # use provided seed
        
        total_tumor_requested = 0
        total_tumor_available = 0
        total_tumor_sampled = 0
        total_non_tumor_requested = 0
        total_non_tumor_available = 0
        total_non_tumor_sampled = 0

        for phase, phase_target in phase_targets.items():
            phase_df = df_split[df_split['ct phase'] == phase]
            if phase_df.empty or phase_target == 0:
                continue

            tumor_rows = phase_df[phase_df['tumor'] == 1]
            non_tumor_rows = phase_df[phase_df['tumor'] == 0]

            if tumor_pct is not None:
                # Use specified tumor percentage
                tumor_target = int(round(phase_target * tumor_pct / 100.0))
                non_target = phase_target - tumor_target
                
                total_tumor_requested += tumor_target
                total_tumor_available += len(tumor_rows)
                total_non_tumor_requested += non_target
                total_non_tumor_available += len(non_tumor_rows)
                
                # Adjust for shortages
                if len(tumor_rows) < tumor_target:
                    tumor_target = len(tumor_rows)
                    non_target = phase_target - tumor_target
                if len(non_tumor_rows) < non_target:
                    non_target = len(non_tumor_rows)
                    tumor_target = phase_target - non_target
                    if len(tumor_rows) < tumor_target:
                        tumor_target = len(tumor_rows)
                
                total_tumor_sampled += tumor_target
                total_non_tumor_sampled += non_target
                
                tumor_sample = tumor_rows.sample(n=tumor_target, random_state=rng_state) if tumor_target > 0 else tumor_rows.iloc[0:0]
                non_sample = non_tumor_rows.sample(n=non_target, random_state=rng_state) if non_target > 0 else non_tumor_rows.iloc[0:0]
                sampled = pd.concat([tumor_sample, non_sample])
            else:
                # Preserve tumor ratio within this phase
                total_phase = len(phase_df)
                if total_phase == 0:
                    continue
                tumor_ratio = len(tumor_rows) / total_phase if total_phase else 0
                tumor_target = int(round(tumor_ratio * phase_target))
                non_target = phase_target - tumor_target

                # Adjust for shortages
                if len(tumor_rows) < tumor_target:
                    tumor_target = len(tumor_rows)
                    non_target = phase_target - tumor_target
                if len(non_tumor_rows) < non_target:
                    non_target = len(non_tumor_rows)
                    tumor_target = phase_target - non_target
                    if len(tumor_rows) < tumor_target:
                        tumor_target = len(tumor_rows)

                tumor_sample = tumor_rows.sample(n=tumor_target, random_state=rng_state) if tumor_target > 0 else tumor_rows.iloc[0:0]
                non_sample = non_tumor_rows.sample(n=non_target, random_state=rng_state) if non_target > 0 else non_tumor_rows.iloc[0:0]
                sampled = pd.concat([tumor_sample, non_sample])

            sampled_parts.append(sampled)

        result = pd.concat(sampled_parts) if sampled_parts else pd.DataFrame(columns=df_split.columns)

        # If due to shortages (rare) we have fewer than n, fill with unsampled remainder (random)
        if len(result) < n:
            remaining_needed = n - len(result)
            remaining_pool = df_split.drop(result.index, errors='ignore')
            if not remaining_pool.empty:
                fill = remaining_pool.sample(n=min(remaining_needed, len(remaining_pool)), random_state=rng_state)
                result = pd.concat([result, fill])

        if len(result) > n:
            result = result.sample(n=n, random_state=rng_state)
        
        # Print informative messages if tumor percentage was requested but not met
        if tumor_pct is not None and split_name:
            actual_tumor_count = (result['tumor'] == 1).sum()
            actual_tumor_pct = (actual_tumor_count / len(result) * 100) if len(result) > 0 else 0
            
            if abs(actual_tumor_pct - tumor_pct) > 0.5:  # More than 0.5% difference
                print(f"\nWarning for {split_name} split:")
                print(f"  Requested: {tumor_pct:.1f}% tumor ({tumor_pct * n / 100:.0f} tumor, {(100 - tumor_pct) * n / 100:.0f} non-tumor)")
                print(f"  Available: {total_tumor_available} tumor, {total_non_tumor_available} non-tumor")
                print(f"  Achieved: {actual_tumor_pct:.1f}% tumor ({actual_tumor_count} tumor, {len(result) - actual_tumor_count} non-tumor)")
                
                if total_tumor_available < total_tumor_requested:
                    print(f"  → Insufficient tumor samples available (requested {total_tumor_requested}, available {total_tumor_available})")
                if total_non_tumor_available < total_non_tumor_requested:
                    print(f"  → Insufficient non-tumor samples available (requested {total_non_tumor_requested}, available {total_non_tumor_available})")
        
        return result

    train_df = df[df['split'] == 'TRAIN']
    test_df = df[df['split'] == 'TEST']

    # Determine sampling order based on tumor percentage specifications
    # Priority: META-VALIDATION → VALIDATION → TRAIN (default)
    # Splits without tumor_pct specified get lowest priority

    sampling_order = []

    # Build priority list
    priority_splits = []
    no_pct_splits = []

    # Default priority order when tumor_pct is specified
    default_order = [
        ('META-VALIDATION', meta_val_count, meta_val_tumor_pct),
        ('VALIDATION', val_count, val_tumor_pct),
        ('TRAIN', train_count, train_tumor_pct)
    ]

    for split_name, count, tumor_pct in default_order:
        if count > 0:
            if tumor_pct is not None:
                priority_splits.append((split_name, count, tumor_pct))
            else:
                no_pct_splits.append((split_name, count, tumor_pct))

    # Combine: priority splits first, then no-pct splits
    sampling_order = priority_splits + no_pct_splits

    # Sample in priority order
    sampled_splits = {}
    remaining_df = train_df.copy()

    for split_name, count, tumor_pct in sampling_order:
        if count > 0:
            # Check if we have enough remaining samples
            if count > len(remaining_df):
                print(f"\nWarning: Requested {count} {split_name} samples, but only {len(remaining_df)} remain after previous sampling.")
                print(f"  Adjusting {split_name} count to {len(remaining_df)}.")
                count = len(remaining_df)

            sampled = sample_split(remaining_df, count, tumor_pct=tumor_pct, split_name=split_name)
            sampled_splits[split_name] = sampled

            # Remove sampled rows from remaining pool
            remaining_df = remaining_df.drop(sampled.index, errors='ignore')
        else:
            sampled_splits[split_name] = pd.DataFrame(columns=train_df.columns)

    # Ensure all splits are present
    sampled_train = sampled_splits.get('TRAIN', pd.DataFrame(columns=train_df.columns))
    sampled_val = sampled_splits.get('VALIDATION', pd.DataFrame(columns=train_df.columns))
    sampled_meta_val = sampled_splits.get('META-VALIDATION', pd.DataFrame(columns=train_df.columns))

    # TEST sampling
    sampled_test = sample_split(test_df, test_count, tumor_pct=test_tumor_pct, split_name="TEST")

    # Relabel splits and finalize
    parts = [sampled_train]

    if not sampled_val.empty:
        val_out = sampled_val.copy()
        val_out.loc[:, 'split'] = 'VALIDATION'
        parts.append(val_out)

    if not sampled_meta_val.empty:
        meta_val_out = sampled_meta_val.copy()
        meta_val_out.loc[:, 'split'] = 'META-VALIDATION'
        parts.append(meta_val_out)

    parts.append(sampled_test)

    final_df = pd.concat(parts, ignore_index=True)

    if final_df.empty:
        print("Warning: No samples selected.", file=sys.stderr)
    else:
        final_df = final_df.sort_values(by='PanTS ID').reset_index(drop=True)
        final_df.to_csv(output_file, index=False)
        print(f"\nSuccessfully sampled TRAIN={len(sampled_train)} VALIDATION={len(sampled_val)} META-VALIDATION={len(sampled_meta_val)} TEST={len(sampled_test)} (total {len(final_df)}).")
        print(f"Sampled data saved to '{output_file}'")

    # --- Sampled Distribution ---
    print("\n--- Sampled Data Distribution ---")
    print("\nCounts per split:")
    print(final_df['split'].value_counts())
    print("\nTumor counts per split:")
    print(final_df.groupby(['split', 'tumor']).size().unstack(fill_value=0))
    print("\nCT phase counts overall (sampled):")
    print(final_df['ct phase'].value_counts())
    print("\nCT phase counts per split (sampled):")
    print(final_df.groupby(['split', 'ct phase']).size().unstack(fill_value=0))
    print("-" * 35)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="""
        Sample fixed counts for TRAIN, VALIDATION, META-VALIDATION (all drawn from input TRAIN), and TEST splits.
        Priority: META-VALIDATION → VALIDATION → TRAIN (when tumor percentage specified).
        Splits without tumor percentage get lowest priority and preserve source distribution.
        """
    )
    parser.add_argument('--input-file', type=str,
        help='Path to the input CSV file.')
    parser.add_argument('--output-file', type=str,
        help='Path to save the sampled CSV file.')
    parser.add_argument('--train-count', type=int,
        help='Number of TRAIN samples to select.')
    parser.add_argument('--test-count', type=int,
        help='Number of TEST samples to select.')
    parser.add_argument('--val-count', type=int, default=0,
        help="Number of VALIDATION samples to draw from TRAIN split (re-labeled as 'VALIDATION' in output).")
    parser.add_argument('--meta-val-count', type=int, default=0,
        help="Number of META-VALIDATION samples to draw from TRAIN split (re-labeled as 'META-VALIDATION' in output).")
    parser.add_argument('--train-tumor-pct', type=float, default=None,
        help='Percentage of tumor samples in TRAIN split (0-100). If not specified, follows source TRAIN distribution.')
    parser.add_argument('--val-tumor-pct', type=float, default=None,
        help='Percentage of tumor samples in VALIDATION split (0-100). If not specified, follows source TRAIN distribution.')
    parser.add_argument('--meta-val-tumor-pct', type=float, default=None,
        help='Percentage of tumor samples in META-VALIDATION split (0-100). If not specified, follows source TRAIN distribution.')
    parser.add_argument('--test-tumor-pct', type=float, default=None,
        help='Percentage of tumor samples in TEST split (0-100). If not specified, follows source TEST distribution.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducible sampling.')

    args = parser.parse_args()

    # Basic validation
    if args.train_count < 0 or args.test_count < 0 or args.val_count < 0 or args.meta_val_count < 0:
        print("Error: train_count, test_count, val_count, and meta_val_count must be non-negative integers.", file=sys.stderr)
        sys.exit(1)
    
    # Validate tumor percentages
    for pct_name, pct_val in [('train-tumor-pct', args.train_tumor_pct), 
                               ('val-tumor-pct', args.val_tumor_pct),
                               ('meta-val-tumor-pct', args.meta_val_tumor_pct),
                               ('test-tumor-pct', args.test_tumor_pct)]:
        if pct_val is not None and (pct_val < 0 or pct_val > 100):
            print(f"Error: --{pct_name} must be between 0 and 100.", file=sys.stderr)
            sys.exit(1)

    stratified_sampler(
        input_file=args.input_file,
        output_file=args.output_file,
        seed=args.seed,
        train_count=args.train_count,
        train_tumor_pct=args.train_tumor_pct,
        val_count=args.val_count,
        val_tumor_pct=args.val_tumor_pct,
        meta_val_count=args.meta_val_count,
        meta_val_tumor_pct=args.meta_val_tumor_pct,
        test_count=args.test_count,
        test_tumor_pct=args.test_tumor_pct
    )
