import pandas as pd
import argparse
import sys
import random
import numpy as np


def stratified_sampler(input_file, output_file, train_count, test_count, prioritize_tumor, seed):
    """
    Sample a fixed number of TRAIN and TEST rows from the input CSV.
    If prioritize_tumor is False, preserve the tumor / non-tumor ratio within each split
    AND the distribution of 'ct phase'.
    If prioritize_tumor is True, preserve overall 'ct phase' distribution while filling
    tumor rows first per phase.
    Reproducibility controlled by 'seed'.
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
    required = {'TRAIN': train_count, 'TEST': test_count}
    for split_name, needed in required.items():
        available = (df['split'] == split_name).sum()
        if available == 0:
            print(f"Error: No rows with split '{split_name}' found.", file=sys.stderr)
            sys.exit(1)
        if needed > available:
            print(f"Error: Requested {needed} {split_name} rows but only {available} available.", file=sys.stderr)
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

    def sample_split(df_split, n, prioritize_tumor):
        if n <= 0 or df_split.empty:
            return pd.DataFrame(columns=df_split.columns)

        # Determine target counts per ct phase
        phase_targets = _allocate_counts_by_phase(df_split, n)

        sampled_parts = []
        rng_state = seed  # use provided seed

        for phase, phase_target in phase_targets.items():
            phase_df = df_split[df_split['ct phase'] == phase]
            if phase_df.empty or phase_target == 0:
                continue

            tumor_rows = phase_df[phase_df['tumor'] == 1]
            non_tumor_rows = phase_df[phase_df['tumor'] == 0]

            if prioritize_tumor:
                # Take as many tumor as possible up to phase_target
                tumor_take = min(len(tumor_rows), phase_target)
                non_take = phase_target - tumor_take
                tumor_sample = tumor_rows.sample(n=tumor_take, random_state=rng_state) if tumor_take > 0 else tumor_rows.iloc[0:0]
                non_sample = non_tumor_rows.sample(n=min(non_take, len(non_tumor_rows)), random_state=rng_state) if non_take > 0 else non_tumor_rows.iloc[0:0]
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
                        # any remaining deficit cannot be filled; will fix later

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
        return result

    train_df = df[df['split'] == 'TRAIN']
    test_df = df[df['split'] == 'TEST']

    sampled_train = sample_split(train_df, train_count, prioritize_tumor)
    sampled_test = sample_split(test_df, test_count, prioritize_tumor)

    final_df = pd.concat([sampled_train, sampled_test], ignore_index=True)

    if final_df.empty:
        print("Warning: No samples selected.", file=sys.stderr)
    else:
        final_df = final_df.sort_values(by='PanTS ID').reset_index(drop=True)
        final_df.to_csv(output_file, index=False)
        print(f"\nSuccessfully sampled TRAIN={len(sampled_train)} TEST={len(sampled_test)} (total {len(final_df)}).")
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
        Sample fixed counts for TRAIN and TEST splits while optionally preserving tumor ratio
        (or prioritizing tumor cases).
        """
    )
    parser.add_argument('--input-file', type=str, help='Path to the input CSV file.')
    parser.add_argument('--output-file', type=str, help='Path to save the sampled CSV file.')
    parser.add_argument('--train-count', type=int, help='Number of TRAIN samples to select.')
    parser.add_argument('--test-count', type=int, help='Number of TEST samples to select.')
    parser.add_argument('--prioritize-tumor', action='store_true',
        help='If set, prioritize tumor rows when filling each split quota.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducible sampling.')

    args = parser.parse_args()

    # Basic validation
    if args.train_count < 0 or args.test_count < 0:
        print("Error: train_count and test_count must be non-negative integers.", file=sys.stderr)
        sys.exit(1)

    stratified_sampler(
        args.input_file,
        args.output_file,
        args.train_count,
        args.test_count,
        args.prioritize_tumor,
        args.seed
    )
