import pandas as pd
import argparse
import sys
import random
import numpy as np


def stratified_sampler(input_file, output_file, train_count, test_count, val_count, prioritize_tumor, seed):
    """
    Sample fixed counts for TRAIN/VALIDATION/TEST.
    - Always sample a combined pool of size (train_count + val_count) from the input TRAIN split
      using 'prioritize_tumor' to control how this sampling is performed.
    - Split that combined pool into TRAIN and VALIDATION for the output while preserving the
      phase distribution ('ct phase') and tumor/non-tumor ratio of the combined pool.
    - Sample TEST directly from the input TEST split (also controlled by 'prioritize_tumor').
    - VALIDATION rows are re-labeled as 'VALIDATION' in the output CSV.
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
    # Replace previous per-split required loop to account for VAL from TRAIN
    available_train = (df['split'] == 'TRAIN').sum()
    available_test = (df['split'] == 'TEST').sum()

    if (train_count + val_count) > available_train:
        print(f"Error: Requested TRAIN ({train_count}) + VALIDATION ({val_count}) exceeds available TRAIN rows ({available_train}).", file=sys.stderr)
        sys.exit(1)
    if test_count > available_test:
        print(f"Error: Requested {test_count} TEST rows but only {available_test} available.", file=sys.stderr)
        sys.exit(1)
    if available_train == 0 and (train_count + val_count) > 0:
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

    # split a combined TRAIN sample into TRAIN/VALIDATION preserving phase and tumor ratios
    def split_train_val_preserving_phase_and_tumor(combined_df: pd.DataFrame, val_n: int):
        if val_n <= 0 or combined_df.empty:
            return combined_df.copy(), combined_df.iloc[0:0].copy()

        # Allocate validation counts per phase proportional to combined sample
        phase_targets = _allocate_counts_by_phase(combined_df, val_n)

        val_parts = []
        rng_state = seed

        for phase, phase_target in phase_targets.items():
            if phase_target == 0:
                continue
            phase_df = combined_df[combined_df['ct phase'] == phase]
            if phase_df.empty:
                continue

            tumor_rows = phase_df[phase_df['tumor'] == 1]
            non_tumor_rows = phase_df[phase_df['tumor'] == 0]

            total_phase = len(phase_df)
            tumor_ratio = len(tumor_rows) / total_phase if total_phase else 0.0

            # Target tumor/non-tumor within this phase for validation
            tumor_target = int(round(tumor_ratio * phase_target))
            non_target = phase_target - tumor_target

            # Adjust for shortages within this phase
            tumor_target = min(tumor_target, len(tumor_rows))
            non_target = min(non_target, len(non_tumor_rows))

            # If still deficit, fill from remaining within phase regardless of label
            taken = tumor_target + non_target
            if taken < phase_target:
                remaining_needed = phase_target - taken
                remaining_pool = phase_df.drop(
                    pd.concat([tumor_rows.iloc[:tumor_target], non_tumor_rows.iloc[:non_target]]).index,
                    errors='ignore'
                )
                if not remaining_pool.empty:
                    fill = remaining_pool.sample(n=min(remaining_needed, len(remaining_pool)), random_state=rng_state)
                    extra = fill
                else:
                    extra = phase_df.iloc[0:0]
            else:
                extra = phase_df.iloc[0:0]

            tumor_sample = tumor_rows.sample(n=tumor_target, random_state=rng_state) if tumor_target > 0 else tumor_rows.iloc[0:0]
            non_sample = non_tumor_rows.sample(n=non_target, random_state=rng_state) if non_target > 0 else non_tumor_rows.iloc[0:0]
            val_phase = pd.concat([tumor_sample, non_sample, extra])
            # If slight overshoot due to fill > needed, trim
            if len(val_phase) > phase_target:
                val_phase = val_phase.sample(n=phase_target, random_state=rng_state)
            val_parts.append(val_phase)

        val_df = pd.concat(val_parts) if val_parts else combined_df.iloc[0:0].copy()

        # Due to rounding across phases, fix global under/over selection
        if len(val_df) < val_n:
            remaining_needed = val_n - len(val_df)
            remainder_pool = combined_df.drop(val_df.index, errors='ignore')
            if not remainder_pool.empty:
                top_up = remainder_pool.sample(n=min(remaining_needed, len(remainder_pool)), random_state=rng_state)
                val_df = pd.concat([val_df, top_up])
        if len(val_df) > val_n:
            val_df = val_df.sample(n=val_n, random_state=rng_state)

        train_df_local = combined_df.drop(val_df.index, errors='ignore')
        return train_df_local, val_df

    train_df = df[df['split'] == 'TRAIN']
    test_df = df[df['split'] == 'TEST']

    # Always: sample combined from TRAIN, then split into TRAIN/VAL
    combined_needed = train_count + val_count
    combined_train_sample = sample_split(train_df, combined_needed, prioritize_tumor=prioritize_tumor)
    sampled_train, sampled_val = split_train_val_preserving_phase_and_tumor(combined_train_sample, val_count)

    # TEST sampling remains stratified per 'prioritize_tumor'
    sampled_test = sample_split(test_df, test_count, prioritize_tumor)

    # Relabel validation split and finalize
    parts = [sampled_train]
    if not sampled_val.empty:
        val_out = sampled_val.copy()
        val_out.loc[:, 'split'] = 'VALIDATION'
        parts.append(val_out)
    parts.append(sampled_test)

    final_df = pd.concat(parts, ignore_index=True)

    if final_df.empty:
        print("Warning: No samples selected.", file=sys.stderr)
    else:
        final_df = final_df.sort_values(by='PanTS ID').reset_index(drop=True)
        final_df.to_csv(output_file, index=False)
        print(f"\nSuccessfully sampled TRAIN={len(sampled_train)} VALIDATION={len(sampled_val)} TEST={len(sampled_test)} (total {len(final_df)}).")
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
        Sample fixed counts for TRAIN, VALIDATION (drawn from TRAIN), and TEST splits while optionally preserving tumor ratio
        (or prioritizing tumor cases).
        """
    )
    parser.add_argument('--input-file', type=str, help='Path to the input CSV file.')
    parser.add_argument('--output-file', type=str, help='Path to save the sampled CSV file.')
    parser.add_argument('--train-count', type=int, help='Number of TRAIN samples to select.')
    parser.add_argument('--test-count', type=int, help='Number of TEST samples to select.')
    parser.add_argument('--val-count', type=int, default=0,
                        help="Number of VALIDATION samples to draw from TRAIN split (re-labeled as 'VALIDATION' in output).")
    parser.add_argument('--prioritize-tumor', action='store_true',
        help='If set, prioritize tumor rows when filling each split quota.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducible sampling.')

    args = parser.parse_args()

    # Basic validation
    if args.train_count < 0 or args.test_count < 0 or args.val_count < 0:
        print("Error: train_count, test_count, and val_count must be non-negative integers.", file=sys.stderr)
        sys.exit(1)

    stratified_sampler(
        args.input_file,
        args.output_file,
        args.train_count,
        args.test_count,
        args.val_count,
        args.prioritize_tumor,
        args.seed
    )
