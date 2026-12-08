import re
import numpy as np
from scipy.stats import binomtest, wilcoxon


def evaluate_performance(filepath, tolerance=0.001):
    baseline_accs = []
    method_accs = []
    dataset_names = []

    with open(filepath, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    # 1. Parse baseline accuracies (the first 27 numeric lines)
    i = 0
    while i < len(lines) and len(baseline_accs) < 27:
        try:
            val = float(lines[i])
            baseline_accs.append(val)
        except ValueError:
            pass
        i += 1

    # 2. Parse method accuracies and dataset names from the remaining lines
    for line in lines[i:]:
        if 'tensor(' in line:
            match = re.match(r'^(.*?)\s+tensor\(\s*([0-9.]+)', line)
            if match:
                ds_name = match.group(1).strip()
                acc = float(match.group(2))
                dataset_names.append(ds_name)
                method_accs.append(acc)

    baseline_accs = np.array(baseline_accs[: len(method_accs)])
    method_accs = np.array(method_accs)

    print(
        f'Successfully parsed {len(baseline_accs)} baseline and'
        f' {len(method_accs)} method results.'
    )
    print(
        'Using Practical Equivalence Threshold (Tolerance):'
        f' ±{tolerance*100}% ({tolerance})\n'
    )

    # 3. Wins, Losses, Ties with Tolerance
    diffs = method_accs - baseline_accs
    wins = np.sum(diffs > tolerance)
    losses = np.sum(diffs < -tolerance)
    ties = np.sum(np.abs(diffs) <= tolerance)

    print('=== Summary Statistics ===')
    print(f'Wins:   {wins}')
    print(f'Losses: {losses}')
    print(f'Ties:   {ties}')

    # 4. Adjusted Wilcoxon Signed-Rank Test (Two-Sided)
    try:
        # Zero out differences within the tolerance band so Wilcoxon treats them as exact ties
        adjusted_diffs = np.where(np.abs(diffs) <= tolerance, 0, diffs)
        adjusted_method_accs = baseline_accs + adjusted_diffs

        stat, wilcoxon_p = wilcoxon(
            adjusted_method_accs,
            baseline_accs,
            alternative='two-sided',  # Changed to two-sided for academic rigor
            zero_method='wilcox',
        )
    except Exception as e:
        wilcoxon_p = f'Could not compute ({e})'

    # 5. Bernoulli / Binomial Sign Test (Two-Sided)
    n_trials = wins + losses
    if n_trials > 0:
        # alternative='two-sided' tests whether wins significantly deviate from 50%
        binom_res = binomtest(wins, n_trials, p=0.5, alternative='two-sided')
        bernoulli_p = binom_res.pvalue
    else:
        bernoulli_p = 1.0

    print(
        'Wilcoxon p-value (Two-Sided):'
        f" {wilcoxon_p if isinstance(wilcoxon_p, str) else f'{wilcoxon_p:.4e}'}"
    )
    print(f'Bernoulli (Sign) p-value (Two-Sided): {bernoulli_p:.4e}')

    # 6. Detailed Dataset-by-Dataset Comparison Table with Status
    print('\n' + '=' * 82)
    print(
        f"{'Dataset':<30} | {'Baseline':<8} | {'Method':<8} | {'Diff':<8} |"
        f" {'Status':<8}"
    )
    print('=' * 82)
    for name, b, m, d in zip(dataset_names, baseline_accs, method_accs, diffs):
        if d > tolerance:
            status = 'Win'
        elif d < -tolerance:
            status = 'Loss'
        else:
            status = 'Tie'
        print(f'{name:<30} | {b:<8.4f} | {m:<8.4f} | {d:+.4f}   | {status:<8}')
    print('=' * 82)


if __name__ == '__main__':
    evaluate_performance('res_main.txt', tolerance=0.002)