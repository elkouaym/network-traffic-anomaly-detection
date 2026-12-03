import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support

FEATURES = ['download_mb', 'upload_mb', 'latency_ms']


def generate(seed=42):
    rng = np.random.default_rng(seed)
    minute = np.arange(800)
    demand = rng.lognormal(1.4, 0.55, len(minute))
    data = pd.DataFrame({
        'download_mb': demand,
        'upload_mb': demand * rng.lognormal(-1.3, 0.4, len(minute)),
        'latency_ms': 12 + demand + rng.gamma(2, 3, len(minute)),
        'scenario': 'routine',
    }, index=pd.Index(minute, name='minute'))
    injected = rng.choice(minute[600:], size=20, replace=False)
    for rows, column, kind in [(injected[:10], 'upload_mb', 'upload burst'),
                               (injected[10:], 'latency_ms', 'slow response')]:
        data.loc[rows, column] *= rng.uniform(1.8, 6, len(rows))
        data.loc[rows, 'scenario'] = kind
    return data.iloc[:600].copy(), data.iloc[600:].copy()


def evaluate(seed=42):
    train, test = generate(seed)
    model = IsolationForest(n_estimators=160, contamination=0.03, random_state=seed)
    model.fit(train[FEATURES])
    test['score'] = -model.decision_function(test[FEATURES])
    test['alert'] = test['score'] > 0
    truth = test['scenario'] != 'routine'
    matrix = confusion_matrix(truth, test['alert'], labels=[False, True])
    metrics = precision_recall_fscore_support(truth, test['alert'], average='binary', zero_division=0)[:3]
    return test, matrix, metrics


def main():
    parser = argparse.ArgumentParser(description='Audit synthetic one-minute network summaries.')
    parser.add_argument('--seed', type=int, default=42, choices=None)
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error('seed must be between 0 and 4294967295')
    test, matrix, metrics = evaluate(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    test.to_csv(args.out / 'minutes.csv')
    fig, (timeline, counts) = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    for name, group in test.groupby('scenario'):
        timeline.scatter(group.index, group.score, label=name, s=16)
    timeline.axhline(0, color='black', linestyle='--', linewidth=1)
    timeline.set(xlabel='Synthetic minute', ylabel='Anomaly score (above zero = alert)', title='Which minutes need review?')
    timeline.legend(fontsize=8)
    ConfusionMatrixDisplay(matrix, display_labels=['Routine', 'Injected']).plot(ax=counts, colorbar=False, cmap='Blues')
    counts.set_title('Held-out minutes')
    fig.savefig(args.out / 'audit.png', dpi=150)
    plt.close(fig)
    print('Precision {:.3f} | Recall {:.3f} | F1 {:.3f}'.format(*metrics))
    print('Rows actual, columns predicted [routine, anomalous]:', matrix.tolist())
    print(test.nlargest(3, 'score')[['scenario', 'score', 'alert']].to_string())


if __name__ == '__main__':
    main()
