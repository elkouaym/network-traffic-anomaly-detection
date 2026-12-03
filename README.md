# Network Traffic Anomaly Detection

If a video call briefly stalls, which minutes would you inspect first? This offline Python experiment ranks unusual one-minute traffic summaries. It generates all measurements locally and uses the known injected events to show where its alerts succeed or fail.

## Run the example

Use Python 3.12 and pip. In the project directory, preferably in a fresh virtual environment, run:

~~~sh
python -m pip install -r requirements.txt
python detector.py --seed 42 --out results
python -m unittest -v
~~~

Open results/audit.png for the timeline and confusion matrix. Above the dashed zero line the model raises an alert. In results/minutes.csv compare the scenario, score and alert for each minute. The terminal prints precision, recall, F1 and the three highest scores. Repeat with --seed 43 --out results43 for another reproducible example.

## How the experiment works

NumPy creates 800 fictional minutes with correlated download volume, upload volume and response time. Pandas keeps one row per minute. The first 600 routine minutes train a scikit-learn Isolation Forest. Its random splits tend to isolate unusual observations quickly. The final 200 minutes are held out. Ten have injected upload bursts and ten have extra latency, with varying severity. Only the three measurements enter the model. The scenario column is reserved for evaluation. A fixed training contamination setting of 0.03 sets the alert threshold against the training scores. Test labels never set the threshold.

Precision counts the fraction of alerts matching injected events. Recall counts the fraction of injected events found. F1 is their harmonic mean. The Matplotlib figure pairs each score with its synthetic event type and gives counts of true and false decisions. This lets a student inspect both missed events and false alarms.

## Scope and credits

The simulated baseline has no day/night cycle, device diversity, real incident labels or changing workloads. A real upload or slow response can be entirely benign. These scores measure agreement with this generator only. No live traffic or real-world validation was used.

[scikit-learn](https://github.com/scikit-learn/scikit-learn) supplies the estimator and metrics under BSD-3-Clause. Its [1.9.1 release on September 11, 2026](https://github.com/scikit-learn/scikit-learn/releases/tag/1.9.1) added Python 3.15 support. The environment here pins the separate versions in requirements.txt. [PyOD](https://github.com/yzhao062/pyod), by Yue Zhao and contributors, inspired the scored-outlier approach. Its [November 22, 2026 maintenance release](https://github.com/yzhao062/pyod/releases/tag/v3.6.9) includes detector scoring fixes. PyOD uses BSD-2-Clause and is an inspiration only. The generator, evaluation, plot and tests are original. NumPy, pandas and Matplotlib are installed separately under their respective upstream licenses.
