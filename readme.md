
# Fair loan approval: from training to retraining

This project trains a model that suggests whether to approve a loan. It also checks
that the model is fair, notices when applicants change, and retrains it safely.
I built it for the Bank of Kigali machine learning internship exercise.

**Try the dashboard:** [bankofkigaliloanmodel.streamlit.app](https://bankofkigaliloanmodel.streamlit.app/)

**In short:** the first model works well (macro F1 0.900) and passed my fairness limit.
When I simulated a hard economy, its score fell to 0.756. The pipeline noticed,
retrained, and promoted a better model (0.783). Two things still need a person's
attention: the meaning of the target, and the approval gap between age groups.

## Where to find each requirement

| The exercise asks for                                      | Where it is                                                               |
| ---------------------------------------------------------- | ------------------------------------------------------------------------- |
| One script that runs everything                            | `pipeline.py`                                                           |
| Two tracked versions, `v1-baseline` and `v2-retrained` | MLflow, after running the script ([screenshot](MlFlow/model_versions.png)) |
| Reference snapshot                                         | `reports/pipeline/reference.csv`                                        |
| Feature types                                              | Top of `pipeline.py`                                                    |
| Fairness check and fix                                     | Section 3 below, and the notebook                                         |
| SHAP charts                                                | `reports/pipeline/`, and one applicant in the notebook                  |
| Drift report                                               | `reports/pipeline/drift_report.html`                                    |
| Gate that can block a model                                | `promotion_gate` in `pipeline.py`                                     |

## What I found

### 1. The data

- 45,000 applications and 14 columns, with no missing values and no duplicates.
- 7 people had ages from 109 to 144. I removed them as errors, leaving 44,993.
- Only 22.2% of applications are approved. A model that always says "no" would be
  77.8% accurate and still useless, so I did not rely on accuracy alone.
- Nobody with a past default was approved: 0 out of 22,858.

### 2. The first model (v1)

I used XGBoost with 5-fold cross-validation.

|           | Always "no" | v1    |
| --------- | ----------- | ----- |
| Accuracy  | 0.778       | 0.934 |
| Precision | -           | 0.895 |
| Recall    | 0           | 0.796 |
| ROC AUC   | 0.5         | 0.978 |

- v1 is careful: it wrongly rejected 1,632 people and wrongly approved 750.
- Past defaults make the task look easier than it is. For people without one,
  accuracy drops from 0.934 to 0.866.
- Lowering the cut-off from 0.5 to 0.3 raised recall to 0.886 but lowered precision
  to 0.786. I kept 0.5, because a wrong approval usually costs a bank more.
- I turned categories into numbers with one-hot encoding and kept education in order.
  The exercise mentions scaling, but I left it out on purpose: tree models split on
  order, not size, so scaling does not help them.

### 3. Fairness

The exercise names no sensitive columns, so I chose gender and age.
My limit is a gap of 0.05.

|               | Approval gap | Equalized odds gap |
| ------------- | ------------ | ------------------ |
| Gender        | 0.005        | 0.003              |
| Age, 3 groups | 0.027        | 0.043              |
| Age, 4 groups | 0.032        | 0.068              |

- I found no meaningful gender gap. The model never sees gender, and the other
  columns could not guess it.
- The 0.068 comes from only 259 people over 50, too few to be sure.
- I also tested a fix that uses different cut-offs for each age group. The equalized
  odds gap fell from 0.043 to 0.020, and accuracy fell from 0.934 to 0.930. I kept
  v1, because it already passed and treats everyone with the same cut-off.

### 4. Why the model decides as it does

- A past default has 54.4% of the total influence. Income (8.5%), interest rate (7.9%)
  and loan size compared with income (7.6%) come next.
- Age has 0.9%. Together with work experience and credit history, which rise with
  age, it has about 2%.
- The notebook also explains the decision for one applicant.
- [See the SHAP chart](reports/v1_shap_summary.png)

### 5. When the world changes

I simulated a hard economy: 25% less income, 25% larger loans, higher interest and
lower credit scores. I also made the approval rule stricter.

- 5 of the 12 features drifted (41.7%, limit 30%), exactly the 5 I had changed.
- Macro F1 fell from 0.900 to 0.756. Every batch of 500 people was below my 0.85 limit.
- Either alarm is enough to start retraining. Both went off.
- [See the F1 chart](reports/rolling_f1.png)

### 6. Retraining and the gate

| After the change         | v1    | v2    |
| ------------------------ | ----- | ----- |
| Macro F1                 | 0.756 | 0.783 |
| Precision                | 0.490 | 0.581 |
| Recall                   | 0.904 | 0.750 |
| Approval gap (age)       | 0.009 | 0.015 |
| Equalized odds gap (age) | 0.019 | 0.067 |

The gate blocks a model if its approval gap reaches 0.05 or if it does not beat the old
one. v2 passed, with two warnings: its equalized odds gap for age, and a macro F1
still under 0.85. I also gave the gate a made-up unfair model, and it blocked it.

### 7. Final test

I kept about 4,500 people aside until the end.

|                    | v1, normal data | v1, after the change | v2, after the change |
| ------------------ | --------------- | -------------------- | -------------------- |
| Macro F1           | 0.902           | 0.748                | 0.774                |
| Approval gap (age) | 0.048           | 0.054                | **0.055**      |

v2 still beats v1, but its age gap is just over my limit. On this sample, the gate would
have blocked it. I did not adjust anything afterwards, because that would spoil the test.

## What to know before trusting it

- **The target is unclear.** The data says 1 means "approved", but low income and high
  interest make a 1 more likely. It may really mean "defaulted". The bank should
  confirm this first.
- **Age needs watching.** I recommend checking fairness every month and collecting more
  data on older applicants.
- **v2 is better, not good enough.** It is still under my 0.85 target.
- **The drift is simulated.** I chose the changes, and some are random, so no model
  could predict them all.
- **The limits are mine,** except the 30% drift limit from the exercise and the 0.05
  fairness limit, which it gives as an example.

## How to run it

I used Python 3.14. Download the data from
[Kaggle](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data)
and save it as `data/loan_data.csv`. Then run:

```bash
pip install -r requirements.txt
python pipeline.py
```

This trains v1, checks it, simulates the change, retrains and runs the gate. It also
creates `mlflow.db` and `mlruns/`, which hold both model versions.

To see them, run this and open http://127.0.0.1:5000:

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Bonus: the dashboard

I added a page where anyone can enter an applicant and see the model's answer and the
reasons for it. It is [online here](https://bankofkigaliloanmodel.streamlit.app/).
To run it on your own computer, run `pipeline.py` first, then:

```bash
python export_model.py
python -m streamlit run dashboard/app.py
```

## Files

- `index.ipynb`: the full story, step by step
- `pipeline.py`: the whole process in one script
- `export_model.py`: copies the approved model to the dashboard
- `dashboard/`: the online page
- `reports/`: charts and drift reports; `reports/pipeline/` comes from the script
- `MlFlow/`: a screenshot of my saved model versions
