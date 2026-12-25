# Feature selection workshop

Does dropping features help a simple classifier? Material of a workshop given in 2025 at the Data
Science Club of Lviv Polytechnic: slides, a notebook that compares the methods, and two homework tasks.

![Weighted F1 of each method; the number of features is in brackets](images/f1_by_method.png)

## Result

Logistic regression on the wine data with added noise: 124 wines for training, **54 for the test**.

| Method | Features | CV F1 (train) | Test F1 |
|---|---|---|---|
| Baseline, raw features | 13 | 0.919 | 0.831 |
| Baseline, scaled | 13 | 0.929 | 0.945 |
| Variance threshold | 10 | 0.927 | 0.926 |
| K-best | 13 | 0.929 | 0.945 |
| RFE | 8 | 0.938 | 0.926 |
| L1 penalty | 11 | 0.935 | 0.908 |

- **Scaling gives the gain, not selection.** Test F1 goes from 0.831 to 0.945 with all 13 features.
- **No method beats the scaled baseline on the test set.** RFE gives the shortest list: 8 features for
  0.926, about one wine less. K-best, tuned by cross-validation, keeps everything.
- The differences are small: one test wine is 1/54, about 0.02 of F1. This test set cannot rank the
  methods.
- RFE drops the four features with the smallest real spread, which the added noise hides most, and
  `magnesium`.

F1 is weighted over the three classes. The table is `results.csv`, written by `main.ipynb`.

## How it works

1. The number of features and the L1 strength are chosen by cross-validation on the training wines
   (5 folds, 5 repeats). The test wines are scored once per method.
2. Scaling and selection sit in one pipeline with the model, so no fold sees data it is scored on.
3. Filter methods (variance threshold, K-best with mutual information) rank features without the
   model. The wrapper method (RFE) trains it many times. The embedded method (L1 penalty) selects
   while it trains.

## Structure

```
main.ipynb                      the comparison, stored with its outputs
workshop.pptx                   28 slides
homework/hw1.ipynb              task: write K-best and RFE by hand, with checks against scikit-learn
homework/hw2.ipynb              task: select features for rain prediction
solutions/feature_selection.py  a solution to homework 1
data/                           wine data with noise, a sample of the rain data
tests/                          the solutions compared with scikit-learn
```

## Run

Python 3.12.

```bash
git clone https://github.com/YuriiTseplitskyi/feature-selection.git
cd feature-selection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace main.ipynb
```

This runs the whole comparison in about a minute and rewrites `results.csv` and the picture. To work
in the notebooks, open the folder in VS Code, or `pip install notebook` and run `jupyter notebook`.

Homework 1 prints `not implemented yet` until you fill in the functions, then `correct` or `wrong`.
Homework 2 starts from a baseline on the sample: F1 0.505 with 64 features on 567 test days, while
the answer "rain" for every day gives 0.368.

## Test

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
pytest --nbmake main.ipynb homework    # runs all notebooks
```

## Data

| Files | Source | Licence |
|---|---|---|
| `data/wine/` | [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine), the copy in scikit-learn, with random noise (standard deviation about 1) added to every feature | CC BY 4.0 |
| `data/rain/rain_sample.csv` | [Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package): every 50th row, 2,910 of 145,460 | Copyright Commonwealth of Australia 2010, Bureau of Meteorology; Kaggle lists the licence as "Other" |

The full rain table is not in the repository. Set `FULL_DATA = True` in `homework/hw2.ipynb` to
download it from Kaggle (4 MB, no account needed).

## Limits

- One small dataset and one model. The result does not say that feature selection never helps.
- The noise was added once and its random seed was not kept, so the noisy files cannot be generated again.
- The variance threshold of 0.03 is a manual choice.

## License

MIT for the code, notebooks and text, see `LICENSE`. It does not cover the data and the illustrations
in the slides that come from other websites; most of them name their source in the alt text.
