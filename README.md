# Mobile Games DL & NLP

Predicting mobile game "success" on the Google Play Store from a mix of tabular metadata, app icon images, and text (name/description) — using a Deep Neural Network (DNN), a Convolutional Neural Network (CNN), an LSTM-based NLP model, and a weighted hybrid ensemble of all three.

## Overview

The target variable is a composite success score:

```
target = log10(Installs) * Rating
```

Three independent models are trained to predict this target from different views of the same apps, then blended into a hybrid prediction:

| Model  | Input                                            |
|--------|---------------------------------------------------|
| DNN    | Tabular metadata (genre, price, content rating, in-app products, last update, etc.) |
| CNN    | App icon images (RGB pixel data + engineered RGB-mean features) |
| NLP    | App name & description text (tokenized, lemmatized, fed through an Embedding + LSTM model) |
| Hybrid | Weighted average of the three model outputs (DNN 0.6 / CNN 0.2 / NLP 0.2) |

### Results (test set)

| Model  | MSE    | MAPE   | MAE   |
|--------|--------|--------|-------|
| DNN    | 10.27  | 10.62% | 2.39  |
| CNN    | 26.53  | 17.29% | 4.03  |
| NLP    | 32.18  | 18.77% | 4.55  |
| Hybrid | 12.99  | 12.00% | 2.72  |

The tabular DNN is the strongest single model; the hybrid ensemble underperforms the DNN alone here, since the weighted blend is dragged down by the weaker CNN/NLP branches.

## Project structure

```
.
├── gpscraper.ipynb              # Scrapes Google Play "Games" category via Playwright + google-play-scraper
├── NLP for Android Games.ipynb  # Text feature engineering + standalone LSTM model on name/description
├── FULL_MODEL.ipynb             # End-to-end pipeline: preprocessing, feature engineering, DNN, CNN, and hybrid ensemble
├── requirements-gpscraper.txt   # Dependencies for the scraper notebook
└── .venv/                       # Local virtual environment (not tracked)
```

### `gpscraper.ipynb`
Collects app IDs from the Google Play "Games" category page with Playwright (headless Chromium, scroll-to-load), then pulls detailed metadata per app via `google-play-scraper` (name, rating, installs, price, description, genre, size, content rating, etc.) into `google_play_games.csv`.

### `NLP for Android Games.ipynb`
Takes the scraped data and:
- Cleans `Number of Rating` / `Installs` and derives the `target` column.
- Engineers text meta-features for name and description (word count, unique word count, stopword count, mean word length, char count, punctuation count).
- Preprocesses text (lowercasing, stopword/punctuation removal, tokenization, lemmatization via NLTK).
- Trains an Embedding + LSTM regression model (Keras/TensorFlow) to predict `target` from the description, saving predictions to `lstm.csv` for later reuse.

### `FULL_MODEL.ipynb`
The main pipeline that ties everything together:
1. **Preprocessing** — cleans raw columns, builds the `target` variable.
2. **Feature engineering** — name/genre/content rating/interactive elements/last update/in-app product pricing/price segmentation.
3. **CNN preprocessing** — loads app icon images, computes RGB-mean features, encodes categorical features with `TargetEncoder`, scales with `MinMaxScaler`.
4. **Models**:
   - **DNN** on scaled tabular features (Dense layers with tanh/relu activations and dropout).
   - **CNN** on icon images (Conv2D + MaxPool2D stack).
   - **NLP** results imported from the LSTM notebook's saved predictions.
5. **Hybrid ensemble** — weighted average of DNN/CNN/NLP predictions, evaluated against each individual model on MSE, MAPE, and MAE.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements-gpscraper.txt
playwright install chromium
```

`FULL_MODEL.ipynb` and `NLP for Android Games.ipynb` additionally require: `tensorflow`, `scikit-learn`, `category_encoders`, `nltk`, `pillow`, `seaborn`, `matplotlib`.

NLTK resources needed at runtime: `punkt`, `wordnet`, `omw-1.4`, `stopwords` (downloaded inline via `nltk.download(...)`).

## Usage

Run the notebooks in order:

1. `gpscraper.ipynb` → produces `google_play_games.csv`.
2. `NLP for Android Games.ipynb` → produces `lstm_results_train.csv` / `lstm_results_test.csv` (LSTM predictions).
3. `FULL_MODEL.ipynb` → loads the tabular data + icon images + LSTM results, trains the DNN and CNN, and builds the final hybrid ensemble.

Note: `FULL_MODEL.ipynb` expects app icons under `Scraping\icons\icon_jpg\` and a preprocessed `data2.csv`, which are produced/curated outside the notebooks included here.
