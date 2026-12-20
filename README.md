# House Rent Category Prediction Using ANN

Assignment 01 for the Neural Network & Fuzzy System course (10th semester).

I built an Artificial Neural Network that classifies a rental property in Chattogram into one of three rent categories, using only the characteristics of the property.

| Category | Monthly rent (BDT) | Label |
|---|---|---|
| Budget | Below 15,000 | 0 |
| Standard | 15,000 to below 25,000 | 1 |
| Premium | 25,000 and above | 2 |

The category is created from the cleaned `Rent2026` column. No rent column is used as an input feature.

## Files

| File | Description |
|---|---|
| `House_Rent_ANN_Assignment.ipynb` | Full report notebook (code, outputs, charts and observations) |
| `Chattogram_House_Rent_Data_2020_2026.csv` | Dataset (130 raw rows, 19 columns) |

## Workflow

1. **Data cleaning:** removed duplicates, fixed comma-formatted rents, handled invalid text entries and impossible values, and removed rows without a valid `Rent2026` (130 rows -> 106 rows).
2. **EDA:** pie chart, bar chart, histogram, scatter plot, line chart and correlation heatmap.
3. **Preprocessing:** stratified 80:20 split (`random_state=42`), median/most-frequent imputation, one-hot encoding of `Area` and `PropertyType`, and Min-Max scaling. Everything is fitted on training data only.
4. **Model:** Dense(16, ReLU) -> Dense(8, ReLU) -> Dense(3, Softmax), trained with Sparse Categorical Cross-Entropy for 100 epochs, batch size 8, 20% validation split.
5. **Comparison:** the same network trained with SGD and with Adam, evaluated with accuracy, macro precision, recall and F1-score, classification reports, confusion matrices and learning curves.

## Results (test set, 22 properties)

| Optimizer | Test loss | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|
| SGD | 0.791 | 0.682 | 0.694 | 0.700 | 0.696 |
| Adam | 0.859 | 0.727 | 0.806 | 0.683 | 0.715 |

Adam learned faster but started to overfit after the first epochs. The dataset is small, so these numbers can change a little between runs and between environments.

## How to run

1. Open the notebook in Google Colab (or Jupyter).
2. Upload `Chattogram_House_Rent_Data_2020_2026.csv` to the same session or folder.
3. Run all cells from top to bottom.

Requirements: Python 3, pandas, numpy, matplotlib, seaborn, scikit-learn, TensorFlow/Keras.
