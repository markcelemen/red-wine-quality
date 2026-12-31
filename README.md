# Red Wine Quality Prediction

Predicting red wine quality scores from physicochemical properties using regression models.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/19MYS1AYFgDlqbK3xlmgkRuCuv-jN9OcD?usp=sharing)

## Dataset

[Red Wine Quality (Cortez et al., 2009)](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009): 1,599 rows with 11 numeric features and a `quality` score (3 to 8 in this data). After removing 240 duplicate rows, 1,359 remain.

## Workflow

1. Data cleaning (missing values, duplicates, outlier checks)
2. Exploratory data analysis
3. 80/20 stratified train/test split
4. Preprocessing (log transform for 5 highly skewed features, robust scaling for all)
5. Feature engineering (bound sulfur dioxide, alcohol and volatile acidity interaction)
6. Model comparison with 5-fold cross-validation
7. Random Forest hyperparameter tuning and test set evaluation

## Results

Two feature sets were compared: the original 11 features, and the original 11 plus 2 engineered features. The engineered features did not meaningfully change performance, so the final model uses the original 11.

Cross-validation with the original features, before tuning:

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Random Forest | 0.649 | 0.497 | 0.378 |
| SVR | 0.662 | 0.500 | 0.354 |
| Gradient Boosting | 0.664 | 0.514 | 0.350 |
| Linear Regression | 0.676 | 0.523 | 0.326 |
| Decision Tree | 0.900 | 0.606 | -0.198 |

Tuning lowered the Random Forest cross-validation RMSE to 0.644.

Tuned Random Forest on the test set: **RMSE 0.608, MAE 0.473, R² 0.450**

## Key findings

- About 82% of wines are rated 5 or 6.
- Alcohol has the strongest positive correlation with quality (r = 0.480).
- Volatile acidity has the strongest negative correlation (r = -0.395).
- The model tends to pull predictions toward the middle scores on a few sample inputs.

## Next steps

- Put preprocessing and the model in one `Pipeline`, so scaling is fitted within each cross-validation fold.
- Try Extra Trees or XGBoost.
- Improve predictions for rare scores (3, 4, 7, 8), for example with sample weights.
- Check the error for each quality score, not only the overall RMSE, MAE and R².
- Use permutation importance to see which features the model relies on.
- Try classification (low, average, high) and compare it with regression.

## How to run

```bash
git clone https://github.com/markcelemen/red-wine-quality.git
cd red-wine-quality
pip install pandas numpy matplotlib seaborn "scikit-learn>=1.4" jupyter
jupyter notebook red_wine_quality.ipynb
```
