# Predicting and Explaining Milling Machine Failures

SDC486L Capstone Project, ECPI University
Addison Smith (addsmi1720)

## Overview

Unplanned machine failures cost manufacturers downtime, scrap, and emergency repairs, while replacing parts on a fixed schedule throws away parts that still have useful life. This project uses the AI4I 2020 Predictive Maintenance Dataset to show how process data a milling machine already produces can support maintenance decisions. Neural network models are compared with simpler baselines, tested under three real world operating scenarios, and presented in an interactive Power BI dashboard.

## Research Questions

| Task | Question | Approach |
|---|---|---|
| RQ1 Classification | Can process data predict machine failure well enough to be useful? | Logistic regression baseline vs. optimized feedforward neural network |
| RQ2 Regression | Can torque be estimated from the other signals as a soft sensor? | Linear regression baseline vs. neural network regressor |
| RQ3 Clustering | Do operating regimes exist, and do failures concentrate in some of them? | K means on raw features vs. autoencoder plus k means |

## Dataset

AI4I 2020 Predictive Maintenance Dataset (Matzka, 2020), UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

10,000 records, 14 columns, 339 failures (3.39%) across five failure modes. Inputs are air temperature, process temperature, rotational speed, torque, tool wear, and product quality type (L, M, H). The data is synthetic and was built to reflect real milling machines.

## Repository Contents

| Path | Description |
|---|---|
| `SDC486L_5.2_Final_Project_addsmi1720.ipynb` | Full pipeline: cleaning, EDA, preprocessing, baselines, neural network optimization, clustering, scenario simulation, and exports |
| `ai4i2020.csv` | Source dataset |
| `dashboard_data/` | CSV files the notebook exports for the dashboard (scenario predictions, scenario summary, final model metrics) |
| `dashboard/` | Power BI dashboard (.pbix), five pages and 20 figures, including the scenario toggle page |
| `report/` | Final written report (.docx) with the dashboard figure appendix |
| `presentation/` | Final presentation (.pptx) with speaker notes |
| `requirements.txt` | Python dependencies |

## How to Run

1. Install Python 3.10 or newer.
2. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Start Jupyter from this folder and open the notebook:
   ```
   jupyter notebook SDC486L_5.2_Final_Project_addsmi1720.ipynb
   ```
4. Run all cells. A full run takes about three minutes on a laptop CPU. The notebook reads `ai4i2020.csv` from the same folder and writes the dashboard files to `dashboard_data/`.
5. Open the `.pbix` file in Power BI Desktop and refresh to load the exported data.

Random seeds are fixed (42). Small differences in neural network results can occur across TensorFlow versions and hardware.

## Methods

* **Cleaning:** no missing values or duplicates. Speed and torque outliers were kept because they are real readings, and torque outliers fail 89.9% of the time.
* **Leakage control:** the five failure mode flags and the ID columns were removed from the inputs.
* **Feature engineering:** temperature difference, mechanical power, strain (tool wear times torque), and four tool wear stages.
* **Preprocessing:** Box Cox transform on rotational speed (skew 1.99 to 0.00), one hot encoding, and standardization fit on training data only.
* **Splits:** stratified 80/20 train and test split, with 20% of the training data held out as a validation set for every tuning decision.
* **Optimization:** four network designs compared with early stopping on validation PR AUC and class weights; the decision threshold was tuned on the validation set to maximize F1.

## Results

### RQ1: Failure Prediction (test set, 2,000 records, 68 failures)

| Model | Accuracy | Precision | Recall | F1 | PR AUC | False Alarms |
|---|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.969 | 0.875 | 0.103 | 0.184 | 0.431 | 1 |
| Part 3 neural network (threshold 0.50) | 0.924 | 0.298 | 0.897 | 0.447 | 0.759 | 144 |
| Optimized neural network, 128/64/32 (threshold 0.92) | 0.976 | 0.640 | 0.706 | 0.671 | 0.727 | 27 |

Optimization cut false alarms by 81% and raised F1 from 0.447 to 0.671. The optimized network catches 48 of 68 failures.

### RQ2: Torque Soft Sensor

| Model | MAE (Nm) | RMSE (Nm) | R squared |
|---|---|---|---|
| Linear regression (baseline) | 3.024 | 4.035 | 0.835 |
| Optimized neural network, 32/16 | 3.002 | 4.026 | 0.836 |

The two models tie, so the linear model is the practical choice: one equation that could run in a PLC with nothing to retrain.

### RQ3: Operating Regimes

| Method | Silhouette | Highest Regime Failure Rate | Lift vs. 3.39% Average |
|---|---|---|---|
| K means on raw features | 0.218 | 7.0% | 2.1x |
| Autoencoder plus k means | 0.146 | 11.3% (hot, high torque) | 3.3x |

## Scenario Analysis

Each scenario changes the inputs for all 10,000 records, runs them through the same pipeline and optimized networks, and compares the result with the baseline predictions on the original data.

| Scenario | Change | Machines Flagged | Change vs. Baseline | Hot, High Torque Share | Soft Sensor MAE |
|---|---|---|---|---|---|
| Baseline | None | 371 | | 14.1% | 2.94 |
| 1. Summer heat | Air +3 K, process +2 K | 809 | +118.1% | 59.5% | 3.15 |
| 2. Extended tool life | Tool wear +30 min | 535 | +44.2% | 14.2% | 2.96 |
| 3. Heavier duty mix | Torque +15% | 1,171 | +215.6% | 17.4% | 6.26 |
| Mitigation test | Tool wear capped at 200 min | 315 | 15.1% lower | 14.1% | 2.94 |

Key findings:
* A heavier duty mix is the largest risk. The End of Life flag rate rises from 12.7% to 35.0%, and the torque soft sensor error doubles because none of its inputs show the change in load.
* Summer heat moves 59.5% of machines into the hot, high torque regime. Part of this result is extrapolation, since 2,647 records fall outside the training temperature range.
* Running tools 30 minutes longer raises flagged machines by 44%.
* Changing tools at 200 minutes is the only change tested that lowers risk.
* Low quality (L) products have the highest flag rate in every scenario.

## Recommendations

1. Deploy the optimized classifier as an early warning tool, with technician review before any work order and a quarterly threshold review.
2. Change tools at or before 200 minutes of wear and do not extend the interval.
3. Plan heavy duty jobs as a known risk, with shorter tool intervals and real torque monitoring.
4. Service cooling systems before summer and alarm when the gap between process and air temperature shrinks.
5. Watch the low quality (L) product line first.

## Limitations

* The dataset is synthetic, so results show the method works rather than how a specific plant would perform.
* Class weights make the risk scores useful for ranking but not calibrated probabilities.
* Each scenario changes one factor at a time.
* The summer heat scenario extrapolates beyond the training temperature range.

## Dependencies

Python 3.10+, numpy, pandas, matplotlib, seaborn, scikit-learn, scipy, tensorflow (Keras), and jupyter. Exact minimum versions are listed in `requirements.txt`. Developed and tested with Python 3.12, TensorFlow 2.22, and scikit-learn 1.9. The dashboard requires Power BI Desktop.

## References

Matzka, S. (2020). *AI4I 2020 predictive maintenance dataset* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C

## Author

Addison Smith, BS Information Technology (Software Development, AI/ML and Data Analytics), ECPI University
