# AI-ML Assignment 1: Medical Insurance Cost Prediction using Multiple Linear Regression

## Objective
Predict medical insurance charges for customers based on their personal and health-related attributes using a Multiple Linear Regression model.

## Dataset Link
Medical Cost Personal Insurance Dataset (Kaggle): https://www.kaggle.com/datasets/mirichoi0218/insurance

## Libraries Used
- pandas
- numpy
- scikit-learn (sklearn)
- matplotlib

## Methodology
1. Loaded the insurance dataset and inspected the first few records to understand feature distributions.
2. Identified numerical features (age, BMI, children), categorical features (sex, smoker, region), and the target variable (charges).
3. Preprocessed the data by encoding categorical variables using one-hot encoding and keeping numerical variables as-is.
4. Split the data into training (80%) and testing (20%) sets.
5. Built a Multiple Linear Regression model using a pipeline that combines preprocessing and regression.
6. Trained the model on the training set and generated predictions for the test set.
7. Evaluated the model using Mean Absolute Error (MAE), Mean Squared Error (MSE), and R² score, and visualized Actual vs Predicted charges using a scatter plot.

## Results
- Mean Absolute Error (MAE): 4181.19
- Mean Squared Error (MSE): 33596915.85
- R² Score: 0.784

The scatter plot of Actual vs Predicted charges shows that most points lie close to the diagonal line, indicating that the model is able to reasonably approximate the actual insurance charges.

## Conclusion
The Multiple Linear Regression model achieves an R² score of 0.784, indicating a reasonably good fit for the data. The Mean Absolute Error (MAE) of 4181.19 and Mean Squared Error (MSE) of 33596915.85 show that predictions are close to actual charges on average. Smoking status and BMI appear to be strong drivers of medical insurance charges compared to other features like age and region. A limitation of linear regression here is that it assumes linear relationships and may not fully capture complex interactions between health factors (e.g., non-linear effects of BMI or age).

