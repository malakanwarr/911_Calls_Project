# Linear Regression Project: Ecommerce Customer Analysis

## Project Overview
In this project, we analyze customer behavior for an Ecommerce company based in New York City that sells clothing online and also offers in-store style sessions. The company wants to determine whether to focus on their **mobile app** or **website** experience to maximize customer spending. Using **Linear Regression**, we predict **Yearly Amount Spent** based on customer metrics.

The dataset includes the following features:

- **Avg. Session Length**: Average length of in-store style advice sessions (minutes)  
- **Time on App**: Average time spent on the mobile app (minutes)  
- **Time on Website**: Average time spent on the website (minutes)  
- **Length of Membership**: Number of years the customer has been a member  
- **Yearly Amount Spent**: Total yearly spending of the customer (target variable)  
- Additional columns: Email, Address, Avatar (not used in modeling)

---

## Libraries Used
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
```

## Data Exploration

We start by loading the dataset and exploring it:
```python
customers = pd.read_csv('Ecommerce Customers')
customers.head()
customers.info()
customers.describe()
```

We perform exploratory data analysis (EDA) using visualizations:

- Jointplot of Time on Website vs Yearly Amount Spent
- Jointplot of Time on App vs Yearly Amount Spent
- 2D hex plot of Time on App vs Length of Membership
- Pairplot to explore relationships across all numerical features
- Linear model plot of Yearly Amount Spent vs Length of Membership
```python
sns.jointplot(x='Time on Website', y='Yearly Amount Spent', data=customers)
sns.jointplot(x='Time on App', y='Yearly Amount Spent', data=customers)
sns.jointplot(x='Time on App', y='Length of Membership', data=customers, kind='hex')
sns.pairplot(customers)
sns.lmplot(x='Length of Membership', y='Yearly Amount Spent', data=customers)
```

## Training and Testing Data

We select the numerical features as inputs (X) and Yearly Amount Spent as the target (y), then split the data:
```python
X = customers[['Avg. Session Length', 'Time on App', 'Time on Website', 'Length of Membership']]
y = customers['Yearly Amount Spent']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=101)
```

## Linear Regression Model

We create and train a Linear Regression model:
```python
lm = LinearRegression()
lm.fit(X_train, y_train)
```

Print model coefficients:
```python
lm.coef_
# Example output: array([25.98154972, 38.59015875, 0.19040528, 61.27909654])
```

## Predictions and Evaluation

Predict values for the test set and visualize results:
```python
pred = lm.predict(X_test)

sns.scatterplot(x=y_test, y=pred)
plt.xlabel('Y Test')
plt.ylabel('Predicted Y')

```
Evaluate the model:
```python
print('MAE:', metrics.mean_absolute_error(y_test, pred))
print('MSE:', metrics.mean_squared_error(y_test, pred))
print('RMSE:', np.sqrt(metrics.mean_squared_error(y_test, pred)))

```
Residuals:
```python
sns.histplot(y_test - pred, kde=True)
```

## Model Interpretation

Coefficients of the model:
```python
df = pd.DataFrame(lm.coef_, X.columns, columns=['Coefficients'])
```


## Interpretation:

- 1 unit increase in Avg. Session Length → +$25.98 spent
- 1 unit increase in Time on App → +$38.59 spent
- 1 unit increase in Time on Website → +$0.19 spent
- 1 unit increase in Length of Membership → +$61.28 spent

This suggests that Time on App and Length of Membership have the most impact on yearly spending.

## Conclusion

Based on the linear regression analysis:

- Focusing on mobile app improvements could yield higher returns compared to the website.
- Length of Membership is a strong predictor, highlighting the value of customer retention strategies.

This project demonstrates a complete workflow for Linear Regression: data exploration, visualization, training, prediction, evaluation, and coefficient interpretation.
