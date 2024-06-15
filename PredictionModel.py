# %% [markdown]
# <h1>Import Libraries</h1>

# %%
#Βιβλιοθήκες
import pandas as pd;
import numpy as np;
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import pycountry;
from sklearn.model_selection import train_test_split
import missingno as msno
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge, Lasso
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
import xgboost as xgb

# %% [markdown]
# <h1>Load and Display Dataset</h1>

# %%
#Φόρτωση των δεδομένων
csv_file_path = 'C:\\Users\\30698\\Documents\\Μαθήματα\\Διπλωματική Εργασία\\DataSet\\newMasterThesisDataSet.csv'
data = pd.read_csv(csv_file_path)

# %%
#Εμφάνιση των δεδομένων
data.info()
data.columns
data.shape

# %%
#Τυπώνουμε κάποιες τυχαίες γραμμές ούτως ώστε να ελέγξουμε τα δεδομένα πριν την επεξεργασία τους
print("Οι πρώτες Δέκα γραμμές του συνόλου δεδομένων")
print(data.head(10))

print("Οι τελευταίες Δέκα γραμμές του συνόλου δεδομένων")
print(data.tail(10))

print("Εμφάνιση του τύπου δεδομένων της εκάστοτε στήλης")
print(data.dtypes)

# %% [markdown]
# <h1>Data Preprocessing</h1>

# %% [markdown]
# <h3>Data Cleaning</h3>

# %% [markdown]
# - Remove columns that are not useful

# %%
data.drop('Time Code', axis=1, inplace=True)
data.drop('Country Code', axis=1, inplace=True)

# %% [markdown]
# - Rename the columns to make the names more understandable

# %%
data.rename(columns=lambda x: x.split(' [')[0], inplace=True)
#Εδω θα χρειαστει να κανω print τα values για να δείξω την αλλαγή των ονομάτων

# %% [markdown]
# - Check the values of the Country Name column because some odd data were observed in the csv preview

# %%
countriesBeforeEdit = data['Country Name'].unique()
print(countriesBeforeEdit)
len(countriesBeforeEdit)

# %% [markdown]
# - Create a function to exclude rows that do not match to a real country

# %%
def is_valid_country(name):
    if pd.isna(name):
        return False
    try:
        #if the country name is valid
        pycountry.countries.lookup(name)
        return True
    except LookupError:
        #if the country is not found, return False
        return False
    

data = data[data['Country Name'].apply(is_valid_country)]

countriesAfterEdit = data['Country Name'].unique()
print(countriesAfterEdit)
len(countriesAfterEdit)

# %% [markdown]
# - Replace the values ".." and "0" with NaN to facilitate the processing of missing data

# %%
data.replace('..', pd.NA, inplace=True)
data.replace('0', pd.NA, inplace=True)

# %% [markdown]
# - Calculate the number of missing values per year and line and sort the years by the number of missing values

# %%
mean_missing_per_year = data.groupby('Time').apply(lambda x: x.isnull().mean().mean()).sort_values(ascending=False)

#Display the list of years by percentage of missing values per column
mean_missing_per_year

# Graphic representation
plt.figure(figsize=(40,7))
mean_missing_per_year.plot(kind='bar', color='skyblue')
plt.title('Απουσιάζουσες Τιμές ανά Έτος')
plt.xlabel('Έτος')
plt.ylabel('Μέσος Όρος Απουσιάζουσων Τιμών')
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# %% [markdown]
# - Set the threshold for the acceptable percentage of missing values per line and year

# %%
row_absent_limit = 0.35 #35%

# Search for values that exceed the specified limit
rows_to_exclude = mean_missing_per_year[ mean_missing_per_year > row_absent_limit].index.tolist()

# Display the values above
print(rows_to_exclude)

# Remove the above values from the dataframe
cleaned_data = data[~data['Time'].isin(rows_to_exclude)]

# %% [markdown]
# - Calculate the missing values per column

# %%
column_missing_values = cleaned_data.isnull().mean().sort_values(ascending=False)

# Display the number of missing values for each column
column_missing_values

# Graphic representation
plt.figure(figsize=(40,7))
column_missing_values.plot(kind='bar', color='purple')
plt.title('Απουσιάζουσες Τιμές ανά Στήλη')
plt.xlabel('Στήλη')
plt.ylabel('Μέσος Όρος Απουσιάζουσων Τιμών')
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# %% [markdown]
# - Set the threshold for the acceptable percentage of missing values per column

# %%
column_absent_limit = 0.47 #47%

#Search for values that exceed the specified limit
columns_to_exclude = column_missing_values[column_missing_values > column_absent_limit].index.tolist()

# Display the values above
columns_to_exclude

# Remove the above values from the dataframe
cleaned_data = cleaned_data.drop(columns=columns_to_exclude)

# Display the remaining columns of the dataset
remaining_columns = cleaned_data.columns.tolist()
remaining_columns

# %%
# Calculate the mean missing values for each country
mean_missing_per_country = cleaned_data.groupby('Country Name').apply(lambda x: x.isnull().mean().mean()).sort_values(ascending=False)

#Display the list of years by percentage of missing values per column
mean_missing_per_country

# Graphic representation
plt.figure(figsize=(40,7))
mean_missing_per_country.plot(kind='bar', color='skyblue')
plt.title('Απουσιάζουσες Τιμές ανά Χώρα')
plt.xlabel('Έτος')
plt.ylabel('Μέσος Όρος Απουσιάζουσων Τιμών')
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# %%
# Set a threshold for acceptable missing values
country_absent_limit = 0.35  #35%

# Identify countries that exceed the missing value limit
countries_to_exclude = mean_missing_per_country[mean_missing_per_country > country_absent_limit].index.tolist()

# Display the countries to be excluded
print("Countries to be excluded:", countries_to_exclude)

# Remove the identified countries from the dataframe
cleaned_data = cleaned_data[~cleaned_data['Country Name'].isin(countries_to_exclude)]


# %% [markdown]
# - Graphically analyse the missingness of the data

# %%
#Visualize missing values as a matrix for the cleaned_data DataFrame
# Group the data by 'Time' and calculate the mean nullity for each column.
mean_missing_per_column = cleaned_data.groupby('Time').apply(lambda x: x.isnull().mean())

# Visualize missing values using the cleaned_data DataFrame but sorted by the average nullity of columns in descending order of missing data
sorted_columns = mean_missing_per_column.mean().sort_values(ascending=False).index
sorted_data = cleaned_data[sorted_columns]
print(mean_missing_per_column.columns)

msno.matrix(sorted_data)

# %%
msno.dendrogram(sorted_data)

# %%
#Visualize the number of missing values as a bar chart 
msno.bar(sorted_data)

# %%
#Correlation between the missing value in each column
msno.heatmap(sorted_data) 

# %% [markdown]
# - Convert all columns that should be numeric but are 'object' type to float
# 

# %%
numeric_columns = cleaned_data.columns.drop(['Time', 'Country Name'])  # Excluding non-numeric columns
cleaned_data[numeric_columns] = cleaned_data[numeric_columns].apply(pd.to_numeric, errors='coerce')
cleaned_data.info()

# %% [markdown]
# - Custom Imputation

# %%
# Replace pd.NA with np.nan because im getting an error 
copy_cleaned_data = cleaned_data.fillna(np.nan) #μάλλον να το κάνω έτσι εξαρχής στις μηδενικές ή κενές τιμές για να μην τρωω error εδω

copy_cleaned_data = cleaned_data.groupby(cleaned_data['Country Name']).transform(lambda x: x.fillna(x.mean()))

# Insert 'Country Name' back at the first position
copy_cleaned_data.insert(0, 'Country Name', cleaned_data['Country Name'])

print(copy_cleaned_data)


# %%
# Check if any null values remain
if copy_cleaned_data.isnull().any().any():
    print("Some NaNs remain after imputation and row removal, requiring further handling.")
else:
    print("All rows with completely empty columns have been successfully removed.")


# %% [markdown]
# - Visualization after imputation

# %%
#Visualize missing values as a matrix for the cleaned_data DataFrame
# Group the data by 'Time' and calculate the mean nullity for each column.
mean_missing_per_column = copy_cleaned_data.groupby('Time').apply(lambda x: x.isnull().mean())

# Visualize missing values using the cleaned_data DataFrame but sorted by the average nullity of columns in descending order of missing data
sorted_columns = mean_missing_per_column.mean().sort_values(ascending=False).index
sorted_data = copy_cleaned_data[sorted_columns]
print(mean_missing_per_column.columns)

msno.matrix(sorted_data)

# %%
# #Visualize the number of missing values as a bar chart 
# msno.bar(sorted_data)

# %% [markdown]
# - Calculate Missing Values Per Country and Column

# %%
# Calculate the percentage of NaNs for each column in each country
country_column_nan = copy_cleaned_data.groupby('Country Name').apply(lambda x: x.isnull().mean())

# Filter to find columns where the percentage of NaNs is 1 (100% missing)
completely_missing = country_column_nan[country_column_nan == 1.0].dropna(how='all', axis=1)

print("Columns with 100% missing data per country:")
print(completely_missing)


# %%
# Heatmap of the missing data percentage
plt.figure(figsize=(10, 8))
sns.heatmap(country_column_nan, annot=True, cmap='viridis', cbar_kws={'label': 'Fraction of missing data'})
plt.title('Missing Data Percentage by Country and Column')
plt.show()


# %%
# Identify the rows that have at least one column completely empty
rows_to_delete = copy_cleaned_data.apply(lambda x: any(x[completely_missing.columns].isnull()), axis=1)

# Remove these rows from the dataset
cleaned_data_final = copy_cleaned_data[~rows_to_delete]

# %%
# Check again for remaining NaNs to ensure complete cleaning
if cleaned_data_final.isnull().any().any():
    print("Some NaNs remain after row removal, requiring further handling.")
else:
    print("All rows with completely empty columns have been successfully removed.")

# %%
# save copy_cleaned_data into an excel file
cleaned_data_final.to_excel('cleaned_data_final.xlsx', sheet_name='cleaned_data_final', index=False)

# %% [markdown]
# <h1>Feature Selection and Scaling</h1>

# %% [markdown]
# 1. Prepare data for feature selection

# %%
# Defining the features and target variables
X = cleaned_data_final.drop('CO2 emissions (kt)', axis=1)
y = cleaned_data_final['CO2 emissions (kt)']

# Label encode 'Country Name'
label_encoder = LabelEncoder() 
X['Country Name'] = label_encoder.fit_transform(X['Country Name'])

# %% [markdown]
# 2. Split the original dataset into training, validation, and test sets

# %%
# Split the data into training and temporary sets
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)

# Split the temporary set into validation and test sets
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# %% [markdown]
# 3. Select features using different methods and trasform the training, validation and test sets using the same scaling parameters

# %% [markdown]
# - Mutual Information:

# %%
# Method 1: SelectKBest with mutual_info_regression
mi_selector = SelectKBest(mutual_info_regression, k=10)
X_train_mi_selected = mi_selector.fit_transform(X_train, y_train)
X_val_mi_selected = mi_selector.transform(X_val)
X_test_mi_selected = mi_selector.transform(X_test)
mi_selected_features = X_train.columns[mi_selector.get_support()]


# %% [markdown]
# - Tree-based Feature Importance
# 

# %%
# Method 2: Tree-based feature importance
rf = RandomForestRegressor(random_state=42)
rf.fit(X_train, y_train)
feature_importances = rf.feature_importances_
importances_df = pd.DataFrame({'Feature': X_train.columns, 'Importance': feature_importances})
importances_df = importances_df.sort_values(by='Importance', ascending=False).head(10)
tree_selected_features = importances_df['Feature'].values

X_train_tree_selected = X_train[tree_selected_features]
X_val_tree_selected = X_val[tree_selected_features]
X_test_tree_selected = X_test[tree_selected_features]


# %% [markdown]
# - Recursive Feature Elimination (RFE)

# %%
# Method 3: Recursive Feature Elimination (RFE)
model = LinearRegression()
rfe_selector = RFE(model, n_features_to_select=10, step=1)
rfe_selector = rfe_selector.fit(X_train, y_train)
rfe_selected_features = X_train.columns[rfe_selector.support_]

X_train_rfe_selected = rfe_selector.transform(X_train)
X_val_rfe_selected = rfe_selector.transform(X_val)
X_test_rfe_selected = rfe_selector.transform(X_test)

# %% [markdown]
# 4. Scale the selected features

# %%
scaler = StandardScaler()

# %% [markdown]
# - Mutual Information selected features

# %%
X_mi_scaled = scaler.fit_transform(X[mi_selected_features])
X_train_mi_scaled = scaler.fit_transform(X_train_mi_selected)
X_val_mi_scaled = scaler.transform(X_val_mi_selected)
X_test_mi_scaled = scaler.transform(X_test_mi_selected)

# %% [markdown]
# - Tree-based selected features

# %%
X_tree_scaled = scaler.fit_transform(X[tree_selected_features])
X_train_tree_scaled = scaler.fit_transform(X_train_tree_selected)
X_val_tree_scaled = scaler.transform(X_val_tree_selected)
X_test_tree_scaled = scaler.transform(X_test_tree_selected)

# %% [markdown]
# - RFE selected features

# %%
X_rfe_scaled = scaler.fit_transform(X[rfe_selected_features])
X_train_rfe_scaled = scaler.fit_transform(X_train_rfe_selected)
X_val_rfe_scaled = scaler.transform(X_val_rfe_selected)
X_test_rfe_scaled = scaler.transform(X_test_rfe_selected)

# %%
# Output the selected features
print("\nSelected Features (Mutual Information):\n", mi_selected_features)
print("\nSelected Features (Tree-based):\n", tree_selected_features)
print("\nSelected Features (RFE):\n", rfe_selected_features)

# %% [markdown]
# <h1>Model Training and Evaluation Setup</h1>

# %% [markdown]
# 1. Initialize the models

# %%
lr = LinearRegression()
rf = RandomForestRegressor(random_state=40)
gb = GradientBoostingRegressor(random_state=40)
xgboost = xgb.XGBRegressor(random_state=40)
ridge = Ridge(random_state=40)
lasso = Lasso(random_state=40)
dt = DecisionTreeRegressor(random_state=40)

# %%
# Print initialized models
print("Models initialized:")
print("Linear Regression:", lr)
print("Random Forest Regressor:", rf)
print("Gradient Boosting Regressor:", gb)
print("XGBoost Regressor:", xgboost)
print("Ridge Regression:", ridge)
print("Lasso Regression:", lasso)
print("Decision Tree Regressor:", dt)

# %% [markdown]
# 2. Create an Evaluation Function

# %%
def evaluate_model(model, X_train, y_train, X_val, y_val):
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    
    train_mse = mean_squared_error(y_train, y_train_pred)
    val_mse = mean_squared_error(y_val, y_val_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    val_r2 = r2_score(y_val, y_val_pred)
    
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Validation MSE: {val_mse:.4f}")
    print(f"Training R2: {train_r2:.4f}")
    print(f"Validation R2: {val_r2:.4f}")

# %% [markdown]
# 3. Create a cross-validation function

# %%
def cross_validation_model(model, X, y, cv=5):
    mse_scores = -cross_val_score(model, X, y, cv=cv, scoring='neg_mean_squared_error')
    r2_scores = cross_val_score(model, X, y, cv=cv, scoring='r2')
    
    print(f"Cross-Validation MSE: {mse_scores.mean():.4f} ± {mse_scores.std():.4f}")
    print(f"Cross-Validation R2: {r2_scores.mean():.4f} ± {r2_scores.std():.4f}")

    return mse_scores, r2_scores

# %% [markdown]
# <h1>Model Training and Initial Evaluation</h1>

# %% [markdown]
# 1. Linear Regression

# %% [markdown]
# - Mutual Information Selected Feautures

# %%
# Evaluate Linear Regression
print("\nLinear Regression (Mutual Information):")
evaluate_model(lr, X_train_mi_scaled, y_train, X_val_mi_scaled, y_val)

# %% [markdown]
# - Tree Based Selected Feautured

# %%
# Evaluate Linear Regression
print("\nLinear Regression (Tree-based):")
evaluate_model(lr, X_train_tree_scaled, y_train, X_val_tree_scaled, y_val)

# %% [markdown]
# - RFE Selected Features

# %%
# Evaluate Linear Regression
print("\nLinear Regression (RFE):")
evaluate_model(lr, X_train_rfe_scaled, y_train, X_val_rfe_scaled, y_val)

# %% [markdown]
# 2. Random Forest Regressor

# %% [markdown]
# - Mutual Information Selected Feautures

# %%
# Evaluate Random Forest
print("\nRandom Forest (Mutual Information):")
evaluate_model(rf, X_train_mi_scaled, y_train, X_val_mi_scaled, y_val)

# %% [markdown]
# - Tree Based Selected Feautured

# %%
# Evaluate Random Forest
print("\nRandom Forest (Tree-based):")
evaluate_model(rf, X_train_tree_scaled, y_train, X_val_tree_scaled, y_val)

# %% [markdown]
# - RFE Selected Features

# %%
# Evaluate Random Forest
print("\nRandom Forest (RFE):")
evaluate_model(rf, X_train_rfe_scaled, y_train, X_val_rfe_scaled, y_val)

# %% [markdown]
# 3. Gradient Boosting Regressor

# %% [markdown]
# - Mutual Information Selected Feautures

# %%
# Evaluate Gradient Boosting
print("\nGradient Boosting (Mutual Information):")
evaluate_model(gb, X_train_mi_scaled, y_train, X_val_mi_scaled, y_val)

# %% [markdown]
# - Tree Based Selected Feautured

# %%
# Evaluate Gradient Boosting
print("\nGradient Boosting (Tree-based):")
evaluate_model(gb, X_train_tree_scaled, y_train, X_val_tree_scaled, y_val)

# %% [markdown]
# - RFE Selected Features

# %%
# Evaluate Gradient Boosting
print("\nGradient Boosting (RFE):")
evaluate_model(gb, X_train_rfe_scaled, y_train, X_val_rfe_scaled, y_val)

# %% [markdown]
# 4. XGBoost

# %% [markdown]
# - Mutual Information Selected Feautures

# %%
# Evaluate XGBoost
print("\nXGBoost (Mutual Information)")
evaluate_model(xgboost, X_train_mi_scaled, y_train, X_val_mi_scaled, y_val)

# %% [markdown]
# - Tree Based Selected Feautured

# %%
# Evaluate XGBoost
print("\nXGBoost (Tree-based)")
evaluate_model(xgboost, X_train_tree_scaled, y_train, X_val_tree_scaled, y_val)

# %% [markdown]
# - RFE Selected Features

# %%
# Evaluate XGBoost
print("\nXGBoost (RFE)")
evaluate_model(xgboost, X_train_rfe_scaled, y_train, X_val_rfe_scaled, y_val)

# %% [markdown]
#  5. Ridge Regression

# %% [markdown]
# - Mutual Information Selected Feautures

# %%
ridge = Ridge()
print("\nRidge Regression (Mutual Information):")
evaluate_model(ridge, X_train_mi_scaled, y_train, X_val_mi_scaled, y_val)

# %% [markdown]
# - Tree Based Selected Feautured

# %%
print("\nRidge Regression (Tree-based):")
evaluate_model(ridge, X_train_tree_scaled, y_train, X_val_tree_scaled, y_val)

# %% [markdown]
# - RFE Selected Features

# %%
print("\nRidge Regression (RFE):")
evaluate_model(ridge, X_train_rfe_scaled, y_train, X_val_rfe_scaled, y_val)

# %% [markdown]
# 6. Lasso Regression

# %% [markdown]
# - Mutual Information Selected Feautures

# %%
print("\nLasso Regression (Mutual Information):")
evaluate_model(lasso, X_train_mi_scaled, y_train, X_val_mi_scaled, y_val)

# %% [markdown]
# - Tree Based Selected Feautured

# %%
print("\nLasso Regression (Tree-based):")
evaluate_model(lasso, X_train_tree_scaled, y_train, X_val_tree_scaled, y_val)

# %% [markdown]
# - RFE Selected Features

# %%
print("\nLasso Regression (RFE):")
evaluate_model(lasso, X_train_rfe_scaled, y_train, X_val_rfe_scaled, y_val)

# %% [markdown]
# 7. Decision Tree Regressor

# %% [markdown]
# - Mutual Information Selected Feautures

# %%
print("\nDecision Tree Regressor (Mutual Information):")
evaluate_model(dt, X_train_mi_scaled, y_train, X_val_mi_scaled, y_val)

# %% [markdown]
# - Tree Based Selected Feautured

# %%
print("\nDecision Tree Regressor (Tree-based):")
evaluate_model(dt, X_train_tree_scaled, y_train, X_val_tree_scaled, y_val)

# %% [markdown]
# - RFE Selected Features

# %%
print("\nDecision Tree Regressor (RFE):")
evaluate_model(dt, X_train_rfe_scaled, y_train, X_val_rfe_scaled, y_val)

# %% [markdown]
# <h1>Cross-Validation to Select the Best Model</h1>

# %% [markdown]
# 1. Linear Regression with Tree-based Features

# %%
print("\nLinear Regression (Tree-based):")
mse_lr, r2_lr = cross_validation_model(lr, X_train_tree_scaled, y_train)

# %% [markdown]
# 2. Random Forest with Mutual Information Features

# %%
print("\nRandom Forest (Mutual Information):")
mse_rf, r2_rf = cross_validation_model(rf, X_train_mi_scaled, y_train)

# %% [markdown]
# 3. Gradient Boosting with Mutual Information Features

# %%
print("\nGradient Boosting (Mutual Information):")
mse_gb, r2_gb = cross_validation_model(gb, X_train_mi_scaled, y_train)

# %% [markdown]
# 4. XGBoost with Mutual Information Features

# %%
print("\nXGBoost (Mutual Information Features):")
mse_xgb, r2_xgb = cross_validation_model(xgboost, X_train_mi_scaled, y_train)

# %% [markdown]
# 5. Ridge Regression with Tree-Based Features

# %%
print("\nRidge Regression (Tree-based):")
mse_ridge, r2_ridge = cross_validation_model(ridge, X_train_tree_scaled, y_train)

# %% [markdown]
# 6. Lasso Reggression with Tree-Based Features

# %%
print("\nLasso Regression (Tree-based):")
mse_lasso, r2_lasso = cross_validation_model(lasso, X_train_tree_scaled, y_train)

# %% [markdown]
# 7. Decision Tree Regression with Mutual Informmation Features

# %%
print("\nDecision Tree Regressor (Mutual Information):")
mse_dt, r2_dt = cross_validation_model(dt, X_train_mi_scaled, y_train)

# %% [markdown]
# <h1>Train All Models</h1>

# %% [markdown]
# 1. Linear Regression with Tree-based Features

# %%
# Test the model on the test set
y_test_pred_lr = lr.predict(X_test_tree_scaled)
test_mse_lr = mean_squared_error(y_test, y_test_pred_lr)
test_r2_lr = r2_score(y_test, y_test_pred_lr)

print(f"Test MSE: {test_mse_lr:.4f}")
print(f"Test R2: {test_r2_lr:.4f}")

# %% [markdown]
# 2. Random Forest with Mutual Information Features

# %%
# Define the parameter grid for Random Forest
param_grid_rf = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'bootstrap': [True, False]
}

# %%
# Initialize GridSearchCV for Random Forest
grid_search_rf = GridSearchCV(estimator=rf, param_grid=param_grid_rf, cv=3, scoring='r2', n_jobs=-1, verbose=2)

# %%
# Fit the model
grid_search_rf.fit(X_train_mi_scaled, y_train)

# %%
# Get the best parameters and best model
best_params_rf = grid_search_rf.best_params_
best_model_rf = grid_search_rf.best_estimator_

print(f"Best Parameters for Random Forest: {best_params_rf}")

# %%
# Test the best model on the test set
y_test_pred_rf = best_model_rf.predict(X_test_mi_scaled)
test_mse_rf = mean_squared_error(y_test, y_test_pred_rf)
test_r2_rf = r2_score(y_test, y_test_pred_rf)

print(f"Test MSE: {test_mse_rf:.4f}")
print(f"Test R2: {test_r2_rf:.4f}")


# %% [markdown]
# 3. Gradient Boosting with Mutual Information Features

# %%
# Define the parameter grid for Gradient Boosting
param_grid_gb = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 4, 5]
}

# %%
# Initialize GridSearchCV for Gradient Boosting
grid_search_gb = GridSearchCV(estimator=gb, param_grid=param_grid_gb, cv=3, scoring='r2', n_jobs=-1, verbose=2)

# %%
# Fit the model
grid_search_gb.fit(X_train_mi_scaled, y_train)

# %%
# Get the best parameters and best model
best_params_gb = grid_search_gb.best_params_
best_model_gb = grid_search_gb.best_estimator_

print(f"Best Parameters for Gradient Boosting: {best_params_gb}")

# %%
# Test the best model on the test set
y_test_pred_gb = best_model_gb.predict(X_test_mi_scaled)
test_mse_gb = mean_squared_error(y_test, y_test_pred_gb)
test_r2_gb = r2_score(y_test, y_test_pred_gb)

print(f"Test MSE: {test_mse_gb:.4f}")
print(f"Test R2: {test_r2_gb:.4f}")

# %% [markdown]
# 4. XGBoost with Mutual Information Features

# %%
# Define the parameter grid for XGBoost
param_grid_xgb = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 4, 5],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0]
}

# %%
# Initialize GridSearchCV for XGBoost
grid_search_xgb = GridSearchCV(estimator=xgboost, param_grid=param_grid_xgb, cv=3, scoring='r2', n_jobs=-1, verbose=2)

# %%
# Fit the model
grid_search_xgb.fit(X_train_mi_scaled, y_train)

# %%
# Get the best parameters and best model
best_params_xgb = grid_search_xgb.best_params_
best_model_xgb = grid_search_xgb.best_estimator_

print(f"Best Parameters for XGBoost: {best_params_xgb}")

# %%
# Test the best model on the test set
y_test_pred_xgb = best_model_xgb.predict(X_test_mi_scaled)
test_mse_xgb = mean_squared_error(y_test, y_test_pred_xgb)
test_r2_xgb = r2_score(y_test, y_test_pred_xgb)

print(f"Test MSE: {test_mse_xgb:.4f}")
print(f"Test R2: {test_r2_xgb:.4f}")

# %% [markdown]
# 5. Ridge Regression with Tree-based Feature

# %%
# Define the parameter grid for Ridge Regression
param_grid_ridge = {
    'alpha': [0.1, 1.0, 10.0]
}

# %%
# Initialize GridSearchCV for Ridge Regression
grid_search_ridge = GridSearchCV(estimator=ridge, param_grid=param_grid_ridge, cv=3, scoring='r2', n_jobs=-1, verbose=2)

# %%
# Fit the model
grid_search_ridge.fit(X_train_tree_scaled, y_train)

# %%
# Get the best parameters and best model
best_params_ridge = grid_search_ridge.best_params_
best_model_ridge = grid_search_ridge.best_estimator_

print(f"Best Parameters for Ridge Regression: {best_params_ridge}")

# %%
# Test the best model on the test set
y_test_pred_ridge = best_model_ridge.predict(X_test_tree_scaled)
test_mse_ridge = mean_squared_error(y_test, y_test_pred_ridge)
test_r2_ridge = r2_score(y_test, y_test_pred_ridge)

print(f"Test MSE: {test_mse_ridge:.4f}")
print(f"Test R2: {test_r2_ridge:.4f}")

# %% [markdown]
# 6. Lasso Regression with Tree-based Features

# %%
# Define the parameter grid for Lasso Regression
param_grid_lasso = {
    'alpha': [0.01, 0.1, 1.0]
}

# %%
# Initialize GridSearchCV for Lasso Regression
grid_search_lasso = GridSearchCV(estimator=lasso, param_grid=param_grid_lasso, cv=3, scoring='r2', n_jobs=-1, verbose=2)

# %%
# Fit the model
grid_search_lasso.fit(X_train_tree_scaled, y_train)

# %%
# Get the best parameters and best model
best_params_lasso = grid_search_lasso.best_params_
best_model_lasso = grid_search_lasso.best_estimator_

print(f"Best Parameters for Lasso Regression: {best_params_lasso}")

# %%
# Test the best model on the test set
y_test_pred_lasso = best_model_lasso.predict(X_test_tree_scaled)
test_mse_lasso = mean_squared_error(y_test, y_test_pred_lasso)
test_r2_lasso = r2_score(y_test, y_test_pred_lasso)

print(f"Test MSE: {test_mse_lasso:.4f}")
print(f"Test R2: {test_r2_lasso:.4f}")

# %% [markdown]
# 7. Decision Tree Regressor with Mutual Information Features

# %%
# Define the parameter grid for Decision Tree
param_grid_dt = {
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# %%
# Initialize GridSearchCV for Decision Tree Regressor
grid_search_dt = GridSearchCV(estimator=dt, param_grid=param_grid_dt, cv=3, scoring='r2', n_jobs=-1, verbose=2)

# %%
# Fit the model
grid_search_dt.fit(X_train_mi_scaled, y_train)

# %%
# Get the best parameters and best model
best_params_dt = grid_search_dt.best_params_
best_model_dt = grid_search_dt.best_estimator_

print(f"Best Parameters for Decision Tree: {best_params_dt}")

# %%
# Test the best model on the test set
y_test_pred_dt = best_model_dt.predict(X_test_mi_scaled)
test_mse_dt = mean_squared_error(y_test, y_test_pred_dt)
test_r2_dt = r2_score(y_test, y_test_pred_dt)

print(f"Test MSE: {test_mse_dt:.4f}")
print(f"Test R2: {test_r2_dt:.4f}")

# %% [markdown]
# <h1>Compare the Models and Select the Best One</h1>

# %% [markdown]
# 1. Scatter Plot with Regression Line

# %%
# Create a figure with 2x2 subplots for scatter plots with regression line
fig, axes = plt.subplots(3, 3, figsize=(20, 18))

# Linear Regression
axes[0, 0].scatter(y_test, y_test_pred_lr, alpha=0.7)
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle='--', color='k', lw=2)
axes[0, 0].set_xlabel('Actual CO2 Emissions')
axes[0, 0].set_ylabel('Predicted CO2 Emissions')
axes[0, 0].set_title('Actual vs Predicted CO2 Emissions (Linear Regression)')

# Random Forest
axes[0, 1].scatter(y_test, y_test_pred_rf, alpha=0.7)
axes[0, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle='--', color='k', lw=2)
axes[0, 1].set_xlabel('Actual CO2 Emissions')
axes[0, 1].set_ylabel('Predicted CO2 Emissions')
axes[0, 1].set_title('Actual vs Predicted CO2 Emissions (Random Forest)')

# Gradient Boosting
axes[1, 0].scatter(y_test, y_test_pred_gb, alpha=0.7)
axes[1, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle='--', color='k', lw=2)
axes[1, 0].set_xlabel('Actual CO2 Emissions')
axes[1, 0].set_ylabel('Predicted CO2 Emissions')
axes[1, 0].set_title('Actual vs Predicted CO2 Emissions (Gradient Boosting)')

# XGBoost
axes[1, 1].scatter(y_test, y_test_pred_xgb, alpha=0.7)
axes[1, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle='--', color='k', lw=2)
axes[1, 1].set_xlabel('Actual CO2 Emissions')
axes[1, 1].set_ylabel('Predicted CO2 Emissions')
axes[1, 1].set_title('Actual vs Predicted CO2 Emissions (XGBoost)')

# Ridge Regression
axes[1, 1].scatter(y_test, y_test_pred_ridge, alpha=0.7)
axes[1, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle='--', color='k', lw=2)
axes[1, 1].set_xlabel('Actual CO2 Emissions')
axes[1, 1].set_ylabel('Predicted CO2 Emissions')
axes[1, 1].set_title('Actual vs Predicted CO2 Emissions (Ridge Regression)')

# Lasso Regression
axes[1, 2].scatter(y_test, y_test_pred_lasso, alpha=0.7)
axes[1, 2].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle='--', color='k', lw=2)
axes[1, 2].set_xlabel('Actual CO2 Emissions')
axes[1, 2].set_ylabel('Predicted CO2 Emissions')
axes[1, 2].set_title('Actual vs Predicted CO2 Emissions (Lasso Regression)')

# Decision Tree
axes[2, 0].scatter(y_test, y_test_pred_dt, alpha=0.7)
axes[2, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle='--', color='k', lw=2)
axes[2, 0].set_xlabel('Actual CO2 Emissions')
axes[2, 0].set_ylabel('Predicted CO2 Emissions')
axes[2, 0].set_title('Actual vs Predicted CO2 Emissions (Decision Tree)')

# Hide unused subplots
axes[2, 1].axis('off')
axes[2, 2].axis('off')

# Adjust layout
plt.tight_layout()
plt.show()


# %% [markdown]
# 2. Residual Plot

# %%
# Residual Plot for All Models
# Create a figure with 3x3 subplots for residual plots
fig, axes = plt.subplots(3, 3, figsize=(20, 18))

# Linear Regression
axes[0, 0].scatter(y_test, y_test_pred_lr - y_test, alpha=0.7)
axes[0, 0].hlines(0, y_test.min(), y_test.max(), linestyle='--', color='k', lw=2)
axes[0, 0].set_xlabel('Actual CO2 Emissions')
axes[0, 0].set_ylabel('Residuals')
axes[0, 0].set_title('Residuals (Linear Regression)')

# Random Forest
axes[0, 1].scatter(y_test, y_test_pred_rf - y_test, alpha=0.7)
axes[0, 1].hlines(0, y_test.min(), y_test.max(), linestyle='--', color='k', lw=2)
axes[0, 1].set_xlabel('Actual CO2 Emissions')
axes[0, 1].set_ylabel('Residuals')
axes[0, 1].set_title('Residuals (Random Forest)')

# Gradient Boosting
axes[0, 2].scatter(y_test, y_test_pred_gb - y_test, alpha=0.7)
axes[0, 2].hlines(0, y_test.min(), y_test.max(), linestyle='--', color='k', lw=2)
axes[0, 2].set_xlabel('Actual CO2 Emissions')
axes[0, 2].set_ylabel('Residuals')
axes[0, 2].set_title('Residuals (Gradient Boosting)')

# XGBoost
axes[1, 0].scatter(y_test, y_test_pred_xgb - y_test, alpha=0.7)
axes[1, 0].hlines(0, y_test.min(), y_test.max(), linestyle='--', color='k', lw=2)
axes[1, 0].set_xlabel('Actual CO2 Emissions')
axes[1, 0].set_ylabel('Residuals')
axes[1, 0].set_title('Residuals (XGBoost)')

# Ridge Regression
axes[1, 1].scatter(y_test, y_test_pred_ridge - y_test, alpha=0.7)
axes[1, 1].hlines(0, y_test.min(), y_test.max(), linestyle='--', color='k', lw=2)
axes[1, 1].set_xlabel('Actual CO2 Emissions')
axes[1, 1].set_ylabel('Residuals')
axes[1, 1].set_title('Residuals (Ridge Regression)')

# Lasso Regression
axes[1, 2].scatter(y_test, y_test_pred_lasso - y_test, alpha=0.7)
axes[1, 2].hlines(0, y_test.min(), y_test.max(), linestyle='--', color='k', lw=2)
axes[1, 2].set_xlabel('Actual CO2 Emissions')
axes[1, 2].set_ylabel('Residuals')
axes[1, 2].set_title('Residuals (Lasso Regression)')

# Decision Tree
axes[2, 0].scatter(y_test, y_test_pred_dt - y_test, alpha=0.7)
axes[2, 0].hlines(0, y_test.min(), y_test.max(), linestyle='--', color='k', lw=2)
axes[2, 0].set_xlabel('Actual CO2 Emissions')
axes[2, 0].set_ylabel('Residuals')
axes[2, 0].set_title('Residuals (Decision Tree)')

# Hide unused subplots
axes[2, 1].axis('off')
axes[2, 2].axis('off')

# Adjust layout
plt.tight_layout()
plt.show()


# %% [markdown]
# 3. Distribution Plot

# %%
# Distribution Plot for All Models
import seaborn as sns

# Create a figure with 3x3 subplots for distribution plots
fig, axes = plt.subplots(3, 3, figsize=(20, 18))

# Linear Regression
sns.histplot(y_test - y_test_pred_lr, kde=True, ax=axes[0, 0], color='blue')
axes[0, 0].set_title('Residual Distribution (Linear Regression)')
axes[0, 0].set_xlabel('Residuals')

# Random Forest
sns.histplot(y_test - y_test_pred_rf, kde=True, ax=axes[0, 1], color='green')
axes[0, 1].set_title('Residual Distribution (Random Forest)')
axes[0, 1].set_xlabel('Residuals')

# Gradient Boosting
sns.histplot(y_test - y_test_pred_gb, kde=True, ax=axes[0, 2], color='red')
axes[0, 2].set_title('Residual Distribution (Gradient Boosting)')
axes[0, 2].set_xlabel('Residuals')

# XGBoost
sns.histplot(y_test - y_test_pred_xgb, kde=True, ax=axes[1, 0], color='purple')
axes[1, 0].set_title('Residual Distribution (XGBoost)')
axes[1, 0].set_xlabel('Residuals')

# Ridge Regression
sns.histplot(y_test - y_test_pred_ridge, kde=True, ax=axes[1, 1], color='orange')
axes[1, 1].set_title('Residual Distribution (Ridge Regression)')
axes[1, 1].set_xlabel('Residuals')

# Lasso Regression
sns.histplot(y_test - y_test_pred_lasso, kde=True, ax=axes[1, 2], color='brown')
axes[1, 2].set_title('Residual Distribution (Lasso Regression)')
axes[1, 2].set_xlabel('Residuals')

# Decision Tree
sns.histplot(y_test - y_test_pred_dt, kde=True, ax=axes[2, 0], color='pink')
axes[2, 0].set_title('Residual Distribution (Decision Tree)')
axes[2, 0].set_xlabel('Residuals')

# Hide unused subplots
axes[2, 1].axis('off')
axes[2, 2].axis('off')

# Adjust layout
plt.tight_layout()
plt.show()


# %% [markdown]
# <h1>Create DataFrame for actual and predicted values</h1>

# %%
# Create DataFrame for actual and predicted values
results = pd.DataFrame({
    'Actual': y_test,
    'Predicted_RF': y_test_pred_rf,
    'Predicted_LR': y_test_pred_lr,
    'Predicted_GB': y_test_pred_gb,
    'Predicted_XGB': y_test_pred_xgb,
    'Predicted_Ridge': y_test_pred_ridge,
    'Predicted_Lasso': y_test_pred_lasso,
    'Predicted_DT': y_test_pred_dt
})

# Save to an Excel file
results.to_excel('model_predictions.xlsx', sheet_name='Predictions', index=False)

print("Results saved to model_predictions.xlsx")



