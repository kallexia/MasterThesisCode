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
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
import missingno as msno
from sklearn.impute import SimpleImputer

# %% [markdown]
# <h1>Load and Display Dataset</h1>

# %%
#Φόρτωση των δεδομένων
csv_file_path = 'C:\\Users\\30698\\Documents\\Μαθήματα\\Διπλωματική Εργασία\\DataSet\\MasterThesisDataSet.csv'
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
# - Imputation

# %%
# Replace pd.NA with np.nan because im getting an error
copy_cleaned_data = cleaned_data.fillna(np.nan)

copy_cleaned_data = cleaned_data.drop('Country Name', axis=1).groupby(cleaned_data['Country Name']).transform(lambda x: x.fillna(x.mean()))

# Insert 'Country Name' back at the first position
copy_cleaned_data.insert(0, 'Country Name', cleaned_data['Country Name'])

print(copy_cleaned_data)


# # Applying imputation
# mean_imputer = SimpleImputer(strategy='most_frequent')
# copy_cleaned_data.iloc[:,:] = mean_imputer.fit_transform(copy_cleaned_data)


# Check if any null values remain
print('Null values before imputation')
print(cleaned_data.isnull().sum())

# Check if any null values remain
print('\nNull values after imputation')
print(copy_cleaned_data.isnull().sum())



# %% [markdown]
# <h1>Split the Dataset</h1>

# %%
# Defining the features and target variables
X = cleaned_data.drop('CO2 emissions (kt)', axis=1)
y = cleaned_data['CO2 emissions (kt)']

# Performing the split into three sets: the training set (X_train, y_train), the validation set (X_set, y_set) and the test set (X_test, y_test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, shuffle=True)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, shuffle=True)


