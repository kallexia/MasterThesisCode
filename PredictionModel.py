import pandas as pd;
#Φόρτωση των δεδομένων
csv_file_path = 'C:\\Users\\30698\\Documents\\Μαθήματα\\Διπλωματική Εργασία\\DataSet\\MasterThesisDataSet.csv'
data = pd.read_csv(csv_file_path)

#Αφαίρεση της στήλης 'Time Code'
data.drop('Time Code', axis=1, inplace=True)

#Αλλαγή ονόματων των στηλών

