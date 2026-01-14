import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, roc_curve, ConfusionMatrixDisplay, confusion_matrix
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

#THIS LOADS ALL DATASETS
df_icustay = pd.read_csv("ICUSTAYS.csv")
df_diagnosesicd = pd.read_csv("DIAGNOSES_ICD.csv")
df_admissions = pd.read_csv("ADMISSIONS.csv")
df_lab = pd.read_csv("LABEVENTS.csv")
df_patients = pd.read_csv('PATIENTS.csv')

#This converts intime, outtime, and dob to datetime, as they were not before. It also removes any rows that do not have a discharge time since you cannot calculate length of stay with this.
df_icustay['INTIME'] = pd.to_datetime(df_icustay['INTIME'])
df_icustay['OUTTIME'] = pd.to_datetime(df_icustay['OUTTIME'])
df_patients['DOB'] = pd.to_datetime(df_patients['DOB'])
df_icustay.dropna(subset=['OUTTIME'], inplace=True)

#This takes data from icustay and puts it into the merged data frame. This is the start of the creation of the data frame
df_merged = df_icustay[['SUBJECT_ID', 'HADM_ID', 'ICUSTAY_ID', 'INTIME', 'OUTTIME']].copy()
# This does something similar, merging data from the patients.csv, but joins based on the subject id
df_merged = df_merged.merge(df_patients[['SUBJECT_ID', 'DOB']], on='SUBJECT_ID', how='left')
# This calculates age for each patient based off the intime date and their date of birth. the .clip(upper=90) was recoomended to set any age above 90 to 90 to protect patient privacy
df_merged['AGE'] = (df_merged['INTIME'].dt.year - df_merged['DOB'].dt.year).clip(upper=90)
# Now that age is calculated, DOB is dropped since it is not needed
df_merged.drop(columns=['DOB'], inplace=True)

# This calculates the total number of distinct diagnoses recorded for each patient. It is then merged into the main data frame, with missing values being filled with 0
totaldiagnoses = df_diagnosesicd.groupby('HADM_ID')['SEQ_NUM'].count()
df_merged['TOTAL_DIAGNOSES'] = totaldiagnoses.reindex(df_merged['HADM_ID'], fill_value=0).values

# This adds admission variables into the merged data set. This is used to understand each patients admission and discharge related features.
df_adm_features = df_admissions[['HADM_ID', 'ADMISSION_TYPE', 'DISCHARGE_LOCATION']]
df_merged = df_merged.merge(df_adm_features, on='HADM_ID', how='left')

# This calculates length of stay in days for each patient.
df_merged['LOS_days'] = (df_merged['OUTTIME'] - df_merged['INTIME']).dt.total_seconds() / (3600 * 24)

# This assigns specific diseases to their ICD9 codes. These diseases are then used for model prediction
disease_dict = {
    'HEART_FAILURE': ['4280','4281','42820','42821','42822','42823'],
    'DIABETES': ['25000','25001','25002','25003'],
    'CKD': ['5851','5852','5853','5854','5855','5856','5859'],
    'LIVER_DISEASE': ['5710','5711','5712','5713','5714','5715','5716','5718','5719'],
    'COPD': ['490','4910','4911','4920','4928','4930','4931','496'],
    'HYPERTENSION': ['4010','4011','4019','4020','4021','4029','4030','4031','4039','4040','4041','4049','4059'],
    'SEPSIS': ['0380','0381','0382','0383','0388','99591','99592']
}

#This cleans the codes for readability, removing any periods and converting to strings
df_diagnosesicd['ICD9_CODE'] = df_diagnosesicd['ICD9_CODE'].astype(str).str.replace('.', '', regex=False)

#This creates a binary flag. If a disease is present, the row gets a 1. It gets a 0 otherwise
for disease, codes in disease_dict.items():
    df_diagnosesicd[disease] = df_diagnosesicd['ICD9_CODE'].isin(codes).astype(int)

# This combines the flags together, using the .max() function. If any disease is present, the final flag becomes 1
disease_flags = df_diagnosesicd.groupby('HADM_ID')[list(disease_dict.keys())].max().reset_index()
df_merged = df_merged.merge(disease_flags, on='HADM_ID', how='left')

# This fills any missing disease flags with 0. This means no disease was present
for disease in disease_dict.keys():
    df_merged[disease] = df_merged[disease].fillna(0).astype(int)

# 51265 is the itemID corresponding to platelet count
PLATELET_ITEMIDS = [51265]
#Theh df_lab data frame is only filtered to include platelet values. It then calculates mean, min, max, and renames the columns
df_platelet = df_lab[df_lab['ITEMID'].isin(PLATELET_ITEMIDS)]
df_platelet_agg = df_platelet.groupby('HADM_ID')['VALUENUM'].agg(['mean','min','max']).rename(columns={
    'mean':'MEAN_PLATELET','min':'MIN_PLATELET','max':'MAX_PLATELET'
}).reset_index()
#This merges the platelet features into the real data frame.
df_merged = df_merged.merge(df_platelet_agg, on='HADM_ID', how='left')

# 50862 and 50976 are the itemIDs corresponding to albumin
ALBUMIN_ITEMIDS = [50862,50976]
#This code is similar to platelet count above calculating mean, min, max, and renaming the columns
df_albumin = df_lab[df_lab['ITEMID'].isin(ALBUMIN_ITEMIDS)]
df_albumin_agg = df_albumin.groupby('HADM_ID')['VALUENUM'].agg(['mean','min','max']).rename(columns={
    'mean':'MEAN_ALBUMIN','min':'MIN_ALBUMIN','max':'MAX_ALBUMIN'
}).reset_index()
df_merged = df_merged.merge(df_albumin_agg, on='HADM_ID', how='left')

# The missing values are filled with the mean value for each column
for col in ['MEAN_PLATELET','MIN_PLATELET','MAX_PLATELET','MEAN_ALBUMIN','MIN_ALBUMIN','MAX_ALBUMIN']:
    df_merged[col].fillna(df_merged[col].mean(), inplace=True)

#This groups the data by patient ID and ICU admission time
df_merged.sort_values(by=['SUBJECT_ID','INTIME'], inplace=True)
#This gets the admission time for the next ICU stay for the same patient
df_merged['NEXT_INTIME'] = df_merged.groupby('SUBJECT_ID')['INTIME'].shift(-1)
#This calulates the time different in days between the current discharge and the following admission to the ICU.
time_diff_days = (df_merged['NEXT_INTIME'] - df_merged['OUTTIME']).dt.total_seconds() / (3600 * 24)
#This creates the target variable, assigning 1 if the readmitted time is <= 720 hours (30 days). It assigns 0 otherwise.
df_merged['READMISSION_30D'] = np.where((time_diff_days>0)&(time_diff_days<=30),1,0)

# This selects the final features!
df_final = df_merged[[
    'READMISSION_30D', 'AGE', 'LOS_days',
    'TOTAL_DIAGNOSES','ADMISSION_TYPE','DISCHARGE_LOCATION',
    'MEAN_PLATELET','MIN_PLATELET','MAX_PLATELET',
    'MEAN_ALBUMIN','MIN_ALBUMIN','MAX_ALBUMIN'
] + list(disease_dict.keys())].dropna()
# This is a plot showing the class distribution betfore upsampling
plt.figure(figsize=(6,4))
df_final['READMISSION_30D'].value_counts().plot(kind='bar', color=['skyblue','lime'])
plt.title("Class Distribution of ICU Readmission (30 Days)")
plt.xlabel("READMISSION_30D")
plt.ylabel("Count")
# xticks set the labels for the x axis. This is the minority and majority groups.
plt.xticks([0,1], ['No Readmission','Readmission'], rotation=0)
plt.savefig("fig1.png", dpi=300, bbox_inches='tight')
plt.show()
# This creates a data frame for the minority and majority class
minority = df_final[df_final['READMISSION_30D']==1]
majority = df_final[df_final['READMISSION_30D']==0]

# This is where upsampling on the minority class occurs by random sample with replacement until the samples equal the majority samples, eliminating the unbalanced classes
minority_upsampled = minority.sample(n=len(majority), replace=True, random_state=42)
# This combines the majority and minority classes and then randomly shuffles the rows
df = pd.concat([majority, minority_upsampled]).sample(frac=1, random_state=42)

# Plot the balanced class distribution after upsampling
plt.figure(figsize=(6,4))
df['READMISSION_30D'].value_counts().plot(kind='bar', color=['skyblue','lime'])
plt.title("Class Distribution After Upsampling")
plt.xlabel("READMISSION_30D")
plt.ylabel("Count")
plt.xticks([0,1], ['No Readmission','Readmission'], rotation=0)
plt.savefig("fig2.png", dpi=300, bbox_inches='tight')
plt.show()

#This is what we are trying to predict
target = 'READMISSION_30D'

numerical_features = ['AGE','TOTAL_DIAGNOSES','LOS_days',
                      'MEAN_PLATELET','MIN_PLATELET','MAX_PLATELET',
                      'MEAN_ALBUMIN','MIN_ALBUMIN','MAX_ALBUMIN']

categorical_features = ['ADMISSION_TYPE','DISCHARGE_LOCATION'] + list(disease_dict.keys())

# X is our features, and Y is our target. We can then test!
X = df[numerical_features + categorical_features]
y = df[target]

# This splits the data into 70% training and 30% test. The stratify = y makes sure that the target class is the same in both of the sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

# Scale all numerical features using StandardScaler() and encode all categorical using OneHotEncoder()
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

# create a pipeline to apply preprocessing to training + testing data, and apply  our Random Forest classifier
rf_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42,
                                          class_weight='balanced', n_jobs=-1))
])

# To find the best hyperparameters, the model is trained using cross validation (also avoids overfitting)
param_grid = {'classifier__max_depth':[8,10,12], 'classifier__min_samples_leaf':[1,3,5,10]}
# This uses Grid Search to find the best hyperparameters using 3 fold cross validation
grid_search = GridSearchCV(rf_pipeline, param_grid, cv=3, scoring='f1', n_jobs=-1)
# The model is then trained using these results
grid_search.fit(X_train, y_train)

# Print the best found hyperparameters
print("Best Hyperparameters found:", grid_search.best_params_)

#This will give the best random forest model configuration used with grid search
best_rf_model = grid_search.best_estimator_
# This calculates the probability of recieving a 1 (readmission) or the test set
y_pred_proba = best_rf_model.predict_proba(X_test)[:,1]

# This goes through thresholds of 0-1, looking at every 0.01th value to find the one that gives the highest scores
thresholds = np.arange(0,1.01,0.01)
best_threshold = 0
best_f1_val = 0
for t in thresholds:
    y_pred_t = (y_pred_proba >= t).astype(int)
    f1_t = f1_score(y_test, y_pred_t, zero_division=0)
    if f1_t>best_f1_val:
        best_f1_val = f1_t
        best_threshold = t
# The best threshold is then used to get the final binary predictions
y_pred_final = (y_pred_proba >= best_threshold).astype(int)

# Below calulates and then prints different metrics(AUCROC, F1, Precision, recall, specificity) based off the model
roc_auc_final = roc_auc_score(y_test, y_pred_proba)
f1_final = f1_score(y_test, y_pred_final)
precision_final = precision_score(y_test, y_pred_final)
recall_final = recall_score(y_test, y_pred_final)
# This calculates the confusion matrix values
tn, fp, fn, tp = np.bincount(y_test*2 + y_pred_final, minlength=4)
# This calculates the specificity, or true negative rate
specificity_final = tn/(tn+fp) if (tn+fp)>0 else 0
# Display a confusion matrix
cm = confusion_matrix(y_test, y_pred_final)
plt.figure(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Readmission', 'Readmission'])
disp.plot(cmap='Blues', values_format='d')
plt.title("Confusion Matrix – ICU Readmission Model")
plt.savefig("fig3.png", dpi=300, bbox_inches='tight')
plt.show()

#Print metrics/results
print(f"\n--- Grid Search Results ---")
print(f"Best F1 (Validation Set): {grid_search.best_score_:.4f}")
print(f"\n--- Final Performance ---")
print(f"Optimal Threshold: {best_threshold:.2f}")
print(f"AUROC: {roc_auc_final:.4f}")
print(f"F1 Score: {f1_final:.4f}")
print(f"Precision: {precision_final:.4f}")
print(f"Recall: {recall_final:.4f}")
print(f"Specificity: {specificity_final:.4f}")

#Display AUCROC curve
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr)
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve – ICU Readmission Model")
plt.savefig("fig4.png", dpi=300, bbox_inches='tight')
plt.show()

#Now, to get a better understanding of specific features, we are going to look at the feature importance of the highest performing model
rf_model = grid_search.best_estimator_
# The names of the one hot encoded categorical variables are used
encoded_features = rf_model.named_steps['preprocess'].named_transformers_['cat'].get_feature_names_out(categorical_features)
# Feature names are then combined!
all_feature_names = numerical_features + list(encoded_features)
# The feature importance scores are then given
importances = rf_model.named_steps['classifier'].feature_importances_

# A data frame is used to hold all the feature names and their importances
feat_df = pd.DataFrame({'feature':all_feature_names, 'importance':importances})

#This function maps the detailed feature back to their original feature overall, minimizing variable names in the plot
#for example, instead of looking at how different values within a categorical feature are important, it just looks at how important the feature is OVERALL
def map_to_parent(feature_name):
    for cat in categorical_features:
        if feature_name.startswith(cat + '_'):
            return cat
    return feature_name

#This function is now applied to the data frame
feat_df['feature_grouped'] = feat_df['feature'].apply(map_to_parent)
# The importances of each component of a grouped feature is then summed, and sorted in ascending order
agg_df = feat_df.groupby('feature_grouped')['importance'].sum().sort_values(ascending=True)

#display feature importance in a bar chart
plt.figure(figsize=(8,6))
agg_df.plot(kind='barh', color='skyblue')
plt.xlabel("Importance")
plt.title("Random Forest Feature Importances (numerical + diseases)")
plt.savefig("fig4.png", dpi=300, bbox_inches='tight')
plt.show()