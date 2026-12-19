import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

#step 1: load dataset and check shape
df = pd.read_csv("RT_IOT2022.csv")
print(df.shape)
# step 2: first  5 rows inspected
print(df.head())
#step 3: check cloumns name 
print(df.columns.tolist())
#Step 4: Check Data Types
print(df.dtypes)
#step 5: Missing Values
print(df.isnull().sum())
# Step 6: Check Duplicate Rows
print(df.duplicated().sum())
# Step 7: Check Unique Values
print(df.nunique())
# Constant Features
print(df.columns[df.nunique() == 1].tolist())
# Step 8: Inspect protocol values
print(df["proto"].value_counts())
# Step 9: Inspect Service Values
print(df["service"].value_counts())
# Step 10: Inspect Target Classes
print(df["Attack_type"].value_counts())
# Step 11: Summary Statistics
print(df.describe())
# Step 12: Check Infinite Values
numeric_df = df.select_dtypes(include=[np.number])
print(np.isinf(numeric_df).sum().sum())
# Step 13: Count Normal vs Attack Traffic

normal_classes = ["Thing_Speak", "MQTT_Publish", "Wipro_bulb"]

normal_count = df["Attack_type"].isin(normal_classes).sum()
attack_count = (~df["Attack_type"].isin(normal_classes)).sum()

print("Normal traffic:", normal_count)
print("Attack traffic:", attack_count)

# Step 14: Inspect Categorical Features

categorical_columns = ["proto", "service", "Attack_type"]

for column in categorical_columns:
    print("\nColumn:", column)
    print("Number of unique values:", df[column].nunique())
    print("Values:", df[column].unique())

# Step 15: Check Duplicates Without Unnamed: 0

df_without_index = df.drop(columns=["Unnamed: 0"])

duplicates_without_index = df_without_index.duplicated().sum()

print("Duplicates without Unnamed: 0:", duplicates_without_index)
# Data Cleaning - Step 1: Remove Unnamed: 0
df = df.drop(columns=["Unnamed: 0"])

print(df.shape)

# Data Cleaning - Step 2: Remove Duplicate Rows
df = df.drop_duplicates()

print(df.shape)


# Data Cleaning - Step 3: Remove Constant Feature
df = df.drop(columns=["bwd_URG_flag_count"])

print(df.shape)

# Data Cleaning - Step 4: Recheck Missing and Infinite Values

print("Missing values:", df.isnull().sum().sum())

numeric_df = df.select_dtypes(include=[np.number])
print("Infinite values:", np.isinf(numeric_df).sum().sum())


# Data Cleaning - Step 5: Replace "-" in service with "unknown"

df["service"] = df["service"].replace("-", "unknown")

print(df["service"].value_counts())
# Data Preprocessing - Step 6: Create Binary Risk Label

normal_classes = ["Thing_Speak", "MQTT_Publish", "Wipro_bulb"]

df["Risk_Label"] = df["Attack_type"].apply(
    lambda x: "Normal" if x in normal_classes else "Attack"
)

print(df["Risk_Label"].value_counts())
print(df.shape)

# Data Preprocessing - Step 7: Separate Features and Target

X = df.drop(columns=["Attack_type", "Risk_Label"])
y = df["Risk_Label"]

print("X shape:", X.shape)
print("y shape:", y.shape)

# Data Preprocessing - Step 8: Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# Data Preprocessing - Step 9: Encode Categorical Features

categorical_features = ["proto", "service"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

print("X_train_encoded shape:", X_train_encoded.shape)
print("X_test_encoded shape:", X_test_encoded.shape)

# Data Preprocessing - Step 10: Get Encoded Feature Names

feature_names = preprocessor.get_feature_names_out()

print("Number of final features:", len(feature_names))
print(feature_names)


# Data Preprocessing - Step 11: Check Class Distribution

print("Training distribution:")
print(y_train.value_counts())
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting distribution:")
print(y_test.value_counts())
print(y_test.value_counts(normalize=True) * 100)


# Data Preprocessing - Step 12: Verify Encoded Data

print("Data type:", X_train_encoded.dtype)
print("Training shape:", X_train_encoded.shape)
print("Testing shape:", X_test_encoded.shape)



# Feature Selection - Step 1: Create DataFrames with Feature Names

X_train_fs = pd.DataFrame(
    X_train_encoded,
    columns=feature_names,
    index=X_train.index
)

X_test_fs = pd.DataFrame(
    X_test_encoded,
    columns=feature_names,
    index=X_test.index
)

print("Feature Selection Training shape:", X_train_fs.shape)
print("Feature Selection Testing shape:", X_test_fs.shape)

print("\nFirst 10 feature names:")
print(X_train_fs.columns[:10].tolist())

# Feature Selection - Step 2: Check Zero-Variance Features

zero_variance_features = X_train_fs.columns[
    X_train_fs.nunique() <= 1
].tolist()

print("Number of zero-variance features:", len(zero_variance_features))
print("Zero-variance features:", zero_variance_features)



# Feature Selection - Step 3: Calculate Mutual Information Scores

from sklearn.feature_selection import mutual_info_classif

y_train_numeric = y_train.map({
    "Normal": 0,
    "Attack": 1
})

mi_scores = mutual_info_classif(
    X_train_fs,
    y_train_numeric,
    random_state=42
)

mi_results = pd.DataFrame({
    "Feature": X_train_fs.columns,
    "MI_Score": mi_scores
})

mi_results = mi_results.sort_values(
    by="MI_Score",
    ascending=False
)

print(mi_results.head(20))

# Feature Selection - Step 4: Inspect MI Score Distribution

print("MI Score Summary:")
print(mi_results["MI_Score"].describe())

print("\nFeatures with MI > 0:", (mi_results["MI_Score"] > 0).sum())
print("Features with MI >= 0.01:", (mi_results["MI_Score"] >= 0.01).sum())
print("Features with MI >= 0.05:", (mi_results["MI_Score"] >= 0.05).sum())
print("Features with MI >= 0.10:", (mi_results["MI_Score"] >= 0.10).sum())

# Feature Selection - Step 5: Prepare Candidate Feature Sets

candidate_sizes = [10, 20, 30, 40, 50, 93]

selected_feature_sets = {}

for k in candidate_sizes:
    selected_features = mi_results.head(k)["Feature"].tolist()
    selected_feature_sets[k] = selected_features

    print(f"Top {k} features: {len(selected_features)}")


# Feature Selection - Step 6: Create Training and Validation Sets

X_train_sub, X_val, y_train_sub, y_val = train_test_split(
    X_train_fs,
    y_train_numeric,
    test_size=0.20,
    random_state=42,
    stratify=y_train_numeric
)

print("Sub-training shape:", X_train_sub.shape)
print("Validation shape:", X_val.shape)

print("Sub-training target shape:", y_train_sub.shape)
print("Validation target shape:", y_val.shape)




# Feature Selection - Step 7: Recalculate MI Using Sub-Training Only

mi_scores_sub = mutual_info_classif(
    X_train_sub,
    y_train_sub,
    random_state=42
)

mi_results_sub = pd.DataFrame({
    "Feature": X_train_sub.columns,
    "MI_Score": mi_scores_sub
})

mi_results_sub = mi_results_sub.sort_values(
    by="MI_Score",
    ascending=False
)

print(mi_results_sub.head(20))

# Feature Selection - Step 8: Create Candidate Sets from Sub-Training MI Ranking

candidate_sizes = [10, 20, 30, 40, 50, 93]

selected_feature_sets_sub = {}

for k in candidate_sizes:

    selected_features = mi_results_sub.head(k)["Feature"].tolist()
    selected_feature_sets_sub[k] = selected_features

    print(f"Top {k} features: {len(selected_features)}")

# Feature Selection - Step 9: Compare Candidate Feature Sets

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time

comparison_results = []

for k in candidate_sizes:

    features = selected_feature_sets_sub[k]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    start_time = time.time()

    model.fit(
        X_train_sub[features],
        y_train_sub
    )

    y_val_pred = model.predict(
        X_val[features]
    )

    elapsed_time = time.time() - start_time

    comparison_results.append({
        "Features": k,
        "Accuracy": accuracy_score(y_val, y_val_pred),
        "Precision_Macro": precision_score(
            y_val, y_val_pred, average="macro"
        ),
        "Recall_Macro": recall_score(
            y_val, y_val_pred, average="macro"
        ),
        "F1_Macro": f1_score(
            y_val, y_val_pred, average="macro"
        ),
        "Time_seconds": elapsed_time
    })

comparison_df = pd.DataFrame(comparison_results)

print(comparison_df)



# Feature Selection - Step 10: Calculate Performance-Complexity Trade-off

baseline_f1 = comparison_df.loc[
    comparison_df["Features"] == 93,
    "F1_Macro"
].iloc[0]

comparison_df["Feature_Reduction_%"] = (
    (93 - comparison_df["Features"]) / 93
) * 100

comparison_df["F1_Loss"] = (
    baseline_f1 - comparison_df["F1_Macro"]
)

print(
    comparison_df[
        ["Features", "F1_Macro", "Feature_Reduction_%", "F1_Loss", "Time_seconds"]
    ]
)


# Feature Selection - Step 11: Validate Top 10 Features with Cross-Validation

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier

top10_features = selected_feature_sets_sub[10]

cv_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_f1_scores = cross_val_score(
    cv_model,
    X_train_sub[top10_features],
    y_train_sub,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

print("F1 scores for each fold:", cv_f1_scores)
print("Mean F1:", cv_f1_scores.mean())
print("Standard deviation:", cv_f1_scores.std())



# Feature Selection - Step 12: Compare Top 10 vs All 93 using 5-Fold CV

top93_features = selected_feature_sets_sub[93]

cv_f1_top10 = cross_val_score(
    cv_model,
    X_train_sub[top10_features],
    y_train_sub,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

cv_f1_top93 = cross_val_score(
    cv_model,
    X_train_sub[top93_features],
    y_train_sub,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

print("Top 10 Mean F1:", cv_f1_top10.mean())
print("Top 10 Std:", cv_f1_top10.std())

print("\nTop 93 Mean F1:", cv_f1_top93.mean())
print("Top 93 Std:", cv_f1_top93.std())

print("\nMean F1 Difference:",
      cv_f1_top93.mean() - cv_f1_top10.mean())



# Feature Selection - Step 13: Display Top 10 Selected Features

final_top10_features = selected_feature_sets_sub[10]

print("Top 10 Selected Features:")

for i, feature in enumerate(final_top10_features, start=1):
    score = mi_results_sub.loc[
        mi_results_sub["Feature"] == feature,
        "MI_Score"
    ].iloc[0]

    print(f"{i}. {feature} --> MI Score: {score:.6f}")


# Feature Selection - Step 14: Create Final Selected Feature Sets

X_train_selected = X_train_fs[final_top10_features]
X_test_selected = X_test_fs[final_top10_features]

print("Final selected training shape:", X_train_selected.shape)
print("Final selected testing shape:", X_test_selected.shape)


# ML Model Building - Step 1: Define Candidate Models

candidate_models = [
    "Random Forest",
    "Logistic Regression",
    "SVM"
]

print("Candidate ML Models:")

for model in candidate_models:
    print("-", model)



# ML Model Building - Step 2: Prepare Training and Testing Targets

y_train_ml = y_train.map({
    "Normal": 0,
    "Attack": 1
})

y_test_ml = y_test.map({
    "Normal": 0,
    "Attack": 1
})

print("Training target:")
print(y_train_ml.value_counts())

print("\nTesting target:")
print(y_test_ml.value_counts())



# ML Model Building - Step 3: Scale Features for Scale-Sensitive Models

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_top10_scaled = scaler.fit_transform(X_train_selected)
X_test_top10_scaled = scaler.transform(X_test_selected)

print("Scaled training shape:", X_train_top10_scaled.shape)
print("Scaled testing shape:", X_test_top10_scaled.shape)


# ML Model Building - Step 4: Train Random Forest

from sklearn.ensemble import RandomForestClassifier
import time

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

start_time = time.time()

rf_model.fit(
    X_train_selected,
    y_train_ml
)

rf_training_time = time.time() - start_time

print("Random Forest training completed.")
print("Training time:", rf_training_time, "seconds")




# ML Model Building - Step 5: Evaluate Random Forest

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

start_time = time.time()

rf_predictions = rf_model.predict(X_test_selected)

rf_prediction_time = time.time() - start_time

rf_accuracy = accuracy_score(y_test_ml, rf_predictions)
rf_precision = precision_score(
    y_test_ml,
    rf_predictions,
    average="macro"
)
rf_recall = recall_score(
    y_test_ml,
    rf_predictions,
    average="macro"
)
rf_f1 = f1_score(
    y_test_ml,
    rf_predictions,
    average="macro"
)

rf_cm = confusion_matrix(
    y_test_ml,
    rf_predictions
)

print("Random Forest Results:")
print("Accuracy:", rf_accuracy)
print("Precision Macro:", rf_precision)
print("Recall Macro:", rf_recall)
print("F1 Macro:", rf_f1)
print("Prediction time:", rf_prediction_time, "seconds")

print("\nConfusion Matrix:")
print(rf_cm)



# ML Model Building - Step 6: Train and Evaluate Logistic Regression

from sklearn.linear_model import LogisticRegression

# Create Logistic Regression model
lr_model = LogisticRegression(
    class_weight="balanced",
    random_state=42,
    max_iter=1000
)

# -------------------------
# Training
# -------------------------

start_time = time.time()

lr_model.fit(
    X_train_top10_scaled,
    y_train_ml
)

lr_training_time = time.time() - start_time


# -------------------------
# Prediction
# -------------------------

start_time = time.time()

lr_predictions = lr_model.predict(
    X_test_top10_scaled
)

lr_prediction_time = time.time() - start_time


# -------------------------
# Evaluation
# -------------------------

lr_accuracy = accuracy_score(
    y_test_ml,
    lr_predictions
)

lr_precision = precision_score(
    y_test_ml,
    lr_predictions,
    average="macro"
)

lr_recall = recall_score(
    y_test_ml,
    lr_predictions,
    average="macro"
)

lr_f1 = f1_score(
    y_test_ml,
    lr_predictions,
    average="macro"
)

lr_cm = confusion_matrix(
    y_test_ml,
    lr_predictions
)


# -------------------------
# Results
# -------------------------

print("Logistic Regression Results:")

print("Training time:", lr_training_time, "seconds")
print("Accuracy:", lr_accuracy)
print("Precision Macro:", lr_precision)
print("Recall Macro:", lr_recall)
print("F1 Macro:", lr_f1)
print("Prediction time:", lr_prediction_time, "seconds")

print("\nConfusion Matrix:")
print(lr_cm)



# ML Model Building - Step 7: Train and Evaluate SVM

from sklearn.svm import SVC

# Create SVM model
svm_model = SVC(
    kernel="rbf",
    class_weight="balanced",
    random_state=42
)

# -------------------------
# Training
# -------------------------

start_time = time.time()

svm_model.fit(
    X_train_top10_scaled,
    y_train_ml
)

svm_training_time = time.time() - start_time


# -------------------------
# Prediction
# -------------------------

start_time = time.time()

svm_predictions = svm_model.predict(
    X_test_top10_scaled
)

svm_prediction_time = time.time() - start_time


# -------------------------
# Evaluation
# -------------------------

svm_accuracy = accuracy_score(
    y_test_ml,
    svm_predictions
)

svm_precision = precision_score(
    y_test_ml,
    svm_predictions,
    average="macro"
)

svm_recall = recall_score(
    y_test_ml,
    svm_predictions,
    average="macro"
)

svm_f1 = f1_score(
    y_test_ml,
    svm_predictions,
    average="macro"
)

svm_cm = confusion_matrix(
    y_test_ml,
    svm_predictions
)


# -------------------------
# Results
# -------------------------

print("SVM Results:")

print("Training time:", svm_training_time, "seconds")
print("Accuracy:", svm_accuracy)
print("Precision Macro:", svm_precision)
print("Recall Macro:", svm_recall)
print("F1 Macro:", svm_f1)
print("Prediction time:", svm_prediction_time, "seconds")

print("\nConfusion Matrix:")
print(svm_cm)


# ML Model Building - Step 8:
# Evaluate Logistic Regression using All 93 Features

# -------------------------
# Scale all 93 features
# -------------------------

scaler_93 = StandardScaler()

X_train_93_scaled = scaler_93.fit_transform(X_train_fs)
X_test_93_scaled = scaler_93.transform(X_test_fs)


# -------------------------
# Create Logistic Regression
# -------------------------

lr_model_93 = LogisticRegression(
    class_weight="balanced",
    random_state=42,
    max_iter=1000
)


# -------------------------
# Training
# -------------------------

start_time = time.time()

lr_model_93.fit(
    X_train_93_scaled,
    y_train_ml
)

lr_93_training_time = time.time() - start_time


# -------------------------
# Prediction
# -------------------------

start_time = time.time()

lr_93_predictions = lr_model_93.predict(
    X_test_93_scaled
)

lr_93_prediction_time = time.time() - start_time


# -------------------------
# Evaluation
# -------------------------

lr_93_accuracy = accuracy_score(
    y_test_ml,
    lr_93_predictions
)

lr_93_precision = precision_score(
    y_test_ml,
    lr_93_predictions,
    average="macro"
)

lr_93_recall = recall_score(
    y_test_ml,
    lr_93_predictions,
    average="macro"
)

lr_93_f1 = f1_score(
    y_test_ml,
    lr_93_predictions,
    average="macro"
)

lr_93_cm = confusion_matrix(
    y_test_ml,
    lr_93_predictions
)


# -------------------------
# Results
# -------------------------

print("Logistic Regression - All 93 Features")

print("Training time:", lr_93_training_time, "seconds")
print("Accuracy:", lr_93_accuracy)
print("Precision Macro:", lr_93_precision)
print("Recall Macro:", lr_93_recall)
print("F1 Macro:", lr_93_f1)
print("Prediction time:", lr_93_prediction_time, "seconds")

print("\nConfusion Matrix:")
print(lr_93_cm)

print("\nTop 10 F1:", lr_f1)
print("All 93 F1:", lr_93_f1)
print("F1 Difference:", lr_93_f1 - lr_f1)

# ML Model Building - Step 9:
# Evaluate SVM using All 93 Features

svm_model_93 = SVC(
    kernel="rbf",
    class_weight="balanced",
    random_state=42
)

# -------------------------
# Training
# -------------------------

start_time = time.time()

svm_model_93.fit(
    X_train_93_scaled,
    y_train_ml
)

svm_93_training_time = time.time() - start_time


# -------------------------
# Prediction
# -------------------------

start_time = time.time()

svm_93_predictions = svm_model_93.predict(
    X_test_93_scaled
)

svm_93_prediction_time = time.time() - start_time


# -------------------------
# Evaluation
# -------------------------

svm_93_accuracy = accuracy_score(
    y_test_ml,
    svm_93_predictions
)

svm_93_precision = precision_score(
    y_test_ml,
    svm_93_predictions,
    average="macro"
)

svm_93_recall = recall_score(
    y_test_ml,
    svm_93_predictions,
    average="macro"
)

svm_93_f1 = f1_score(
    y_test_ml,
    svm_93_predictions,
    average="macro"
)

svm_93_cm = confusion_matrix(
    y_test_ml,
    svm_93_predictions
)


# -------------------------
# Results
# -------------------------

print("SVM - All 93 Features")

print("Training time:", svm_93_training_time, "seconds")
print("Accuracy:", svm_93_accuracy)
print("Precision Macro:", svm_93_precision)
print("Recall Macro:", svm_93_recall)
print("F1 Macro:", svm_93_f1)
print("Prediction time:", svm_93_prediction_time, "seconds")

print("\nConfusion Matrix:")
print(svm_93_cm)

print("\nTop 10 F1:", svm_f1)
print("All 93 F1:", svm_93_f1)
print("F1 Difference:", svm_93_f1 - svm_f1)





































# Supervisor Fix 1 - Step 1:
# Check for exact duplicate records between Training and Testing

train_rows = X_train_fs.copy()
train_rows["Risk_Label"] = y_train_ml.values

test_rows = X_test_fs.copy()
test_rows["Risk_Label"] = y_test_ml.values

common_rows = train_rows.merge(
    test_rows,
    how="inner"
)

print("Exact duplicate rows shared between Train and Test:", len(common_rows))


print(common_rows)


# Find duplicate feature patterns while ignoring Attack_type and Risk_Label

feature_columns = [
    col for col in df.columns
    if col not in ["Attack_type", "Risk_Label"]
]

duplicate_feature_patterns = df[
    df.duplicated(subset=feature_columns, keep=False)
]

print("Rows with identical feature values:",
      len(duplicate_feature_patterns))

print(
    duplicate_feature_patterns[
        ["Attack_type", "Risk_Label"]
    ].value_counts()
)





# Check whether identical feature patterns have conflicting Risk Labels

conflicting_patterns = (
    duplicate_feature_patterns
    .groupby(feature_columns)["Risk_Label"]
    .nunique()
)

conflicting_patterns = conflicting_patterns[
    conflicting_patterns > 1
]

print("Identical feature patterns with conflicting Risk Labels:",
      len(conflicting_patterns))


# Show the records that have identical features
# but conflicting Normal/Attack labels

conflicting_rows = duplicate_feature_patterns.merge(
    conflicting_patterns.reset_index()[feature_columns],
    on=feature_columns,
    how="inner"
)

print(
    conflicting_rows[
        ["Attack_type", "Risk_Label"]
    ].value_counts()
)



# Show each conflicting feature pattern separately

conflict_details = (
    conflicting_rows
    .groupby(feature_columns)
    .agg(
        Attack_Types=("Attack_type", lambda x: list(x)),
        Risk_Labels=("Risk_Label", lambda x: list(x)),
        Count=("Risk_Label", "size")
    )
    .reset_index()
)

for i, row in conflict_details.iterrows():
    print(f"\nConflict Pattern {i + 1}")
    print("Attack Types:", row["Attack_Types"])
    print("Risk Labels:", row["Risk_Labels"])
    print("Number of rows:", row["Count"])



# Check identical feature records between Train and Test
# BEFORE One-Hot Encoding

train_original = X_train.copy()
train_original["Risk_Label"] = y_train.values

test_original = X_test.copy()
test_original["Risk_Label"] = y_test.values

shared_original = train_original.merge(
    test_original,
    how="inner"
)

print(
    "Identical Train/Test records before encoding:",
    len(shared_original)
)

print("Shared record labels:")
print(shared_original["Risk_Label"].value_counts())

# Near-duplicate check using rounded numeric features

train_near = X_train.select_dtypes(include=["number"]).round(4)
test_near = X_test.select_dtypes(include=["number"]).round(4)

near_duplicates = train_near.merge(
    test_near,
    how="inner"
)

print("Near-duplicate rows between Train and Test:", len(near_duplicates))




# More accurate near-duplicate check
# Keep categorical features and round only numeric features

train_near_full = X_train.copy()
test_near_full = X_test.copy()

numeric_cols = X_train.select_dtypes(include=["number"]).columns

train_near_full[numeric_cols] = train_near_full[numeric_cols].round(4)
test_near_full[numeric_cols] = test_near_full[numeric_cols].round(4)

near_duplicates_full = train_near_full.merge(
    test_near_full,
    how="inner"
)

print(
    "Near-duplicate rows including categorical features:",
    len(near_duplicates_full)
)



# Check how many near-duplicates are also exact duplicates

exact_numeric_categorical = X_train.merge(
    X_test,
    how="inner"
)

print("Exact feature matches:", len(exact_numeric_categorical))
print("Near-duplicate matches:", len(near_duplicates_full))
print(
    "Additional matches caused by rounding:",
    len(near_duplicates_full) - len(exact_numeric_categorical)
)


# Examine labels of exact feature matches across Train and Test

train_check = X_train.copy()
train_check["Train_Label"] = y_train.values

test_check = X_test.copy()
test_check["Test_Label"] = y_test.values

exact_match_details = train_check.merge(
    test_check,
    on=list(X_train.columns),
    how="inner"
)

print(
    exact_match_details[
        ["Train_Label", "Test_Label"]
    ].value_counts()
)




# Identify the original Attack_type of the exact Train/Test feature matches

train_details = X_train.copy()
train_details["Train_Risk_Label"] = y_train.values
train_details["Train_Attack_Type"] = df.loc[X_train.index, "Attack_type"].values

test_details = X_test.copy()
test_details["Test_Risk_Label"] = y_test.values
test_details["Test_Attack_Type"] = df.loc[X_test.index, "Attack_type"].values

match_attack_details = train_details.merge(
    test_details,
    on=list(X_train.columns),
    how="inner"
)

print(
    match_attack_details[
        [
            "Train_Attack_Type",
            "Train_Risk_Label",
            "Test_Attack_Type",
            "Test_Risk_Label"
        ]
    ].to_string(index=False)
)


# Count rows that belong to conflicting feature patterns

conflicting_feature_rows = df.merge(
    conflicting_patterns.reset_index()[feature_columns],
    on=feature_columns,
    how="inner"
)

print("Rows belonging to conflicting feature patterns:",
      len(conflicting_feature_rows))




# Create a cleaned copy before removing conflicting patterns
df_verified = df.copy()

# Remove all rows belonging to conflicting feature patterns
conflict_index = pd.MultiIndex.from_frame(
    conflicting_patterns.reset_index()[feature_columns]
)

row_index = pd.MultiIndex.from_frame(
    df_verified[feature_columns]
)

df_verified = df_verified[
    ~row_index.isin(conflict_index)
].copy()

print("Original dataset size:", len(df))
print("Verified dataset size:", len(df_verified))
print("Rows removed:", len(df) - len(df_verified))



# Create features and target from the verified dataset

X_verified = df_verified.drop(
    columns=["Attack_type", "Risk_Label"]
)

y_verified = df_verified["Risk_Label"]

print("Verified X shape:", X_verified.shape)
print("Verified y shape:", y_verified.shape)

print("\nVerified target distribution:")
print(y_verified.value_counts())




# Create a new verified Train/Test split

from sklearn.model_selection import train_test_split

X_train_verified, X_test_verified, y_train_verified, y_test_verified = train_test_split(
    X_verified,
    y_verified,
    test_size=0.20,
    random_state=42,
    stratify=y_verified
)

print("Verified Training X shape:", X_train_verified.shape)
print("Verified Testing X shape:", X_test_verified.shape)

print("Verified Training y shape:", y_train_verified.shape)
print("Verified Testing y shape:", y_test_verified.shape)

print("\nTraining distribution:")
print(y_train_verified.value_counts())

print("\nTesting distribution:")
print(y_test_verified.value_counts())


# One-Hot Encoding for the verified dataset

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

categorical_features = ["proto", "service"]

preprocessor_verified = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

# Fit ONLY on training data
X_train_verified_encoded = preprocessor_verified.fit_transform(
    X_train_verified
)

# Transform test data using the training-fitted encoder
X_test_verified_encoded = preprocessor_verified.transform(
    X_test_verified
)

print(
    "Verified encoded training shape:",
    X_train_verified_encoded.shape
)

print(
    "Verified encoded testing shape:",
    X_test_verified_encoded.shape
)


# Get verified feature names after One-Hot Encoding

verified_feature_names = preprocessor_verified.get_feature_names_out()

X_train_verified_fs = pd.DataFrame(
    X_train_verified_encoded,
    columns=verified_feature_names,
    index=X_train_verified.index
)

X_test_verified_fs = pd.DataFrame(
    X_test_verified_encoded,
    columns=verified_feature_names,
    index=X_test_verified.index
)

print("Verified training DataFrame shape:",
      X_train_verified_fs.shape)

print("Verified testing DataFrame shape:",
      X_test_verified_fs.shape)

print("Number of verified features:",
      len(verified_feature_names))



# Mutual Information Feature Selection
# IMPORTANT: MI is calculated using TRAINING DATA ONLY

from sklearn.feature_selection import mutual_info_classif

# Convert training labels to numeric values
y_train_verified_numeric = y_train_verified.map({
    "Normal": 0,
    "Attack": 1
})

# Calculate Mutual Information using ONLY verified training data
mi_scores_verified = mutual_info_classif(
    X_train_verified_fs,
    y_train_verified_numeric,
    random_state=42
)

# Create a table containing feature names and MI scores
mi_results_verified = pd.DataFrame({
    "Feature": X_train_verified_fs.columns,
    "MI_Score": mi_scores_verified
}).sort_values(
    by="MI_Score",
    ascending=False
)

# Display the Top 10 features
print("\nTop 10 MI Features - Training Data Only:")
print(mi_results_verified.head(10).to_string(index=False))



# Select the verified Top 10 MI features

verified_top10_features = (
    mi_results_verified
    .head(10)["Feature"]
    .tolist()
)

X_train_verified_top10 = X_train_verified_fs[
    verified_top10_features
]

X_test_verified_top10 = X_test_verified_fs[
    verified_top10_features
]

print(
    "Verified Top-10 Training shape:",
    X_train_verified_top10.shape
)

print(
    "Verified Top-10 Testing shape:",
    X_test_verified_top10.shape
)

print("\nSelected Top 10 features:")
for i, feature in enumerate(verified_top10_features, 1):
    print(i, feature)




# Verify Random Forest using the new verified Top-10 dataset

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Convert labels to numeric values
y_train_verified_ml = y_train_verified.map({
    "Normal": 0,
    "Attack": 1
})

y_test_verified_ml = y_test_verified.map({
    "Normal": 0,
    "Attack": 1
})

# Create the Random Forest model
rf_verified = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Train using Top 10 verified features
rf_verified.fit(
    X_train_verified_top10,
    y_train_verified_ml
)

# Predict the verified test set
rf_verified_predictions = rf_verified.predict(
    X_test_verified_top10
)

# Overall results
print("\nRandom Forest - Verified Results")

print(
    "Accuracy:",
    accuracy_score(
        y_test_verified_ml,
        rf_verified_predictions
    )
)

print(
    "Macro F1:",
    f1_score(
        y_test_verified_ml,
        rf_verified_predictions,
        average="macro"
    )
)

# Per-class results
print("\nPer-Class Classification Report:")

print(
    classification_report(
        y_test_verified_ml,
        rf_verified_predictions,
        target_names=["Normal", "Attack"],
        digits=6
    )
)

# Confusion Matrix
print("Confusion Matrix:")

print(
    confusion_matrix(
        y_test_verified_ml,
        rf_verified_predictions
    )
)




# ============================================================
# Logistic Regression - Verified Top 10 Features
# ============================================================

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Scale Top-10 features
# IMPORTANT: fit the scaler ONLY on training data
scaler_verified_top10 = StandardScaler()

X_train_verified_top10_scaled = scaler_verified_top10.fit_transform(
    X_train_verified_top10
)

# Test data is transformed only
X_test_verified_top10_scaled = scaler_verified_top10.transform(
    X_test_verified_top10
)

# Create Logistic Regression model
lr_verified = LogisticRegression(
    class_weight="balanced",
    random_state=42,
    max_iter=1000
)

# Train model
lr_verified.fit(
    X_train_verified_top10_scaled,
    y_train_verified_ml
)

# Predict test data
lr_verified_predictions = lr_verified.predict(
    X_test_verified_top10_scaled
)

# Overall results
print("\nLogistic Regression - Verified Results")

print(
    "Accuracy:",
    accuracy_score(
        y_test_verified_ml,
        lr_verified_predictions
    )
)

print(
    "Macro F1:",
    f1_score(
        y_test_verified_ml,
        lr_verified_predictions,
        average="macro"
    )
)

# Per-class results
print("\nPer-Class Classification Report:")

print(
    classification_report(
        y_test_verified_ml,
        lr_verified_predictions,
        target_names=["Normal", "Attack"],
        digits=6
    )
)

# Confusion Matrix
print("Confusion Matrix:")

print(
    confusion_matrix(
        y_test_verified_ml,
        lr_verified_predictions
    )
)




from sklearn.svm import SVC

# Create SVM model
svm_verified = SVC(
    kernel="rbf",
    class_weight="balanced",
    random_state=42
)

# Train SVM
svm_verified.fit(
    X_train_verified_top10_scaled,
    y_train_verified_ml
)

# Predict
svm_verified_predictions = svm_verified.predict(
    X_test_verified_top10_scaled
)

# Overall results
print("\nSVM - Verified Results")

print(
    "Accuracy:",
    accuracy_score(
        y_test_verified_ml,
        svm_verified_predictions
    )
)

print(
    "Macro F1:",
    f1_score(
        y_test_verified_ml,
        svm_verified_predictions,
        average="macro"
    )
)

# Per-class results
print("\nPer-Class Classification Report:")

print(
    classification_report(
        y_test_verified_ml,
        svm_verified_predictions,
        target_names=["Normal", "Attack"],
        digits=6
    )
)

# Confusion Matrix
print("Confusion Matrix:")

print(
    confusion_matrix(
        y_test_verified_ml,
        svm_verified_predictions
    )
)



# ============================================================
# Random Forest - 5-Fold Stratified Cross-Validation
# Verified Top 10 Features
# ============================================================

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier

# Define Stratified 5-Fold Cross-Validation
cv_verified = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Create a fresh Random Forest model
rf_cv_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Cross-validation is performed ONLY on the training partition
rf_cv_scores = cross_val_score(
    rf_cv_model,
    X_train_verified_top10,
    y_train_verified_ml,
    cv=cv_verified,
    scoring="f1_macro",
    n_jobs=-1
)

print("\nRandom Forest - 5-Fold Stratified Cross-Validation")

print("Fold Macro F1 Scores:")
print(rf_cv_scores)

print("Mean Macro F1:", rf_cv_scores.mean())
print("Standard Deviation:", rf_cv_scores.std())

print(
    "Mean ± Std:",
    f"{rf_cv_scores.mean():.6f} ± {rf_cv_scores.std():.6f}"
)





# ============================================================
# Logistic Regression - 5-Fold Stratified Cross-Validation
# Scaling is performed INSIDE each fold
# ============================================================

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

lr_cv_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        class_weight="balanced",
        random_state=42,
        max_iter=1000
    ))
])

lr_cv_scores = cross_val_score(
    lr_cv_model,
    X_train_verified_top10,
    y_train_verified_ml,
    cv=cv_verified,
    scoring="f1_macro",
    n_jobs=-1
)

print("\nLogistic Regression - 5-Fold Stratified Cross-Validation")

print("Fold Macro F1 Scores:")
print(lr_cv_scores)

print("Mean Macro F1:", lr_cv_scores.mean())
print("Standard Deviation:", lr_cv_scores.std())

print(
    "Mean ± Std:",
    f"{lr_cv_scores.mean():.6f} ± {lr_cv_scores.std():.6f}"
)


# ============================================================
# SVM - 5-Fold Stratified Cross-Validation
# Scaling is performed INSIDE each fold
# ============================================================

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score

svm_cv_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(
        kernel="rbf",
        class_weight="balanced"
    ))
])

svm_cv_scores = cross_val_score(
    svm_cv_model,
    X_train_verified_top10,
    y_train_verified_ml,
    cv=cv_verified,
    scoring="f1_macro",
    n_jobs=-1
)

print("\nSVM - 5-Fold Stratified Cross-Validation")

print("Fold Macro F1 Scores:")
print(svm_cv_scores)

print("Mean Macro F1:", svm_cv_scores.mean())
print("Standard Deviation:", svm_cv_scores.std())

print(
    "Mean ± Std:",
    f"{svm_cv_scores.mean():.6f} ± {svm_cv_scores.std():.6f}"
)


# ============================================================
# Final Verified Model Comparison
# ============================================================

final_comparison = pd.DataFrame({
    "Model": [
        "Random Forest",
        "Logistic Regression",
        "SVM"
    ],

    "Test Accuracy": [
        0.998770,
        0.870754,
        0.980367
    ],

    "Test Macro F1": [
        0.996631,
        0.765419,
        0.949667
    ],

    "CV Mean Macro F1": [
        rf_cv_scores.mean(),
        lr_cv_scores.mean(),
        svm_cv_scores.mean()
    ],

    "CV Std": [
        rf_cv_scores.std(),
        lr_cv_scores.std(),
        svm_cv_scores.std()
    ]
})

print("\nFinal Verified Model Comparison:")
print(final_comparison.to_string(index=False))



# ============================================================
# Reproducibility Check
# Random Forest 5-Fold Cross-Validation
# ============================================================

rf_cv_scores_repeat = cross_val_score(
    rf_cv_model,
    X_train_verified_top10,
    y_train_verified_ml,
    cv=cv_verified,
    scoring="f1_macro",
    n_jobs=-1
)

print("\nReproducibility Check")

print("Original CV scores:")
print(rf_cv_scores)

print("\nRepeated CV scores:")
print(rf_cv_scores_repeat)

print(
    "\nScores identical:",
    np.allclose(rf_cv_scores, rf_cv_scores_repeat)
)


# ============================================================
# ============================================================
# ============================================================
# ============================================================
# ============================================================
# FEATURE SELECTION COMPARISON
# Mutual Information vs Chi-Square vs RFE
# ============================================================

import pandas as pd
import numpy as np
import time

from sklearn.feature_selection import mutual_info_classif, chi2, RFE
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression


# ============================================================
# STEP 1: CHECK THE INPUT DATA
# ============================================================

print("\n" + "=" * 70)
print("STEP 1: CHECKING INPUT DATA")
print("=" * 70)

print("Training feature shape:", X_train_verified_fs.shape)
print("Testing feature shape :", X_test_verified_fs.shape)

print("\nTraining target shape:", y_train_verified_numeric.shape)

print("\nNumber of available features:",
      X_train_verified_fs.shape[1])

print("\nTarget distribution:")
print(y_train_verified_numeric.value_counts())


# ============================================================
# STEP 2: NUMBER OF FEATURES TO SELECT
# ============================================================

TOP_K = 10

print("\n" + "=" * 70)
print("STEP 2: FEATURE-SELECTION CONFIGURATION")
print("=" * 70)

print("Each method will select Top", TOP_K, "features.")
print("Methods:")
print("1. Mutual Information")
print("2. Chi-Square")
print("3. RFE")


# ============================================================
# STEP 3: MUTUAL INFORMATION FEATURE SELECTION
# ============================================================

print("\n" + "=" * 70)
print("STEP 3: MUTUAL INFORMATION")
print("=" * 70)

mi_start_time = time.perf_counter()

mi_scores = mutual_info_classif(
    X_train_verified_fs,
    y_train_verified_numeric,
    random_state=42
)

mi_end_time = time.perf_counter()

mi_selection_time = mi_end_time - mi_start_time


# Create MI result table
mi_results = pd.DataFrame({
    "Feature": X_train_verified_fs.columns,
    "MI_Score": mi_scores
})

mi_results = mi_results.sort_values(
    by="MI_Score",
    ascending=False
).reset_index(drop=True)


# Select Top 10
mi_top10 = mi_results.head(TOP_K).copy()

mi_selected_features = mi_top10["Feature"].tolist()


print("\nTop 10 Mutual Information Features:")
print(mi_top10.to_string(index=False))

print("\nMI Selection Time:",
      round(mi_selection_time, 6),
      "seconds")


# Prepare MI datasets
X_train_MI = X_train_verified_fs[
    mi_selected_features
].copy()

X_test_MI = X_test_verified_fs[
    mi_selected_features
].copy()


print("\nMI Training Shape:", X_train_MI.shape)
print("MI Testing Shape :", X_test_MI.shape)


# ============================================================
# STEP 4: CHI-SQUARE FEATURE SELECTION
# ============================================================

print("\n" + "=" * 70)
print("STEP 4: CHI-SQUARE")
print("=" * 70)


# ------------------------------------------------------------
# Chi-Square requires NON-NEGATIVE values.
#
# Therefore, MinMaxScaler is fitted ONLY on the training set.
# The test set is transformed using the already-fitted scaler.
# ------------------------------------------------------------

chi_scaler = MinMaxScaler()

chi_scaler.fit(X_train_verified_fs)

X_train_chi_scaled = chi_scaler.transform(
    X_train_verified_fs
)

X_test_chi_scaled = chi_scaler.transform(
    X_test_verified_fs
)


# Convert scaled arrays back to DataFrames
X_train_chi_scaled = pd.DataFrame(
    X_train_chi_scaled,
    columns=X_train_verified_fs.columns,
    index=X_train_verified_fs.index
)

X_test_chi_scaled = pd.DataFrame(
    X_test_chi_scaled,
    columns=X_test_verified_fs.columns,
    index=X_test_verified_fs.index
)


# Check for negative values
print(
    "Minimum training value after MinMax scaling:",
    X_train_chi_scaled.min().min()
)


chi_start_time = time.perf_counter()

chi_scores, chi_p_values = chi2(
    X_train_chi_scaled,
    y_train_verified_numeric
)

chi_end_time = time.perf_counter()

chi_selection_time = chi_end_time - chi_start_time


# Create Chi-Square result table
chi_results = pd.DataFrame({
    "Feature": X_train_verified_fs.columns,
    "Chi2_Score": chi_scores,
    "P_Value": chi_p_values
})

chi_results = chi_results.sort_values(
    by="Chi2_Score",
    ascending=False
).reset_index(drop=True)


# Select Top 10
chi_top10 = chi_results.head(TOP_K).copy()

chi_selected_features = chi_top10[
    "Feature"
].tolist()


print("\nTop 10 Chi-Square Features:")
print(chi_top10.to_string(index=False))

print(
    "\nChi-Square Selection Time:",
    round(chi_selection_time, 6),
    "seconds"
)


# IMPORTANT:
# We use the selected FEATURE NAMES,
# but keep the original encoded values for later model testing.

X_train_CHI = X_train_verified_fs[
    chi_selected_features
].copy()

X_test_CHI = X_test_verified_fs[
    chi_selected_features
].copy()


print("\nChi-Square Training Shape:",
      X_train_CHI.shape)

print("Chi-Square Testing Shape :",
      X_test_CHI.shape)


# ============================================================
# STEP 5: RFE FEATURE SELECTION - CORRECTED VERSION
# ============================================================

print("\n" + "=" * 70)
print("STEP 5: RECURSIVE FEATURE ELIMINATION - RFE")
print("=" * 70)

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

# ------------------------------------------------------------
# Scale features because Logistic Regression is sensitive
# to differences in feature magnitude.
#
# Scaler is fitted ONLY on the training data.
# ------------------------------------------------------------

rfe_scaler = StandardScaler()

X_train_rfe_scaled = rfe_scaler.fit_transform(
    X_train_verified_fs
)

X_test_rfe_scaled = rfe_scaler.transform(
    X_test_verified_fs
)


# ------------------------------------------------------------
# Logistic Regression estimator for RFE
# ------------------------------------------------------------

rfe_estimator = LogisticRegression(
    max_iter=5000,
    class_weight="balanced",
    random_state=42,
    solver="liblinear"
)


rfe_selector = RFE(
    estimator=rfe_estimator,
    n_features_to_select=TOP_K,
    step=0.1
)


# ------------------------------------------------------------
# Run RFE
# ------------------------------------------------------------

rfe_start_time = time.perf_counter()

rfe_selector.fit(
    X_train_rfe_scaled,
    y_train_verified_numeric
)

rfe_end_time = time.perf_counter()

rfe_selection_time = (
    rfe_end_time - rfe_start_time
)


# ------------------------------------------------------------
# Create results table
# ------------------------------------------------------------

rfe_results = pd.DataFrame({
    "Feature": X_train_verified_fs.columns,
    "Selected": rfe_selector.support_,
    "RFE_Rank": rfe_selector.ranking_
})


rfe_top10 = rfe_results[
    rfe_results["Selected"] == True
].copy()


rfe_selected_features = (
    rfe_top10["Feature"].tolist()
)


print("\nTop 10 RFE Features:")
print(rfe_top10.to_string(index=False))


print(
    "\nRFE Selection Time:",
    round(rfe_selection_time, 6),
    "seconds"
)


# ------------------------------------------------------------
# IMPORTANT:
# After RFE chooses feature names,
# return to the ORIGINAL encoded values.
#
# Scaling here was only used to make the Logistic Regression
# estimator perform RFE properly.
# ------------------------------------------------------------

X_train_RFE = X_train_verified_fs[
    rfe_selected_features
].copy()

X_test_RFE = X_test_verified_fs[
    rfe_selected_features
].copy()


print(
    "\nRFE Training Shape:",
    X_train_RFE.shape
)

print(
    "RFE Testing Shape :",
    X_test_RFE.shape
)


# ============================================================
# STEP 6: VERIFY ALL THREE FEATURE SETS
# ============================================================

print("\n" + "=" * 70)
print("STEP 6: VERIFYING THE THREE FEATURE SETS")
print("=" * 70)


print("\nMI:")
print("Train:", X_train_MI.shape)
print("Test :", X_test_MI.shape)

print("\nChi-Square:")
print("Train:", X_train_CHI.shape)
print("Test :", X_test_CHI.shape)

print("\nRFE:")
print("Train:", X_train_RFE.shape)
print("Test :", X_test_RFE.shape)


# ============================================================
# STEP 7: PRINT SELECTED FEATURES SIDE-BY-SIDE
# ============================================================

print("\n" + "=" * 70)
print("STEP 7: SELECTED FEATURES COMPARISON")
print("=" * 70)


selected_features_table = pd.DataFrame({
    "MI_Top10": mi_selected_features,
    "Chi2_Top10": chi_selected_features,
    "RFE_Top10": rfe_selected_features
})


print("\nSelected Features:")
print(selected_features_table.to_string(index=False))


# ============================================================
# STEP 8: FEATURE-SELECTION TIME COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("STEP 8: FEATURE-SELECTION TIME")
print("=" * 70)


selection_time_results = pd.DataFrame({

    "Feature_Selection_Method": [
        "Mutual Information",
        "Chi-Square",
        "RFE"
    ],

    "Number_of_Selected_Features": [
        len(mi_selected_features),
        len(chi_selected_features),
        len(rfe_selected_features)
    ],

    "Selection_Time_Seconds": [
        mi_selection_time,
        chi_selection_time,
        rfe_selection_time
    ]
})


print(
    selection_time_results.to_string(
        index=False
    )
)


# ============================================================
# STEP 9: CHECK FEATURE OVERLAP
# ============================================================

print("\n" + "=" * 70)
print("STEP 9: FEATURE OVERLAP")
print("=" * 70)


mi_set = set(mi_selected_features)
chi_set = set(chi_selected_features)
rfe_set = set(rfe_selected_features)


mi_chi_common = mi_set.intersection(chi_set)

mi_rfe_common = mi_set.intersection(rfe_set)

chi_rfe_common = chi_set.intersection(rfe_set)

all_three_common = (
    mi_set
    .intersection(chi_set)
    .intersection(rfe_set)
)


print(
    "\nCommon features: MI and Chi-Square =",
    len(mi_chi_common)
)

print(sorted(mi_chi_common))


print(
    "\nCommon features: MI and RFE =",
    len(mi_rfe_common)
)

print(sorted(mi_rfe_common))


print(
    "\nCommon features: Chi-Square and RFE =",
    len(chi_rfe_common)
)

print(sorted(chi_rfe_common))


print(
    "\nFeatures selected by ALL THREE methods =",
    len(all_three_common)
)

print(sorted(all_three_common))


# ============================================================
# STEP 10: CREATE SUMMARY TABLE
# ============================================================

print("\n" + "=" * 70)
print("STEP 10: FEATURE-SELECTION SUMMARY")
print("=" * 70)


feature_selection_summary = pd.DataFrame({

    "Method": [
        "Mutual Information",
        "Chi-Square",
        "RFE"
    ],

    "Type": [
        "Filter / Model-independent",
        "Filter / Model-independent",
        "Wrapper / Model-dependent"
    ],

    "Selected_Features": [
        len(mi_selected_features),
        len(chi_selected_features),
        len(rfe_selected_features)
    ],

    "Selection_Time_sec": [
        mi_selection_time,
        chi_selection_time,
        rfe_selection_time
    ]

})


print(
    feature_selection_summary.to_string(
        index=False
    )
)


# ============================================================
# STEP 11: SAVE RESULTS
# ============================================================

mi_top10.to_csv(
    "MI_Top10_Features.csv",
    index=False
)

chi_top10.to_csv(
    "ChiSquare_Top10_Features.csv",
    index=False
)

rfe_top10.to_csv(
    "RFE_Top10_Features.csv",
    index=False
)

selected_features_table.to_csv(
    "Feature_Selection_Comparison.csv",
    index=False
)

feature_selection_summary.to_csv(
    "Feature_Selection_Summary.csv",
    index=False
)


print("\nResults saved successfully.")


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("FEATURE-SELECTION STAGE COMPLETED")
print("=" * 70)

print(
    "\nMutual Information selected:",
    len(mi_selected_features),
    "features"
)

print(
    "Chi-Square selected:",
    len(chi_selected_features),
    "features"
)

print(
    "RFE selected:",
    len(rfe_selected_features),
    "features"
)

print(
    "\nNext stage:"
    "\nEvaluate the same machine-learning models"
    "\non each feature-selection method."
)




# ============================================================
# MODEL COMPARISON STAGE
#
# Feature Selection:
# 1. Mutual Information
# 2. Chi-Square
# 3. RFE
#
# Models:
# 1. Random Forest
# 2. Logistic Regression
# 3. SVM
# 4. LightGBM
# 5. 1D-CNN
#
# Evaluation:
# 5-Fold Stratified Cross-Validation
# ============================================================


import numpy as np
import pandas as pd
import time
import random
import warnings

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# STEP 11: CHECK REQUIRED LIBRARIES
# ============================================================

print("\n" + "=" * 75)
print("STEP 11: CHECKING MODEL LIBRARIES")
print("=" * 75)


# ------------------------------------------------------------
# LightGBM
# ------------------------------------------------------------

try:
    from lightgbm import LGBMClassifier

    LIGHTGBM_AVAILABLE = True

    print("LightGBM: AVAILABLE")

except ImportError:

    LIGHTGBM_AVAILABLE = False

    print("LightGBM: NOT INSTALLED")


# ------------------------------------------------------------
# TensorFlow for 1D-CNN
# ------------------------------------------------------------

try:
    import tensorflow as tf

    from tensorflow.keras.models import Sequential

    from tensorflow.keras.layers import (
        Input,
        Conv1D,
        MaxPooling1D,
        GlobalAveragePooling1D,
        Dense,
        Dropout
    )

    from tensorflow.keras.callbacks import EarlyStopping

    TENSORFLOW_AVAILABLE = True

    print("TensorFlow / 1D-CNN: AVAILABLE")

except ImportError:

    TENSORFLOW_AVAILABLE = False

    print("TensorFlow / 1D-CNN: NOT INSTALLED")


print("\nLibrary check completed.")


# ============================================================
# STEP 12: REPRODUCIBILITY SETTINGS
# ============================================================

print("\n" + "=" * 75)
print("STEP 12: REPRODUCIBILITY SETTINGS")
print("=" * 75)


SEED = 42

np.random.seed(SEED)

random.seed(SEED)


if TENSORFLOW_AVAILABLE:

    tf.keras.utils.set_random_seed(SEED)


print("Random seed:", SEED)


# ============================================================
# STEP 13: PREPARE FEATURE SETS
# ============================================================

print("\n" + "=" * 75)
print("STEP 13: PREPARING FEATURE SETS")
print("=" * 75)


feature_sets = {

    "Mutual Information":
        X_train_MI,

    "Chi-Square":
        X_train_CHI,

    "RFE":
        X_train_RFE
}


y_model = np.asarray(
    y_train_verified_numeric
)


for feature_method, X_data in feature_sets.items():

    print(
        feature_method,
        "shape:",
        X_data.shape
    )


print(
    "\nTarget shape:",
    y_model.shape
)


# ============================================================
# STEP 14: STRATIFIED 5-FOLD CONFIGURATION
# ============================================================

print("\n" + "=" * 75)
print("STEP 14: 5-FOLD STRATIFIED CROSS-VALIDATION")
print("=" * 75)


N_SPLITS = 5


cv = StratifiedKFold(

    n_splits=N_SPLITS,

    shuffle=True,

    random_state=SEED

)


print(
    "Number of folds:",
    N_SPLITS
)


# ============================================================
# STEP 15: DEFINE 1D-CNN MODEL
# ============================================================

def build_1d_cnn(number_of_features):

    """
    Build a lightweight 1D-CNN model.

    Input:
        10 selected features

    Shape required by Conv1D:
        (samples, features, channels)
    """

    model = Sequential([

        Input(
            shape=(
                number_of_features,
                1
            )
        ),

        Conv1D(
            filters=32,
            kernel_size=3,
            activation="relu",
            padding="same"
        ),

        MaxPooling1D(
            pool_size=2
        ),

        Conv1D(
            filters=16,
            kernel_size=3,
            activation="relu",
            padding="same"
        ),

        GlobalAveragePooling1D(),

        Dense(
            16,
            activation="relu"
        ),

        Dropout(
            0.20
        ),

        Dense(
            1,
            activation="sigmoid"
        )

    ])


    model.compile(

        optimizer="adam",

        loss="binary_crossentropy",

        metrics=["accuracy"]

    )


    return model


# ============================================================
# STEP 16: STORAGE FOR RESULTS
# ============================================================

print("\n" + "=" * 75)
print("STEP 16: INITIALIZING RESULTS")
print("=" * 75)


all_fold_results = []


# ============================================================
# STEP 17: FEATURE-SELECTION LOOP
# ============================================================

for feature_method, X_selected in feature_sets.items():

    print("\n")
    print("#" * 75)

    print(
        "FEATURE SELECTION METHOD:",
        feature_method
    )

    print("#" * 75)


    # Convert DataFrame to NumPy array
    X_values = X_selected.to_numpy()


    # ========================================================
    # MODEL LOOP
    # ========================================================

    model_names = [

        "Random Forest",

        "Logistic Regression",

        "SVM",

        "LightGBM",

        "1D-CNN"

    ]


    for model_name in model_names:

        print("\n" + "-" * 65)

        print(
            feature_method,
            "→",
            model_name
        )

        print("-" * 65)


        # ----------------------------------------------------
        # Skip model if library is unavailable
        # ----------------------------------------------------

        if (
            model_name == "LightGBM"
            and
            not LIGHTGBM_AVAILABLE
        ):

            print(
                "SKIPPED:"
                " LightGBM is not installed."
            )

            continue


        if (
            model_name == "1D-CNN"
            and
            not TENSORFLOW_AVAILABLE
        ):

            print(
                "SKIPPED:"
                " TensorFlow is not installed."
            )

            continue


        fold_number = 1


        # ====================================================
        # CROSS-VALIDATION LOOP
        # ====================================================

        for train_index, val_index in cv.split(
            X_values,
            y_model
        ):

            print(
                "Fold",
                fold_number,
                "/",
                N_SPLITS
            )


            # -----------------------------------------------
            # Split current CV fold
            # -----------------------------------------------

            X_fold_train = X_values[
                train_index
            ]

            X_fold_val = X_values[
                val_index
            ]


            y_fold_train = y_model[
                train_index
            ]

            y_fold_val = y_model[
                val_index
            ]


            # -----------------------------------------------
            # Start total training timer
            # -----------------------------------------------

            training_start = (
                time.perf_counter()
            )


            # =================================================
            # RANDOM FOREST
            # =================================================

            if model_name == "Random Forest":

                model = RandomForestClassifier(

                    n_estimators=100,

                    class_weight="balanced",

                    random_state=SEED,

                    n_jobs=-1

                )


                model.fit(

                    X_fold_train,

                    y_fold_train

                )


                training_end = (
                    time.perf_counter()
                )


                inference_start = (
                    time.perf_counter()
                )


                y_pred = model.predict(
                    X_fold_val
                )


                inference_end = (
                    time.perf_counter()
                )


            # =================================================
            # LOGISTIC REGRESSION
            # =================================================

            elif model_name == "Logistic Regression":

                # Scaling is fitted ONLY on
                # the current training fold.

                scaler = StandardScaler()


                X_fold_train_scaled = (
                    scaler.fit_transform(
                        X_fold_train
                    )
                )


                X_fold_val_scaled = (
                    scaler.transform(
                        X_fold_val
                    )
                )


                model = LogisticRegression(

                    max_iter=5000,

                    class_weight="balanced",

                    random_state=SEED

                )


                model.fit(

                    X_fold_train_scaled,

                    y_fold_train

                )


                training_end = (
                    time.perf_counter()
                )


                inference_start = (
                    time.perf_counter()
                )


                y_pred = model.predict(
                    X_fold_val_scaled
                )


                inference_end = (
                    time.perf_counter()
                )


            # =================================================
            # SVM
            # =================================================

            elif model_name == "SVM":

                scaler = StandardScaler()


                X_fold_train_scaled = (
                    scaler.fit_transform(
                        X_fold_train
                    )
                )


                X_fold_val_scaled = (
                    scaler.transform(
                        X_fold_val
                    )
                )


                model = SVC(

                    kernel="rbf",

                    class_weight="balanced",

                    random_state=SEED

                )


                model.fit(

                    X_fold_train_scaled,

                    y_fold_train

                )


                training_end = (
                    time.perf_counter()
                )


                inference_start = (
                    time.perf_counter()
                )


                y_pred = model.predict(
                    X_fold_val_scaled
                )


                inference_end = (
                    time.perf_counter()
                )


            # =================================================
            # LIGHTGBM
            # =================================================

            elif model_name == "LightGBM":

                model = LGBMClassifier(

                    n_estimators=100,

                    learning_rate=0.05,

                    num_leaves=31,

                    class_weight="balanced",

                    random_state=SEED,

                    n_jobs=-1,

                    verbosity=-1

                )


                model.fit(

                    X_fold_train,

                    y_fold_train

                )


                training_end = (
                    time.perf_counter()
                )


                inference_start = (
                    time.perf_counter()
                )


                y_pred = model.predict(
                    X_fold_val
                )


                inference_end = (
                    time.perf_counter()
                )


            # =================================================
            # 1D-CNN
            # =================================================

            elif model_name == "1D-CNN":

                # --------------------------------------------
                # Standardize data
                # only using current training fold.
                # --------------------------------------------

                cnn_scaler = StandardScaler()


                X_fold_train_scaled = (
                    cnn_scaler.fit_transform(
                        X_fold_train
                    )
                )


                X_fold_val_scaled = (
                    cnn_scaler.transform(
                        X_fold_val
                    )
                )


                # Conv1D requires 3D input:
                #
                # samples × features × channels
                # --------------------------------------------

                X_fold_train_cnn = (
                    X_fold_train_scaled.reshape(
                        X_fold_train_scaled.shape[0],
                        X_fold_train_scaled.shape[1],
                        1
                    )
                )


                X_fold_val_cnn = (
                    X_fold_val_scaled.reshape(
                        X_fold_val_scaled.shape[0],
                        X_fold_val_scaled.shape[1],
                        1
                    )
                )


                # Reset TensorFlow model/session
                # between CV folds.

                tf.keras.backend.clear_session()


                tf.keras.utils.set_random_seed(
                    SEED + fold_number
                )


                model = build_1d_cnn(

                    X_fold_train_cnn.shape[1]

                )


                early_stopping = EarlyStopping(

                    monitor="val_loss",

                    patience=3,

                    restore_best_weights=True,

                    verbose=0

                )


                model.fit(

                    X_fold_train_cnn,

                    y_fold_train,

                    epochs=20,

                    batch_size=256,

                    validation_split=0.10,

                    callbacks=[
                        early_stopping
                    ],

                    verbose=0,

                    shuffle=True

                )


                training_end = (
                    time.perf_counter()
                )


                inference_start = (
                    time.perf_counter()
                )


                probabilities = model.predict(

                    X_fold_val_cnn,

                    batch_size=256,

                    verbose=0

                ).ravel()


                y_pred = (

                    probabilities >= 0.50

                ).astype(int)


                inference_end = (
                    time.perf_counter()
                )


            # =================================================
            # CALCULATE METRICS
            # =================================================

            accuracy = accuracy_score(

                y_fold_val,

                y_pred

            )


            precision_macro = precision_score(

                y_fold_val,

                y_pred,

                average="macro",

                zero_division=0

            )


            recall_macro = recall_score(

                y_fold_val,

                y_pred,

                average="macro",

                zero_division=0

            )


            f1_macro = f1_score(

                y_fold_val,

                y_pred,

                average="macro",

                zero_division=0

            )


            training_time = (

                training_end
                -
                training_start

            )


            inference_time = (

                inference_end
                -
                inference_start

            )


            # -----------------------------------------------
            # Store results
            # -----------------------------------------------

            all_fold_results.append({

                "Feature_Selection":
                    feature_method,

                "Model":
                    model_name,

                "Fold":
                    fold_number,

                "Accuracy":
                    accuracy,

                "Precision_Macro":
                    precision_macro,

                "Recall_Macro":
                    recall_macro,

                "F1_Macro":
                    f1_macro,

                "Training_Time_sec":
                    training_time,

                "Inference_Time_sec":
                    inference_time

            })


            print(
                "Macro F1:",
                round(
                    f1_macro,
                    6
                )
            )


            fold_number += 1


# ============================================================
# STEP 18: CONVERT RESULTS TO DATAFRAME
# ============================================================

print("\n" + "=" * 75)
print("STEP 18: CREATING RESULTS TABLE")
print("=" * 75)


fold_results_df = pd.DataFrame(
    all_fold_results
)


print(
    "\nTotal completed fold experiments:",
    len(fold_results_df)
)


# ============================================================
# STEP 19: CALCULATE MEAN ± STANDARD DEVIATION
# ============================================================

print("\n" + "=" * 75)
print("STEP 19: CROSS-VALIDATION SUMMARY")
print("=" * 75)


cv_summary = (

    fold_results_df

    .groupby([
        "Feature_Selection",
        "Model"
    ])

    .agg(

        Accuracy_Mean=(
            "Accuracy",
            "mean"
        ),

        Accuracy_Std=(
            "Accuracy",
            "std"
        ),

        Precision_Macro_Mean=(
            "Precision_Macro",
            "mean"
        ),

        Precision_Macro_Std=(
            "Precision_Macro",
            "std"
        ),

        Recall_Macro_Mean=(
            "Recall_Macro",
            "mean"
        ),

        Recall_Macro_Std=(
            "Recall_Macro",
            "std"
        ),

        F1_Macro_Mean=(
            "F1_Macro",
            "mean"
        ),

        F1_Macro_Std=(
            "F1_Macro",
            "std"
        ),

        Training_Time_Mean_sec=(
            "Training_Time_sec",
            "mean"
        ),

        Inference_Time_Mean_sec=(
            "Inference_Time_sec",
            "mean"
        )

    )

    .reset_index()

)


# Sort highest F1 first

cv_summary = cv_summary.sort_values(

    by="F1_Macro_Mean",

    ascending=False

).reset_index(drop=True)


print(
    "\nCOMPLETE MODEL COMPARISON:"
)


print(
    cv_summary.to_string(
        index=False
    )
)


# ============================================================
# STEP 20: CREATE SIMPLE F1 COMPARISON TABLE
# ============================================================

print("\n" + "=" * 75)
print("STEP 20: MACRO F1 COMPARISON")
print("=" * 75)


f1_comparison = cv_summary[[

    "Feature_Selection",

    "Model",

    "F1_Macro_Mean",

    "F1_Macro_Std"

]].copy()


print(
    f1_comparison.to_string(
        index=False
    )
)


# ============================================================
# STEP 21: BEST MODEL FOR EACH FEATURE-SELECTION METHOD
# ============================================================

print("\n" + "=" * 75)
print("STEP 21: BEST MODEL FOR EACH FEATURE-SELECTION METHOD")
print("=" * 75)


best_by_feature_method = (

    cv_summary

    .sort_values(

        "F1_Macro_Mean",

        ascending=False

    )

    .groupby(
        "Feature_Selection",
        as_index=False
    )

    .first()

)


print(
    best_by_feature_method[
        [
            "Feature_Selection",
            "Model",
            "F1_Macro_Mean",
            "F1_Macro_Std"
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# STEP 22: BEST OVERALL COMBINATION
# ============================================================

print("\n" + "=" * 75)
print("STEP 22: BEST OVERALL COMBINATION")
print("=" * 75)


best_overall = cv_summary.iloc[0]


print(
    "Feature Selection:",
    best_overall[
        "Feature_Selection"
    ]
)


print(
    "Model:",
    best_overall[
        "Model"
    ]
)


print(
    "Mean Macro F1:",
    round(
        best_overall[
            "F1_Macro_Mean"
        ],
        6
    )
)


print(
    "Std Macro F1:",
    round(
        best_overall[
            "F1_Macro_Std"
        ],
        6
    )
)


# ============================================================
# STEP 23: SAVE RESULTS
# ============================================================

fold_results_df.to_csv(

    "All_Model_CV_Fold_Results.csv",

    index=False

)


cv_summary.to_csv(

    "Model_Comparison_CV_Summary.csv",

    index=False

)


f1_comparison.to_csv(

    "Macro_F1_Model_Comparison.csv",

    index=False

)


best_by_feature_method.to_csv(

    "Best_Model_Per_Feature_Method.csv",

    index=False

)


print("\nResults saved successfully.")


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 75)
print("MODEL COMPARISON STAGE COMPLETED")
print("=" * 75)


print(
    "\nThe models were compared using"
    " 5-fold Stratified Cross-Validation."
)


print(
    "\nThe holdout test set was NOT used"
    " for selecting the best model."
)


print(
    "\nNext stage:"
)


print(
    "1. Analyze MI vs Chi-Square vs RFE"
)


print(
    "2. Analyze RF vs LR vs SVM"
    " vs LightGBM vs 1D-CNN"
)


print(
    "3. Select candidate model(s)"
)


print(
    "4. Final holdout-test evaluation"
)


print(
    "5. Measure deployability:"
)


print(
    "   - inference latency"
)


print(
    "   - model size"
)


print(
    "   - RAM usage"
)


print(
    "   - CPU usage"
)


print(
    "   - throughput"
)

# ============================================================
# FINAL HOLDOUT TEST EVALUATION
#
# Candidate combinations:
# 1. MI + Random Forest
# 2. MI + LightGBM
# 3. MI + 1D-CNN
#
# IMPORTANT:
# - MI features were selected using training data only.
# - No new feature selection is performed here.
# - Models are trained on training data.
# - Final evaluation is performed on the held-out test set.
# ============================================================

import numpy as np
import pandas as pd
import time
import random

from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from lightgbm import LGBMClassifier

import tensorflow as tf

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    GlobalAveragePooling1D,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import EarlyStopping


# ============================================================
# STEP 24: REPRODUCIBILITY
# ============================================================

print("\n" + "=" * 80)
print("STEP 24: FINAL TEST EVALUATION - REPRODUCIBILITY")
print("=" * 80)


SEED = 42

np.random.seed(SEED)
random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

print("Random seed:", SEED)


# ============================================================
# STEP 25: PREPARE MI TRAINING AND TEST DATA
# ============================================================

print("\n" + "=" * 80)
print("STEP 25: PREPARING MI TOP-10 DATA")
print("=" * 80)


print("MI Training shape:", X_train_MI.shape)
print("MI Testing shape :", X_test_MI.shape)


# Convert target to NumPy arrays
y_train_final = np.asarray(
    y_train_verified_ml
)

y_test_final = np.asarray(
    y_test_verified_ml
)

print("Training target shape:", y_train_final.shape)
print("Testing target shape :", y_test_final.shape)


print("\nFinal MI-selected features:")

for i, feature in enumerate(
    X_train_MI.columns,
    start=1
):
    print(i, feature)


# Storage for final results
final_results = []


# ============================================================
# HELPER FUNCTION FOR EVALUATION
# ============================================================

def evaluate_final_model(
    model_name,
    y_true,
    y_pred,
    training_time,
    inference_time
):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision_macro = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall_macro = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )


    # --------------------------------------------------------
    # Per-class metrics
    # --------------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        target_names=[
            "Normal",
            "Attack"
        ],
        output_dict=True,
        zero_division=0
    )


    normal_f1 = report[
        "Normal"
    ]["f1-score"]

    attack_f1 = report[
        "Attack"
    ]["f1-score"]


    cm = confusion_matrix(
        y_true,
        y_pred
    )


    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print(model_name)
    print("-" * 70)

    print(
        "Accuracy        :",
        round(accuracy, 6)
    )

    print(
        "Precision Macro :",
        round(precision_macro, 6)
    )

    print(
        "Recall Macro    :",
        round(recall_macro, 6)
    )

    print(
        "Macro F1        :",
        round(f1_macro, 6)
    )

    print(
        "Normal F1       :",
        round(normal_f1, 6)
    )

    print(
        "Attack F1       :",
        round(attack_f1, 6)
    )

    print(
        "Training Time   :",
        round(training_time, 6),
        "seconds"
    )

    print(
        "Inference Time  :",
        round(inference_time, 6),
        "seconds"
    )


    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=[
                "Normal",
                "Attack"
            ],
            digits=6,
            zero_division=0
        )
    )


    print("Confusion Matrix:")

    print(cm)


    # --------------------------------------------------------
    # Store summary
    # --------------------------------------------------------

    final_results.append({

        "Feature_Selection":
            "Mutual Information",

        "Model":
            model_name,

        "Accuracy":
            accuracy,

        "Precision_Macro":
            precision_macro,

        "Recall_Macro":
            recall_macro,

        "F1_Macro":
            f1_macro,

        "Normal_F1":
            normal_f1,

        "Attack_F1":
            attack_f1,

        "Training_Time_sec":
            training_time,

        "Inference_Time_sec":
            inference_time

    })


    return cm


# ============================================================
# STEP 26: MI + RANDOM FOREST
# ============================================================

print("\n" + "=" * 80)
print("STEP 26: MI + RANDOM FOREST")
print("=" * 80)


rf_final = RandomForestClassifier(

    n_estimators=100,

    class_weight="balanced",

    random_state=SEED,

    n_jobs=-1

)


# Training timer
rf_train_start = time.perf_counter()

rf_final.fit(

    X_train_MI,

    y_train_final

)

rf_train_end = time.perf_counter()


rf_training_time = (
    rf_train_end
    -
    rf_train_start
)


# Prediction timer
rf_inference_start = time.perf_counter()

rf_pred = rf_final.predict(
    X_test_MI
)

rf_inference_end = time.perf_counter()


rf_inference_time = (
    rf_inference_end
    -
    rf_inference_start
)


rf_cm = evaluate_final_model(

    "Random Forest",

    y_test_final,

    rf_pred,

    rf_training_time,

    rf_inference_time

)


# ============================================================
# STEP 27: MI + LIGHTGBM
# ============================================================

print("\n" + "=" * 80)
print("STEP 27: MI + LIGHTGBM")
print("=" * 80)


lgbm_final = LGBMClassifier(

    n_estimators=100,

    learning_rate=0.05,

    num_leaves=31,

    class_weight="balanced",

    random_state=SEED,

    n_jobs=-1,

    verbosity=-1

)


# Training timer
lgbm_train_start = time.perf_counter()

lgbm_final.fit(

    X_train_MI,

    y_train_final

)

lgbm_train_end = time.perf_counter()


lgbm_training_time = (
    lgbm_train_end
    -
    lgbm_train_start
)


# Prediction timer
lgbm_inference_start = time.perf_counter()

lgbm_pred = lgbm_final.predict(
    X_test_MI
)

lgbm_inference_end = time.perf_counter()


lgbm_inference_time = (
    lgbm_inference_end
    -
    lgbm_inference_start
)


lgbm_cm = evaluate_final_model(

    "LightGBM",

    y_test_final,

    lgbm_pred,

    lgbm_training_time,

    lgbm_inference_time

)


# ============================================================
# STEP 28: BUILD FINAL 1D-CNN
# ============================================================

print("\n" + "=" * 80)
print("STEP 28: MI + 1D-CNN")
print("=" * 80)


def build_final_1d_cnn(
    number_of_features
):

    model = Sequential([

        Input(
            shape=(
                number_of_features,
                1
            )
        ),

        Conv1D(
            filters=32,
            kernel_size=3,
            activation="relu",
            padding="same"
        ),

        MaxPooling1D(
            pool_size=2
        ),

        Conv1D(
            filters=16,
            kernel_size=3,
            activation="relu",
            padding="same"
        ),

        GlobalAveragePooling1D(),

        Dense(
            16,
            activation="relu"
        ),

        Dropout(
            0.20
        ),

        Dense(
            1,
            activation="sigmoid"
        )

    ])


    model.compile(

        optimizer="adam",

        loss="binary_crossentropy",

        metrics=["accuracy"]

    )


    return model


# ============================================================
# STEP 29: SCALE DATA FOR CNN
# ============================================================

cnn_scaler_final = StandardScaler()


# Fit ONLY on training data
X_train_cnn_scaled = (
    cnn_scaler_final.fit_transform(
        X_train_MI
    )
)


# Apply same transformation to test data
X_test_cnn_scaled = (
    cnn_scaler_final.transform(
        X_test_MI
    )
)


# Convert to 3D for Conv1D
#
# shape:
# samples × features × channels

X_train_cnn_final = (
    X_train_cnn_scaled.reshape(

        X_train_cnn_scaled.shape[0],

        X_train_cnn_scaled.shape[1],

        1

    )
)


X_test_cnn_final = (
    X_test_cnn_scaled.reshape(

        X_test_cnn_scaled.shape[0],

        X_test_cnn_scaled.shape[1],

        1

    )
)


print(
    "CNN Training shape:",
    X_train_cnn_final.shape
)

print(
    "CNN Testing shape :",
    X_test_cnn_final.shape
)


# ============================================================
# STEP 30: TRAIN FINAL CNN
# ============================================================

tf.keras.backend.clear_session()

tf.keras.utils.set_random_seed(
    SEED
)


cnn_final = build_final_1d_cnn(

    X_train_cnn_final.shape[1]

)


early_stopping_final = EarlyStopping(

    monitor="val_loss",

    patience=3,

    restore_best_weights=True,

    verbose=1

)


cnn_train_start = (
    time.perf_counter()
)


cnn_history = cnn_final.fit(

    X_train_cnn_final,

    y_train_final,

    epochs=20,

    batch_size=256,

    validation_split=0.10,

    callbacks=[
        early_stopping_final
    ],

    verbose=1,

    shuffle=True

)


cnn_train_end = (
    time.perf_counter()
)


cnn_training_time = (

    cnn_train_end
    -
    cnn_train_start

)


# ============================================================
# STEP 31: CNN TEST PREDICTION
# ============================================================

cnn_inference_start = (
    time.perf_counter()
)


cnn_probabilities = (

    cnn_final.predict(

        X_test_cnn_final,

        batch_size=256,

        verbose=0

    )

    .ravel()

)


cnn_inference_end = (
    time.perf_counter()
)


cnn_inference_time = (

    cnn_inference_end
    -
    cnn_inference_start

)


# Binary decision threshold
cnn_pred = (

    cnn_probabilities >= 0.50

).astype(int)


cnn_cm = evaluate_final_model(

    "1D-CNN",

    y_test_final,

    cnn_pred,

    cnn_training_time,

    cnn_inference_time

)


# ============================================================
# STEP 32: FINAL TEST COMPARISON TABLE
# ============================================================

print("\n" + "=" * 80)
print("STEP 32: FINAL HOLDOUT TEST COMPARISON")
print("=" * 80)


final_results_df = pd.DataFrame(
    final_results
)


final_results_df = (
    final_results_df

    .sort_values(

        by="F1_Macro",

        ascending=False

    )

    .reset_index(
        drop=True
    )
)


print(
    final_results_df[
        [
            "Model",
            "Accuracy",
            "Precision_Macro",
            "Recall_Macro",
            "F1_Macro",
            "Normal_F1",
            "Attack_F1"
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# STEP 33: BEST PREDICTIVE MODEL ON FINAL TEST
# ============================================================

print("\n" + "=" * 80)
print("STEP 33: BEST PREDICTIVE MODEL")
print("=" * 80)


best_final_model = (
    final_results_df.iloc[0]
)


print(
    "Feature Selection:",
    best_final_model[
        "Feature_Selection"
    ]
)


print(
    "Model:",
    best_final_model[
        "Model"
    ]
)


print(
    "Test Macro F1:",
    round(
        best_final_model[
            "F1_Macro"
        ],
        6
    )
)


print(
    "Test Accuracy:",
    round(
        best_final_model[
            "Accuracy"
        ],
        6
    )
)


# ============================================================
# STEP 34: SAVE FINAL RESULTS
# ============================================================

final_results_df.to_csv(

    "Final_MI_Test_Comparison.csv",

    index=False

)


pd.DataFrame(

    rf_cm,

    index=[
        "Actual_Normal",
        "Actual_Attack"
    ],

    columns=[
        "Predicted_Normal",
        "Predicted_Attack"
    ]

).to_csv(

    "RF_Final_Confusion_Matrix.csv"

)


pd.DataFrame(

    lgbm_cm,

    index=[
        "Actual_Normal",
        "Actual_Attack"
    ],

    columns=[
        "Predicted_Normal",
        "Predicted_Attack"
    ]

).to_csv(

    "LightGBM_Final_Confusion_Matrix.csv"

)


pd.DataFrame(

    cnn_cm,

    index=[
        "Actual_Normal",
        "Actual_Attack"
    ],

    columns=[
        "Predicted_Normal",
        "Predicted_Attack"
    ]

).to_csv(

    "CNN_Final_Confusion_Matrix.csv"

)


print(
    "\nFinal results saved successfully."
)



# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 80)
print("FINAL MI-BASED MODEL EVALUATION COMPLETED")
print("=" * 80)


print(
    "\nModels evaluated:"
)


print(
    "1. MI + Random Forest"
)


print(
    "2. MI + LightGBM"
)


print(
    "3. MI + 1D-CNN"
)


print(
    "\nNext stage:"
)


print(
    "Deployability evaluation:"
)


print(
    "- inference latency"
)


print(
    "- model size"
)


print(
    "- RAM usage"
)


print(
    "- CPU usage"
)


print(
    "- throughput"
)




# ============================================================
# DEPLOYABILITY EVALUATION
#
# Models:
# 1. MI + Random Forest
# 2. MI + LightGBM
# 3. MI + 1D-CNN
#
# Metrics:
# - Inference latency
# - Model size
# - RAM usage
# - CPU usage
# - Throughput
# ============================================================

import os
import gc
import time
import tempfile
import threading
import psutil
import joblib
import numpy as np
import pandas as pd


# ============================================================
# STEP 35: DEPLOYABILITY CONFIGURATION
# ============================================================

print("\n" + "=" * 85)
print("STEP 35: DEPLOYABILITY EVALUATION")
print("=" * 85)


PROCESS = psutil.Process(os.getpid())

N_SAMPLES = len(X_test_MI)

WARMUP_RUNS = 2
BENCHMARK_RUNS = 5

print("Test samples:", N_SAMPLES)
print("Warm-up runs:", WARMUP_RUNS)
print("Measured runs:", BENCHMARK_RUNS)
print("Logical CPU cores:", psutil.cpu_count(logical=True))


# ============================================================
# STEP 36: HELPER - MODEL SIZE
# ============================================================

def get_file_size_mb(file_path):

    size_bytes = os.path.getsize(file_path)

    return size_bytes / (1024 ** 2)


def measure_rf_size(model):

    with tempfile.TemporaryDirectory() as temp_dir:

        path = os.path.join(
            temp_dir,
            "random_forest.joblib"
        )

        joblib.dump(
            model,
            path,
            compress=3
        )

        model_size_mb = get_file_size_mb(path)

    return model_size_mb


def measure_lgbm_size(model):

    with tempfile.TemporaryDirectory() as temp_dir:

        path = os.path.join(
            temp_dir,
            "lightgbm_model.txt"
        )

        model.booster_.save_model(path)

        model_size_mb = get_file_size_mb(path)

    return model_size_mb


def measure_cnn_size(
    model,
    scaler
):

    with tempfile.TemporaryDirectory() as temp_dir:

        model_path = os.path.join(
            temp_dir,
            "cnn_model.keras"
        )

        scaler_path = os.path.join(
            temp_dir,
            "cnn_scaler.joblib"
        )

        model.save(
            model_path,
            include_optimizer=False
        )

        joblib.dump(
            scaler,
            scaler_path,
            compress=3
        )

        model_size_mb = get_file_size_mb(
            model_path
        )

        scaler_size_mb = get_file_size_mb(
            scaler_path
        )

        total_size_mb = (
            model_size_mb
            +
            scaler_size_mb
        )

    return (
        model_size_mb,
        scaler_size_mb,
        total_size_mb
    )


# ============================================================
# STEP 37: HELPER - PEAK RAM MONITOR
# ============================================================

class PeakMemoryMonitor:

    def __init__(
        self,
        process,
        interval=0.005
    ):

        self.process = process
        self.interval = interval

        self.running = False

        self.peak_rss = 0

        self.thread = None


    def _monitor(self):

        while self.running:

            try:

                current_rss = (
                    self.process
                    .memory_info()
                    .rss
                )

                if current_rss > self.peak_rss:

                    self.peak_rss = current_rss

            except psutil.Error:

                pass

            time.sleep(
                self.interval
            )


    def start(self):

        self.peak_rss = (
            self.process
            .memory_info()
            .rss
        )

        self.running = True

        self.thread = threading.Thread(
            target=self._monitor
        )

        self.thread.daemon = True

        self.thread.start()


    def stop(self):

        self.running = False

        if self.thread is not None:

            self.thread.join()

        return self.peak_rss


# ============================================================
# STEP 38: GENERIC INFERENCE BENCHMARK
# ============================================================

def benchmark_model(
    model_name,
    prediction_function,
    number_of_samples,
    warmup_runs=2,
    benchmark_runs=5
):

    print("\n" + "-" * 75)

    print(
        "Benchmarking:",
        model_name
    )

    print("-" * 75)


    # --------------------------------------------------------
    # Warm-up
    # --------------------------------------------------------

    for _ in range(warmup_runs):

        _ = prediction_function()


    gc.collect()


    latency_results = []
    throughput_results = []
    ram_results = []
    cpu_results = []


    logical_cpu_count = (
        psutil.cpu_count(logical=True)
        or
        1
    )


    # --------------------------------------------------------
    # Repeated benchmark
    # --------------------------------------------------------

    for run in range(
        1,
        benchmark_runs + 1
    ):

        gc.collect()


        # -----------------------------------------------
        # Baseline RAM
        # -----------------------------------------------

        baseline_ram = (
            PROCESS
            .memory_info()
            .rss
        )


        # -----------------------------------------------
        # CPU time before inference
        # -----------------------------------------------

        cpu_before = PROCESS.cpu_times()

        process_cpu_before = (
            cpu_before.user
            +
            cpu_before.system
        )


        # -----------------------------------------------
        # Start RAM monitor
        # -----------------------------------------------

        memory_monitor = PeakMemoryMonitor(
            PROCESS
        )

        memory_monitor.start()


        # -----------------------------------------------
        # Start timer
        # -----------------------------------------------

        start_time = (
            time.perf_counter()
        )


        # -----------------------------------------------
        # Run prediction
        # -----------------------------------------------

        predictions = (
            prediction_function()
        )


        # -----------------------------------------------
        # Stop timer
        # -----------------------------------------------

        end_time = (
            time.perf_counter()
        )


        # -----------------------------------------------
        # Stop RAM monitor
        # -----------------------------------------------

        peak_ram = (
            memory_monitor.stop()
        )


        # -----------------------------------------------
        # CPU time after inference
        # -----------------------------------------------

        cpu_after = PROCESS.cpu_times()

        process_cpu_after = (
            cpu_after.user
            +
            cpu_after.system
        )


        wall_time = (
            end_time
            -
            start_time
        )


        process_cpu_time = (
            process_cpu_after
            -
            process_cpu_before
        )


        # -----------------------------------------------
        # Per-sample latency
        # -----------------------------------------------

        latency_ms = (

            wall_time
            /
            number_of_samples

        ) * 1000


        # -----------------------------------------------
        # Throughput
        # -----------------------------------------------

        throughput = (

            number_of_samples
            /
            wall_time

        )


        # -----------------------------------------------
        # Additional RAM used during inference
        # -----------------------------------------------

        additional_ram_mb = (

            max(
                0,
                peak_ram - baseline_ram
            )

            /
            (1024 ** 2)

        )


        # -----------------------------------------------
        # CPU usage
        #
        # Normalized so approximately:
        #
        # 100% = full use of the whole CPU
        #
        # rather than 100% = one CPU core.
        # -----------------------------------------------

        if wall_time > 0:

            cpu_usage_percent = (

                process_cpu_time
                /
                wall_time
                /
                logical_cpu_count

            ) * 100

        else:

            cpu_usage_percent = 0


        latency_results.append(
            latency_ms
        )

        throughput_results.append(
            throughput
        )

        ram_results.append(
            additional_ram_mb
        )

        cpu_results.append(
            cpu_usage_percent
        )


        print(
            f"Run {run}: "
            f"Latency = {latency_ms:.6f} ms/sample, "
            f"Throughput = {throughput:.2f} samples/sec, "
            f"RAM = {additional_ram_mb:.3f} MB, "
            f"CPU = {cpu_usage_percent:.2f}%"
        )


    # --------------------------------------------------------
    # Final statistics
    # --------------------------------------------------------

    result = {

        "Model":
            model_name,

        "Latency_ms_per_sample_Mean":
            np.mean(
                latency_results
            ),

        "Latency_ms_per_sample_Std":
            np.std(
                latency_results
            ),

        "Throughput_samples_per_sec_Mean":
            np.mean(
                throughput_results
            ),

        "Throughput_samples_per_sec_Std":
            np.std(
                throughput_results
            ),

        "Peak_Additional_RAM_MB_Mean":
            np.mean(
                ram_results
            ),

        "Peak_Additional_RAM_MB_Max":
            np.max(
                ram_results
            ),

        "CPU_Usage_Percent_Mean":
            np.mean(
                cpu_results
            ),

        "CPU_Usage_Percent_Std":
            np.std(
                cpu_results
            )

    }


    return result


# ============================================================
# STEP 39: MEASURE MODEL SIZES
# ============================================================

print("\n" + "=" * 85)
print("STEP 39: MODEL SIZE")
print("=" * 85)


rf_size_mb = measure_rf_size(
    rf_final
)


lgbm_size_mb = measure_lgbm_size(
    lgbm_final
)


(
    cnn_model_size_mb,
    cnn_scaler_size_mb,
    cnn_total_size_mb

) = measure_cnn_size(

    cnn_final,

    cnn_scaler_final

)


print(
    "Random Forest model size:",
    round(
        rf_size_mb,
        4
    ),
    "MB"
)


print(
    "LightGBM model size:",
    round(
        lgbm_size_mb,
        4
    ),
    "MB"
)


print(
    "1D-CNN model size:",
    round(
        cnn_model_size_mb,
        4
    ),
    "MB"
)


print(
    "CNN scaler size:",
    round(
        cnn_scaler_size_mb,
        4
    ),
    "MB"
)


print(
    "CNN total deployment artifact size:",
    round(
        cnn_total_size_mb,
        4
    ),
    "MB"
)


# ============================================================
# STEP 40: DEFINE PREDICTION FUNCTIONS
# ============================================================

def predict_rf():

    return rf_final.predict(
        X_test_MI
    )


def predict_lgbm():

    return lgbm_final.predict(
        X_test_MI
    )


def predict_cnn():

    probabilities = cnn_final.predict(

        X_test_cnn_final,

        batch_size=256,

        verbose=0

    ).ravel()


    return (

        probabilities >= 0.50

    ).astype(int)


# ============================================================
# STEP 41: RANDOM FOREST DEPLOYABILITY
# ============================================================

print("\n" + "=" * 85)
print("STEP 41: MI + RANDOM FOREST DEPLOYABILITY")
print("=" * 85)


rf_deployment = benchmark_model(

    "Random Forest",

    predict_rf,

    N_SAMPLES,

    WARMUP_RUNS,

    BENCHMARK_RUNS

)


rf_deployment[
    "Model_Size_MB"
] = rf_size_mb


rf_deployment[
    "Total_Deployment_Size_MB"
] = rf_size_mb


# ============================================================
# STEP 42: LIGHTGBM DEPLOYABILITY
# ============================================================

print("\n" + "=" * 85)
print("STEP 42: MI + LIGHTGBM DEPLOYABILITY")
print("=" * 85)


lgbm_deployment = benchmark_model(

    "LightGBM",

    predict_lgbm,

    N_SAMPLES,

    WARMUP_RUNS,

    BENCHMARK_RUNS

)


lgbm_deployment[
    "Model_Size_MB"
] = lgbm_size_mb


lgbm_deployment[
    "Total_Deployment_Size_MB"
] = lgbm_size_mb


# ============================================================
# STEP 43: 1D-CNN DEPLOYABILITY
# ============================================================

print("\n" + "=" * 85)
print("STEP 43: MI + 1D-CNN DEPLOYABILITY")
print("=" * 85)


cnn_deployment = benchmark_model(

    "1D-CNN",

    predict_cnn,

    N_SAMPLES,

    WARMUP_RUNS,

    BENCHMARK_RUNS

)


cnn_deployment[
    "Model_Size_MB"
] = cnn_model_size_mb


cnn_deployment[
    "Total_Deployment_Size_MB"
] = cnn_total_size_mb


# ============================================================
# STEP 44: DEPLOYABILITY SUMMARY
# ============================================================

print("\n" + "=" * 85)
print("STEP 44: DEPLOYABILITY SUMMARY")
print("=" * 85)


deployment_results = pd.DataFrame([

    rf_deployment,

    lgbm_deployment,

    cnn_deployment

])


# Arrange important columns
deployment_results = deployment_results[[

    "Model",

    "Latency_ms_per_sample_Mean",

    "Latency_ms_per_sample_Std",

    "Model_Size_MB",

    "Total_Deployment_Size_MB",

    "Peak_Additional_RAM_MB_Mean",

    "Peak_Additional_RAM_MB_Max",

    "CPU_Usage_Percent_Mean",

    "CPU_Usage_Percent_Std",

    "Throughput_samples_per_sec_Mean",

    "Throughput_samples_per_sec_Std"

]]


print(
    deployment_results.to_string(
        index=False
    )
)


# ============================================================
# STEP 45: SIMPLE DEPLOYABILITY TABLE
# ============================================================

print("\n" + "=" * 85)
print("STEP 45: SIMPLE DEPLOYABILITY COMPARISON")
print("=" * 85)


simple_deployment = deployment_results[[

    "Model",

    "Latency_ms_per_sample_Mean",

    "Model_Size_MB",

    "Peak_Additional_RAM_MB_Mean",

    "CPU_Usage_Percent_Mean",

    "Throughput_samples_per_sec_Mean"

]].copy()


simple_deployment.columns = [

    "Model",

    "Latency_ms_per_sample",

    "Model_Size_MB",

    "RAM_MB",

    "CPU_Percent",

    "Throughput_samples_sec"

]


print(
    simple_deployment.to_string(
        index=False
    )
)


# ============================================================
# STEP 46: COMBINE PERFORMANCE + DEPLOYABILITY
# ============================================================

print("\n" + "=" * 85)
print("STEP 46: PERFORMANCE + DEPLOYABILITY")
print("=" * 85)


performance_results = (
    final_results_df[
        [
            "Model",
            "Accuracy",
            "F1_Macro"
        ]
    ]
    .copy()
)


final_performance_deployment = (

    performance_results.merge(

        simple_deployment,

        on="Model",

        how="inner"

    )

)


final_performance_deployment = (

    final_performance_deployment

    .sort_values(

        by="F1_Macro",

        ascending=False

    )

    .reset_index(
        drop=True
    )

)


print(

    final_performance_deployment.to_string(
        index=False
    )

)


# ============================================================
# STEP 47: SAVE DEPLOYABILITY RESULTS
# ============================================================

deployment_results.to_csv(

    "MI_Deployability_Detailed_Results.csv",

    index=False

)


simple_deployment.to_csv(

    "MI_Deployability_Summary.csv",

    index=False

)


final_performance_deployment.to_csv(

    "MI_Performance_Deployability_Comparison.csv",

    index=False

)


print(
    "\nDeployability results saved successfully."
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 85)
print("DEPLOYABILITY EVALUATION COMPLETED")
print("=" * 85)


print(
    "\nMetrics evaluated:"
)

print(
    "1. Inference latency"
)

print(
    "2. Model size"
)

print(
    "3. RAM usage"
)

print(
    "4. CPU usage"
)

print(
    "5. Throughput"
)


print(
    "\nThe final model should be selected"
    " based on the trade-off between:"
)

print(
    "- predictive performance"
)

print(
    "- computational efficiency"
)

print(
    "- memory requirements"
)

print(
    "- storage requirements"
)

print(
    "- inference speed"
)


# ============================================================
# FINAL MODEL SELECTION
# Based on the variables already created in Steps 32-47
#
# Main principle:
# Security detection performance is the primary criterion.
# Deployability metrics are then used to assess whether
# the winning model is still practical for lightweight use.
# ============================================================


# ============================================================
# STEP 48: CHECK FINAL COMPARISON DATA
# ============================================================

print("\n" + "=" * 90)
print("STEP 48: FINAL MODEL-SELECTION CHECK")
print("=" * 90)


required_columns = [
    "Model",
    "Accuracy",
    "F1_Macro",
    "Latency_ms_per_sample",
    "Model_Size_MB",
    "RAM_MB",
    "CPU_Percent",
    "Throughput_samples_sec"
]


missing_columns = [
    col
    for col in required_columns
    if col not in final_performance_deployment.columns
]


if len(missing_columns) > 0:

    raise ValueError(
        "Missing columns in final_performance_deployment: "
        + str(missing_columns)
    )


final_selection_table = (
    final_performance_deployment[
        required_columns
    ]
    .copy()
)


print("\nFinal comparison data:")

print(
    final_selection_table.to_string(
        index=False
    )
)


# ============================================================
# STEP 49: FIND THE WINNER FOR EACH METRIC
# ============================================================

print("\n" + "=" * 90)
print("STEP 49: BEST MODEL FOR EACH METRIC")
print("=" * 90)


best_f1 = final_selection_table.loc[
    final_selection_table["F1_Macro"].idxmax()
]


best_accuracy = final_selection_table.loc[
    final_selection_table["Accuracy"].idxmax()
]


best_latency = final_selection_table.loc[
    final_selection_table[
        "Latency_ms_per_sample"
    ].idxmin()
]


best_size = final_selection_table.loc[
    final_selection_table[
        "Model_Size_MB"
    ].idxmin()
]


best_ram = final_selection_table.loc[
    final_selection_table[
        "RAM_MB"
    ].idxmin()
]


best_cpu = final_selection_table.loc[
    final_selection_table[
        "CPU_Percent"
    ].idxmin()
]


best_throughput = final_selection_table.loc[
    final_selection_table[
        "Throughput_samples_sec"
    ].idxmax()
]


print(
    "Highest Macro F1        :",
    best_f1["Model"]
)

print(
    "Highest Accuracy        :",
    best_accuracy["Model"]
)

print(
    "Lowest Inference Latency:",
    best_latency["Model"]
)

print(
    "Smallest Model Size     :",
    best_size["Model"]
)

print(
    "Lowest RAM Usage        :",
    best_ram["Model"]
)

print(
    "Lowest CPU Usage        :",
    best_cpu["Model"]
)

print(
    "Highest Throughput      :",
    best_throughput["Model"]
)


# ============================================================
# STEP 50: FINAL MODEL SELECTION
# ============================================================

print("\n" + "=" * 90)
print("STEP 50: FINAL SELECTED MODEL")
print("=" * 90)


# ------------------------------------------------------------
# For the security framework, predictive performance is
# treated as the primary criterion.
#
# Therefore, the model with the highest Macro F1 is selected.
#
# Deployability results are then reported to verify that
# this model is still lightweight enough for gateway use.
# ------------------------------------------------------------


selected_model_name = best_f1["Model"]


selected_model_row = (
    final_selection_table[
        final_selection_table["Model"]
        == selected_model_name
    ]
    .iloc[0]
)


print(
    "\nSelected Feature-Selection Method:"
)

print(
    "Mutual Information - Top 10 Features"
)


print(
    "\nSelected Machine-Learning Model:"
)

print(
    selected_model_name
)


print(
    "\nPredictive Performance:"
)

print(
    "Accuracy:",
    round(
        selected_model_row["Accuracy"],
        6
    )
)

print(
    "Macro F1:",
    round(
        selected_model_row["F1_Macro"],
        6
    )
)


print(
    "\nDeployability Results:"
)

print(
    "Inference Latency:",
    round(
        selected_model_row[
            "Latency_ms_per_sample"
        ],
        6
    ),
    "ms/sample"
)

print(
    "Model Size:",
    round(
        selected_model_row[
            "Model_Size_MB"
        ],
        6
    ),
    "MB"
)

print(
    "Additional RAM:",
    round(
        selected_model_row[
            "RAM_MB"
        ],
        6
    ),
    "MB"
)

print(
    "CPU Usage:",
    round(
        selected_model_row[
            "CPU_Percent"
        ],
        6
    ),
    "%"
)

print(
    "Throughput:",
    round(
        selected_model_row[
            "Throughput_samples_sec"
        ],
        2
    ),
    "samples/sec"
)


# ============================================================
# STEP 51: RANDOM FOREST vs LIGHTGBM TRADE-OFF
# ============================================================

print("\n" + "=" * 90)
print("STEP 51: RANDOM FOREST vs LIGHTGBM TRADE-OFF")
print("=" * 90)


rf_row = (
    final_selection_table[
        final_selection_table["Model"]
        == "Random Forest"
    ]
    .iloc[0]
)


lgbm_row = (
    final_selection_table[
        final_selection_table["Model"]
        == "LightGBM"
    ]
    .iloc[0]
)


f1_difference = (
    rf_row["F1_Macro"]
    -
    lgbm_row["F1_Macro"]
)


accuracy_difference = (
    rf_row["Accuracy"]
    -
    lgbm_row["Accuracy"]
)


latency_reduction_lgbm = (

    (
        rf_row["Latency_ms_per_sample"]
        -
        lgbm_row["Latency_ms_per_sample"]
    )

    /
    rf_row["Latency_ms_per_sample"]

) * 100


size_reduction_lgbm = (

    (
        rf_row["Model_Size_MB"]
        -
        lgbm_row["Model_Size_MB"]
    )

    /
    rf_row["Model_Size_MB"]

) * 100


ram_reduction_lgbm = (

    (
        rf_row["RAM_MB"]
        -
        lgbm_row["RAM_MB"]
    )

    /
    rf_row["RAM_MB"]

) * 100


throughput_improvement_lgbm = (

    (
        lgbm_row["Throughput_samples_sec"]
        -
        rf_row["Throughput_samples_sec"]
    )

    /
    rf_row["Throughput_samples_sec"]

) * 100


print(
    "Random Forest Macro F1 advantage:",
    round(
        f1_difference,
        6
    )
)


print(
    "Random Forest Accuracy advantage:",
    round(
        accuracy_difference,
        6
    )
)


print(
    "LightGBM latency reduction:",
    round(
        latency_reduction_lgbm,
        2
    ),
    "%"
)


print(
    "LightGBM model-size reduction:",
    round(
        size_reduction_lgbm,
        2
    ),
    "%"
)


print(
    "LightGBM RAM reduction:",
    round(
        ram_reduction_lgbm,
        2
    ),
    "%"
)


print(
    "LightGBM throughput improvement:",
    round(
        throughput_improvement_lgbm,
        2
    ),
    "%"
)


# ============================================================
# STEP 52: FINAL DECISION SUMMARY
# ============================================================

print("\n" + "=" * 90)
print("STEP 52: FINAL DECISION SUMMARY")
print("=" * 90)


print(
    "\nRandom Forest achieved the highest "
    "predictive performance."
)


print(
    "LightGBM achieved better latency, "
    "model size, RAM usage, and throughput."
)


print(
    "\nBecause security detection performance "
    "is the primary requirement of the proposed "
    "framework, while the Random Forest model "
    "still has a small deployment footprint, "
    "Random Forest is selected as the final "
    "machine-learning model."
)


print(
    "\nFINAL ML PIPELINE:"
)

print(
    "RT-IoT2022"
)

print(
    "-> Data Cleaning and Preprocessing"
)

print(
    "-> Mutual Information Top-10 Feature Selection"
)

print(
    "-> Random Forest"
)

print(
    "-> Risk Assessment"
)

print(
    "-> Low / Medium / High Risk"
)

print(
    "-> Adaptive Security Decision"
)


# ============================================================
# STEP 53: SAVE FINAL MODEL-SELECTION RESULTS
# ============================================================

final_selection_table.to_csv(
    "Final_Model_Selection_Comparison.csv",
    index=False
)


selected_model_output = pd.DataFrame(
    [
        {
            "Feature_Selection":
                "Mutual Information Top 10",

            "Selected_Model":
                selected_model_name,

            "Accuracy":
                selected_model_row[
                    "Accuracy"
                ],

            "Macro_F1":
                selected_model_row[
                    "F1_Macro"
                ],

            "Latency_ms_per_sample":
                selected_model_row[
                    "Latency_ms_per_sample"
                ],

            "Model_Size_MB":
                selected_model_row[
                    "Model_Size_MB"
                ],

            "RAM_MB":
                selected_model_row[
                    "RAM_MB"
                ],

            "CPU_Percent":
                selected_model_row[
                    "CPU_Percent"
                ],

            "Throughput_samples_sec":
                selected_model_row[
                    "Throughput_samples_sec"
                ]
        }
    ]
)


selected_model_output.to_csv(
    "Final_Selected_Model.csv",
    index=False
)


tradeoff_output = pd.DataFrame(
    [
        {
            "RF_F1_Advantage":
                f1_difference,

            "RF_Accuracy_Advantage":
                accuracy_difference,

            "LightGBM_Latency_Reduction_Percent":
                latency_reduction_lgbm,

            "LightGBM_Size_Reduction_Percent":
                size_reduction_lgbm,

            "LightGBM_RAM_Reduction_Percent":
                ram_reduction_lgbm,

            "LightGBM_Throughput_Improvement_Percent":
                throughput_improvement_lgbm
        }
    ]
)


tradeoff_output.to_csv(
    "RF_vs_LightGBM_Tradeoff.csv",
    index=False
)


print(
    "\nFinal model-selection results saved successfully."
)


print("\n" + "=" * 90)
print("ML MODEL DEVELOPMENT AND EVALUATION COMPLETED")
print("=" * 90)

print(
    "\nSelected Feature Selection:"
)

print(
    "Mutual Information Top 10"
)

print(
    "Selected Final Model:"
)

print(
    selected_model_name
)

print(
    "\nNEXT FRAMEWORK STAGE:"
)

print(
    "Risk Assessment -> Low / Medium / High"
)