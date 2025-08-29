
\"\"\"Run heart disease models from command line.
Usage: python run_models.py --data heart.csv --target target
\"\"\"
import argparse, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, required=True, help='Path to CSV (e.g., heart.csv)')
    p.add_argument('--target', type=str, default='target', help='Target column name')
    args = p.parse_args()
    df = pd.read_csv(args.data)
    if args.target not in df.columns:
        print(f\"Target '{args.target}' not found in columns: {df.columns.tolist()}\"); sys.exit(1)
    df[args.target] = df[args.target].apply(lambda x: 1 if x>0 else 0)
    y = df[args.target].astype(int)
    X = df.drop(columns=[args.target])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    numeric_transformer = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    categorical_transformer = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore', sparse=False))])
    preprocessor = ColumnTransformer([('num', numeric_transformer, num_cols), ('cat', categorical_transformer, cat_cols)])
    models = {
        'logreg': Pipeline([('preprocess', preprocessor), ('model', LogisticRegression(max_iter=1000, random_state=42))]),
        'dtree': Pipeline([('preprocess', preprocessor), ('model', DecisionTreeClassifier(random_state=42))]),
        'rf': Pipeline([('preprocess', preprocessor), ('model', RandomForestClassifier(n_estimators=200, random_state=42))])
    }
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        proba = clf.predict_proba(X_test)[:,1] if hasattr(clf, 'predict_proba') else None
        metrics = {
            'accuracy': accuracy_score(y_test, pred),
            'precision': precision_score(y_test, pred, zero_division=0),
            'recall': recall_score(y_test, pred, zero_division=0),
            'f1': f1_score(y_test, pred, zero_division=0)
        }
        if proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, proba)
        print(name, metrics)
    # Tune RF
    param_grid = {'model__n_estimators':[100,200,400], 'model__max_depth':[None,4,8,12], 'model__min_samples_split':[2,5,10]}
    rf_clf = Pipeline([('preprocess', preprocessor), ('model', RandomForestClassifier(random_state=42))])
    grid = GridSearchCV(rf_clf, param_grid, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), scoring='roc_auc', n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    print('Best params:', grid.best_params_)
    best = grid.best_estimator_
    pred = best.predict(X_test); proba = best.predict_proba(X_test)[:,1]
    metrics = {'accuracy': accuracy_score(y_test, pred), 'precision': precision_score(y_test, pred, zero_division=0), 'recall': recall_score(y_test, pred, zero_division=0), 'f1': f1_score(y_test, pred, zero_division=0), 'roc_auc': roc_auc_score(y_test, proba)}
    print('Tuned RF metrics:', metrics)
    joblib.dump(best, 'best_heart_model.joblib'); print('Saved best_heart_model.joblib')

if __name__ == '__main__':
    main()
