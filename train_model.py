import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve

BASE = Path(__file__).resolve().parent
SEED = 42
FEATURES = ['cgpa','ssc_percentage','hsc_percentage','internships','projects','certifications','aptitude_score','communication_score','technical_score','backlogs']

def main():
    df = pd.read_csv(BASE / 'placement_data.csv')
    X, y = df[FEATURES], df['placed']
    if X.isna().any().any() or set(y.unique()) != {0,1}:
        raise ValueError('Expected complete numeric features and binary labels.')
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
    cv = StratifiedKFold(5,shuffle=True,random_state=SEED)
    models = {
        'Logistic Regression': (Pipeline([('scale',StandardScaler()),('model',LogisticRegression(max_iter=2000))]), {'model__C':[.1,1,10],'model__class_weight':[None,'balanced']}),
        'Random Forest': (RandomForestClassifier(random_state=SEED,n_jobs=1), {'n_estimators':[100,200],'max_depth':[5,None],'class_weight':[None,'balanced']}),
        'Support Vector Machine': (Pipeline([('scale',StandardScaler()),('model',SVC(random_state=SEED))]), {'model__C':[.1,1,10],'model__gamma':['scale'],'model__class_weight':[None,'balanced']}),
        'Decision Tree': (DecisionTreeClassifier(random_state=SEED), {'max_depth':[3,5,10],'min_samples_leaf':[5,15],'class_weight':[None,'balanced']}),
        'Gradient Boosting': (GradientBoostingClassifier(random_state=SEED), {'n_estimators':[50,100],'max_depth':[2,3],'learning_rate':[.05,.1]})
    }
    fitted, results = {}, {}
    for name,(estimator,grid) in models.items():
        search = GridSearchCV(estimator,grid,scoring='f1',cv=cv,n_jobs=2,error_score='raise')
        search.fit(X_train,y_train)
        fitted[name] = search.best_estimator_
        results[name] = {'cv_f1':float(search.best_score_), 'cv_f1_std':float(search.cv_results_['std_test_score'][search.best_index_]), 'best_params':search.best_params_}
        print(f'{name}: CV F1 = {search.best_score_:.4f}',flush=True)
    best = max(results,key=lambda n:results[n]['cv_f1'])
    # Select before inspecting any test metrics. Calibrate SVM probabilities on training data only.
    for name,model in fitted.items():
        if name == 'Support Vector Machine':
            model = CalibratedClassifierCV(model,cv=cv,ensemble=False).fit(X_train,y_train)
            fitted[name] = model
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:,list(model.classes_).index(1)]
        fpr,tpr,_ = roc_curve(y_test,prob)
        results[name].update(accuracy=float(accuracy_score(y_test,pred)),precision=float(precision_score(y_test,pred,zero_division=0)),recall=float(recall_score(y_test,pred,zero_division=0)),f1_score=float(f1_score(y_test,pred,zero_division=0)),confusion_matrix=confusion_matrix(y_test,pred,labels=[0,1]).tolist(),roc_auc=float(roc_auc_score(y_test,prob)),roc_curve={'fpr':fpr.tolist(),'tpr':tpr.tolist()})
    model = fitted[best]
    importance = permutation_importance(model,X_test,y_test,scoring='f1',n_repeats=10,random_state=SEED,n_jobs=1)
    baseline = DummyClassifier(strategy='most_frequent').fit(X_train,y_train).predict(X_test)
    info = dict(best_model=best,features=FEATURES,dataset_size=len(df),train_size=len(X_train),test_size=len(X_test),selection_metric='5-fold CV F1',baseline_accuracy=float(accuracy_score(y_test,baseline)),results=results,feature_importance=[dict(feature=f,mean=float(m),std=float(s)) for f,m,s in zip(FEATURES,importance.importances_mean,importance.importances_std)])
    joblib.dump(model,BASE/'model.pkl')
    (BASE/'model_results.json').write_text(json.dumps(info,indent=4),encoding='utf-8')
    print(f'Best model: {best}; test accuracy: {results[best]["accuracy"]:.2%}; test F1: {results[best]["f1_score"]:.2%}')

if __name__ == '__main__':
    main()
