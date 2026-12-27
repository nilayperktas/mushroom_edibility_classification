"""Frozen RFE finalist. On repeat runs, use the recorded result."""
from pathlib import Path
import json
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import RFE
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix
from myco_protocol import load_split, preprocessor, score_predictions

def evaluate():
    out = Path(__file__).with_name("rfe_holdout.json")
    if out.exists():
        return json.loads(out.read_text())
    X,y,g = load_split("train.csv")
    assert len(X)==48714 and g.nunique()==138
    pipe = Pipeline([
        ("preprocessor", preprocessor(X.columns)),
        ("select", RFE(DecisionTreeClassifier(max_depth=5, class_weight="balanced",random_state=42),
                       n_features_to_select=24,step=0.5)),
        ("model",ExtraTreesClassifier(n_estimators=40,max_depth=12,class_weight="balanced",random_state=42,n_jobs=1))
    ])
    pipe.fit(X,y)
    features = pipe[:-1].get_feature_names_out().tolist()
    assert len(features)==24
    Xt,yt,gt = load_split("test.csv")
    assert len(Xt)==12355 and gt.nunique()==35 and set(g).isdisjoint(gt)
    assert X.columns.equals(Xt.columns)
    pred = pipe.predict(Xt)
    result = dict(model="Extra Trees",path="RFE",depth=12,trees=40,seed=42,features=features,
                  sklearn=sklearn.__version__,metrics=score_predictions(yt,pred),
                  labels=["e","p"],actual_by_predicted=confusion_matrix(yt,pred,labels=["e","p"]).tolist(),
                  history="Previously used holdout. Supplementary evaluation, no retuning.")
    with out.open('x') as f:
        json.dump(result,f,indent=2)
    return result

if __name__=="__main__":
    print(evaluate())
