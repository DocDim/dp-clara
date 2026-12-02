import json
import urllib.request
from pathlib import Path
import time
import sys

import numpy as np
import pandas as pd
import psycopg

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from benchmarks.experiment_evaluation import (
    evaluate_kernelshap_fidelity,
    fit_no_noise_clara,
    mean_gower_distortion,
    random_rows_background,
)
from dp_clara.schema import PublicSchema, NumericBound, CategoricalDomain
from dp_clara.client import DPClaraClient


ADULT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
ADMIN_DSN = "postgresql://postgres:postgres@127.0.0.1:55433/dp_clara"
ADULT_COLUMNS = [
    "age","workclass","fnlwgt","education","education_num","marital_status",
    "occupation","relationship","race","sex","capital_gain","capital_loss",
    "hours_per_week","native_country","income",
]
PUBLIC_NUMERIC_BOUNDS = {
    "age": (0.0, 100.0),
    "education_num": (0.0, 20.0),
    "hours_per_week": (0.0, 168.0),
}
PUBLIC_CATEGORICAL_DOMAINS = {
    "sex": ("Female", "Male"),
    "workclass": (
        "Federal-gov",
        "Local-gov",
        "Never-worked",
        "Private",
        "Self-emp-inc",
        "Self-emp-not-inc",
        "State-gov",
        "Without-pay",
    ),
}


def load_adult(cache: Path) -> pd.DataFrame:
    cache.parent.mkdir(parents=True,exist_ok=True)
    if cache.exists():
        frame=pd.read_csv(cache)
        return frame
    try:
        urllib.request.urlretrieve(ADULT_URL,cache.with_suffix(".raw"))
        frame=pd.read_csv(cache.with_suffix(".raw"),names=ADULT_COLUMNS,na_values=" ?",skipinitialspace=True)
        frame.to_csv(cache,index=False)
        return frame
    except Exception as error:
        raise RuntimeError("Unable to load the real Adult Census dataset") from error


def build_explanation_model(frame, numeric_cols, categorical_cols, seed):
    features = numeric_cols + categorical_cols
    labels = frame["income"].astype(str).str.strip().eq(">50K").astype(int)
    train_features, test_features, train_labels, _ = train_test_split(
        frame[features],
        labels,
        test_size=0.2,
        random_state=seed,
        stratify=labels,
    )
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(train_features, train_labels)

    def predict(values):
        prediction_frame = pd.DataFrame(
            np.asarray(values, dtype=object), columns=features
        )
        for column in numeric_cols:
            prediction_frame[column] = pd.to_numeric(
                prediction_frame[column], errors="coerce"
            )
        return model.predict_proba(prediction_frame)[:, 1]

    reference_background = train_features.sample(
        n=min(512, len(train_features)), random_state=seed
    ).to_numpy(dtype=object)
    explanation_rows = test_features.sample(
        n=min(16, len(test_features)), random_state=seed + 1
    ).to_numpy(dtype=object)
    return predict, reference_background, explanation_rows


def prepare_experiment_database(
    frame,
    numeric_cols,
    categorical_cols,
    schema,
    admin_dsn=ADMIN_DSN,
):
    with psycopg.connect(admin_dsn) as con:
        with con.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS public.adult_experiment")
            definitions=[]
            for column in numeric_cols:
                definitions.append(f'"{column}" integer')
            for column in categorical_cols:
                definitions.append(f'"{column}" text')
            cur.execute(
                "CREATE TABLE public.adult_experiment("
                + ",".join(definitions)
                + ")"
            )
            cols=numeric_cols+categorical_cols
            with cur.copy(
                "COPY public.adult_experiment ("
                + ",".join(cols)
                + ") FROM STDIN"
            ) as copy:
                for row in frame[cols].itertuples(index=False,name=None):
                    copy.write_row(row)
            cur.execute(
                "ALTER TABLE public.adult_experiment OWNER TO dp_clara_owner"
            )
            cur.execute(
                "GRANT SELECT ON public.adult_experiment TO dp_clara_owner"
            )
            cur.execute("SELECT dp_clara.set_budget('dp_clara_client',100.0)")
    with psycopg.connect(admin_dsn) as con:
        con.execute(
            "SELECT dp_clara.register_dataset(%s,%s,%s,%s::jsonb)",
            (
                "adult_experiment",
                "public",
                "adult_experiment",
                schema.to_json(),
            ),
        )


def main():
    cache=Path("benchmarks/data/adult.csv")
    frame=load_adult(cache)
    numeric_cols=["age","education_num","hours_per_week"]
    categorical_cols=["sex","workclass"]
    numeric_cols=[c for c in numeric_cols if c in frame.columns]
    categorical_cols=[c for c in categorical_cols if c in frame.columns]
    feature_cols=numeric_cols+categorical_cols
    numeric_bounds={
        column: PUBLIC_NUMERIC_BOUNDS[column]
        for column in numeric_cols
    }
    categorical_domains={
        column: PUBLIC_CATEGORICAL_DOMAINS[column]
        for column in categorical_cols
    }

    random_centers, random_weights = random_rows_background(
        frame, feature_cols, k=8, seed=20261201
    )
    no_noise_centers, no_noise_weights = fit_no_noise_clara(
        frame,
        numeric_bounds,
        categorical_domains,
        k=8,
        r=3,
        t=5,
        q=0.1,
        seed=20261201,
        integer_numeric=numeric_cols,
    )

    numeric=tuple(
        NumericBound(c,*PUBLIC_NUMERIC_BOUNDS[c],True)
        for c in numeric_cols
    )
    categorical=tuple(
        CategoricalDomain(c,PUBLIC_CATEGORICAL_DOMAINS[c])
        for c in categorical_cols
    )
    schema=PublicSchema(numeric,categorical)
    prepare_experiment_database(
        frame,
        numeric_cols,
        categorical_cols,
        schema,
    )
    started=time.perf_counter()
    background=DPClaraClient().fit("adult_experiment",k=8,r=3,t=5,q=.1,eps_run=1.0,eps_select=.5,eps_weights=.5)
    runtime=time.perf_counter()-started

    Xframe=frame[numeric_cols].fillna(frame[numeric_cols].median()).astype(float).to_numpy()
    reference=KMeans(n_clusters=8,n_init="auto",random_state=20261201).fit(Xframe)
    ref_dist=np.min(((Xframe[:,None,:]-reference.cluster_centers_[None,:,:])**2).sum(axis=2),axis=1).mean()
    dp_centers=background.centers[:,:len(numeric_cols)].astype(float)
    dp_dist=np.min(((Xframe[:,None,:]-dp_centers[None,:,:])**2).sum(axis=2),axis=1).mean()
    predict, reference_background, explanation_rows = build_explanation_model(
        frame, numeric_cols, categorical_cols, seed=20261201
    )
    shap_fidelity=evaluate_kernelshap_fidelity(
        predict,
        reference_background,
        {
            "Random rows": (random_centers, random_weights),
            "No-noise CLARA": (no_noise_centers, no_noise_weights),
            "DP-CLARA": (background.centers, background.weights),
        },
        explanation_rows,
        feature_cols,
        nsamples=64,
    )

    result={
        "data_source":"Adult Census UCI",
        "rows":len(frame),
        "features":feature_cols,
        "k":8,"r":3,"t":5,"q":0.1,"epsilon_run":1.0,"epsilon_select":0.5,"epsilon_weights":0.5,
        "epsilon_total":background.epsilon_spent,"runtime_seconds":runtime,
        "reference_mse":float(ref_dist),"dp_background_mse":float(dp_dist),
        "all_feature_gower_distortion":{
            "Random rows":mean_gower_distortion(
                frame,random_centers,numeric_bounds,categorical_domains
            ),
            "No-noise CLARA":mean_gower_distortion(
                frame,no_noise_centers,numeric_bounds,categorical_domains
            ),
            "DP-CLARA":mean_gower_distortion(
                frame,background.centers,numeric_bounds,categorical_domains
            ),
        },
        "kernelshap_fidelity":shap_fidelity,
        "explanation_model":{
            "type":"LogisticRegression",
            "target":"income >50K",
            "training_fraction":0.8,
            "reference_background_rows":len(reference_background),
            "explained_rows":len(explanation_rows),
            "seed":20261201,
        },
        "baseline_privacy":{
            "Random rows":"non-private benchmark baseline",
            "No-noise CLARA":"non-private benchmark baseline",
            "DP-CLARA":"private SQL release",
        },
        "weights":background.weights.tolist(),"audit_id":background.audit_id,
        "real_dataset":True,
    }
    out=Path("benchmarks/results/real_experiment.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
