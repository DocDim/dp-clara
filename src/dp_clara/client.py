from dataclasses import dataclass
import numpy as np
import psycopg

@dataclass(frozen=True)
class DPBackground:
    centers: np.ndarray
    weights: np.ndarray
    epsilon_spent: float
    audit_id: str
    def to_shap(self):
        return self.centers,self.weights

class DPClaraClient:
    def __init__(self,dsn="postgresql://dp_clara_client:dp_clara_client@127.0.0.1:55433/dp_clara"):
        self.dsn=dsn
    def fit(self,dataset_name,k=5,r=1,t=5,q=.1,eps_run=1.0,eps_select=.5,eps_weights=.5):
        with psycopg.connect(self.dsn, autocommit=True) as con:
            with con.cursor() as cur:
                cur.execute("SELECT dp_clara.fit(%s,%s,%s,%s,%s,%s,%s,%s)",
                            (dataset_name,k,r,t,q,eps_run,eps_select,eps_weights))
                payload=cur.fetchone()[0]
        if isinstance(payload,str):
            import json
            payload=json.loads(payload)
        return DPBackground(np.asarray(payload["centers"]),np.asarray(payload["weights"],dtype=float),
                            float(payload["epsilon_spent"]),str(payload["audit_id"]))
