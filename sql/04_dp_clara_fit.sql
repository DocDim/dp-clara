DROP FUNCTION IF EXISTS dp_clara.fit(
    text,text,text,integer,integer,integer,
    double precision,double precision,double precision,double precision
);

CREATE OR REPLACE FUNCTION dp_clara.fit(
    p_dataset_name text,
    p_k integer,
    p_r integer DEFAULT 1,
    p_t integer DEFAULT 5,
    p_q double precision DEFAULT 0.1,
    p_eps_run double precision DEFAULT 1.0,
    p_eps_select double precision DEFAULT 0.5,
    p_eps_weights double precision DEFAULT 0.5
) RETURNS jsonb
LANGUAGE plpython3u SECURITY DEFINER
SET search_path=pg_catalog,pg_temp
AS $$
import json, math, secrets, struct
import psycopg
from opendp.mod import enable_features
# OpenDP 0.16.0 gates make_laplace and make_noisy_max behind "contrib".
# The README documents the review status of these components.
enable_features("contrib")
from opendp.domains import atom_domain, vector_domain
from opendp.metrics import l1_distance, linf_distance
from opendp.measures import max_divergence
from opendp.measurements import make_laplace, make_noisy_max

NUMERIC_TYPES={"int2","int4","int8","float4","float8","numeric"}

def num_lit(x):
    # Parenthesized so a negative value can never form a "--" comment token.
    x=float(x)
    if not math.isfinite(x):
        plpy.error("internal error: non-finite SQL literal")
    return "("+repr(x)+"::float8)"

def numeric_lit(x):
    return "("+repr(float(x))+"::numeric)"

def float32_floor(x):
    # Largest float4 value <= x, for x >= 0.
    f=struct.unpack("f",struct.pack("f",x))[0]
    if f>x:
        bits=struct.unpack("I",struct.pack("f",f))[0]
        f=struct.unpack("f",struct.pack("I",bits-1))[0]
    return f

# ---------------------------------------------------------------------------
# Parameter and public-schema validation (no data access, no budget spent).
# ---------------------------------------------------------------------------
if any(v is None for v in (p_dataset_name,p_k,p_r,p_t,p_q,p_eps_run,p_eps_select,p_eps_weights)):
    plpy.error("fit parameters must not be NULL")
if p_k<1 or p_k>32 or p_r<1 or p_r>10 or p_t<1 or p_t>50 or not (0<p_q<=1):
    plpy.error("fit parameters exceed limits: k 1..32, r 1..10, t 1..50, q (0,1]")
if not all(math.isfinite(float(x)) for x in (p_q,p_eps_run,p_eps_select,p_eps_weights)):
    plpy.error("fit parameters must be finite")
if p_eps_run<=0 or p_eps_weights<=0 or p_eps_select<0 or (p_r>1 and p_eps_select<=0):
    plpy.error("epsilon values must be positive; selection epsilon is required when r > 1")

dataset_plan=plpy.prepare(
    "SELECT table_oid,schema_json::text AS schema_json,table_schema,table_name "
    "FROM dp_clara.datasets WHERE name=$1::text",
    ["text"],
)
registered=plpy.execute(dataset_plan,[p_dataset_name])
if not registered:
    plpy.error("unknown or unregistered dataset")
dataset=registered[0]
try: public_schema=json.loads(dataset["schema_json"])
except Exception: plpy.error("invalid registered public schema")
if not isinstance(public_schema,dict) or set(public_schema)-{"numeric","categorical"}:
    plpy.error("public schema must contain only numeric and categorical declarations")
numeric=public_schema.get("numeric",[]); categorical=public_schema.get("categorical",[])
if not isinstance(numeric,list) or not isinstance(categorical,list):
    plpy.error("numeric and categorical declarations must be lists")
if not numeric and not categorical: plpy.error("empty public schema")
names=[]
num_cols=[]
for col in numeric:
    if not isinstance(col,dict) or not {"name","min","max"}<=set(col):
        plpy.error("numeric declaration requires name, min, and max")
    try:
        lo=float(col["min"]); hi=float(col["max"])
    except Exception: plpy.error("numeric bounds must be finite numbers")
    if not math.isfinite(lo) or not math.isfinite(hi) or lo>=hi:
        plpy.error("numeric bounds must be finite and min < max")
    if not math.isfinite(hi-lo):
        plpy.error("numeric bound span must be finite")
    if not isinstance(col["name"],str) or not col["name"]:
        plpy.error("column names must be non-empty strings")
    is_integer=col.get("is_integer",False)
    if not isinstance(is_integer,bool):
        plpy.error("is_integer must be a boolean")
    names.append(col["name"])
    num_cols.append({"name":col["name"],"lo":lo,"hi":hi,"span":hi-lo,"is_integer":is_integer})
cat_cols=[]
for col in categorical:
    if not isinstance(col,dict) or not {"name","allowed_categories"}<=set(col):
        plpy.error("categorical declaration requires name and allowed_categories")
    cats=col["allowed_categories"]
    if not isinstance(col["name"],str) or not col["name"] or not isinstance(cats,list) or not cats:
        plpy.error("categorical domains need a name and at least one allowed category")
    if any(not isinstance(value,str) for value in cats) or len(set(cats))!=len(cats):
        plpy.error("categorical domains must contain unique strings")
    names.append(col["name"])
    cat_cols.append({"name":col["name"],"allowed_categories":cats})
if len(set(names))!=len(names):
    plpy.error("public schema column names must be unique")

tr=plpy.prepare(
 "SELECT c.oid FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace "
 "WHERE c.oid=$1::oid AND n.nspname=$2::text AND c.relname=$3::text "
 "AND c.relkind='r' AND c.relowner='dp_clara_owner'::regrole",
 ["oid","text","text"])
trr=plpy.execute(
    tr,
    [dataset["table_oid"],dataset["table_schema"],dataset["table_name"]],
)
if not trr:
    plpy.error("registered dataset is unavailable or no longer approved")
table_oid=dataset["table_oid"]
table=plpy.quote_ident(dataset["table_schema"])+"."+plpy.quote_ident(dataset["table_name"])

column_plan=plpy.prepare(
    "SELECT t.typname::text AS typname FROM pg_catalog.pg_attribute a "
    "JOIN pg_catalog.pg_type t ON t.oid=a.atttypid "
    "WHERE a.attrelid=$1::oid AND a.attname=$2::text AND a.attnum>0 AND NOT a.attisdropped",
    ["oid","text"],
)
def column_type(name,kind):
    rows=plpy.execute(column_plan,[table_oid,name])
    if not rows: plpy.error("unknown "+kind+" column")
    return rows[0]["typname"]

for col in num_cols:
    # Rejecting non-numeric types here keeps casts from failing on particular
    # rows after the budget is reserved (a data-dependent error channel).
    typname=column_type(col["name"],"numeric")
    if typname not in NUMERIC_TYPES:
        plpy.error("numeric column must have type smallint, integer, bigint, real, double precision, or numeric")
    col["qname"]=plpy.quote_ident(col["name"])
    ref="s."+col["qname"]
    mid=(col["lo"]+col["hi"])/2
    if typname=="numeric":
        # Clamp in numeric first so huge numeric values cannot overflow float8.
        value=("least("+numeric_lit(col["hi"])+",greatest("+numeric_lit(col["lo"])+
               ",coalesce("+ref+","+numeric_lit(mid)+")))::float8")
    else:
        value="coalesce("+ref+"::float8,"+num_lit(mid)+")"
    # NULL maps to the public midpoint; NaN and infinities clamp to a bound.
    col["clamp"]="least("+num_lit(col["hi"])+",greatest("+num_lit(col["lo"])+","+value+"))"
    col["normalized"]="(("+col["clamp"]+"-"+num_lit(col["lo"])+")/"+num_lit(col["span"])+")"
for col in cat_cols:
    column_type(col["name"],"categorical")
    col["qname"]=plpy.quote_ident(col["name"])

d=len(num_cols)+len(cat_cols)
stats_per_center=1+len(num_cols)+sum(len(c["allowed_categories"]) for c in cat_cols)

# ---------------------------------------------------------------------------
# Build every measurement up front and charge the epsilon OpenDP maps report.
# ---------------------------------------------------------------------------
def f64_vector(size):
    return vector_domain(atom_domain(T="f64",nan=False),size=size)

def check_allocation(label,mapped,allocated):
    if not math.isfinite(mapped) or mapped>allocated*(1+1e-9):
        plpy.error(label+" privacy map exceeds its epsilon allocation")

# Each row contributes one count, at most one normalized value in [0,1] per
# numeric column, and one category indicator per categorical column, to a
# single cluster block: L1 sensitivity 1 + d under add/remove-one-row.
aggregate_sensitivity=float(1+d)
aggregate_measurement=make_laplace(
    f64_vector(p_k*stats_per_center),
    l1_distance(T="f64"),
    aggregate_sensitivity*p_t/p_eps_run,
)
eps_iteration=float(aggregate_measurement.map(aggregate_sensitivity))
check_allocation("aggregate",eps_iteration,p_eps_run/p_t)

# PostgreSQL BERNOULLI takes a float4 percentage and rounds it to a 32-bit
# cutoff. Pass a float4 value <= 100q and charge for the effective rate.
tablesample_percent=float32_floor(p_q*100.0)
q_effective=min(1.0,tablesample_percent/100.0+2.0**-32)
eps_amp=math.log1p(q_effective*math.expm1(p_t*eps_iteration))

selection_measurement=None
eps_selection=0.0
if p_r>1:
    # Each per-row Gower cost is in [0,1] and adding or removing a row moves
    # every candidate cost in the same direction, so the cost vector has
    # monotonic L-infinity sensitivity 1.
    selection_measurement=make_noisy_max(
        f64_vector(p_r),
        linf_distance(T="f64",monotonic=True),
        max_divergence(),
        1.0/p_eps_select,
    )
    eps_selection=float(selection_measurement.map(1.0))
    check_allocation("selection",eps_selection,p_eps_select)

# One row changes exactly one full-table cluster count by one.
weight_measurement=make_laplace(
    f64_vector(p_k),
    l1_distance(T="f64"),
    1.0/p_eps_weights,
)
eps_weights=float(weight_measurement.map(1.0))
check_allocation("weights",eps_weights,p_eps_weights)

eps_total=p_r*eps_amp+eps_selection+eps_weights

# ---------------------------------------------------------------------------
# Reserve the budget atomically on an independent committed connection.
# ---------------------------------------------------------------------------
role=plpy.execute("SELECT session_user::text")[0]["session_user"]
reservation_problem=None
audit=None
with psycopg.connect(
    "host=/var/run/postgresql dbname=dp_clara user=dp_clara_reserver",
    autocommit=True,
) as budget_connection:
    with budget_connection.transaction():
        ledger=budget_connection.execute(
            "SELECT max_budget,spent FROM dp_clara.ledger "
            "WHERE username=%s::name FOR UPDATE",
            (role,),
        ).fetchone()
        if ledger is None:
            reservation_problem="no budget configured"
        elif float(ledger[1])+eps_total>float(ledger[0])+1e-12:
            reservation_problem="budget exceeded"
        else:
            budget_connection.execute(
                "UPDATE dp_clara.ledger SET spent=%s,updated_at=clock_timestamp() "
                "WHERE username=%s::name",
                (float(ledger[1])+eps_total,role),
            )
            audit=budget_connection.execute(
                "INSERT INTO dp_clara.audit(username,table_oid,k,r,epsilon_total) "
                "VALUES(%s::name,%s::oid,%s,%s,%s) RETURNING audit_id",
                (role,table_oid,p_k,p_r,eps_total),
            ).fetchone()[0]
if reservation_problem is not None:
    plpy.error(reservation_problem)

# ---------------------------------------------------------------------------
# Data access starts here.
# ---------------------------------------------------------------------------
rng=secrets.SystemRandom()

def bound_center(col,value):
    v=min(col["hi"],max(col["lo"],float(value)))
    if col["is_integer"]:
        lo_i=math.ceil(col["lo"]); hi_i=math.floor(col["hi"])
        if lo_i<=hi_i:
            return int(min(hi_i,max(lo_i,round(v))))
    return v

def random_numeric():
    return [bound_center(c,rng.uniform(c["lo"],c["hi"])) for c in num_cols]

def distance_sql(center):
    # Gower distance in [0,1]: centers lie inside the bounds, so each numeric
    # term is at most 1 and each categorical term is 0 or 1.
    nv,cv=center
    terms=["abs("+col["clamp"]+"-"+num_lit(nv[j])+")/"+num_lit(col["span"])
           for j,col in enumerate(num_cols)]
    terms+=["(s."+col["qname"]+"::text IS DISTINCT FROM "+plpy.quote_literal(cv[j])+")::int"
            for j,col in enumerate(cat_cols)]
    return "(("+" + ".join(terms)+")/"+num_lit(d)+")"

def nearest_sql(centers,alias):
    # Nearest center per row; ties go to the lowest center ID.
    values=",".join("("+str(i+1)+","+distance_sql(c)+")" for i,c in enumerate(centers))
    return ("CROSS JOIN LATERAL (SELECT candidate.center_id,candidate.distance "
            "FROM (VALUES "+values+") AS candidate(center_id,distance) "
            "ORDER BY candidate.distance,candidate.center_id LIMIT 1) "+alias)

aggregate_select=["n.center_id","count(*) AS a_count"]
for j,col in enumerate(num_cols):
    # numeric sums are exact, so float summation order cannot inflate sensitivity.
    aggregate_select.append("coalesce(sum("+col["normalized"]+"::numeric),0) AS a_num_"+str(j))
for j,col in enumerate(cat_cols):
    for i,cat in enumerate(col["allowed_categories"]):
        aggregate_select.append(
            "count(*) FILTER (WHERE s."+col["qname"]+"::text="+plpy.quote_literal(cat)+") "
            "AS a_cat_"+str(j)+"_"+str(i))
sample_columns=",".join(plpy.quote_ident(n) for n in names)

candidates=[]
for run in range(p_r):
    sample="pg_temp.dp_clara_sample_"+secrets.token_hex(8)
    plpy.execute(
        "CREATE TEMP TABLE "+sample+" ON COMMIT DROP AS SELECT "+sample_columns+
        " FROM "+table+" TABLESAMPLE BERNOULLI ("+repr(tablesample_percent)+"::float4)")
    cs=[(random_numeric(),[rng.choice(c["allowed_categories"]) for c in cat_cols])
        for _ in range(p_k)]
    for _ in range(p_t):
        rows=plpy.execute(
            "SELECT "+",".join(aggregate_select)+" FROM "+sample+" s "+
            nearest_sql(cs,"n")+" GROUP BY n.center_id")
        exact_stats=[0.0]*(p_k*stats_per_center)
        for row in rows:
            base=(int(row["center_id"])-1)*stats_per_center
            exact_stats[base]=float(row["a_count"])
            pos=base+1
            for j in range(len(num_cols)):
                exact_stats[pos]=float(row["a_num_"+str(j)]); pos+=1
            for j,col in enumerate(cat_cols):
                for i in range(len(col["allowed_categories"])):
                    exact_stats[pos]=float(row["a_cat_"+str(j)+"_"+str(i)]); pos+=1

        noisy_stats=[float(v) for v in aggregate_measurement(exact_stats)]
        cs=[]
        for c in range(p_k):
            offset=c*stats_per_center
            noisy_count=max(noisy_stats[offset],0.0); offset+=1
            noisy_sums=noisy_stats[offset:offset+len(num_cols)]; offset+=len(num_cols)
            modes=[]
            for col in cat_cols:
                end=offset+len(col["allowed_categories"])
                hist=noisy_stats[offset:end]
                modes.append(col["allowed_categories"][max(range(len(hist)),key=lambda i:hist[i])])
                offset=end
            if noisy_count<1:
                nv=random_numeric()
            else:
                nv=[bound_center(col,col["lo"]+min(1.0,max(0.0,noisy_sums[j]/noisy_count))*col["span"])
                    for j,col in enumerate(num_cols)]
            cs.append((nv,modes))
    plpy.execute("DROP TABLE IF EXISTS "+sample)
    candidates.append(cs)

# One full-table scan: per candidate, nearest-center cost and cluster counts.
full_select=[]
laterals=[]
for r,cs in enumerate(candidates):
    alias="n"+str(r+1)
    laterals.append(nearest_sql(cs,alias))
    full_select.append("coalesce(sum("+alias+".distance::numeric),0) AS cost_"+str(r+1))
    for c in range(p_k):
        full_select.append(
            "count(*) FILTER (WHERE "+alias+".center_id="+str(c+1)+") AS count_"+str(r+1)+"_"+str(c+1))
full=plpy.execute("SELECT "+",".join(full_select)+" FROM "+table+" s "+" ".join(laterals))[0]

if selection_measurement is None:
    winner=0
else:
    costs=[-float(full["cost_"+str(r+1)]) for r in range(p_r)]
    winner=int(selection_measurement(costs))

exact_weights=[float(full["count_"+str(winner+1)+"_"+str(c+1)]) for c in range(p_k)]
weight=[max(float(w),0.0) for w in weight_measurement(exact_weights)]
total=sum(weight)
weights=[w/total for w in weight] if total>0 else [1/p_k]*p_k

result=[nv+cv for nv,cv in candidates[winner]]
return json.dumps({"centers":result,"weights":weights,"epsilon_spent":eps_total,"audit_id":str(audit)})
$$;
