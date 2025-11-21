import os, json, re, difflib, datetime
from pathlib import Path
from datetime import timedelta
import time  # added for Twilio number cache TTL
import numpy as np
import pandas as pd
import requests
import bcrypt
import smtplib
from email.message import EmailMessage
import streamlit as st
from dotenv import load_dotenv
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

# Optional: MongoDB
try:
    from pymongo import MongoClient, errors as pymongo_errors
except Exception:  # keep optional
    MongoClient = None
    pymongo_errors = None
# Optional: Twilio
try:
    from twilio.rest import Client as TwilioClient  # type: ignore
    from twilio.base.exceptions import TwilioRestException  # type: ignore
except Exception:
    TwilioClient = None
    TwilioRestException = None

# ==============================
# Load environment variables
# ==============================
_SCRIPT_DIR = Path(__file__).resolve().parent
load_dotenv(_SCRIPT_DIR / '.env')
GROQ_API_ENV = os.getenv("groq_api_key", "").strip()
ORS_API_KEY = os.getenv("ORS_API_KEY", "").strip()
# Twilio credentials (optional)
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
TWILIO_FROM_NUMBER = os.getenv("TWILIO_FROM_NUMBER", "").strip()
TWILIO_MESSAGING_SERVICE_SID = os.getenv("TWILIO_MESSAGING_SERVICE_SID", "").strip()

# Track last Twilio error for diagnostics
LAST_TWILIO_ERROR = {"status": None, "code": None, "message": None}
# Cache for owned Twilio numbers to proactively validate FROM ownership (reduces 21659 attempts)
_TWILIO_NUMBER_CACHE = {"fetched_at": 0, "numbers": []}  # raw numbers list

def get_twilio_owned_numbers(force: bool = False, ttl: int = 300):
    """Return list of raw owned Twilio incoming phone numbers (cached). Safe failure -> [].

    force: bypass TTL and refetch now.
    ttl: seconds to keep cached list.
    """
    if TwilioClient is None or not (TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN):
        return []
    now = time.time()
    if (not force) and _TWILIO_NUMBER_CACHE['numbers'] and (now - _TWILIO_NUMBER_CACHE['fetched_at'] < ttl):
        return _TWILIO_NUMBER_CACHE['numbers']
    try:
        client = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        nums = client.incoming_phone_numbers.list(limit=100)
        owned = [getattr(n, 'phone_number', '') for n in nums if getattr(n, 'phone_number', '')]
        _TWILIO_NUMBER_CACHE.update({"fetched_at": now, "numbers": owned})
        return owned
    except Exception:
        return _TWILIO_NUMBER_CACHE['numbers'] or []

def list_twilio_numbers(mask: bool = True):
    """Return list of dicts with (masked/raw) phone number and capabilities. Safe fail.

    mask: if True, obscures middle digits for UI display.
    """
    if TwilioClient is None or not (TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN):
        return [], "Twilio client not configured."
    try:
        client = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        nums = client.incoming_phone_numbers.list(limit=50)
        out = []
        for n in nums:
            raw = getattr(n, 'phone_number', '') or ''
            displayed = (raw[:4] + "***" + raw[-2:]) if (mask and len(raw) > 6) else raw
            caps = getattr(n, 'capabilities', {})
            out.append({
                'number': displayed,
                'raw_number': raw,
                'sms': bool(caps.get('sms')),
                'mms': bool(caps.get('mms')),
                'voice': bool(caps.get('voice')),
                'raw_region': getattr(n, 'iso_country', 'NA')
            })
        return out, None
    except Exception as e:
        return [], str(e)[:180]
# Handle multiple possible casings / names for Mongo URI
MONGO_URI = (
    os.getenv("MONGO_URI") or
    os.getenv("Mongo_URI") or
    os.getenv("mongo_uri") or
    os.getenv("MONGODB_URI") or
    ""
).strip()
# Database name optional; fallback to 'eqrev' if URI present but name missing
MONGO_DB_NAME = (os.getenv("MONGO_DB") or os.getenv("MONGODB_DB") or "").strip()
if MONGO_URI and not MONGO_DB_NAME:
    MONGO_DB_NAME = "eqrev"

# ==============================
# Utility: JSON persistence
# ==============================
DATA_DIR = Path(".")
USERS_FILE = DATA_DIR / "users.json"
RESTOCK_FILE = DATA_DIR / "restock_events.json"

def load_json(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default

def save_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")

users_db = load_json(USERS_FILE, {})  # in-memory cache (may be overridden by Mongo)
restock_events = load_json(RESTOCK_FILE, [])  # only used for JSON fallback

# ==============================
# MongoDB Helpers (optional)
# ==============================
def mongo_enabled():
    return bool(MONGO_URI and MONGO_DB_NAME and MongoClient is not None)

# Track last Mongo error for UI diagnostics
LAST_MONGO_ERROR = {"message": None}

@st.cache_resource(show_spinner=False)
def get_mongo_db():
    if not mongo_enabled():
        return None
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=4000)
        _ = client.server_info()  # force connection / raise if fails
        db = client[MONGO_DB_NAME]
        # indexes
        db.users.create_index("username", unique=True)
        db.restock_events.create_index([("timestamp", 1)])
        LAST_MONGO_ERROR["message"] = None
        return db
    except Exception as e:
        LAST_MONGO_ERROR["message"] = str(e)
        return None

def load_all_users_mongo():
    db = get_mongo_db()
    if not db:
        return {}
    out = {}
    for doc in db.users.find({}, {"_id":0}):
        out[doc['username']] = {
            "password": doc.get('password',''),
            "role": doc.get('role','owner'),
            "profile": doc.get('profile',{"email":"","phone":"","address":"","company":"","notes":""})
        }
    return out

if mongo_enabled():
    _mongo_loaded_users = load_all_users_mongo()
    if _mongo_loaded_users:
        users_db = _mongo_loaded_users  # replace cache if fetch succeeded

def get_restock_events():
    """Return list of restock event dicts from active backend."""
    if mongo_enabled():
        db = get_mongo_db()
        if not db:
            return []
        return [
            {k:v for k,v in doc.items() if k != '_id'}
            for doc in db.restock_events.find({}, {"_id":0})
        ]
    return restock_events

def storage_backend_label():
    if mongo_enabled() and get_mongo_db():
        return f"MongoDB ({MONGO_DB_NAME})"
    return "JSON"

def safe_rerun():
    """Compatibility wrapper for Streamlit rerun across versions."""
    try:
        # Newer versions
        if hasattr(st, 'rerun'):
            st.rerun()
        else:
            st.experimental_rerun()
    except Exception:
        pass

# ==============================
# Auth helpers
# ==============================
def hash_pw(pw: str) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()

def check_pw(pw: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(pw.encode(), hashed.encode())
    except Exception:
        return False

def register_user(username, password, role='owner'):
    if not username or not password:
        return False, "Username / password required."
    if username in users_db:
        return False, "Username exists."
    pwd_hash = hash_pw(password)
    user_doc = {
        "username": username,
        "password": pwd_hash,
        "role": role,
        "profile": {"email":"","phone":"","address":"","company":"","notes":""}
    }
    if mongo_enabled():
        db = get_mongo_db()
        if db:  # only attempt insert if connection succeeded
            try:
                db.users.insert_one(user_doc)
            except Exception as e:
                LAST_MONGO_ERROR["message"] = f"Insert failed: {e}"
                # continue with JSON fallback
        else:
            # fallback mode; keep a diagnostic message
            LAST_MONGO_ERROR["message"] = LAST_MONGO_ERROR.get("message") or "Initial connection failed"
    # update local cache & JSON fallback (still write JSON for backup)
    users_db[username] = {k:v for k,v in user_doc.items() if k != 'username'}
    save_json(USERS_FILE, users_db)
    msg = "Registered (Mongo fallback to JSON)" if LAST_MONGO_ERROR["message"] else "Registered."
    return True, msg

def update_profile(username, **fields):
    if username not in users_db:
        return False, "User missing."
    users_db[username]["profile"].update(fields)
    if mongo_enabled():
        db = get_mongo_db()
        if db:
            try:
                db.users.update_one({"username": username}, {"$set": {"profile": users_db[username]["profile"]}})
            except Exception:
                pass
    save_json(USERS_FILE, users_db)
    return True, "Profile updated."

def log_restock(username, product_name, city_name, qty, gap_before, gap_after):
    event = {
        "user": username,
        "product_name": product_name,
        "city_name": city_name,
        "qty": qty,
        "gap_before": gap_before,
        "gap_after": gap_after,
        "timestamp": pd.Timestamp.utcnow().isoformat()
    }
    if mongo_enabled():
        db = get_mongo_db()
        if db:
            try:
                db.restock_events.insert_one(event)
            except Exception:
                pass
    # still keep local cache for session + JSON backup
    restock_events.append(event)
    save_json(RESTOCK_FILE, restock_events)

def compute_performance(restock_events):
    if not restock_events:
        return pd.DataFrame(columns=['user','total_qty','actions','avg_fill_improve','speed_score','performance'])
    df = pd.DataFrame(restock_events)
    df['fill_improve'] = df['gap_before'] - df['gap_after']
    now = pd.Timestamp.utcnow()
    df['age_hours'] = (now - pd.to_datetime(df['timestamp']))/pd.Timedelta(hours=1)
    df['speed_score'] = 1/(1+df['age_hours'])
    agg = df.groupby('user').agg({
        'qty':'sum',
        'fill_improve':'mean',
        'speed_score':'sum',
        'product_name':'count'
    }).rename(columns={'product_name':'actions','fill_improve':'avg_fill_improve','qty':'total_qty'}).reset_index()
    agg['performance'] = (agg['avg_fill_improve'].clip(lower=0)) + 0.1*agg['speed_score'] + 0.01*agg['total_qty']
    return agg.sort_values('performance', ascending=False)

# ==============================
# ML: Demand & Urgency Model
# ==============================
@st.cache_data(show_spinner=False)
def train_demand_urgency_model(sales_df, stock_df):
    df = sales_df.copy()
    if 'date' not in df.columns:
        # fabricate a single recent date for all rows to still allow aggregation
        df['date'] = pd.Timestamp.today().normalize()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date'])
    lookback_days = 14
    recent = df[df['date'] >= df['date'].max() - timedelta(days=lookback_days-1)]
    if recent.empty:
        return None, None, pd.DataFrame()

    # Aggregate sales stats
    agg = (recent.groupby(['product_id','product_name','city_name'])
           .agg(units_sum=('units_sold','sum'),
                units_mean=('units_sold','mean'),
                units_std=('units_sold','std'),
                units_max=('units_sold','max'),
                units_min=('units_sold','min'))
           .reset_index())
    agg.rename(columns={
        'units_sum':'demand',
        'units_mean':'sales_rate',
        'units_std':'sales_std',
        'units_max':'max_sales',
        'units_min':'min_sales'
    }, inplace=True)

    merged = pd.merge(agg, stock_df, on=['product_id','product_name','city_name'], how='left')
    merged['stock_quantity'] = merged['stock_quantity'].fillna(0)
    merged['sales_std'] = merged['sales_std'].fillna(0)
    merged['stock_to_demand'] = merged['stock_quantity'] / (merged['demand'] + 1)
    merged['sales_volatility'] = (merged['max_sales'] - merged['min_sales']) / (merged['sales_rate'] + 1)

    feature_cols = ['demand','sales_rate','sales_std','max_sales','min_sales',
                    'stock_quantity','stock_to_demand','sales_volatility']
    X = merged[feature_cols].fillna(0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    y = merged['demand']
    reg = RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1)
    reg.fit(Xs, y)
    merged['demand_pred'] = reg.predict(Xs)
    merged['urgency_pred'] = (merged['stock_quantity'] < 0.2 * merged['demand_pred']).astype(int)
    out_cols = ['product_id','product_name','city_name','demand','demand_pred','sales_rate','stock_quantity','urgency_pred']
    return reg, scaler, merged[out_cols].sort_values('urgency_pred', ascending=False)

# ==============================
# Discount suggestion helper
# ==============================
def add_discount_suggestions(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'discount_suggestion' column based on excess stock vs demand & low sales.

    Criteria:
      High stock (stock_quantity > 1.5 * demand_pred) AND low sales (sales_rate < 0.5 * demand_pred)
        > 3 * demand_pred  -> 30%
        > 2 * demand_pred  -> 20%
        else               -> 10%
      Otherwise -> 'No discount'
    Safe on empty frames or missing columns (returns original frame unchanged).
    """
    if df is None or df.empty:
        return df
    needed = {'stock_quantity','demand_pred','sales_rate'}
    if not needed.issubset(df.columns):
        return df
    df = df.copy()
    suggestions = []
    for r in df.itertuples():
        try:
            if (r.stock_quantity > 1.5 * r.demand_pred) and (r.sales_rate < 0.5 * r.demand_pred):
                if r.stock_quantity > 3 * r.demand_pred:
                    discount = '30%'
                elif r.stock_quantity > 2 * r.demand_pred:
                    discount = '20%'
                else:
                    discount = '10%'
            else:
                discount = 'No discount'
        except Exception:
            discount = 'No discount'
        suggestions.append(discount)
    df['discount_suggestion'] = suggestions
    return df

# ==============================
# Chatbot context helpers
# ==============================
def get_recent_sales_summary(sales_df, top_n=5):
    if 'units_sold' not in sales_df.columns:
        return pd.DataFrame()
    grp_cols = [c for c in ['product_id','product_name'] if c in sales_df.columns]
    if not grp_cols:
        return pd.DataFrame()
    return (sales_df.groupby(grp_cols)['units_sold']
            .sum().reset_index()
            .sort_values('units_sold', ascending=False)
            .head(top_n))

@st.cache_data(show_spinner=False)
def build_compact_context(sales_df, ml_pred_df, top_n=5, urgent_n=5):
    top_products_df = get_recent_sales_summary(sales_df, top_n)
    top_products = top_products_df.to_dict(orient='records')
    urgent_rows = ml_pred_df[ml_pred_df['urgency_pred']==1] if not ml_pred_df.empty else pd.DataFrame()
    urgent_sample = (urgent_rows.sort_values('demand_pred', ascending=False)
                     .head(urgent_n)[['product_name','city_name','demand_pred','stock_quantity']]
                     .to_dict(orient='records'))
    context = {
        'summary': {
            'total_products': int(sales_df['product_id'].nunique()) if 'product_id' in sales_df.columns else 0,
            'total_cities': int(sales_df['city_name'].nunique()) if 'city_name' in sales_df.columns else 0,
            'urgent_count': int(len(urgent_rows))
        },
        'top_products': top_products,
        'urgent_items_sample': urgent_sample
    }
    return json.dumps(context, separators=(',',':'))

def find_product_context(user_query, ml_pred_df):
    q = user_query.lower()
    for r in ml_pred_df.itertuples():
        if str(r.product_name).lower() in q:
            return {
                'product_name': r.product_name,
                'city_name': r.city_name,
                'demand_pred': float(r.demand_pred),
                'stock_quantity': int(r.stock_quantity),
                'urgency_pred': int(r.urgency_pred)
            }
    return None

def parse_product_and_stock(user_query):
    stock_match = re.search(r'(\d{2,9})\s*(?:units|stock)', user_query, re.IGNORECASE)
    stock_val = int(stock_match.group(1)) if stock_match else None
    cleaned = re.sub(r'\d+',' ', user_query)
    cleaned = re.sub(r'\b(have|stock|units|allocate|need|needed|for|what|which|cities|where|is|are|i|of|with|how|much)\b',' ', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'\s+',' ', cleaned).strip()
    return cleaned or None, stock_val

def best_match_product(fragment, ml_pred_df):
    if not fragment:
        return None
    names = ml_pred_df['product_name'].unique().tolist()
    scores = [(difflib.SequenceMatcher(None, fragment.lower(), n.lower()).ratio(), n) for n in names]
    scores.sort(reverse=True)
    return scores[0][1] if scores and scores[0][0] >= 0.4 else None

def query_chatbot(user_query, sales_df, stock_df, groq_api_key, ml_pred_df):
    if ml_pred_df.empty:
        return "No prediction data available yet."
    compact_context = build_compact_context(sales_df, ml_pred_df, top_n=3, urgent_n=5)
    parsed_name, provided_stock = parse_product_and_stock(user_query)
    product_rows = None
    if parsed_name:
        match_name = best_match_product(parsed_name, ml_pred_df)
        if match_name:
            product_rows = ml_pred_df[ml_pred_df['product_name']==match_name].copy()
    if product_rows is not None and not product_rows.empty:
        product_rows['gap'] = (product_rows['demand_pred'] - product_rows['stock_quantity']).clip(lower=0).round(2)
        if provided_stock and provided_stock > 0:
            total_gap = product_rows['gap'].sum()
            to_allocate = min(provided_stock, total_gap) if total_gap>0 else 0
            if to_allocate>0:
                raw = product_rows['gap']/total_gap*to_allocate
                alloc_int = np.floor(raw).astype(int)
                remainder = int(to_allocate - alloc_int.sum())
                if remainder>0:
                    frac = (raw - alloc_int).values
                    order = np.argsort(-frac)[:remainder]
                    alloc_int.iloc[order] += 1
                product_rows['allocation'] = alloc_int
                product_rows['post_gap'] = (product_rows['gap'] - product_rows['allocation']).clip(lower=0)
        prod_summary = product_rows[['city_name','demand_pred','stock_quantity','gap'] +
                                    (['allocation','post_gap'] if 'allocation' in product_rows.columns else [])] \
                       .sort_values('gap', ascending=False).head(15).to_dict(orient='records')
    else:
        prod_summary = None

    wrapper = {
        'context': compact_context,
        'focus_product_fragment': parsed_name,
        'supplied_stock': provided_stock,
        'focus_rows': prod_summary
    }

    prompt = (
        "You are a concise Q-Commerce allocation assistant.\n"
        "If focus_rows present: output a markdown table with columns in order: City|Demand|Stock|Gap"
        "|Allocation|PostGap (omit last two if absent). Keep numeric values unchanged.\n"
        "After table give one sentence recommendation (<25 words).\n"
        "JSON_DATA=" + json.dumps(wrapper, separators=(',',':')) +
        "\nQUESTION=" + user_query
    )
    headers = {"Authorization": f"Bearer {groq_api_key}", "Content-Type": "application/json"}
    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role":"system","content":"You are a precise Q-Commerce analytics assistant."},
            {"role":"user","content": prompt}
        ],
        "max_tokens": 180,
        "temperature": 0.25
    }
    try:
        r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                          headers=headers, json=payload, timeout=25)
        if r.status_code==200:
            return r.json()['choices'][0]['message']['content'].strip()
        return f"API Error {r.status_code}: {r.text[:120]}"
    except Exception as e:
        return f"Request failed: {e}"

# ==============================
# Email notification
# ==============================
def send_notification_email(product_name, city_name, to_email,
                            smtp_host, smtp_port, smtp_user, smtp_pass):
    if not all([smtp_host, smtp_port, smtp_user, smtp_pass, to_email]):
        return False, "Missing SMTP credentials or recipient."
    try:
        msg = EmailMessage()
        msg['Subject'] = f"Restock Needed: {product_name}"
        msg['From'] = smtp_user
        msg['To'] = to_email
        msg.set_content(f"The product '{product_name}' is low or out of stock in {city_name}. Please refill.")
        with smtplib.SMTP(smtp_host, int(smtp_port), timeout=25) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        return True, "Email sent."
    except Exception as e:
        em = str(e)
        if 'getaddrinfo failed' in em.lower():
            return False, "SMTP host DNS lookup failed. Check SMTP_HOST or network connectivity."
        if 'authentication' in em.lower():
            return False, "SMTP authentication failed. Verify SMTP_USER / SMTP_PASS."
        return False, em

# ==============================
# SMS (Twilio) notification helper
# ==============================
def send_sms_alert(to_number: str, product_name: str, city_name: str):
    """Send SMS about low stock using Twilio if configured. Returns (ok, msg)."""
    if not to_number:
        return False, "Recipient number missing."
    # Enforce Indian E.164 mobile format (+91 followed by 10 digits starting 6-9)
    if not re.fullmatch(r"\+91[6-9]\d{9}", to_number.strip()):
        return False, "Recipient number must be an Indian mobile in E.164 format (+91XXXXXXXXXX starting with 6-9)."
    if not all([TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN]) or (not TWILIO_FROM_NUMBER and not TWILIO_MESSAGING_SERVICE_SID):
        return False, "Twilio credentials missing (need SID/token and FROM number or Messaging Service SID)."
    if TwilioClient is None:
        return False, "Twilio library not installed."
    # Pre-check ownership of FROM number if direct send path will be used
    if TWILIO_FROM_NUMBER and not TWILIO_MESSAGING_SERVICE_SID:  # only direct path available
        owned = get_twilio_owned_numbers()
        if owned and TWILIO_FROM_NUMBER not in owned:
            return False, ("Pre-send validation: TWILIO_FROM_NUMBER not found in your Twilio account numbers. This would trigger 21659. "
                           "Fix: Purchase/verify an SMS-capable Twilio number and set TWILIO_FROM_NUMBER, or configure TWILIO_MESSAGING_SERVICE_SID."
                           )
    elif TWILIO_FROM_NUMBER:  # both configured, still validate for clarity
        owned = get_twilio_owned_numbers()
        if owned and TWILIO_FROM_NUMBER not in owned:
            # Continue but warn user via message after failure path; convert to using messaging service proactively? We'll just short-circuit with guidance.
            return False, ("Pre-send validation: Configured TWILIO_FROM_NUMBER not owned. Either remove it to force Messaging Service usage or purchase a proper SMS-capable number."
                           )
    client = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    body = f"Restock needed: {product_name} at {city_name}."
    def _send(primary: bool = True):
        if TWILIO_MESSAGING_SERVICE_SID and (not primary or not TWILIO_FROM_NUMBER):
            return client.messages.create(body=body, messaging_service_sid=TWILIO_MESSAGING_SERVICE_SID, to=to_number)
        return client.messages.create(body=body, from_=TWILIO_FROM_NUMBER, to=to_number)
    try:
        msg = _send(primary=True)
    except TwilioRestException as e1:  # type: ignore
        code1 = getattr(e1, 'code', None)
        status1 = getattr(e1, 'status', None)
        raw1 = str(e1).split('\n')[0]
        if code1 == 21659 and TWILIO_MESSAGING_SERVICE_SID:
            # Retry using Messaging Service explicitly (fallback) if first attempt used direct number
            try:
                msg = _send(primary=False)
            except TwilioRestException as e2:  # still failing
                code2 = getattr(e2, 'code', None); status2 = getattr(e2, 'status', None)
                LAST_TWILIO_ERROR.update({"status": status2, "code": code2, "message": str(e2)[:250]})
                return False, ("Twilio 21659 after fallback. Steps: 1) Verify FROM number exists & SMS capable (Diagnostics → Fetch Numbers) 2) If personal SIM or non-Twilio number, purchase a Twilio SMS number "
                               "3) Ensure Messaging Service has at least one SMS number 4) For India traffic register DLT templates if required. Raw: " + raw1[:90])
        else:
            LAST_TWILIO_ERROR.update({"status": status1, "code": code1, "message": raw1[:250]})
            if code1 == 21659:
                return False, ("Twilio 21659: Sender invalid. Causes: (a) FROM not owned (b) Not SMS capable (c) Trial mismatch "
                               "(d) Attempting to use a personal mobile/SIM not provisioned in Twilio (e) Region restrictions. Fix: Purchase an SMS capable Twilio number "
                               "OR configure TWILIO_MESSAGING_SERVICE_SID with at least one SMS number. For India: only Twilio-provisioned numbers / approved templates will deliver. Raw: " + raw1[:90])
            return False, f"Twilio HTTP error status={status1} code={code1} msg={raw1[:120]}"
    except Exception as ex1:
        es = str(ex1)
        LAST_TWILIO_ERROR.update({"status": None, "code": None, "message": es[:250]})
        return False, es[:180]
    # Success path
    sid_short = getattr(msg, 'sid', 'unknown')
    if len(sid_short) > 12:
        sid_short = sid_short[:10] + '...'
    LAST_TWILIO_ERROR.update({"status": None, "code": None, "message": None})
    return True, f"SMS sent (sid {sid_short})."

# ==============================
# ORS Travel Time / Distance
# ==============================
@st.cache_data(show_spinner=False)
def get_travel_info(origin_lonlat, dest_lonlat, ors_key):
    if not ors_key:
        return None, None, "Missing ORS_API_KEY"
    url = "https://api.openrouteservice.org/v2/matrix/driving-car"
    body = {"locations":[origin_lonlat, dest_lonlat],"metrics":["distance","duration"]}
    try:
        resp = requests.post(url, json=body,
                             headers={"Authorization": ors_key,"Content-Type":"application/json"},
                             timeout=20)
        if resp.status_code==200:
            data = resp.json()
            duration_min = round(data['durations'][0][1]/60,2)
            distance_km = round(data['distances'][0][1]/1000,2)
            return duration_min, distance_km, None
        return None, None, f"ORS {resp.status_code}: {resp.text[:100]}"
    except Exception as e:
        return None, None, str(e)

# Basic city coordinate mapping (extend as needed)
CITY_COORDS = {
    "agra": [78.0081,27.1767],
    "ahmedabad":[72.5714,23.0225],
    "bangalore":[77.5946,12.9716],
    "bengaluru":[77.5946,12.9716],
    "mumbai":[72.8777,19.0760],
    "delhi":[77.2090,28.6139],
    "chennai":[80.2707,13.0827],
    "hyderabad":[78.4867,17.3850],
    "pune":[73.8567,18.5204],
    "kolkata":[88.3639,22.5726],
    "jaipur":[75.7873,26.9124],
    "noida ghaziabad":[77.4326,28.6692],
    "gurugram faridabad":[77.3160,28.4500],
    "rest of india":[78.9629,20.5937]
}

# ==============================
# Streamlit App
# ==============================
st.set_page_config(page_title="Q-Commerce Dashboard", layout="wide")
st.title("🤖 Q-Commerce Agent Dashboard")
st.caption(f"Storage Backend: {storage_backend_label()}")
if MONGO_URI and os.getenv("MONGO_DB") is None and os.getenv("MONGODB_DB") is None:
    st.warning("MONGO_DB not set; using fallback database name 'eqrev'. Set MONGO_DB in .env to customize.")
if mongo_enabled() and LAST_MONGO_ERROR.get("message"):
    st.error(f"MongoDB issue (using JSON fallback): {LAST_MONGO_ERROR['message']}")
    with st.expander("Mongo Troubleshooting"):
        st.markdown("""
**Checklist**
1. Verify your cluster IP whitelist allows this machine.
2. Ensure the username/password in the URI are correct and URL-encoded.
3. Append a database name: mongodb+srv://user:pass@cluster/yourdb
4. If using corporate network, test DNS: `nslookup cluster0...mongodb.net`
5. Try adding `?retryWrites=true&w=majority` to the URI.
        """)

# ==============================
# Sidebar: Authentication ONLY (all other sidebar items removed per request)
# ==============================
# Groq key now only from environment (.env) for simplicity
groq_api_key = GROQ_API_ENV

# Persistent dataset paths (auto-loaded, no upload widgets)
PERSIST_SALES = DATA_DIR / "persist_sales.csv"
PERSIST_STOCK = DATA_DIR / "persist_inventory.csv"

# Auth panel
if 'auth_user' not in st.session_state: st.session_state.auth_user = None

with st.sidebar.expander("Authentication", expanded=False):
    if st.session_state.auth_user:
        st.success(f"Logged in as {st.session_state.auth_user}")
        if st.button("Logout"):
            st.session_state.auth_user = None
    else:
        st.markdown("**Login**")
        lu = st.text_input("Username", key="login_u")
        lp = st.text_input("Password", type="password", key="login_p")
        if st.button("Login"):
            if lu in users_db and check_pw(lp, users_db[lu]['password']):
                st.session_state.auth_user = lu
                safe_rerun()
            else:
                st.error("Invalid credentials.")
        st.markdown("---")
        st.markdown("**Register**")
        ru = st.text_input("New Username", key="reg_u")
        rp = st.text_input("New Password", type="password", key="reg_p")
        role = st.selectbox("Role", ['owner','admin'], key="reg_role")
        if st.button("Register"):
            ok,msg = register_user(ru, rp, role)
            (st.success if ok else st.error)(msg)
            if ok:
                safe_rerun()

current_user = st.session_state.auth_user

def auto_load_dataset(primary_name: str, persist_path: Path, label: str):
    """Load dataset priority: persisted copy -> root CSV -> None.
    If root CSV found and no persisted copy, persist it for future sessions."""
    if persist_path.exists():
        try:
            return pd.read_csv(persist_path)
        except Exception as e:
            st.warning(f"Failed reading persisted {label}: {e}")
    root_csv = DATA_DIR / f"{primary_name}.csv"
    if root_csv.exists():
        try:
            df = pd.read_csv(root_csv)
            try:
                df.to_csv(persist_path, index=False)
            except Exception:
                pass
            return df
        except Exception as e:
            st.error(f"Failed reading {root_csv.name}: {e}")
    return None

sales_df = auto_load_dataset("sales", PERSIST_SALES, "sales")
stock_df = auto_load_dataset("inventory", PERSIST_STOCK, "inventory")

if sales_df is None or stock_df is None:
    st.info("👆 Upload missing dataset(s) at least once to proceed (both sales & inventory required).")
    st.stop()

# Normalize expected column names
if 'stock' in stock_df.columns and 'stock_quantity' not in stock_df.columns:
    stock_df.rename(columns={'stock':'stock_quantity'}, inplace=True)
if 'units_sold' not in sales_df.columns:
    st.error("sales.csv must contain 'units_sold'.")
    st.stop()

for col in ['product_id','product_name','city_name']:
    if col in sales_df.columns:
        sales_df[col] = sales_df[col].astype(str).str.strip()
    if col in stock_df.columns:
        stock_df[col] = stock_df[col].astype(str).str.strip()

if 'product_id' in sales_df.columns:
    sales_df['product_id'] = sales_df['product_id'].astype(str)
if 'product_id' in stock_df.columns:
    stock_df['product_id'] = stock_df['product_id'].astype(str)

if not current_user:
    st.warning("Login to access analytics. (Datasets auto-loaded from sales.csv & inventory.csv or persisted copies.)")
    st.stop()

# Train model BEFORE tabs so all tabs can use ml_pred_df
reg, scaler, ml_pred_df = train_demand_urgency_model(sales_df, stock_df)
if ml_pred_df.empty:
    st.error("Not enough data to build demand model.")
    st.stop()

tabs = st.tabs(["Dashboard","Urgency & Demand","Logistics","Leaderboard","Profile","Chatbot","Future Sales","Notify","Diagnostics"])

# ---------------- Dashboard ----------------
with tabs[0]:
    st.markdown("### 📈 Overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Units Sold", int(sales_df['units_sold'].sum()))
    c2.metric("Distinct Products", sales_df['product_id'].nunique() if 'product_id' in sales_df.columns else 0)
    c3.metric("Cities", sales_df['city_name'].nunique() if 'city_name' in sales_df.columns else 0)
    urgent_cnt = int((ml_pred_df['urgency_pred']==1).sum())
    c4.metric("Urgent (Predicted)", urgent_cnt)

    st.markdown("#### Top Products (All-Time Units Sold)")
    top_df = get_recent_sales_summary(sales_df, top_n=5)
    st.dataframe(top_df, use_container_width=True, height=230)

    # Daily highlight builder
    st.markdown("### 🔁 Daily Highlights (Slack / Teams)")
    slack_wh = st.text_input("Slack Webhook URL", type='password')
    teams_wh = st.text_input("Teams Webhook URL", type='password')

    def build_highlights():
        today = datetime.date.today().isoformat()
        urgent_sample = ml_pred_df.sort_values('demand_pred', ascending=False).head(3)
        lines = [f"Daily Highlights {today}",
                 f"Urgent predicted: {urgent_cnt}",
                 "Top 3 Predicted Demand:"]
        for r in urgent_sample.itertuples():
            lines.append(f"- {r.product_name} ({r.city_name}): {round(r.demand_pred,1)} demand_pred stock {int(r.stock_quantity)}")
        perf_df = compute_performance(get_restock_events())
        if not perf_df.empty:
            lines.append("Top Restock Performers:")
            for r in perf_df.head(3).itertuples():
                lines.append(f"- {r.user} perf={round(r.performance,2)} fillΔ={round(r.avg_fill_improve,2)} acts={r.actions}")
        return "\n".join(lines)

    if st.button("Preview Highlights"):
        st.text(build_highlights())

    def post_webhook(url, text):
        try:
            r = requests.post(url, json={"text": text}, timeout=8)
            return r.status_code, r.text[:120]
        except Exception as e:
            return None, str(e)

    if st.button("Post Highlights", disabled=not (slack_wh or teams_wh)):
        msg = build_highlights()
        if slack_wh:
            code, resp = post_webhook(slack_wh, msg); st.write(f"Slack: {code} {resp}")
        if teams_wh:
            code, resp = post_webhook(teams_wh, msg); st.write(f"Teams: {code} {resp}")

# --------- Urgency & Demand -----------
with tabs[1]:
    st.subheader("📊 Predicted Demand & Urgency")
    urgent_only = st.checkbox("Show only urgent", value=False)
    view_df = ml_pred_df[ml_pred_df['urgency_pred']==1] if urgent_only else ml_pred_df
    st.dataframe(view_df, use_container_width=True, height=450)

# -------------- Logistics (NEW ORS) --------------
with tabs[2]:
    st.subheader("🚚 Logistics Travel Time (OpenRouteService)")
    if not ORS_API_KEY:
        st.warning("Add ORS_API_KEY to .env for travel calculations.")
    all_cities = sorted(ml_pred_df['city_name'].str.lower().unique())
    origin_city = st.selectbox("Origin City (e.g. warehouse)", all_cities, index=0)
    dest_cities = st.multiselect("Destination Cities", all_cities, default=all_cities[:5])
    if st.button("Compute Travel Matrix", disabled=not ORS_API_KEY):
        rows = []
        for dc in dest_cities:
            if dc == origin_city: continue
            o_coord = CITY_COORDS.get(origin_city.lower())
            d_coord = CITY_COORDS.get(dc.lower())
            if not (o_coord and d_coord):
                rows.append({'destination': dc, 'time_min': None, 'distance_km': None, 'status':'coords missing'})
                continue
            t,d,err = get_travel_info(o_coord, d_coord, ORS_API_KEY)
            rows.append({'destination': dc,
                         'time_min': t,
                         'distance_km': d,
                         'status': 'ok' if not err else err})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.markdown("#### Add Travel Metrics to Urgent Products (Optional)")
    selected_product = st.selectbox("Select product for urgent logistics", ml_pred_df['product_name'].unique())
    subset = ml_pred_df[(ml_pred_df['product_name']==selected_product) & (ml_pred_df['urgency_pred']==1)]
    if ORS_API_KEY and not subset.empty and st.button("Compute Product Travel"):
        o_coord = CITY_COORDS.get(origin_city.lower())
        enriched = []
        for r in subset.itertuples():
            d_coord = CITY_COORDS.get(r.city_name.lower())
            if not (o_coord and d_coord):
                enriched.append({'city': r.city_name, 'demand_pred': r.demand_pred,
                                 'stock_qty': r.stock_quantity, 'time_min': None, 'distance_km': None})
            else:
                t,d,err = get_travel_info(o_coord, d_coord, ORS_API_KEY)
                enriched.append({'city': r.city_name, 'demand_pred': r.demand_pred,
                                 'stock_qty': r.stock_quantity,
                                 'time_min': t, 'distance_km': d})
        st.dataframe(pd.DataFrame(enriched).sort_values('demand_pred', ascending=False), use_container_width=True)

# -------------- Leaderboard --------------
with tabs[3]:
    st.subheader("🏆 Restock Performance Leaderboard")
    perf_df = compute_performance(get_restock_events())
    if perf_df.empty:
        st.info("No restock events logged yet.")
    else:
        st.dataframe(perf_df, use_container_width=True, height=400)

# -------------- Profile --------------
with tabs[4]:
    st.subheader("👤 Profile")
    prof = users_db.get(current_user, {}).get('profile', {})
    with st.form("profile_form"):
        email = st.text_input("Email", value=prof.get('email',''))
        phone = st.text_input("Phone", value=prof.get('phone',''))
        address = st.text_area("Address", value=prof.get('address',''))
        company = st.text_input("Company", value=prof.get('company',''))
        notes = st.text_area("Notes", value=prof.get('notes',''))
        submitted = st.form_submit_button("Save")
        if submitted:
            ok,msg = update_profile(current_user, email=email, phone=phone,
                                    address=address, company=company, notes=notes)
            (st.success if ok else st.error)(msg)
    st.write("Role:", users_db.get(current_user, {}).get('role','-'))

# -------------- Chatbot --------------
with tabs[5]:
    st.subheader("💬 Chatbot")
    q = st.text_input("Ask about demand, allocation, urgency, logistics...")
    if q:
        if not groq_api_key:
            st.error("Set groq_api_key in your .env file to enable chatbot.")
        else:
            with st.spinner("Thinking..."):
                answer = query_chatbot(q, sales_df, stock_df, groq_api_key, ml_pred_df)
            st.write("🤖 Agent:", answer)

# -------------- Future Sales (Forecast) --------------
with tabs[6]:
    st.subheader("📅 Future Sales Forecast (LSTM)")
    if 'date' not in sales_df.columns:
        st.warning("sales.csv lacks 'date' column; cannot perform time-series forecast.")
    else:
        # Prepare monthly aggregated series
        sdf = sales_df.copy()
        sdf['date'] = pd.to_datetime(sdf['date'], errors='coerce')
        sdf = sdf.dropna(subset=['date'])
        if 'units_sold' not in sdf.columns:
            st.error("'units_sold' column missing.")
        else:
            monthly = (sdf.groupby(pd.Grouper(key='date', freq='MS'))['units_sold']
                        .sum().reset_index().sort_values('date'))
            st.write("Historical Monthly Units Sold")
            st.dataframe(monthly.tail(24), use_container_width=True, height=300)

            # LSTM forecast helper
            try:
                import tensorflow as tf  # type: ignore
                from tensorflow.keras import Sequential  # type: ignore
                from tensorflow.keras.layers import LSTM, Dense  # type: ignore
            except Exception:
                tf = None  # type: ignore

            look_back = 12
            values = monthly['units_sold'].values.astype(float)
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler(feature_range=(0,1))
            scaled = scaler.fit_transform(values.reshape(-1,1)) if len(values)>0 else np.array([])

            def build_supervised(data, lb):
                X,y = [],[]
                for i in range(len(data)-lb):
                    X.append(data[i:i+lb,0])
                    y.append(data[i+lb,0])
                return np.array(X), np.array(y)

            model = None
            train_status = ""
            if tf is not None and len(values) > max(look_back+2, 14):
                X,y = build_supervised(scaled, min(look_back, len(values)-1))
                if len(X) > 5:
                    X = X.reshape((X.shape[0], X.shape[1], 1))
                    model = Sequential([
                        LSTM(32, input_shape=(X.shape[1],1)),
                        Dense(1)
                    ])
                    model.compile(optimizer='adam', loss='mse')
                    model.fit(X,y, epochs=25, batch_size=8, verbose=0)
                    train_status = f"LSTM trained on {len(X)} samples (look_back={X.shape[1]})."
                else:
                    train_status = "Insufficient sequence samples for LSTM; will fallback to moving average."            
            else:
                if tf is None:
                    train_status = "TensorFlow not installed (install tensorflow-cpu to enable LSTM). Using fallback average." 
                else:
                    train_status = "Not enough historical months for LSTM; using fallback average."            
            st.caption(train_status)

            today_default = datetime.date.today()
            pred_date = st.date_input("Prediction Month (any date within target month)", value=(today_default + datetime.timedelta(days=30)))
            if st.button("Predict Future Sales"):
                target_month = datetime.date(pred_date.year, pred_date.month, 1)
                last_month = monthly['date'].max().date().replace(day=1) if not monthly.empty else today_default.replace(day=1)
                steps_ahead = (target_month.year - last_month.year)*12 + (target_month.month - last_month.month)
                if steps_ahead <=0:
                    st.error("Prediction month must be after last available month.")
                else:
                    # forecasting
                    forecast_vals = list(scaled.flatten()) if len(scaled)>0 else []
                    effective_lb = min(look_back, len(forecast_vals)-1) if len(forecast_vals)>1 else 0
                    if model is None or effective_lb < 2:
                        # Fallback: simple mean of last 3 months * steps_ahead decay factor
                        base = float(np.mean(values[-3:])) if len(values)>=3 else (float(np.mean(values)) if len(values)>0 else 0.0)
                        pred = base  # no multi-step adjustment for simplicity
                        st.warning("Fallback (no LSTM): simple recent average used.")
                    else:
                        for _ in range(steps_ahead):
                            window = forecast_vals[-effective_lb:]
                            if len(window) < effective_lb:
                                window = [forecast_vals[-1]]* (effective_lb - len(window)) + window
                            arr = np.array(window).reshape((1, effective_lb,1))
                            next_scaled = float(model.predict(arr, verbose=0)[0][0])
                            forecast_vals.append(next_scaled)
                        pred_scaled = forecast_vals[-1]
                        pred = float(scaler.inverse_transform([[pred_scaled]])[0][0])
                    st.success(f"Predicted units_sold for {target_month.strftime('%Y-%m')} : {int(round(pred))}")
                    st.caption(f"Steps ahead: {steps_ahead}")

# -------------- Notify --------------
with tabs[7]:
    st.subheader("✉️ Notify Store (Urgent Items)")
    urgent_rows = ml_pred_df[ml_pred_df['urgency_pred']==1]
    if urgent_rows.empty:
        st.info("No urgent predicted rows.")
    else:
        urgent_rows = urgent_rows.reset_index(drop=True)
        with st.expander("Preview Bulk Urgent SMS Text"):
            if st.button("Generate Preview"):
                preview_rows = urgent_rows.sort_values('demand_pred', ascending=False).head(10)
                lines = ["URGENT RESTOCK ALERT"]
                for r in preview_rows.itertuples():
                    gap = max(int(r.demand_pred - r.stock_quantity), 0)
                    lines.append(f"{r.product_name} {r.city_name}: stock {int(r.stock_quantity)} pred {int(r.demand_pred)} gap {gap}")
                sms_preview = " | ".join(lines)
                st.text_area("Preview (not sent)", value=sms_preview, height=120)
        options = [
            f"{r.product_name} | {r.city_name} | DemandPred={int(r.demand_pred)} | Stock={int(r.stock_quantity)}"
            for r in urgent_rows.itertuples()
        ]
        sel = st.selectbox("Select urgent item", options)
        sel_row = urgent_rows.iloc[options.index(sel)] if sel else None
        to_email = st.text_input("Store Email")
        to_phone = st.text_input("Store Phone (Indian E.164, e.g. +919812345678)")
        send_sms = st.checkbox("Send SMS notification", value=False, help="Requires Twilio credentials in environment.")
        with st.expander("SMTP Settings"):
            smtp_host = st.text_input("SMTP Host", value=os.getenv('SMTP_HOST',''))
            smtp_port = st.text_input("SMTP Port", value=os.getenv('SMTP_PORT','587'))
            smtp_user = st.text_input("SMTP User", value=os.getenv('SMTP_USER',''))
            smtp_pass = st.text_input("SMTP Password", type='password', value=os.getenv('SMTP_PASS',''))
        if st.button("Notify Store", disabled= not (sel_row is not None and (to_email or (send_sms and to_phone)))):
            gap_before = max(sel_row.demand_pred - sel_row.stock_quantity, 0)
            with st.spinner("Sending..."):
                results = []
                if to_email:
                    e_ok,e_msg = send_notification_email(sel_row.product_name, sel_row.city_name,
                                                         to_email, smtp_host, smtp_port, smtp_user, smtp_pass)
                    results.append((e_ok, f"Email: {e_msg}"))
                if send_sms and to_phone:
                    if not re.fullmatch(r"\+91[6-9]\d{9}", to_phone.strip()):
                        results.append((False, "SMS: Phone must be Indian (+91XXXXXXXXXX starting 6-9)."))
                    else:
                        s_ok,s_msg = send_sms_alert(to_phone, sel_row.product_name, sel_row.city_name)
                        results.append((s_ok, f"SMS: {s_msg}"))
            any_success = any(r[0] for r in results)
            for ok,msg in results:
                (st.success if ok else st.error)(msg)
            if any_success:
                log_restock(current_user, sel_row.product_name, sel_row.city_name,
                            int(gap_before), gap_before, max(gap_before - gap_before,0))

    # ---------------- Discount Suggestions & Owner Notification ----------------
    st.markdown("---")
    st.subheader("💡 Discount Suggestions (High Stock / Low Sales)")
    disc_df = add_discount_suggestions(ml_pred_df)
    if 'discount_suggestion' in disc_df.columns:
        disc_candidates = disc_df[disc_df['discount_suggestion'] != 'No discount']
    else:
        disc_candidates = pd.DataFrame()
    if disc_candidates.empty:
        st.info("No discount opportunities detected.")
    else:
        st.dataframe(disc_candidates[['product_name','city_name','demand_pred','sales_rate','stock_quantity','discount_suggestion']]
                     .sort_values(['discount_suggestion','stock_quantity'], ascending=[False, False]),
                     use_container_width=True, height=360)
        st.markdown("#### Notify Owner About Discount Opportunities")
        owner_email = st.text_input("Owner Email", value=users_db.get(current_user, {}).get('profile', {}).get('email',''), key='disc_owner_email')
        owner_phone = st.text_input("Owner Phone (Indian E.164)", value=users_db.get(current_user, {}).get('profile', {}).get('phone',''), key='disc_owner_phone')
        custom_msg = st.text_area("Custom Message (prepend to auto summary)", placeholder="Optional context: e.g. Overstock building up in Tier-1 cities. Consider promo.", key='disc_custom_msg')
        include_top_n = st.slider("How many discount candidates to summarize", 1, min(10, len(disc_candidates)), value=min(5, len(disc_candidates)))
        send_disc_email = st.checkbox("Send Email", value=bool(owner_email), key='disc_send_email')
        send_disc_sms = st.checkbox("Send SMS", value=False, help="Uses Twilio; ensure credentials configured.", key='disc_send_sms')

        def build_discount_message():
            sample = disc_candidates.head(include_top_n)
            lines = []
            for r in sample.itertuples():
                lines.append(f"{r.product_name} {r.city_name} stock={int(r.stock_quantity)} demand={int(r.demand_pred)} rate={round(r.sales_rate,1)} suggest={r.discount_suggestion}")
            summary = "DISCOUNT CANDIDATES: " + " | ".join(lines)
            if custom_msg.strip():
                return custom_msg.strip() + " | " + summary
            return summary

        if st.button("Send Discount Notification", disabled=not ((send_disc_email and owner_email) or (send_disc_sms and owner_phone))):
            payload_text = build_discount_message()
            with st.spinner("Sending discount notifications..."):
                # Email path
                if send_disc_email and owner_email:
                    ok,msg = send_notification_email("Discount Opportunities", "Multi-City", owner_email,
                                                     os.getenv('SMTP_HOST',''), os.getenv('SMTP_PORT','587'),
                                                     os.getenv('SMTP_USER',''), os.getenv('SMTP_PASS',''))
                    if ok:
                        st.success("Discount email sent (subject only). Full summary below:")
                    else:
                        st.error(f"Email failed: {msg}")
                # Show full message (always display so user can copy/paste)
                st.text_area("Message Preview", value=payload_text, height=140)
                # SMS path
                if send_disc_sms and owner_phone:
                    if not re.fullmatch(r"\+91[6-9]\d{9}", owner_phone.strip()):
                        st.error("Owner phone must be valid Indian E.164 (+91XXXXXXXXXX).")
                    else:
                        if TwilioClient and all([TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN]) and (TWILIO_FROM_NUMBER or TWILIO_MESSAGING_SERVICE_SID):
                            try:
                                client = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
                                try:
                                    if TWILIO_MESSAGING_SERVICE_SID:
                                        msg_obj = client.messages.create(body=payload_text[:1400], to=owner_phone, messaging_service_sid=TWILIO_MESSAGING_SERVICE_SID)
                                    else:
                                        msg_obj = client.messages.create(body=payload_text[:1400], to=owner_phone, from_=TWILIO_FROM_NUMBER)
                                    sid_short = getattr(msg_obj,'sid','?')
                                    st.success(f"Discount SMS sent (sid {sid_short[:10]}...).")
                                except TwilioRestException as tex:  # type: ignore
                                    st.error(f"SMS failed: code={getattr(tex,'code',None)} {str(tex)[:160]}")
                                except Exception as ex:
                                    st.error(f"SMS failed: {ex}")
                            except Exception as outer_ex:
                                st.error(f"Twilio send error: {outer_ex}")
                        else:
                            st.error("Twilio not fully configured (SID/token and sender missing).")
            st.caption("Discount notification attempt complete.")

# -------------- Diagnostics --------------
with tabs[8]:
    st.subheader("🛠 Diagnostics")
    st.markdown("### MongoDB")
    if not MONGO_URI:
        st.info("No MONGO_URI configured.")
    else:
        masked_uri = MONGO_URI
        # mask password if present
        if '://' in masked_uri and '@' in masked_uri:
            prefix, rest = masked_uri.split('://',1)
            creds, hostpart = rest.split('@',1)
            if ':' in creds:
                user, pwd = creds.split(':',1)
                masked_uri = f"{prefix}://{user}:***@{hostpart}"
        st.code(masked_uri, language='text')
        db = get_mongo_db() if mongo_enabled() else None
        if db:
            try:
                colls = db.list_collection_names()
                counts = {}
                for c in colls:
                    try:
                        counts[c] = db[c].estimated_document_count()
                    except Exception:
                        counts[c] = 'err'
                st.json({
                    'database': MONGO_DB_NAME,
                    'collections': counts,
                    'last_error': LAST_MONGO_ERROR['message']
                })
            except Exception as e:
                st.error(f"Failed listing collections: {e}")
        else:
            st.warning("Mongo not connected; using JSON fallback.")
            if LAST_MONGO_ERROR['message']:
                st.error(LAST_MONGO_ERROR['message'])
    st.markdown("### SMTP Quick Checklist")
    st.write("Ensure host resolves, port open (587), credentials valid, and STARTTLS supported.")
    st.markdown("### Twilio")
    if TwilioClient is None:
        import sys
        st.error("Twilio library not installed in this environment.")
        st.code(f"Python: {sys.executable}", language='text')
        st.markdown("""
Install into THIS environment (PowerShell):
```
cd d:\EQ-Rev
 .\.venv\Scripts\Activate.ps1
pip install twilio
```
Then restart the Streamlit app.
""")
    elif not TWILIO_ACCOUNT_SID:
        st.info("Twilio SID not configured.")
    else:
        masked_sid = TWILIO_ACCOUNT_SID[:6] + "..." + TWILIO_ACCOUNT_SID[-4:] if len(TWILIO_ACCOUNT_SID) > 12 else TWILIO_ACCOUNT_SID
        masked_from = (TWILIO_FROM_NUMBER[:4] + "***" + TWILIO_FROM_NUMBER[-2:]) if TWILIO_FROM_NUMBER else "(none)"
        masked_ms = (TWILIO_MESSAGING_SERVICE_SID[:6] + "..." + TWILIO_MESSAGING_SERVICE_SID[-4:]) if TWILIO_MESSAGING_SERVICE_SID and len(TWILIO_MESSAGING_SERVICE_SID) > 12 else (TWILIO_MESSAGING_SERVICE_SID or "(none)")
        st.json({
            'twilio_sid': masked_sid,
            'from_number': masked_from,
            'messaging_service_sid': masked_ms,
            'configured': all([TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, (TWILIO_FROM_NUMBER or TWILIO_MESSAGING_SERVICE_SID)])
        })
        if LAST_TWILIO_ERROR.get('message'):
            st.warning(f"Last Twilio Error: status={LAST_TWILIO_ERROR.get('status')} code={LAST_TWILIO_ERROR.get('code')} msg={LAST_TWILIO_ERROR.get('message')}")
        with st.expander("List Provisioned Twilio Numbers"):
            if st.button("Fetch Numbers"):
                nums, err = list_twilio_numbers()
                if err:
                    st.error(err)
                else:
                    df_nums = pd.DataFrame(nums)
                    st.dataframe(df_nums[['number','sms','mms','voice','raw_region']], use_container_width=True)
                    # Validate configured FROM number if present
                    if TWILIO_FROM_NUMBER:
                        if TWILIO_FROM_NUMBER not in df_nums['raw_number'].values:
                            st.error("Configured TWILIO_FROM_NUMBER not found in your account numbers – 21659 likely due to wrong / unfunded number.")
                        else:
                            row = df_nums[df_nums['raw_number']==TWILIO_FROM_NUMBER].iloc[0]
                            if not row['sms']:
                                st.error("Configured TWILIO_FROM_NUMBER is present but NOT SMS capable – purchase/enable an SMS number or use Messaging Service.")
                            else:
                                st.success("Configured TWILIO_FROM_NUMBER is SMS capable and in your account.")
        with st.expander("Troubleshooting Guide"):
            st.markdown("""
**Common Twilio Issues**
1. Auth Failed: Ensure SID starts with AC... and token matches the Dashboard. Re-copy (no whitespace) into .env.
2. Trial Account: You can only send to verified numbers. Verify the destination number in Twilio Console or upgrade.
3. Invalid From Number: TWILIO_FROM_NUMBER must be a purchased/verified SMS-capable number (check capabilities in Console).
4. E.164 Format: Destination must include +countrycode (e.g. +919812345678). Remove spaces/dashes.
5. Region / Firewall: If behind a proxy, ensure outbound HTTPS to api.twilio.com:443 allowed.
6. Library Missing: If Diagnostics says 'Twilio library not installed', run `pip install twilio` in the SAME virtual env used to run Streamlit.
7. Error 21659: Use an SMS capable number (capabilities show SMS), or set TWILIO_MESSAGING_SERVICE_SID for dynamic sender; for India ensure compliance/DLT.
8. India DLT: For large scale or promotional SMS to Indian recipients you must register Sender IDs & templates with DLT (e.g. via your operator portal) or delivery may fail silently.
            """)
        test_num = st.text_input("Test SMS Number (Indian E.164)", key="twilio_test_number")
        if st.button("Send Test SMS", disabled=not (test_num and all([TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN]) and (TWILIO_FROM_NUMBER or TWILIO_MESSAGING_SERVICE_SID))):
            if not re.fullmatch(r"\+91[6-9]\d{9}", test_num.strip()):
                ok,msg = False, "Test number must be Indian (+91XXXXXXXXXX starting 6-9)."
            else:
                ok,msg = send_sms_alert(test_num, "Diagnostics Test", "TestCity")
            (st.success if ok else st.error)(msg)
            if not ok:
                st.info("If HTTP error: Double-check FROM number is SMS capable, destination verified (trial), and balance sufficient.")
    st.caption("Security: Rotate any credentials shared earlier. Store secrets only in .env and never commit it.")