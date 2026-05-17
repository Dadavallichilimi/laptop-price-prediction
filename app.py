"""
Laptop Price Prediction - Flask Web App
Run: python app.py
Open: http://127.0.0.1:5000
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle, json, warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

app = Flask(__name__)

# ── Feature Engineering ───────────────────────────────────────
def engineer(df):
    df = df.copy()
    res_map = {'1366x768':1366*768,'1920x1080':1920*1080,
               '2560x1440':2560*1440,'3840x2160':3840*2160,'2560x1600':2560*1600}
    df['Pixels'] = df['Resolution'].map(res_map).fillna(1920*1080)
    df['PPI'] = np.sqrt(df['Pixels']) / df['Screen_Size']
    df['CPU_Tier'] = df['CPU'].map({'Intel Core i3':1,'Intel Core i5':2,'AMD Ryzen 5':2,
        'Intel Core i7':3,'AMD Ryzen 7':3,'Apple M1':3,'Apple M2':4,'AMD Ryzen 9':4,'Intel Core i9':4}).fillna(2)
    df['GPU_Tier'] = df['GPU'].map({'Integrated':0,'Intel Iris Xe':1,'AMD Radeon RX 6600':2,
        'NVIDIA GTX 1650':2,'NVIDIA RTX 3060':3,'NVIDIA RTX 3070':4,'NVIDIA RTX 4060':4,'NVIDIA RTX 4070':5}).fillna(1)
    df['RAM_Storage_Combo'] = df['RAM_GB'] * np.log1p(df['Storage_GB'])
    df['Is_SSD'] = (df['Storage_Type'] == 'SSD').astype(int)
    le = LabelEncoder()
    for col in ['Brand','Type','CPU','GPU','Resolution','OS','Storage_Type']:
        df[col+'_Enc'] = le.fit_transform(df[col].astype(str))
    return df

FEATURE_COLS = ['Brand_Enc','Type_Enc','CPU_Enc','GPU_Enc','RAM_GB','Storage_GB',
    'Storage_Type_Enc','Resolution_Enc','Screen_Size','Battery_Hours','Weight_Kg',
    'Touchscreen','IPS_Display','OS_Enc','CPU_Tier','GPU_Tier','PPI','RAM_Storage_Combo','Is_SSD']

# ── Train Models ──────────────────────────────────────────────
print("\nTraining models... please wait...\n")
df = pd.read_csv('data/laptops.csv')
df = engineer(df)
X = df[FEATURE_COLS]; y = df['Price']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
scaler = StandardScaler()
Xtr_sc = scaler.fit_transform(X_train); Xte_sc = scaler.transform(X_test)

all_models = {
    'Random Forest':     RandomForestRegressor(n_estimators=200,max_depth=15,random_state=42,n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=150,learning_rate=0.1,max_depth=5,random_state=42),
    'Decision Tree':     DecisionTreeRegressor(max_depth=12,min_samples_leaf=4,random_state=42),
    'Ridge Regression':  Ridge(alpha=1.0),
    'SVR':               SVR(kernel='rbf',C=100,epsilon=0.1),
}

RESULTS = {}
for name, mdl in all_models.items():
    Xtr = Xtr_sc if name in ['Ridge Regression','SVR'] else X_train
    Xte = Xte_sc if name in ['Ridge Regression','SVR'] else X_test
    mdl.fit(Xtr, y_train); preds = mdl.predict(Xte)
    RESULTS[name] = {
        'R2': round(r2_score(y_test,preds),4),
        'MAE': int(mean_absolute_error(y_test,preds)),
        'RMSE': int(np.sqrt(mean_squared_error(y_test,preds))),
        'actual': [int(v) for v in y_test.tolist()[:60]],
        'predicted': [int(v) for v in preds.tolist()[:60]],
    }
    print(f"  {name:<22} R²={RESULTS[name]['R2']}  MAE=₹{RESULTS[name]['MAE']:,}")

BEST = max(RESULTS, key=lambda k: RESULTS[k]['R2'])
BEST_MODEL = all_models[BEST]
RF_MODEL   = all_models['Random Forest']
print(f"\n  Best model: {BEST} ✅")

# chart data
FEAT_IMP   = sorted(zip(FEATURE_COLS, RF_MODEL.feature_importances_), key=lambda x:x[1], reverse=True)[:10]
bins=[0,30000,50000,75000,100000,150000,250000,600000]
labels=['<30K','30-50K','50-75K','75-100K','100-150K','150-250K','>250K']
PRICE_DIST = pd.cut(df['Price'],bins=bins,labels=labels).value_counts().reindex(labels).fillna(0).astype(int).to_dict()
BRAND_AVG  = df.groupby('Brand')['Price'].mean().astype(int).to_dict()

# ── Prediction Helper ─────────────────────────────────────────
ENC = {
    'Brand':{'Dell':0,'HP':1,'Lenovo':2,'Asus':3,'Acer':4,'Apple':5,'Microsoft':6,'Razer':7,'MSI':8,'Toshiba':9},
    'Type':{'Notebook':0,'Ultrabook':1,'Gaming':2,'Workstation':3,'Chromebook':4,'Netbook':5},
    'CPU':{'Intel Core i3':0,'Intel Core i5':1,'Intel Core i7':2,'Intel Core i9':3,'AMD Ryzen 5':4,'AMD Ryzen 7':5,'AMD Ryzen 9':6,'Apple M1':7,'Apple M2':8},
    'GPU':{'Integrated':0,'Intel Iris Xe':1,'NVIDIA GTX 1650':2,'NVIDIA RTX 3060':3,'NVIDIA RTX 3070':4,'NVIDIA RTX 4060':5,'NVIDIA RTX 4070':6,'AMD Radeon RX 6600':7},
    'Res':{'1366x768':0,'1920x1080':1,'2560x1440':2,'3840x2160':3,'2560x1600':4},
    'OS':{'Windows':0,'macOS':1,'Linux':2,'Chrome OS':3},
    'ST':{'SSD':0,'HDD':1,'SSD+HDD':2},
}
CPU_TIER={'Intel Core i3':1,'Intel Core i5':2,'AMD Ryzen 5':2,'Intel Core i7':3,'AMD Ryzen 7':3,'Apple M1':3,'Apple M2':4,'AMD Ryzen 9':4,'Intel Core i9':4}
GPU_TIER={'Integrated':0,'Intel Iris Xe':1,'AMD Radeon RX 6600':2,'NVIDIA GTX 1650':2,'NVIDIA RTX 3060':3,'NVIDIA RTX 3070':4,'NVIDIA RTX 4060':4,'NVIDIA RTX 4070':5}
RES_PIX ={'1366x768':1366*768,'1920x1080':1920*1080,'2560x1440':2560*1440,'3840x2160':3840*2160,'2560x1600':2560*1600}

def make_vector(f):
    ram=int(f['ram']); storage=int(f['storage']); screen=float(f['screen'])
    res=f['resolution']; cpu=f['cpu']; gpu=f['gpu']; stype=f['storage_type']
    ppi=np.sqrt(RES_PIX.get(res,1920*1080))/screen
    return [[ENC['Brand'].get(f['brand'],0),ENC['Type'].get(f['type'],0),
             ENC['CPU'].get(cpu,1),ENC['GPU'].get(gpu,0),
             ram,storage,ENC['ST'].get(stype,0),ENC['Res'].get(res,1),
             screen,int(f['battery']),float(f['weight']),
             int(f.get('touchscreen',0)),int(f.get('ips',0)),
             ENC['OS'].get(f['os'],0),CPU_TIER.get(cpu,2),GPU_TIER.get(gpu,1),
             ppi,ram*np.log1p(storage),1 if stype=='SSD' else 0]]

# ── Routes ────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html',
        total=len(df), min_p=int(df['Price'].min()),
        max_p=int(df['Price'].max()), mean_p=int(df['Price'].mean()),
        best=BEST, best_r2=RESULTS[BEST]['R2'])

@app.route('/predict', methods=['POST'])
def predict():
    fv    = make_vector(request.form)
    price = int(round(BEST_MODEL.predict(fv)[0]/500)*500)
    price = max(10000,price)
    low   = int(round(price*0.92/500)*500)
    high  = int(round(price*1.10/500)*500)
    seg   = 'Budget' if price<40000 else 'Mid-range' if price<80000 else 'Premium' if price<150000 else 'Flagship'
    return jsonify({'price':price,'low':low,'high':high,'segment':seg,'model':BEST,'r2':RESULTS[BEST]['R2']})

@app.route('/dashboard')
def dashboard():
    models_list = [{'name':k,'r2':v['R2'],'mae':v['MAE'],'rmse':v['RMSE']} for k,v in RESULTS.items()]
    feat_list   = [{'feature':f,'importance':round(i*100,2)} for f,i in FEAT_IMP]
    scatter     = {'actual':RESULTS[BEST]['actual'],'predicted':RESULTS[BEST]['predicted']}
    return render_template('dashboard.html',
        models=json.dumps(models_list), features=json.dumps(feat_list),
        price_dist=json.dumps(PRICE_DIST), brand_avg=json.dumps(BRAND_AVG),
        scatter=json.dumps(scatter), best_name=BEST, best_r2=RESULTS[BEST]['R2'])

if __name__ == '__main__':
    print("\n" + "="*45)
    print("  ✅ Server starting...")
    print("  ➜  Open this link: http://127.0.0.1:5000")
    print("="*45 + "\n")
    app.run(debug=True)
