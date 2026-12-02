# =============================================================================
# Ramil Hasanov | 2026 — v4 (hoca revizyon listesi, 20 madde)
# Cross-Domain Hierarchical FL for Communication-Efficient IoT Streaming
# -----------------------------------------------------------------------------
# COLAB'DA ÇALIŞTIRMA SIRASI:  Hücre 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 11
#   Her hücre "HÜCRE N" başlığıyla başlar; ayrı Colab hücrelerine yapıştırın
#   ya da hepsini tek hücrede çalıştırın. Sonuçlar ayrıca Drive'a CSV olarak
#   kaydedilir (RESULTS_DIR). EN SONDA yazdırılan "ÖZET RAPOR"u kopyalayıp
#   gönderin.
#
# v3 → v4 değişiklikleri (hocanın listesindeki madde numaraları):
#   [1,7]  Domain adapter: her domain'in kendi giriş katmanı; adapter'lar fog'da,
#          ortak gövde cloud'da toplanır (önerilen yöntem: HFL-DA).
#          Ayrıca özellik seçimi artık ölçekten bağımsız (ANOVA-F, sadece train).
#   [2,3,18] Bant genişliği her bağlantı ve yön için GERÇEK aktarılan
#          parametre baytından sayılır (0.5 katsayısı YOK; cloud→fog dahil).
#   [4]    Gerçek client dropout: client o round'a hiç katılmaz (eğitim yok,
#          upload yok). Kayıt bazlı paket kaybı ayrı tutulur ve ayrı sayılır.
#   [5]    Adil karşılaştırma: her algoritmaya pencere başına aynı adım bütçesi;
#          öğrenme oranı her algoritma için doğrulama kümesinde ayrı seçilir.
#   [6]    Ablation yeniden tasarlandı: eşit akış hacmiyle tek-domain
#          federasyonları (in-domain + out-of-domain) ve leave-one-domain-out.
#   [8]    TOST eşdeğerlik testi (±1 puan), 10 seed, %95 GA.
#   [9,10] Gecikme: duvar saati yerine açık parametreli ağ modeli (bant
#          genişliği, yayılım gecikmesi, jitter, paylaşılan giriş kapasitesi,
#          kayıpta yeniden iletim). Değerlendirme süresi gecikmeye girmez.
#   [11,12] Majority baseline, balanced accuracy, macro-F1, MCC raporlanır.
#   [13]   Ek karşılaştırmalar: Centralized, Local-only, FedBN.
#   [14]   Pencere boyutu: W∈{5,10,20,30,50}, (a) pencere başına sabit epoch,
#          (b) round başına sabit adım sayısı.
#   [15]   Leakage kontrolü: etiketle ilişkili sütunlar açıkça atılır
#          (TON_IoT 'label', EdgeIIoT 'Attack_type' vb.); train/test arası
#          tekrar eden satırlar raporlanır ve testten çıkarılır.
#   [16]   Drift senaryosu: her domain'de bir saldırı tipi akışa ancak
#          ortadan sonra girer; o tipin recall'u round round izlenir.
#   [17]   Deterministik simülasyon (thread/sleep yok): aynı seed → aynı sonuç.
# =============================================================================


# ██████████████████████████████████████████████████████████████
# HÜCRE 1 — KÜTÜPHANELER, DRIVE, AYARLAR
# ██████████████████████████████████████████████████████████████
import os, glob, json, time, copy, random, warnings
from collections import OrderedDict, defaultdict
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import f_classif
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             matthews_corrcoef, precision_recall_fscore_support)
from scipy import stats

import torch
import torch.nn as nn

try:
    from google.colab import drive
    drive.mount('/content/drive')
    IN_COLAB = True
except Exception:
    IN_COLAB = False

# ── Yollar ───────────────────────────────────────────────────
BASE = '/content/drive/MyDrive' if IN_COLAB else os.environ.get('FL_DATA_BASE', './data')
PATHS = {
    'TON_IoT' : f'{BASE}/TON_IOT/ton-iot.csv',
    'N_BaIoT' : f'{BASE}/N-BaIoT/',
    'CIC_IoT' : f'{BASE}/CIC_IoT/ciciot.csv',
    'EdgeIIoT': f'{BASE}/EdgeIIoT/edgeiiot.csv',
}
# ── Dosya yoksa Drive içinde otomatik ara (klasör adı / büyük-küçük harf farkı) ──
def _find(name, path, is_dir):
    if os.path.exists(path):
        return path
    rules = {
        'TON_IoT' : lambda f: f.endswith('.csv') and 'ton' in f and 'iot' in f,
        'CIC_IoT' : lambda f: f.endswith('.csv') and 'ciciot' in f.replace('-', '').replace('_', ''),
        'EdgeIIoT': lambda f: f.endswith('.csv') and 'edge' in f and 'iiot' in f,
        'N_BaIoT' : lambda f: f.endswith('.csv') and 'benign' in f,
    }
    cands = []
    for root, dirs, files in os.walk(BASE):
        if root[len(BASE):].count(os.sep) > 4:
            dirs[:] = []; continue
        dirs[:] = [d for d in dirs if not d.startswith('.') and d != 'fl_v4_results']
        for f in files:
            if rules[name](f.lower()):
                if is_dir:
                    if len([x for x in files if x.lower().endswith('.csv')]) >= 5:
                        return root + '/'
                else:
                    fp = os.path.join(root, f)
                    cands.append((os.path.getsize(fp), fp))
    if cands:
        cands.sort(reverse=True)            # en büyük dosya = asıl veri seti
        print(f'  {name} adayları:', [(c[1], f'{c[0]/1e6:.1f} MB') for c in cands])
        return cands[0][1]
    raise FileNotFoundError(
        f"{name} bulunamadı. Beklenen yol: {path}\n"
        f"Drive'ın kök klasörü: {sorted(os.listdir(BASE)) if os.path.isdir(BASE) else 'YOK'}\n"
        "→ Doğru Google hesabının bağlı olduğundan emin olun ya da PATHS'i elle düzeltin.")

for _n in list(PATHS):
    PATHS[_n] = _find(_n, PATHS[_n], _n == 'N_BaIoT')
print('  Kullanılan veri yolları:', json.dumps(PATHS, ensure_ascii=False, indent=1))

RESULTS_DIR = f'{BASE}/fl_v4_results' if IN_COLAB else os.environ.get('FL_RESULTS', './fl_v4_results')
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Deney ayarları (hepsi makalede Tablo 3'e yazılacak) ──────
CFG = dict(
    DATA_SEED      = 42,       # veri örnekleme / bölme (sabit)
    MAX_SAMPLES    = 15000,    # veri seti başına üst sınır
    TEST_FRAC      = 0.20,     # held-out test
    VAL_FRAC       = 0.10,     # train içinden doğrulama (sadece lr seçimi)
    N_FEATURES     = 20,       # domain başına seçilen özellik
    N_EDGE         = 8,
    N_FOG          = 2,
    ROUNDS         = 30,
    RECORDS_PER_ROUND = 40,    # 20 kayıt/sn × 2 sn senkronizasyon aralığı
    WINDOW         = 30,       # W (ana ayar)
    LOCAL_EPOCHS   = 3,        # pencere başına adım (her algoritmada aynı)
    BATCH          = 32,
    PACKET_LOSS    = 0.05,     # kayıt bazlı kayıp (ayrı sayılır)
    CLIENT_DROPOUT = 0.10,     # round bazlı client kopması
    FEDPROX_MU     = 0.01,
    LR_GRID        = [0.001, 0.005, 0.01, 0.05],
    MU_GRID        = [0.001, 0.01, 0.1, 1.0],   # FedProx μ (doğrulamada seçilir)
    MAIN_SEEDS     = list(range(42, 52)),   # 10 seed
    ABL_SEEDS      = list(range(42, 47)),   # 5 seed
    TOST_MARGIN    = 0.01,     # ±1 puan
    HIDDEN         = 64,
)
# Hızlı deneme için (tam sonuç için False bırakın)
QUICK = os.environ.get('FL_QUICK', '0') == '1'
if QUICK:
    CFG.update(ROUNDS=6, MAIN_SEEDS=[42, 43], ABL_SEEDS=[42], LR_GRID=[0.005, 0.01], MAX_SAMPLES=3000)

# ── Ağ modeli (madde 9–10): açık, belgelenmiş parametreler ───
# Değerler varsayımdır ve makalede tablo olarak verilmelidir.
NET = dict(
    edge_fog   = dict(bw_mbps=20.0, delay_ms=5.0,  jitter_ms=1.0),   # kısa menzilli
    fog_cloud  = dict(bw_mbps=50.0, delay_ms=40.0, jitter_ms=5.0),
    edge_cloud = dict(bw_mbps=10.0, delay_ms=50.0, jitter_ms=5.0),
    cloud_ingress_mbps = 50.0,     # cloud'a eşzamanlı uploadların paylaştığı kapasite
    fog_ingress_mbps   = 100.0,
    transfer_loss      = 0.02,     # model aktarımı başına kayıp → yeniden iletim
    bytes_per_param    = 4,
)

DEVICE = torch.device('cpu')   # deterministiklik için CPU
torch.use_deterministic_algorithms(True, warn_only=True)
torch.set_num_threads(1)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

print('✅ Hücre 1 | QUICK =', QUICK, '| sonuç klasörü:', RESULTS_DIR)


# ██████████████████████████████████████████████████████████████
# HÜCRE 2 — VERİ YÜKLEME (LEAKAGE KONTROLLÜ)  [madde 15]
# ██████████████████████████████████████████████████████████████
NORMAL_KW = ['normal', 'benign', 'legitimate']

def to_binary(series):
    s = series.astype(str).str.lower().str.strip()
    is_normal = (s == '0')
    for kw in NORMAL_KW:
        is_normal |= s.str.contains(kw, regex=False, na=False)
    return (~is_normal).astype(np.int64).values

# Etiketle doğrudan ilişkili ya da tanımlayıcı sütunlar → her zaman atılır
LEAK_COLS = {
    'TON_IoT' : ['label', 'type', 'ts', 'src_ip', 'dst_ip'],
    'N_BaIoT' : [],
    'CIC_IoT' : ['label', 'Label', 'timestamp', 'Timestamp', 'Flow ID', 'Src IP', 'Dst IP',
                 'flow_id', 'src_ip', 'dst_ip'],
    'EdgeIIoT': ['Attack_label', 'Attack_type', 'frame.time', 'ip.src_host', 'ip.dst_host',
                 'arp.src.proto_ipv4', 'arp.dst.proto_ipv4', 'http.file_data',
                 'http.request.full_uri', 'icmp.transmit_timestamp', 'dns.qry.name'],
}

def load_raw(name):
    p = PATHS[name]
    if name == 'N_BaIoT':
        files = sorted(glob.glob(os.path.join(p, '*.csv')))[:12]
        dfs = []
        for f in files:
            fn = os.path.basename(f).lower()
            d = pd.read_csv(f, nrows=1500).replace([np.inf, -np.inf], np.nan).fillna(0)
            d['__type'] = 'benign' if 'benign' in fn else ('mirai' if 'mirai' in fn else 'gafgyt')
            dfs.append(d)
        df = pd.concat(dfs, ignore_index=True).sample(frac=1, random_state=CFG['DATA_SEED'])
        return df.reset_index(drop=True), '__type', '__type'
    df = pd.read_csv(p, low_memory=False)
    if name == 'TON_IoT':
        tc = 'type' if 'type' in df.columns else 'label'
        return df, tc, tc
    if name == 'CIC_IoT':
        tc = next(c for c in ['label', 'Label', 'attack', 'class'] if c in df.columns)
        return df, tc, tc
    if name == 'EdgeIIoT':
        tc = 'Attack_label' if 'Attack_label' in df.columns else 'label'
        typ = 'Attack_type' if 'Attack_type' in df.columns else tc
        return df, tc, typ

def stratified_cap(y, n, rng):
    idx = np.arange(len(y))
    if len(idx) <= n:
        return idx
    out = []
    for c in np.unique(y):
        ci = idx[y == c]
        k = max(1, int(round(n * len(ci) / len(y))))
        out.extend(rng.choice(ci, min(k, len(ci)), replace=False))
    out = np.array(out); rng.shuffle(out)
    return out

LEAKAGE_REPORT = {}
DATA = {}   # name → dict(Xtr, ytr, ttr(type), Xval, yval, Xte, yte, tte, features)

def process(name):
    rng = np.random.RandomState(CFG['DATA_SEED'])
    df, target, typecol = load_raw(name)
    if len(df) < 1000:
        raise ValueError(f"{name}: dosyada yalnızca {len(df)} satır var ({PATHS[name]}). "
                         "Bu asıl veri seti değil; PATHS['%s'] yolunu doğru dosyaya ayarlayın." % name)
    y = to_binary(df[target])
    types = df[typecol].astype(str).str.strip().values
    drop = [c for c in LEAK_COLS[name] + [target, typecol] if c in df.columns]
    X = df.drop(columns=list(dict.fromkeys(drop)))
    X = X.dropna(axis=1, thresh=int(len(X) * 0.5))
    sub = stratified_cap(y, CFG['MAX_SAMPLES'], rng)
    X, y, types = X.iloc[sub].reset_index(drop=True), y[sub], types[sub]

    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=CFG['TEST_FRAC'], random_state=CFG['DATA_SEED'], stratify=y)
    tr, va = train_test_split(tr, test_size=CFG['VAL_FRAC'], random_state=CFG['DATA_SEED'], stratify=y[tr])

    cat = list(X.select_dtypes(include='object').columns)
    Xtr, Xva, Xte = X.iloc[tr].copy(), X.iloc[va].copy(), X.iloc[te].copy()
    for c in cat:                                    # train-only encoding
        le = LabelEncoder().fit(Xtr[c].astype(str)); known = set(le.classes_); unk = len(le.classes_)
        m = {k: i for i, k in enumerate(le.classes_)}
        for D in (Xtr, Xva, Xte):
            D[c] = D[c].astype(str).map(lambda v: m.get(v, unk))
    to_np = lambda D: D.replace([np.inf, -np.inf], np.nan).fillna(0).values.astype(np.float64)
    Atr, Ava, Ate = to_np(Xtr), to_np(Xva), to_np(Xte)

    # ── Leakage kontrolü: train ile birebir aynı test satırları ──
    tr_rows = set(map(lambda r: r.tobytes(), Atr))
    dup_te = np.array([r.tobytes() in tr_rows for r in Ate])
    LEAKAGE_REPORT[name] = dict(test_rows=int(len(Ate)), duplicates_of_train=int(dup_te.sum()),
                                dropped_leak_columns=list(dict.fromkeys(drop)))
    keep = ~dup_te
    Ate, yte, tte = Ate[keep], y[te][keep], types[te][keep]

    # ── Özellik seçimi: ANOVA-F (sadece train, ölçekten bağımsız) ──
    sc0 = StandardScaler().fit(Atr)
    F, _ = f_classif(sc0.transform(Atr), y[tr])
    F = np.nan_to_num(F, nan=0.0)
    k = min(CFG['N_FEATURES'], Atr.shape[1])
    sel = np.sort(np.argsort(F)[::-1][:k])
    sc = StandardScaler().fit(Atr[:, sel])
    f32 = lambda A: np.clip(sc.transform(A[:, sel]), -10, 10).astype(np.float32)
    pad = lambda A: np.hstack([A, np.zeros((len(A), CFG['N_FEATURES'] - A.shape[1]), np.float32)]) if A.shape[1] < CFG['N_FEATURES'] else A
    DATA[name] = dict(Xtr=pad(f32(Atr)), ytr=y[tr], ttr=types[tr],
                      Xval=pad(f32(Ava)), yval=y[va],
                      Xte=pad(f32(Ate)), yte=yte, tte=tte,
                      features=[list(X.columns)[i] for i in sel])
    print(f"  {name:<9} train {len(tr):>6} | val {len(va):>5} | test {len(yte):>5} "
          f"(çıkarılan tekrar: {int(dup_te.sum())}) | attack oranı test %{yte.mean()*100:.1f}")

print('=' * 70); print('  VERİ YÜKLENİYOR (v4, leakage kontrollü)'); print('=' * 70)
for n in PATHS:
    process(n)
DOMAINS = list(DATA.keys())

# Global test: tüm domain'lerin test kümeleri (domain etiketi korunur)
XTE = np.vstack([DATA[d]['Xte'] for d in DOMAINS]); YTE = np.hstack([DATA[d]['yte'] for d in DOMAINS])
DTE = np.hstack([[d] * len(DATA[d]['yte']) for d in DOMAINS])

print('\n  LEAKAGE RAPORU:', json.dumps(LEAKAGE_REPORT, ensure_ascii=False))
print('  SEÇİLEN ÖZELLİKLER:')
for d in DOMAINS:
    print(f"   {d}: {DATA[d]['features']}")
print('✅ Hücre 2')


# ██████████████████████████████████████████████████████████████
# HÜCRE 3 — CLIENT ATAMASI ve AKIŞLAR  [madde 6, 16]
# ██████████████████████████████████████████████████████████████
def make_clients(domains, n_edge=CFG['N_EDGE'], drift=False, seed=0):
    """Her domain'in train verisi, o domain'e düşen client'lar arasında AYRIK
    bölünür. Tek domain verilirse 8 client'ın hepsi o domain'den, ayrık parçalarla.
    drift=True: her domain'de bir saldırı tipi akışın ikinci yarısına ertelenir."""
    rng = np.random.RandomState(1000 + seed)
    per = n_edge // len(domains)
    clients, drift_types = [], {}
    for d in domains:
        X, y, t = DATA[d]['Xtr'], DATA[d]['ytr'], DATA[d]['ttr']
        order = rng.permutation(len(y))
        parts = np.array_split(order, per)
        held = None
        if drift:
            att = pd.Series(t[y == 1]).value_counts()
            att = att[att >= 30]
            held = att.index[len(att) // 2] if len(att) else None
            drift_types[d] = held
        for p in parts:
            if drift and held is not None:
                late = p[t[p] == held]; early = p[t[p] != held]
                half = CFG['ROUNDS'] * CFG['RECORDS_PER_ROUND'] // 2
                early_part, rest = early[:half], early[half:]
                p = np.concatenate([early_part, rng.permutation(np.concatenate([late, rest]))])
            clients.append(dict(domain=d, X=X[p], y=y[p]))
    return clients, drift_types

def fog_groups(n_clients, n_fog=CFG['N_FOG']):
    return [list(a) for a in np.array_split(np.arange(n_clients), n_fog)]

print('✅ Hücre 3')


# ██████████████████████████████████████████████████████████████
# HÜCRE 4 — MODEL: PAYLAŞILAN GÖVDE + DOMAIN ADAPTER  [madde 1, 7]
# ██████████████████████████████████████████████████████████████
class Net(nn.Module):
    """adapters: domain başına giriş katmanı (use_adapters=False → tek ortak
    giriş katmanı, v3 modeliyle aynı mimari, 3,682 parametre)."""
    def __init__(self, domains, use_adapters, d_in=CFG['N_FEATURES'], h=CFG['HIDDEN']):
        super().__init__()
        keys = list(domains) if use_adapters else ['shared']
        self.use_adapters = use_adapters
        self.adapters = nn.ModuleDict({k: nn.Sequential(nn.Linear(d_in, h), nn.LayerNorm(h),
                                                        nn.ReLU(), nn.Dropout(0.3)) for k in keys})
        self.body = nn.Sequential(nn.Linear(h, h // 2), nn.LayerNorm(h // 2), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(h // 2, 2))
    def forward(self, x, domain):
        return self.body(self.adapters[domain if self.use_adapters else 'shared'](x))

def norm_keys(model):
    ks = []
    for n, m in model.named_modules():
        if isinstance(m, nn.LayerNorm):
            ks += [f'{n}.weight', f'{n}.bias']
    return set(ks)

def keyset(model, part, domain=None):
    """part: 'all' | 'body' | 'adapter' (domain'in adapter'ı) | 'shared_adapter'"""
    sd = model.state_dict()
    if part == 'all':
        return [k for k in sd]
    if part == 'body':
        return [k for k in sd if k.startswith('body.')]
    if part == 'adapter':
        return [k for k in sd if k.startswith(f'adapters.{domain}.')]
    raise ValueError(part)

def nbytes(keys, sd):
    return int(sum(sd[k].numel() for k in keys) * NET['bytes_per_param'])

def avg_states(states, weights, keys):
    tot = float(sum(weights))
    return {k: sum(w / tot * s[k] for s, w in zip(states, weights)) for k in keys}

print('✅ Hücre 4 | v3 eşdeğer model parametresi:',
      sum(p.numel() for p in Net(['a'], False).parameters()))


# ██████████████████████████████████████████████████████████████
# HÜCRE 5 — AĞ MODELİ, METRİKLER  [madde 9, 10, 11, 12]
# ██████████████████████████████████████████████████████████████
def link_time(rng, link, size_bytes, n_concurrent=1, ingress_mbps=None):
    L = NET[link]
    bw = L['bw_mbps']
    if ingress_mbps is not None and n_concurrent > 0:
        bw = min(bw, ingress_mbps / n_concurrent)
    t = (L['delay_ms'] + abs(rng.normal(0, L['jitter_ms']))) / 1000.0 + size_bytes * 8 / (bw * 1e6)
    attempts = 1
    while rng.rand() < NET['transfer_loss']:
        attempts += 1
    return t * attempts

def metrics(y, p):
    return dict(acc=accuracy_score(y, p), bacc=balanced_accuracy_score(y, p),
                f1_macro=f1_score(y, p, average='macro', zero_division=0),
                f1_weighted=f1_score(y, p, average='weighted', zero_division=0),
                mcc=matthews_corrcoef(y, p) if len(np.unique(p)) > 1 else 0.0)

@torch.no_grad()
def predict(model, X, D):
    model.eval()
    out = np.empty(len(X), dtype=np.int64)
    for d in np.unique(D):
        m = D == d
        out[m] = model(torch.from_numpy(X[m]), d).argmax(1).numpy()
    return out

MAJORITY = {d: float(max(DATA[d]['yte'].mean(), 1 - DATA[d]['yte'].mean())) for d in DOMAINS}
MAJORITY['GLOBAL'] = float(max(YTE.mean(), 1 - YTE.mean()))
print('  Majority baseline (accuracy):', {k: round(v, 4) for k, v in MAJORITY.items()})
print('✅ Hücre 5')


# ██████████████████████████████████████████████████████████████
# HÜCRE 6 — DETERMİNİSTİK FL SİMÜLASYONU  [madde 2,3,4,5,9,17]
# ██████████████████████████████████████████████████████████████
ALGOS = {
    # name : (aggregation, use_adapters, optimizer, prox)
    'FedAvg'   : ('fedavg', False, 'sgd',  False),
    'FedProx'  : ('fedavg', False, 'sgd',  True),
    'Streaming': ('fedavg', False, 'adam', False),
    'FedBN'    : ('fedbn',  False, 'sgd',  False),
    'HFL-DA'   : ('da',     True,  'sgd',  False),   # önerilen
}

def class_weights(y, on=True):
    c = np.bincount(y, minlength=2)
    if not on or c.min() == 0:
        return torch.ones(2)
    return torch.tensor([len(y) / (2.0 * c[0]), len(y) / (2.0 * c[1])], dtype=torch.float32)

def local_update(model, opt, X, y, domain, steps_per_window, prox_ref, cw_on, window):
    """Pencere tamamlanınca: aynı adım bütçesi (steps_per_window) her algoritmada."""
    model.train()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    lossf = nn.CrossEntropyLoss(weight=class_weights(y, cw_on))
    bs = min(CFG['BATCH'], len(y))
    for _ in range(steps_per_window):
        idx = torch.randperm(len(y))[:bs]
        opt.zero_grad()
        loss = lossf(model(Xt[idx], domain), yt[idx])
        if prox_ref is not None:
            loss = loss + CFG['FEDPROX_MU'] / 2 * sum(((p - prox_ref[n]) ** 2).sum()
                                                       for n, p in model.named_parameters() if n in prox_ref)
        loss.backward(); opt.step()

def run_fl(algo, arch, clients, seed, lr, rounds=None, window=None, steps_mode='per_window',
           fixed_steps=12, cw_on=True, dropout=None, track_type=None, eval_domains=None):
    """arch: 'hier' | 'flat'. Döndürür: son round metrikleri, bant genişliği, gecikme."""
    set_seed(seed)
    rng = np.random.RandomState(seed)
    agg, use_ad, optname, prox = ALGOS[algo]
    rounds = rounds or CFG['ROUNDS']; W = window or CFG['WINDOW']
    p_drop = CFG['CLIENT_DROPOUT'] if dropout is None else dropout
    doms = sorted(set(c['domain'] for c in clients))
    glob_model = Net(doms, use_ad)
    n = len(clients)
    models = [copy.deepcopy(glob_model) for _ in range(n)]
    mk_opt = (lambda m: torch.optim.Adam(m.parameters(), lr=lr)) if optname == 'adam' else \
             (lambda m: torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9))
    opts = [mk_opt(m) for m in models]
    fogs = fog_groups(n)
    fog_of = {c: f for f, g in enumerate(fogs) for c in g}
    nk = norm_keys(glob_model)
    sd0 = glob_model.state_dict()
    # Hangi parametreler hangi seviyede paylaşılır
    if agg == 'fedavg':
        cloud_keys = keyset(glob_model, 'all')
    elif agg == 'fedbn':
        cloud_keys = [k for k in keyset(glob_model, 'all') if k not in nk]
    else:  # da
        cloud_keys = keyset(glob_model, 'body')
    ptr = [0] * n; buf = [[] for _ in range(n)]
    bytes_up = defaultdict(int); bytes_down = defaultdict(int)
    lat_hist, lost_records, drop_events, curve, type_curve = [], 0, 0, [], []

    for r in range(1, rounds + 1):
        online, weights = [], {}
        for c in range(n):
            # yeni kayıtlar (kayıt bazlı paket kaybı ayrı sayılır)
            cl = clients[c]; k = CFG['RECORDS_PER_ROUND']
            idx = np.arange(ptr[c], ptr[c] + k) % len(cl['y']); ptr[c] += k
            keep = rng.rand(k) >= CFG['PACKET_LOSS']; lost_records += int((~keep).sum())
            buf[c].extend(idx[keep].tolist())
            if rng.rand() < p_drop:            # client bu round'da tamamen çevrimdışı
                drop_events += 1; continue
            used = 0
            ref = {kk: v.detach().clone() for kk, v in models[c].named_parameters()} if prox else None
            if steps_mode == 'per_window':
                while len(buf[c]) >= W:
                    win = buf[c][:W]; buf[c] = buf[c][W:]
                    local_update(models[c], opts[c], cl['X'][win], cl['y'][win], cl['domain'],
                                 CFG['LOCAL_EPOCHS'], ref, cw_on, W); used += len(win)
            else:  # fixed_steps: round başına sabit adım, batch = W
                if len(buf[c]) >= W:
                    data = np.array(buf[c]); buf[c] = []
                    for _ in range(fixed_steps):
                        b = rng.choice(data, W, replace=len(data) < W)
                        local_update(models[c], opts[c], cl['X'][b], cl['y'][b], cl['domain'],
                                     1, ref, cw_on, W)
                    used += len(data)
            if used > 0:
                online.append(c); weights[c] = used      # n_k = bu round'da eğitilen örnek

        # ── Toplama + gerçek bayt sayımı + ağ gecikmesi ──
        t_round = 0.0
        if online:
            sd_c = {c: models[c].state_dict() for c in online}
            if arch == 'flat':
                ups = [link_time(rng, 'edge_cloud', nbytes(cloud_keys + (keyset(glob_model, 'adapter', clients[c]['domain']) if agg == 'da' else []), sd0),
                                 len(online), NET['cloud_ingress_mbps']) for c in online]
                for c in online:
                    b = nbytes(cloud_keys + (keyset(glob_model, 'adapter', clients[c]['domain']) if agg == 'da' else []), sd0)
                    bytes_up['edge_cloud'] += b
                new = avg_states([sd_c[c] for c in online], [weights[c] for c in online], cloud_keys)
                ad_new = {}
                if agg == 'da':
                    for d in doms:
                        cs = [c for c in online if clients[c]['domain'] == d]
                        if cs:
                            ks = keyset(glob_model, 'adapter', d)
                            ad_new.update(avg_states([sd_c[c] for c in cs], [weights[c] for c in cs], ks))
                downs = []
                for c in range(n):
                    upd = dict(new)
                    if agg == 'da':
                        ks = keyset(glob_model, 'adapter', clients[c]['domain'])
                        upd.update({k: v for k, v in ad_new.items() if k in ks})
                    b = nbytes(list(upd.keys()), sd0); bytes_down['edge_cloud'] += b
                    downs.append(link_time(rng, 'edge_cloud', b))
                    models[c].load_state_dict({**models[c].state_dict(), **upd})
                t_round = max(ups) + max(downs)
            else:  # hier
                fog_states, fog_w, t_up_fog = {}, {}, []
                for f, g in enumerate(fogs):
                    on = [c for c in g if c in online]
                    if not on:
                        continue
                    tf = []
                    for c in on:
                        b = nbytes(cloud_keys + (keyset(glob_model, 'adapter', clients[c]['domain']) if agg == 'da' else []), sd0)
                        bytes_up['edge_fog'] += b
                        tf.append(link_time(rng, 'edge_fog', b, len(on), NET['fog_ingress_mbps']))
                    fog_states[f] = avg_states([sd_c[c] for c in on], [weights[c] for c in on], cloud_keys)
                    if agg == 'da':   # adapter'lar fog'da, domain başına
                        for d in doms:
                            cs = [c for c in on if clients[c]['domain'] == d]
                            if cs:
                                ks = keyset(glob_model, 'adapter', d)
                                fog_states[f].update(avg_states([sd_c[c] for c in cs], [weights[c] for c in cs], ks))
                    fog_w[f] = sum(weights[c] for c in on)
                    t_up_fog.append(max(tf))
                fl = list(fog_states)
                t_fc = []
                for f in fl:
                    b = nbytes(cloud_keys, sd0); bytes_up['fog_cloud'] += b
                    t_fc.append(link_time(rng, 'fog_cloud', b, len(fl), NET['cloud_ingress_mbps']))
                new = avg_states([fog_states[f] for f in fl], [fog_w[f] for f in fl], cloud_keys)
                t_cf, t_fe = [], []
                for f, g in enumerate(fogs):
                    b = nbytes(cloud_keys, sd0); bytes_down['cloud_fog'] += b
                    t_cf.append(link_time(rng, 'fog_cloud', b))
                    for c in g:
                        upd = dict(new)
                        if agg == 'da' and f in fog_states:
                            ks = keyset(glob_model, 'adapter', clients[c]['domain'])
                            upd.update({k: v for k, v in fog_states[f].items() if k in ks})
                        b2 = nbytes(list(upd.keys()), sd0); bytes_down['fog_edge'] += b2
                        t_fe.append(link_time(rng, 'edge_fog', b2))
                        models[c].load_state_dict({**models[c].state_dict(), **upd})
                t_round = max(t_up_fog) + max(t_fc) + max(t_cf) + max(t_fe)
        lat_hist.append(t_round * 1000)

        # ── Değerlendirme (gecikmeye dahil değil) ──
        ev = assemble_eval_model(glob_model, models, clients, agg, doms, cloud_keys)
        mask = np.isin(DTE, eval_domains) if eval_domains is not None else np.ones(len(YTE), bool)
        pred = predict_global(ev, models, clients, agg, XTE[mask], DTE[mask], doms)
        curve.append(metrics(YTE[mask], pred)['acc'])
        if track_type is not None:
            rec = []
            for d, tt in track_type.items():
                if tt is None:
                    continue
                m = (DTE == d)
                tmask = DATA[d]['tte'] == tt
                if tmask.sum():
                    p = predict_global(ev, models, clients, agg, DATA[d]['Xte'][tmask],
                                       np.array([d] * int(tmask.sum())), doms)
                    rec.append(p.mean())
            type_curve.append(float(np.mean(rec)) if rec else np.nan)

    mask = np.isin(DTE, eval_domains) if eval_domains is not None else np.ones(len(YTE), bool)
    pred = predict_global(ev, models, clients, agg, XTE[mask], DTE[mask], doms)
    res = metrics(YTE[mask], pred)
    for d in DOMAINS:
        m = DTE[mask] == d
        if m.sum() and (eval_domains is None or d in eval_domains):
            res[f'acc_{d}'] = accuracy_score(YTE[mask][m], pred[m])
            res[f'f1m_{d}'] = f1_score(YTE[mask][m], pred[m], average='macro', zero_division=0)
    pr, rc, f1, _ = precision_recall_fscore_support(YTE[mask], pred, labels=[0, 1], zero_division=0)
    res.update(prec_normal=pr[0], rec_normal=rc[0], f1_normal=f1[0], prec_attack=pr[1], rec_attack=rc[1], f1_attack=f1[1])
    tot = lambda dct: sum(dct.values()) / 2 ** 20
    res.update(
        bw_total_MiB=tot(bytes_up) + tot(bytes_down),
        bw_cloud_MiB=(bytes_up['fog_cloud'] + bytes_down['cloud_fog'] + bytes_up['edge_cloud'] + bytes_down['edge_cloud']) / 2 ** 20,
        bw_edgefog_MiB=(bytes_up['edge_fog'] + bytes_down['fog_edge']) / 2 ** 20,
        lat_ms_mean=float(np.mean(lat_hist)), lat_ms_median=float(np.median(lat_hist)),
        client_dropout_events=drop_events, lost_records=lost_records,
        curve=curve, type_curve=type_curve)
    return res

def assemble_eval_model(glob_model, models, clients, agg, doms, cloud_keys):
    """Global değerlendirme modeli: ortak kısım client'lar arasında aynı (son dağıtım);
    adapter (DA) ve norm (FedBN) parametreleri domain'in client'larından alınır."""
    return models

def predict_global(_, models, clients, agg, X, D, doms):
    """Her test örneği kendi domain'inin (ilk) client modeliyle tahmin edilir.
    FedAvg/FedProx/Streaming'de dağıtımdan sonra bütün client modelleri aynıdır;
    FedBN ve HFL-DA'da domain'e özgü kısım o domain'in client'ındadır.
    Görülmemiş domain (LODO): paylaşılan model (client 0) kullanılır."""
    out = np.empty(len(X), dtype=np.int64)
    first = {}
    for i, c in enumerate(clients):
        first.setdefault(c['domain'], i)
    for d in np.unique(D):
        m = D == d
        mdl = models[first[d]] if d in first else models[0]
        if mdl.use_adapters:
            if d not in mdl.adapters:
                raise ValueError(f'{d} için adapter yok')
            key = d
        else:
            key = 'shared'
        mdl.eval()
        with torch.no_grad():
            out[m] = mdl(torch.from_numpy(X[m]), key).argmax(1).numpy()
    return out

def run_local_only(clients, seed, lr):
    """Her client sadece kendi akışıyla (iletişim yok)."""
    set_seed(seed); rng = np.random.RandomState(seed)
    doms = sorted(set(c['domain'] for c in clients))
    models = [Net(doms, False) for _ in clients]
    opts = [torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9) for m in models]
    ptr = [0] * len(clients); buf = [[] for _ in clients]
    for r in range(CFG['ROUNDS']):
        for c, cl in enumerate(clients):
            k = CFG['RECORDS_PER_ROUND']; idx = np.arange(ptr[c], ptr[c] + k) % len(cl['y']); ptr[c] += k
            buf[c].extend(idx[rng.rand(k) >= CFG['PACKET_LOSS']].tolist())
            while len(buf[c]) >= CFG['WINDOW']:
                w = buf[c][:CFG['WINDOW']]; buf[c] = buf[c][CFG['WINDOW']:]
                local_update(models[c], opts[c], cl['X'][w], cl['y'][w], cl['domain'], CFG['LOCAL_EPOCHS'], None, True, CFG['WINDOW'])
    # in-domain: her domain'in test verisi o domain'in ilk client'ıyla; global: client 0 hepsine
    pin = predict_global(None, models, clients, 'local', XTE, DTE, doms)
    res = metrics(YTE, pin)
    p0 = np.empty(len(XTE), dtype=np.int64)
    with torch.no_grad():
        models[0].eval(); p0[:] = models[0](torch.from_numpy(XTE), 'shared').argmax(1).numpy()
    res['acc_single_client_on_global'] = accuracy_score(YTE, p0)
    res.update(bw_total_MiB=0.0, bw_cloud_MiB=0.0, bw_edgefog_MiB=0.0, lat_ms_mean=0.0)
    for d in DOMAINS:
        m = DTE == d; res[f'acc_{d}'] = accuracy_score(YTE[m], pin[m])
        res[f'f1m_{d}'] = f1_score(YTE[m], pin[m], average='macro', zero_division=0)
    return res

def run_centralized(seed, lr, use_adapters):
    """Bütün client akışları tek yerde; aynı toplam adım bütçesi."""
    set_seed(seed); rng = np.random.RandomState(seed)
    clients, _ = make_clients(DOMAINS, seed=seed)
    doms = sorted(DOMAINS)
    model = Net(doms, use_adapters)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    ptr = [0] * len(clients); buf = [[] for _ in clients]
    for r in range(CFG['ROUNDS']):
        for c, cl in enumerate(clients):
            k = CFG['RECORDS_PER_ROUND']; idx = np.arange(ptr[c], ptr[c] + k) % len(cl['y']); ptr[c] += k
            buf[c].extend(idx[rng.rand(k) >= CFG['PACKET_LOSS']].tolist())
            while len(buf[c]) >= CFG['WINDOW']:
                w = buf[c][:CFG['WINDOW']]; buf[c] = buf[c][CFG['WINDOW']:]
                local_update(model, opt, cl['X'][w], cl['y'][w], cl['domain'], CFG['LOCAL_EPOCHS'], None, True, CFG['WINDOW'])
    if use_adapters:
        pred = np.empty(len(XTE), dtype=np.int64)
        with torch.no_grad():
            model.eval()
            for d in doms:
                m = DTE == d; pred[m] = model(torch.from_numpy(XTE[m]), d).argmax(1).numpy()
    else:
        with torch.no_grad():
            model.eval(); pred = model(torch.from_numpy(XTE), 'shared').argmax(1).numpy()
    res = metrics(YTE, pred)
    for d in DOMAINS:
        m = DTE == d; res[f'acc_{d}'] = accuracy_score(YTE[m], pred[m])
        res[f'f1m_{d}'] = f1_score(YTE[m], pred[m], average='macro', zero_division=0)
    res.update(bw_total_MiB=np.nan, bw_cloud_MiB=np.nan, bw_edgefog_MiB=np.nan, lat_ms_mean=np.nan)
    return res

print('✅ Hücre 6')


# ██████████████████████████████████████████████████████████████
# HÜCRE 7 — ÖĞRENME ORANI SEÇİMİ (doğrulama kümesi)  [madde 5]
# ██████████████████████████████████████████████████████████████
XVA = np.vstack([DATA[d]['Xval'] for d in DOMAINS]); YVA = np.hstack([DATA[d]['yval'] for d in DOMAINS])
DVA = np.hstack([[d] * len(DATA[d]['yval']) for d in DOMAINS])

def val_score(algo, lr, seed=CFG['DATA_SEED']):
    global XTE, YTE, DTE
    bak = (XTE, YTE, DTE); XTE, YTE, DTE = XVA, YVA, DVA     # geçici: doğrulamada değerlendir
    try:
        cl, _ = make_clients(DOMAINS, seed=seed)
        r = run_fl(algo, 'hier', cl, seed, lr)
    finally:
        XTE, YTE, DTE = bak
    return r['f1_macro']

BEST_LR = {}
print('=' * 70); print('  ÖĞRENME ORANI SEÇİMİ (doğrulama macro-F1, test kümesi kullanılmaz)'); print('=' * 70)
for a in ALGOS:
    scores = {lr: val_score(a, lr) for lr in CFG['LR_GRID']}
    BEST_LR[a] = max(scores, key=scores.get)
    print(f"  {a:<10} " + ' | '.join(f'lr={k}: {v:.4f}' for k, v in scores.items()) + f'  → seçilen {BEST_LR[a]}')
mu_scores = {}
for mu in CFG['MU_GRID']:
    CFG['FEDPROX_MU'] = mu; mu_scores[mu] = val_score('FedProx', BEST_LR['FedProx'])
CFG['FEDPROX_MU'] = max(mu_scores, key=mu_scores.get)
print('  FedProx μ  ' + ' | '.join(f'μ={k}: {v:.4f}' for k, v in mu_scores.items()) + f"  → seçilen {CFG['FEDPROX_MU']}")
BEST_LR['Local'] = BEST_LR['FedAvg']; BEST_LR['Central'] = BEST_LR['FedAvg']
print('✅ Hücre 7')


# ██████████████████████████████████████████████████████████████
# HÜCRE 8 — ANA DENEYLER (10 seed)  [madde 3, 8, 11, 12, 13]
# ██████████████████████████████████████████████████████████████
SCEN = [('FedAvg', 'flat'), ('FedAvg', 'hier'), ('FedProx', 'hier'), ('Streaming', 'hier'),
        ('FedBN', 'hier'), ('HFL-DA', 'flat'), ('HFL-DA', 'hier')]
ROWS = []
print('=' * 70); print(f"  ANA DENEYLER ({len(CFG['MAIN_SEEDS'])} seed)"); print('=' * 70)
for s in CFG['MAIN_SEEDS']:
    cl, _ = make_clients(DOMAINS, seed=s)
    for a, arch in SCEN:
        r = run_fl(a, arch, cl, s, BEST_LR[a])
        ROWS.append(dict(scenario=f'{a}_{arch}', seed=s, **{k: v for k, v in r.items() if k not in ('curve', 'type_curve')}))
    ROWS.append(dict(scenario='LocalOnly', seed=s, **run_local_only(cl, s, BEST_LR['Local'])))
    ROWS.append(dict(scenario='Centralized_shared', seed=s, **run_centralized(s, BEST_LR['Central'], False)))
    ROWS.append(dict(scenario='Centralized_adapters', seed=s, **run_centralized(s, BEST_LR['Central'], True)))
    print(f'  seed {s} tamam')
MAIN = pd.DataFrame(ROWS); MAIN.to_csv(f'{RESULTS_DIR}/main_results.csv', index=False)
print('✅ Hücre 8')


# ██████████████████████████████████████████████████████████████
# HÜCRE 9 — İSTATİSTİK: GA, TOST, ANOVA  [madde 8]
# ██████████████████████████████████████████████████████████████
def paired(a, b):
    d = np.asarray(a) - np.asarray(b); n = len(d); sd = d.std(ddof=1) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else np.nan; tc = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
    p = stats.ttest_rel(a, b).pvalue if n > 1 and sd > 0 else 1.0
    m = CFG['TOST_MARGIN']
    if n > 1 and sd > 0:
        p_lo = 1 - stats.t.cdf((d.mean() + m) / se, n - 1); p_hi = stats.t.cdf((d.mean() - m) / se, n - 1)
        p_tost = max(p_lo, p_hi)
    else:
        p_tost = 0.0 if abs(d.mean()) < m else 1.0
    return d.mean(), d.mean() - tc * se, d.mean() + tc * se, p, p_tost

STAT_LINES = []
pairs = [('FedAvg_hier', 'FedAvg_flat'), ('HFL-DA_hier', 'HFL-DA_flat'), ('HFL-DA_hier', 'FedAvg_hier'),
         ('HFL-DA_hier', 'FedBN_hier'), ('FedProx_hier', 'FedAvg_hier'), ('Streaming_hier', 'FedAvg_hier')]
alpha_b = 0.05 / len(pairs)
for metric in ['acc', 'f1_macro']:
    for a, b in pairs:
        A = MAIN[MAIN.scenario == a].sort_values('seed')[metric].values
        B = MAIN[MAIN.scenario == b].sort_values('seed')[metric].values
        md, lo, hi, p, pt = paired(A, B)
        STAT_LINES.append(f"{metric:<8} {a} − {b}: Δ={md*100:+.2f} puan [%95 GA {lo*100:+.2f}, {hi*100:+.2f}] "
                          f"p={p:.4f} ({'anlamlı' if p < alpha_b else 'anlamlı değil'} @α={alpha_b:.4f}) | "
                          f"TOST(±{CFG['TOST_MARGIN']*100:.0f} puan) p={pt:.4f} → {'EŞDEĞER' if pt < 0.05 else 'eşdeğerlik gösterilemedi'}")
fed = [s for s, _ in [(f'{a}_{b}', 0) for a, b in SCEN]]
groups = [MAIN[MAIN.scenario == s]['f1_macro'].values for s in fed]
F_, p_anova = stats.f_oneway(*groups) if len(CFG['MAIN_SEEDS']) > 1 else (np.nan, np.nan)
STAT_LINES.append(f"ANOVA (macro-F1, {len(fed)} FL senaryosu): F={F_:.3f}, p={p_anova:.4f}")
print('\n'.join(STAT_LINES)); print('✅ Hücre 9')


# ██████████████████████████████████████████████████████████████
# HÜCRE 10 — ABLATION, PENCERE, DRIFT  [madde 6, 14, 16]
# ██████████████████████████████████████████████████████████████
ABL = []
print('=' * 70); print('  ABLATION (HFL-DA hiyerarşik üzerinde)'); print('=' * 70)
for s in CFG['ABL_SEEDS']:
    cl, _ = make_clients(DOMAINS, seed=s)
    lrd = BEST_LR['HFL-DA']
    for name, kw in [('Full (HFL-DA, hier)', dict(algo='HFL-DA', arch='hier')),
                     ('No class weighting', dict(algo='HFL-DA', arch='hier', cw_on=False)),
                     ('No hierarchy (flat)', dict(algo='HFL-DA', arch='flat')),
                     ('No adapters (=FedAvg hier)', dict(algo='FedAvg', arch='hier')),
                     ('No client dropout', dict(algo='HFL-DA', arch='hier', dropout=0.0))]:
        a = kw.pop('algo'); arch = kw.pop('arch')
        r = run_fl(a, arch, cl, s, BEST_LR[a], **kw)
        ABL.append(dict(config=name, seed=s, acc=r['acc'], f1_macro=r['f1_macro'], bacc=r['bacc']))
    # Tek-domain federasyonları (8 client, ayrık parçalar, aynı akış hacmi)
    for d in DOMAINS:
        cl1, _ = make_clients([d], seed=s)
        r_in = run_fl('HFL-DA', 'hier', cl1, s, lrd, eval_domains=[d])
        r_glob = run_fl('FedAvg', 'hier', cl1, s, BEST_LR['FedAvg'])
        ABL.append(dict(config=f'Single-domain {d}', seed=s, acc=r_glob['acc'], f1_macro=r_glob['f1_macro'],
                        bacc=r_glob['bacc'], acc_in_domain=r_in['acc'], f1m_in_domain=r_in['f1_macro']))
    # Leave-one-domain-out (paylaşılan model, görülmemiş domain'de test)
    for d in DOMAINS:
        rest = [x for x in DOMAINS if x != d]
        n_e = (CFG['N_EDGE'] // len(rest)) * len(rest)
        clL, _ = make_clients(rest, n_edge=n_e, seed=s)
        r = run_fl('FedAvg', 'hier', clL, s, BEST_LR['FedAvg'], eval_domains=[d])
        ABL.append(dict(config=f'LODO held-out {d}', seed=s, acc=r['acc'], f1_macro=r['f1_macro'], bacc=r['bacc']))
ABL = pd.DataFrame(ABL); ABL.to_csv(f'{RESULTS_DIR}/ablation.csv', index=False)

WIN = []
print('=' * 70); print('  PENCERE BOYUTU (HFL-DA hier)'); print('=' * 70)
for s in CFG['ABL_SEEDS']:
    cl, _ = make_clients(DOMAINS, seed=s)
    for Wv in [5, 10, 20, 30, 50]:
        for mode in ['per_window', 'fixed_steps']:
            r = run_fl('HFL-DA', 'hier', cl, s, BEST_LR['HFL-DA'], window=Wv, steps_mode=mode)
            WIN.append(dict(W=Wv, mode=mode, seed=s, acc=r['acc'], f1_macro=r['f1_macro']))
WIN = pd.DataFrame(WIN); WIN.to_csv(f'{RESULTS_DIR}/window.csv', index=False)

DRIFT = []
print('=' * 70); print('  DRIFT (geciken saldırı tipi)'); print('=' * 70)
for s in CFG['ABL_SEEDS']:
    cl, held = make_clients(DOMAINS, drift=True, seed=s)
    for a in ['FedAvg', 'Streaming', 'HFL-DA']:
        r = run_fl(a, 'hier', cl, s, BEST_LR[a], track_type=held)
        tc = np.array(r['type_curve']); half = CFG['ROUNDS'] // 2
        DRIFT.append(dict(algo=a, seed=s, held_types=json.dumps(held), recall_before=np.nanmean(tc[:half]),
                          recall_after=np.nanmean(tc[half:]), recall_final=tc[-1], acc=r['acc'], f1_macro=r['f1_macro']))
DRIFT = pd.DataFrame(DRIFT); DRIFT.to_csv(f'{RESULTS_DIR}/drift.csv', index=False)
print('✅ Hücre 10')


# ██████████████████████████████████████████████████████████████
# HÜCRE 11 — ÖZET RAPOR (bunu kopyalayıp gönderin)
# ██████████████████████████████████████████████████████████████
def ms(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return f'{x.mean():.4f} ± {x.std(ddof=1):.4f}' if len(x) > 1 else (f'{x[0]:.4f}' if len(x) else '—')

out = []
P = out.append
P('=' * 100); P('ÖZET RAPOR — v4'); P('=' * 100)
P('CFG: ' + json.dumps({k: v for k, v in CFG.items()}, ensure_ascii=False))
P('NET: ' + json.dumps(NET)); P('BEST_LR: ' + json.dumps(BEST_LR))
P('LEAKAGE: ' + json.dumps(LEAKAGE_REPORT, ensure_ascii=False))
P('MAJORITY: ' + json.dumps({k: round(v, 4) for k, v in MAJORITY.items()}))
P('\n[A] ANA SONUÇLAR (mean ± std, seed sayısı=%d)' % len(CFG['MAIN_SEEDS']))
cols = ['acc', 'bacc', 'f1_macro', 'f1_weighted', 'mcc', 'bw_total_MiB', 'bw_cloud_MiB', 'bw_edgefog_MiB', 'lat_ms_mean']
P(f"{'scenario':<22}" + ''.join(f'{c:>20}' for c in cols))
for sc in MAIN.scenario.unique():
    g = MAIN[MAIN.scenario == sc]
    P(f'{sc:<22}' + ''.join(f'{ms(g[c]) if c in g else "—":>20}' for c in cols))
P('\n[B] DOMAIN BAZLI ACCURACY / MACRO-F1')
for sc in MAIN.scenario.unique():
    g = MAIN[MAIN.scenario == sc]
    P(f'{sc:<22}' + ' | '.join(f"{d}: acc {ms(g[f'acc_{d}'])}, F1m {ms(g[f'f1m_{d}'])}" for d in DOMAINS if f'acc_{d}' in g))
P('\n[C] SINIF BAZLI (normal / attack)')
for sc in MAIN.scenario.unique():
    g = MAIN[MAIN.scenario == sc]
    if 'rec_normal' in g and g['rec_normal'].notna().any():
        P(f"{sc:<22} normal P {ms(g.prec_normal)} R {ms(g.rec_normal)} F1 {ms(g.f1_normal)} | attack P {ms(g.prec_attack)} R {ms(g.rec_attack)} F1 {ms(g.f1_attack)}")
P('\n[D] DROPOUT / KAYIP SAYIMLARI (ortalama)')
for sc in MAIN.scenario.unique():
    g = MAIN[MAIN.scenario == sc]
    if 'client_dropout_events' in g and g['client_dropout_events'].notna().any():
        P(f"{sc:<22} client dropout olayı {g.client_dropout_events.mean():.1f} | kayıp kayıt {g.lost_records.mean():.1f}")
P('\n[E] İSTATİSTİK'); out.extend(STAT_LINES)
P('\n[F] ABLATION (mean ± std)')
for c in ABL.config.unique():
    g = ABL[ABL.config == c]
    extra = f" | in-domain acc {ms(g.acc_in_domain)}, F1m {ms(g.f1m_in_domain)}" if 'acc_in_domain' in g and g.acc_in_domain.notna().any() else ''
    P(f'{c:<30} acc {ms(g.acc)} | F1m {ms(g.f1_macro)} | bacc {ms(g.bacc)}{extra}')
base = ABL[ABL.config == 'Full (HFL-DA, hier)'].sort_values('seed')
nab = [c for c in ABL.config.unique() if c != 'Full (HFL-DA, hier)' and not c.startswith(('Single', 'LODO'))]
for c in nab:
    g = ABL[ABL.config == c].sort_values('seed')
    if len(g) == len(base) and len(g) > 1:
        p = stats.ttest_rel(g.f1_macro.values, base.f1_macro.values).pvalue
        P(f'   {c:<28} ΔF1m={(g.f1_macro.mean()-base.f1_macro.mean())*100:+.2f} puan, p={p:.4f} (Bonferroni α={0.05/len(nab):.4f})')
P('\n[G] PENCERE BOYUTU (mean ± std)')
for (Wv, mode), g in WIN.groupby(['W', 'mode']):
    P(f'W={Wv:<3} {mode:<12} acc {ms(g.acc)} | F1m {ms(g.f1_macro)}')
P('\n[H] DRIFT (geciken saldırı tipinin recall\'u)')
P('Geciktirilen tipler: ' + DRIFT.held_types.iloc[0])
for a, g in DRIFT.groupby('algo'):
    P(f'{a:<10} recall önce {ms(g.recall_before)} | sonra {ms(g.recall_after)} | son {ms(g.recall_final)} | acc {ms(g.acc)}')
REPORT = '\n'.join(out)
print(REPORT)
with open(f'{RESULTS_DIR}/OZET_RAPOR.txt', 'w', encoding='utf-8') as f:
    f.write(REPORT)
print(f'\n✅ Bitti. Rapor ayrıca kaydedildi: {RESULTS_DIR}/OZET_RAPOR.txt')
