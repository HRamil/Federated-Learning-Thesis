# =============================================================================
# Ramil Hasanov | 2026 — v7 (v6 üzerine mantık kontrolleri)
# -----------------------------------------------------------------------------
# v6 → v7 değişiklikleri:
#   [M1] Test–train kopyası artık modelin GÖRDÜĞÜ 20 seçilmiş özellikte de ölçülür.
#        v6 tekrarları 34–36 aday sütunda ayıklıyordu; model ise yalnız 20 sütun
#        görür, bu yüzden 20 sütunda birebir aynı olan train/test satırları
#        kalabiliyordu. v7 her veri seti için bu satırların sayısını ve etiketi
#        train'dekinden farklı olanları raporlar; ayrıca bütün metrikler bu satırlar
#        ÇIKARILMIŞ test kümesinde de hesaplanır (*_novel sütunları, rapor [A2]).
#        Ana sonuçlar (tam test kümesi) değişmez; *_novel bir duyarlılık analizidir.
#   [M2] Değerlendirme: v6 her domain'in test verisini yalnız o domain'in İLK
#        client modeliyle ölçüyordu. LocalOnly'de iki ayrı model, FedBN'de iki ayrı
#        LayerNorm vardı; ikinci client hiç ölçülmüyordu. v7 her domain'in bütün
#        client modelleriyle ölçer ve metriklerin ortalamasını alır (FedAvg, HFL-DA
#        gibi client'ları aynı modeli taşıyan yöntemlerde sonuç değişmez).
#   [M3] ANOVA: aynı 10 seed bütün yöntemlerde kullanıldığı için ölçümler
#        eşleştirilmiştir. v7 tekrarlı ölçüm ANOVA (seed = blok) ve Friedman testi
#        kullanır; v6'daki bağımsız örneklem one-way ANOVA da karşılaştırma için
#        yazdırılır. ANOVA satırındaki 'flat = hier' ifadesi artık kontrol edilerek
#        yazılır.
#   [M4] Strict küme: Edge-IIoTset'te 'dns.retransmit_request_in' (çerçeve numarası,
#        tcp.seq ile aynı türden bir sıra/kimlik alanı) ve 'mbtcp.unit_id' (Modbus
#        cihaz adresi; IP adresleri zaten atılıyor) da atılır; kontrol deseni bu
#        türleri de yakalar.
#   [M5] N-BaIoT'ta saldırı tipi artık alt saldırıyla birlikte tutulur
#        (ör. 'gafgyt.udp'). Etiket değişmez (benign → normal); yalnızca drift
#        deneyinde geciktirilen tip, diğer veri setlerindeki gibi TEK bir saldırı
#        olur (v6'da bütün gafgyt ailesi, saldırıların ~%44'ü geciktiriliyordu).
#   [M6] Öğrenme oranı ızgarasına 0.2 eklendi (v6'da base FedAvg/FedBN ve strict
#        Central_offline_shared ızgaranın ucundaki 0.1'i seçiyordu).
#   Strict sütunları değiştiği için tekrar ayıklama ve veri değişir: sonuçlar YENİ
#   klasöre (fl_v7_results/) yazılır, rapor: OZET_RAPOR_v7.txt.
# =============================================================================
# Ramil Hasanov | 2026 — v6 (Dr. Şimşek'in 19 Aralık kontrol notlarına göre)
# -----------------------------------------------------------------------------
# v5 (Ramil_FL_v5.py) DEĞİŞTİRİLMEDİ; bu dosya onun üzerine kuruludur.
# v5 → v6 değişiklikleri:
#   [K5] 'strict' özellik kümesi bütün veri setlerinde tutarlı hale getirildi:
#        TON_IoT'ta dst_port, Edge-IIoTset'te tcp.seq, udp.port, http.tls_port,
#        icmp.seq_le ve mbtcp.trans_id de atılır (port, sıra numarası ve işlem
#        kimliği niteliğindeki bütün sütunlar). Strict modda bu türden bir sütun
#        kalırsa kod durur ve sütunun adını yazar (sessiz tutarsızlık olmaz).
#   [K7] N-BaIoT: v5 klasördeki yalnızca ilk 12 dosyayı alıp her birinin ilk
#        1.500 satırını okuyordu (1. cihazın 11 dosyası + 2. cihazın normal
#        trafiği). v6 dokuz cihazın bütün dosyalarını okur ve kayıtları bütün
#        veri setinden rastgele (dosya boyutuyla orantılı) örnekler; böylece
#        sınıf ve cihaz oranları veri setinin kendi oranlarıdır. Dokuz cihazdan
#        biri ya da bir dosyası eksikse kod durur ve eksikleri listeler.
#        Cihaz numarası (__device) özellik olarak KULLANILMAZ.
#   [K1] Her veri seti için saldırı payı ayrı ayrı raporlanır: eğitim, test
#        (kopyalar atılmadan önce) ve test (kopyalar atıldıktan sonra).
#   [K4] ANOVA yalnızca beş farklı FL yöntemiyle yapılır; FedAvg_flat ve
#        HFL-DA_flat, hiyerarşik karşılıklarıyla birebir aynı olduğu için
#        çıkarılır (aynı sonucu iki kez saymamak için). Serbestlik dereceleri
#        ve yuvarlanmamış değerler yazdırılır.
#   [K3] base → strict karşılaştırmasında (Tablo 8) Bonferroni eşiği yazdırılır
#        ve p değerleri yuvarlanmadan (6 basamak) verilir. Karşılaştırma ailesi
#        CFG['LEAK_TABLE'] ile seçilir (Tablo 8'deki yöntemler).
#   [K8] Tekrar eden kayıtlar örnekleme ve train/val/test bölmesinden ÖNCE bir kez
#        tutulur (strict sütunlarına göre; CFG['DEDUP_BEFORE_SPLIT']). v5'te kopyalar
#        bölmeden sonra test kümesinden atılıyordu; strict kümede Edge-IIoTset'in
#        3000 test satırından yalnızca 74'ü kalıyordu.
#   [v6] Bellek: tam tablo kopyalanmaz (önce satır seçimi, sonra sütunlar); ham
#        tablolar veri hazırlandıktan sonra bellekten silinir.
#   [v6] Sonuç klasörüne veri parmak izi yazılır; klasörde başka veriyle üretilmiş
#        CSV/lr dosyası varsa kod durur (eski sonuçlar sessizce okunmaz).
#   Veri değiştiği için: sonuçlar YENİ klasöre (fl_v6_results/) yazılır ve
#   öğrenme oranları yeniden seçilir (v5'in kayıtlı seçimleri OKUNMAZ).
# =============================================================================
# (Aşağıdaki v5 açıklamaları olduğu gibi korunmuştur; klasör ve rapor adları için
#  yukarıdaki v6 notu geçerlidir: fl_v6_results/, OZET_RAPOR_v6.txt.)
# =============================================================================
# Ramil Hasanov | 2026 — v5 (SON SÜRÜM)
# -----------------------------------------------------------------------------
# Bu dosya önceki v5 / v5_final / v6 kodlarının yerini alır ve hepsini içerir:
#   [R1]–[R5]  ortak rastgele sayılar, her yönteme ayrı öğrenme oranı, leakage
#              (base/strict), shuffle'lı merkezi model, ortak nitelik raporu
#   [R6]       base ve strict aynı test satırlarıyla ölçülür (ortak test kümesi)
#   [R7]       veri seti sırası / fog ataması deneyi (TON en sonda vb.)
#   [R8] YENİ  NİTELİK SIRASI SHUFFLE DENEYİ (Dr. Şimşek, 4 ve 10 Aralık):
#              Önceki kodda seçilen 20 nitelik giriş vektörüne CSV'deki sütun
#              sırasıyla diziliyordu (sel = np.sort(...)). Bu deneyde her veri
#              setinin 20 niteliği farklı sıralarla dizilir ve sonuçlar ayrı
#              ayrı raporlanır:
#                column   : CSV sütun sırası (önceki bütün sonuçlar)
#                fscore   : ANOVA F-skoruna göre büyükten küçüğe
#                random1–5: her veri seti için ayrı, rastgele permütasyon
#              Beklenti: adapter'lı modeller (HFL-DA, adapter'lı merkezi) her
#              veri setine kendi giriş katmanını verdiği için sıradan
#              etkilenmemeli; ortak giriş katmanlı modeller (FedAvg vb.)
#              etkilenebilir.
#   Ablation / pencere / drift de yeniden koşulur (RUN_EXTRA = True).
#   Sonuçlar Drive'da fl_v5_final_results/ klasörüne yazılır; rapor:
#   OZET_RAPOR_v5_final.txt. Öğrenme oranları fl_v5_results/ klasöründeki
#   doğrulama seçiminden okunur (klasör yoksa yeniden seçilir).
# =============================================================================
# (Aşağıdaki açıklamalar v5'ten aynen korunmuştur.)
# Ramil Hasanov | 2026 — v5 (2. danışman Dr. Mehmet Ulvi ŞİMŞEK revizyonları)
# Cross-Domain Hierarchical FL for Communication-Efficient IoT Streaming
# -----------------------------------------------------------------------------
# v4 (Ramil_FL_v4.py) DEĞİŞTİRİLMEDİ. Bu dosya onun yanında ayrı bir deneydir.
#
# COLAB'DA ÇALIŞTIRMA:  Hücre 1 → 2 → ... → 11 (ya da hepsi tek hücrede).
#   Sonuçlar Drive'da  fl_v5_final_results/  klasörüne yazılır. EN SONDA yazdırılan
#   "ÖZET RAPOR — v5 (son)" metnini kopyalayıp gönderin (dosya: OZET_RAPOR_v5_final.txt).
#   Colab bağlantısı koparsa aynı kodu yeniden çalıştırın: biten seed'ler
#   CSV'den okunur, kaldığı yerden devam eder (RESUME = True).
#
# v4 → v5 değişiklikleri (hocanın mesajlarına göre):
#   [R1] Ortak rastgele sayılar (common random numbers): paket kaybı ve client
#        dropout'u her client için AYRI, sabit bir üreteçten önceden üretilir.
#        Ağ gecikmesi ve mini-batch seçimi de ayrı üreteçlerdir. Böylece aynı
#        seed'de bütün yöntemler ve iki topoloji (edge→cloud / hiyerarşik)
#        BİREBİR aynı kayıp/dropout desenini görür. v4'te iki topoloji tek
#        üreteci farklı sırada tükettiği için desenler ayrışıyordu (Tablo 4'te
#        ortalamalar aynı, std'ler farklı çıkmasının nedeni).
#        Not: FedAvg'de ağırlıklı ortalamanın ağırlıklı ortalaması, düz ağırlıklı
#        ortalamaya eşittir; bu yüzden aynı koşullarda FedAvg_flat ile
#        FedAvg_hier'in doğruluk sonuçları (std dahil) aynı çıkmalıdır. Fark
#        yalnızca iletişim hacminde ve gecikmededir.
#   [R2] Öğrenme oranı HER yöntem için doğrulama kümesinde ayrı seçilir:
#        Local-only ve bütün merkezi modeller dahil (v4'te Local ve Central,
#        FedAvg'in oranını kullanıyordu). Izgaraya 0.1 eklendi (v4'te çoğu yöntem
#        ızgaranın ucundaki 0.05'i seçiyordu). Seçim 2 seed ortalamasıyla yapılır.
#   [R3] Leakage deneyi: iki özellik kümesi yan yana koşulur.
#          'base'   = v4 ile aynı sütunlar
#          'strict' = hocanın listesi de çıkarılır:
#             Edge-IIoTset: udp.stream, tcp.ack_raw, tcp.ack, sağlama toplamları
#                           (tcp/icmp/udp/ip.checksum), tcp.options, tcp.dstport,
#                           metin alanları (tcp.payload, http.*uri*, http.referer,
#                           mqtt.msg, mqtt.topic, ...)
#             TON_IoT:      src_port, dns_query, http_uri
#             + tutarlılık için Edge'de tcp.srcport (TON'daki src_port'un
#               karşılığı) ve her veri setinde çok-değerli serbest metin sütunları
#               (object tipinde, >50 farklı değer: user_agent, ssl_subject ...).
#        Ayrıca seçilen her özelliğin tek başına AUC'si raporlanır (≥0.99 olanlar
#        "tek başına etiketi ele veriyor" diye işaretlenir).
#   [R4] Merkezi model düzeltildi. v4'te merkezi model client'ları her round
#        sabit sırayla (1→8) işliyordu; her mini-batch tek domain'dendi ve model
#        sırayla dört hedefe çekiliyordu (catastrophic forgetting). v5'te:
#          Central_mixed_*   : aynı akış, aynı adım bütçesi, ama o round gelen
#                              bütün kayıtlar ortak havuzda karıştırılır; her
#                              pencere/mini-batch birden çok domain içerir.
#          Central_offline_* : bütün train verisi, karıştırılmış mini-batch,
#                              birkaç epoch (klasik üst sınır referansı).
#          Central_seq_*     : v4'teki sıralı yöntem, yalnızca karşılaştırma
#                              için (sıralamanın etkisini göstermek amacıyla).
#   [R5] Özellik hizalaması raporu: veri setleri arasında aynı adlı (normalize
#        edilmiş) ham sütunlar ve seçilen 20 özellik arasındaki ortaklar
#        yazdırılır. Paylaşılan giriş katmanlı modellerde (FedAvg vb.) i'inci
#        giriş farklı veri setlerinde farklı anlam taşır; HFL-DA'nın domain
#        adapter'ı bu sorunu her domain'e kendi giriş katmanını vererek çözer.
#   Diğer: değerlendirme kümesi parametre olarak verilir (global değişken
#   takası yok); her seed sonrası CSV'ye yazılır (kopma olursa devam eder).
# =============================================================================


# ██████████████████████████████████████████████████████████████
# HÜCRE 1 — KÜTÜPHANELER, DRIVE, AYARLAR
# ██████████████████████████████████████████████████████████████
import os, re, glob, json, copy, random, warnings
from collections import defaultdict
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import f_classif
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)
from scipy import stats

import torch
import torch.nn as nn

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB and not os.path.isdir('/content/drive/MyDrive'):
    from google.colab import drive
    # Hata olursa (izin verilmedi, zaman aşımı) burada açıkça görünür, gizlenmez.
    drive.mount('/content/drive', force_remount=True)

# ── Yollar ───────────────────────────────────────────────────
if os.path.isdir('/content/drive/MyDrive'):
    BASE = '/content/drive/MyDrive'
else:
    BASE = os.environ.get('FL_DATA_BASE', './data')
print('  Veri kök klasörü:', BASE, '| Colab:', IN_COLAB, '| sürüm: v7')
PATHS = {
    'TON_IoT' : f'{BASE}/TON_IOT/ton-iot.csv',
    'N_BaIoT' : f'{BASE}/N-BaIoT/',
    'CIC_IoT' : f'{BASE}/CIC_IoT/ciciot.csv',
    'EdgeIIoT': f'{BASE}/EdgeIIoT/edgeiiot.csv',
}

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
        dirs[:] = [d for d in dirs if not d.startswith('.') and not d.startswith('fl_v')]
        for f in files:
            if rules[name](f.lower()):
                if is_dir:
                    if len([x for x in files if x.lower().endswith('.csv')]) >= 5:
                        return root + '/'
                else:
                    fp = os.path.join(root, f)
                    cands.append((os.path.getsize(fp), fp))
    if cands:
        cands.sort(reverse=True)
        return cands[0][1]
    raise FileNotFoundError(f"{name} bulunamadı. Beklenen yol: {path}")

for _n in list(PATHS):
    PATHS[_n] = _find(_n, PATHS[_n], _n == 'N_BaIoT')
print('  Kullanılan veri yolları:', json.dumps(PATHS, ensure_ascii=False, indent=1))

RESULTS_DIR = os.environ.get('FL_RESULTS', f'{BASE}/fl_v7_results')   # [v7] yeni klasör: v6 CSV'leri karışmaz
os.makedirs(RESULTS_DIR, exist_ok=True)
RESUME = True          # biten seed'leri CSV'den oku

CFG = dict(
    DATA_SEED      = 42,
    MAX_SAMPLES    = 15000,
    TEST_FRAC      = 0.20,
    VAL_FRAC       = 0.10,
    N_FEATURES     = 20,
    N_EDGE         = 8,
    N_FOG          = 2,
    ROUNDS         = 30,
    RECORDS_PER_ROUND = 40,
    WINDOW         = 30,
    LOCAL_EPOCHS   = 3,
    BATCH          = 32,
    PACKET_LOSS    = 0.05,
    CLIENT_DROPOUT = 0.10,
    FEDPROX_MU     = 0.01,
    LR_GRID        = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2],  # [R2] 0.1, [M6] 0.2 eklendi
    MU_GRID        = [0.001, 0.01, 0.1, 1.0],
    TUNE_SEEDS     = [42, 43],                             # [R2] lr seçimi 2 seed ortalaması
    MAIN_SEEDS     = list(range(42, 52)),
    ABL_SEEDS      = list(range(42, 47)),
    TOST_MARGIN    = 0.01,
    HIDDEN         = 64,
    OFFLINE_EPOCHS = 10,                                   # [R4] Central_offline
    OFFLINE_BATCH  = 64,
    TEXT_MAX_UNIQUE = 50,                                  # [R3] serbest metin eşiği
    FEATURE_MODES  = ['base', 'strict'],                   # [R3]
    EXTRA_MODE     = 'strict',   # sıra deneyi bu modda koşar
    RUN_EXTRA      = True,       # ablation/pencere/drift
    ORDER_SEEDS    = list(range(42, 52)),
    # [K7] N-BaIoT örneklemesi
    NBAIOT_SAMPLING = 'proportional',   # 'proportional': bütün kayıtlardan rastgele (veri setinin kendi oranları)
                                        # 'per_file'    : her dosyadan eşit sayıda rastgele kayıt
    NBAIOT_ROWS     = None,             # örnek büyüklüğü; None → MAX_SAMPLES
    NBAIOT_ALLOW_PARTIAL = False,       # True yapılırsa eksik cihaz/dosya yalnızca uyarı verir (önerilmez)
    # [K3] Tablo 8'deki (base → strict) yöntemler; Bonferroni ailesi bunlardır.
    # None → flat kopyaları hariç bütün senaryolar. Makaledeki tabloyla aynı
    # listeyi yazın, aksi halde eşik makaledekinden farklı olur.
    LEAK_TABLE      = None,
    # [K8] True: strict sütunlarında birebir aynı kayıtlar örnekleme ve bölmeden ÖNCE bir
    # kez tutulur → test kümesi train kopyası içermez, test satırı atılmaz.
    # False: v5 davranışı (bölmeden sonra, train'in kopyası olan test satırları atılır;
    # Edge-IIoTset strict'te 3000 test satırından yalnızca 74'ü kalır).
    DEDUP_BEFORE_SPLIT = True,
)
DOMAIN_NAMES = ['TON_IoT', 'N_BaIoT', 'CIC_IoT', 'EdgeIIoT']
ORDERS = {   # [R7] ad : (veri seti sırası, fog atama türü)
    'v4_order'   : (['TON_IoT', 'N_BaIoT', 'CIC_IoT', 'EdgeIIoT'], 'contiguous'),
    'ton_last'   : (['EdgeIIoT', 'CIC_IoT', 'N_BaIoT', 'TON_IoT'], 'contiguous'),
    'other_pairs': (['CIC_IoT', 'TON_IoT', 'EdgeIIoT', 'N_BaIoT'], 'contiguous'),
    'interleaved': (['TON_IoT', 'N_BaIoT', 'CIC_IoT', 'EdgeIIoT'], 'interleaved'),
}
ORDER_SCEN = [('FedAvg', 'hier'), ('FedBN', 'hier'), ('HFL-DA', 'flat'), ('HFL-DA', 'hier')]
ORDER_CENTRAL = ['Central_seq_shared', 'Central_seq_adapters', 'Central_mixed_shared', 'Central_mixed_adapters']
FEATURE_ORDERS = ['column', 'fscore', 'random1', 'random2', 'random3', 'random4', 'random5']   # [R8]
FEAT_SCEN = [('FedAvg', 'hier'), ('FedProx', 'hier'), ('FedBN', 'hier'), ('HFL-DA', 'hier')]
FEAT_CENTRAL = ['Central_seq_shared', 'Central_mixed_shared', 'Central_mixed_adapters']
QUICK = os.environ.get('FL_QUICK', '0') == '1'
if QUICK:
    CFG.update(ROUNDS=6, MAIN_SEEDS=[42, 43], ABL_SEEDS=[42], TUNE_SEEDS=[42], ORDER_SEEDS=[42, 43],
               LR_GRID=[0.01, 0.05], MU_GRID=[0.01], MAX_SAMPLES=3000, OFFLINE_EPOCHS=2)
# [K4] ANOVA'ya giren FL yöntemleri: flat varyantlar hiyerarşik olanlarla birebir aynı
# sonucu verdiği için (ağırlıklı ortalamanın ağırlıklı ortalaması) çıkarılır.
ANOVA_SCEN = ['FedAvg_hier', 'FedProx_hier', 'Streaming_hier', 'FedBN_hier', 'HFL-DA_hier']

NET = dict(
    edge_fog   = dict(bw_mbps=20.0, delay_ms=5.0,  jitter_ms=1.0),
    fog_cloud  = dict(bw_mbps=50.0, delay_ms=40.0, jitter_ms=5.0),
    edge_cloud = dict(bw_mbps=10.0, delay_ms=50.0, jitter_ms=5.0),
    cloud_ingress_mbps = 50.0,
    fog_ingress_mbps   = 100.0,
    transfer_loss      = 0.02,
    bytes_per_param    = 4,
)

DEVICE = torch.device('cpu')
torch.use_deterministic_algorithms(True, warn_only=True)
torch.set_num_threads(1)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

print('✅ Hücre 1 | QUICK =', QUICK, '| sonuç klasörü:', RESULTS_DIR)


# ██████████████████████████████████████████████████████████████
# HÜCRE 2 — VERİ YÜKLEME, LEAKAGE MODLARI  [R3, R5]
# ██████████████████████████████████████████████████████████████
NORMAL_KW = ['normal', 'benign', 'legitimate']

def to_binary(series):
    s = series.astype(str).str.lower().str.strip()
    is_normal = (s == '0')
    for kw in NORMAL_KW:
        is_normal |= s.str.contains(kw, regex=False, na=False)
    return (~is_normal).astype(np.int64).values

# v4 ile aynı: etiket / tanımlayıcı sütunlar (her iki modda atılır)
LEAK_COLS = {
    'TON_IoT' : ['label', 'type', 'ts', 'src_ip', 'dst_ip'],
    'N_BaIoT' : ['__device'],                       # [K7] cihaz numarası özellik değildir
    'CIC_IoT' : ['label', 'Label', 'timestamp', 'Timestamp', 'Flow ID', 'Src IP', 'Dst IP',
                 'flow_id', 'src_ip', 'dst_ip'],
    'EdgeIIoT': ['Attack_label', 'Attack_type', 'frame.time', 'ip.src_host', 'ip.dst_host',
                 'arp.src.proto_ipv4', 'arp.dst.proto_ipv4', 'http.file_data',
                 'http.request.full_uri', 'icmp.transmit_timestamp', 'dns.qry.name'],
}
# [R3] 'strict' modda ek olarak atılanlar (hocanın listesi + tutarlılık)
STRICT_EXTRA = {
    'TON_IoT' : ['src_port', 'dst_port',               # [K5] dst_port: Edge'deki tcp.dstport'un karşılığı
                 'dns_query', 'http_uri'],
    'N_BaIoT' : [],
    'CIC_IoT' : [],
    'EdgeIIoT': ['udp.stream', 'tcp.ack_raw', 'tcp.ack',
                 'tcp.checksum', 'icmp.checksum', 'udp.checksum', 'ip.checksum',
                 'tcp.options', 'tcp.dstport',
                 'tcp.srcport',                       # TON src_port'un karşılığı
                 'tcp.seq', 'icmp.seq_le',            # [K5] sıra numaraları (tcp.ack ile aynı tür)
                 'udp.port', 'http.tls_port',         # [K5] kalan port sütunları
                 'mbtcp.trans_id',                    # [K5] Modbus işlem kimliği
                 'dns.retransmit_request_in',         # [M4] çerçeve numarası (sıra/kimlik)
                 'mbtcp.unit_id',                     # [M4] Modbus cihaz adresi (IP'nin karşılığı)
                 'tcp.payload', 'http.request.uri.query', 'http.referer',
                 'http.request.full_uri', 'http.file_data', 'mqtt.msg', 'mqtt.topic',
                 'dns.qry.name'],
}

# [K5] strict modda kalmaması gereken sütun türleri: port, sıra/onay numarası,
# sağlama toplamı, akış/işlem kimliği. ('flag' geçen bayrak sütunları hariç.)
IDENT_PAT = re.compile(r'(^|[._ ])(src|dst|s|d)?_?port$|(^|[._])port([._]|$)|(^|[._])seq(_le|_raw)?$'
                       r'|(^|[._])ack(_raw)?$|checksum|trans_id|(^|[._])stream$|unit_id|request_in$')
def identifier_like(cols):
    return [c for c in cols if IDENT_PAT.search(str(c).lower()) and 'flag' not in str(c).lower()]

# [K7] N-BaIoT: dosya adı "<cihaz>.<benign|gafgyt|mirai>[.<saldırı>].csv"
NBAIOT_RE = re.compile(r'^(\d+)\.(benign|gafgyt|mirai)(?:\.([a-z0-9_]+))?\.csv$')
NBAIOT_DEVICES = [str(i) for i in range(1, 10)]
NBAIOT_NO_MIRAI = {'3', '7'}   # orijinal veri setinde bu iki cihazın mirai trafiği yoktur
NBAIOT_INFO = {}

def _count_rows(path):
    """Başlık hariç satır sayısı (dosyayı belleğe almadan)."""
    n, last = 0, b'\n'
    with open(path, 'rb') as fh:
        for buf in iter(lambda: fh.read(1 << 24), b''):
            n += buf.count(b'\n'); last = buf[-1:]
    if last != b'\n':
        n += 1
    return max(n - 1, 0)

def load_nbaiot(p):
    allf = sorted(glob.glob(os.path.join(p, '*.csv')))
    files = []
    for f in allf:
        m = NBAIOT_RE.match(os.path.basename(f).lower())
        if m:
            files.append((f, m.group(1), m.group(2), m.group(3)))   # [M5] alt saldırı
    ignored = [os.path.basename(f) for f in allf if not NBAIOT_RE.match(os.path.basename(f).lower())]
    # Dosya kontrolü: her cihazda 1 benign, 5 gafgyt, 5 mirai (3 ve 7'de mirai yok)
    have = {d: {'benign': 0, 'gafgyt': 0, 'mirai': 0} for d in NBAIOT_DEVICES}
    for _, d, k, _sub in files:
        have.setdefault(d, {'benign': 0, 'gafgyt': 0, 'mirai': 0})[k] += 1
    problems = []
    for d in NBAIOT_DEVICES:
        exp = {'benign': 1, 'gafgyt': 5, 'mirai': 0 if d in NBAIOT_NO_MIRAI else 5}
        if have[d] != exp:
            problems.append(f"cihaz {d}: bulunan {have[d]}, beklenen {exp}")
    print(f"  [N-BaIoT] {len(files)} veri dosyası, cihazlar: "
          + ', '.join(f"{d}:{sum(have[d].values())}" for d in sorted(have, key=int))
          + (f" | yok sayılan dosyalar: {ignored}" if ignored else ''))
    if problems:
        msg = ("N-BaIoT klasörü eksik (beklenen: 9 cihaz, 89 dosya):\n   " + '\n   '.join(problems)
               + f"\n   Klasör: {p}\n   Eksik dosyaları Drive'a yükleyin "
               "(UCI: detection+of+iot+botnet+attacks+n+baiot).")
        if not CFG['NBAIOT_ALLOW_PARTIAL']:
            raise RuntimeError(msg)
        print('⚠️  ' + msg)
    # Örnekleme: kayıt sayısı → rastgele satır indeksleri
    counts = np.array([_count_rows(f) for f, _, _, _ in files], dtype=np.int64)
    total = int(counts.sum())
    S = int(min(CFG['NBAIOT_ROWS'] or CFG['MAX_SAMPLES'], total))
    rng = np.random.RandomState(CFG['DATA_SEED'])
    if CFG['NBAIOT_SAMPLING'] == 'proportional':
        g = np.sort(rng.choice(total, S, replace=False))
        ends = np.cumsum(counts); starts = ends - counts
        fid = np.searchsorted(ends, g, side='right')
        picks = [g[fid == i] - starts[i] for i in range(len(files))]
    elif CFG['NBAIOT_SAMPLING'] == 'per_file':
        per = int(np.ceil(S / len(files)))
        picks = [np.sort(rng.choice(c, min(per, c), replace=False)) for c in counts]
    else:
        raise ValueError(CFG['NBAIOT_SAMPLING'])
    dfs, cols0 = [], None
    for (f, dev, kind, sub), rows in zip(files, picks):
        if len(rows) == 0:
            continue
        keep = set((rows + 1).tolist())          # +1: 0. satır başlık
        d = pd.read_csv(f, skiprows=lambda i: i != 0 and i not in keep)
        if len(d) != len(rows):
            raise RuntimeError(f"{os.path.basename(f)}: {len(rows)} satır istendi, {len(d)} okundu")
        if cols0 is None:
            cols0 = list(d.columns)
        elif list(d.columns) != cols0:
            raise RuntimeError(f"{os.path.basename(f)}: sütunlar diğer dosyalardan farklı")
        d = d.replace([np.inf, -np.inf], np.nan).fillna(0)
        d['__type'] = kind if not sub else f'{kind}.{sub}'   # [M5] ör. 'gafgyt.udp'; etiket: benign → normal
        d['__device'] = dev
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True).sample(frac=1, random_state=CFG['DATA_SEED']).reset_index(drop=True)
    kinds = np.array([k for _, _, k, _ in files])
    NBAIOT_INFO.update(
        files=len(files), total_records=total, sampled=len(df), sampling=CFG['NBAIOT_SAMPLING'],
        benign_share_dataset=round(float(counts[kinds == 'benign'].sum() / total), 4),
        benign_share_sample=round(float((df['__type'] == 'benign').mean()), 4),
        records_per_device_sample={d: int(v) for d, v in df['__device'].value_counts().sort_index(key=lambda x: x.astype(int)).items()},
        problems=problems)
    print(f"  [N-BaIoT] toplam {total} kayıt → örnek {len(df)} | normal payı: veri seti "
          f"%{NBAIOT_INFO['benign_share_dataset']*100:.1f}, örnek %{NBAIOT_INFO['benign_share_sample']*100:.1f} | "
          f"cihaz başına: {NBAIOT_INFO['records_per_device_sample']}")
    return df, '__type', '__type'

def load_raw(name):
    p = PATHS[name]
    if name == 'N_BaIoT':
        return load_nbaiot(p)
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

def norm_col(c):
    return re.sub(r'[^a-z0-9]+', '_', str(c).lower()).strip('_')

RAW_CACHE = {}
def process(name, mode, test_keep=None, only_dup=False):
    """[R6] only_dup=True: sadece 'test satırı train'in kopyası mı' maskesini döndürür.
    test_keep verilirse test satırları bu ortak maskeye göre seçilir.
    [v6] Bellek: tam tablo kopyalanmaz; önce satırlar seçilir (≤ MAX_SAMPLES), sonra
    yalnızca bu satırların sütunları alınır (CIC_IoT 5,5 milyon satır)."""
    df, y_full, types_full = raw_frame(name)
    cols, drop, text_dropped = candidate_cols(name, mode)
    n_raw = len(y_full)
    rows = np.arange(n_raw)
    if CFG['DEDUP_BEFORE_SPLIT']:                    # [K8] aynı vektör bir kez
        rows = rows[dedup_keep(name)]
    rng = np.random.RandomState(CFG['DATA_SEED'])
    rows = rows[stratified_cap(y_full[rows], CFG['MAX_SAMPLES'], rng)]
    X = df.iloc[rows][cols].reset_index(drop=True)
    y, types = y_full[rows], types_full[rows]
    return _process_split(name, mode, X, y, types, drop, text_dropped, n_raw, test_keep, only_dup)

LABEL_CACHE = {}
def raw_frame(name):
    if name not in RAW_CACHE:
        RAW_CACHE[name] = load_raw(name)
    df, target, typecol = RAW_CACHE[name]
    if len(df) < 1000:
        raise ValueError(f"{name}: yalnızca {len(df)} satır var ({PATHS[name]}).")
    if name not in LABEL_CACHE:
        LABEL_CACHE[name] = (to_binary(df[target]), df[typecol].astype(str).str.strip().values)
    return (df,) + LABEL_CACHE[name]

COLS_CACHE = {}
def candidate_cols(name, mode):
    """Moda göre aday sütun adları (tablo kopyalanmadan)."""
    key = (name, mode)
    if key not in COLS_CACHE:
        raw_frame(name)
        df, target, typecol = RAW_CACHE[name]
        drop = LEAK_COLS[name] + [target, typecol]
        if mode == 'strict':
            drop = drop + STRICT_EXTRA[name]
        drop = [c for c in dict.fromkeys(drop) if c in df.columns]
        thresh = int(len(df) * 0.5)                 # v5: dropna(axis=1, thresh=%50)
        cols = [c for c in df.columns if c not in drop and int(df[c].notna().sum()) >= thresh]
        text_dropped = []
        if mode == 'strict':      # çok-değerli serbest metin sütunları
            obj = list(df.iloc[:0][cols].select_dtypes(include='object').columns)   # v5 ile aynı seçim
            text_dropped = [c for c in obj if df[c].nunique(dropna=True) > CFG['TEXT_MAX_UNIQUE']]
            cols = [c for c in cols if c not in text_dropped]
            left = identifier_like(cols)            # [K5] tutarlılık kontrolü
            if left:
                raise RuntimeError(f"{name} [strict]: port/sıra/kimlik türünde sütun kaldı: {left}. "
                                   "STRICT_EXTRA listesine ekleyin.")
        COLS_CACHE[key] = (cols, drop, text_dropped)
    return COLS_CACHE[key]

def _row_hash(df, cols):
    """Satır başına 64-bit özet, sütun sütun (tablo kopyalanmaz)."""
    h = np.zeros(len(df), dtype=np.uint64)
    with np.errstate(over='ignore'):
        for c in cols:
            hc = pd.util.hash_pandas_object(df[c], index=False).values
            h = (h * np.uint64(0x9E3779B97F4A7C15)) ^ hc
    return h

DEDUP_CACHE = {}
DEDUP_INFO = {}
def dedup_keep(name):
    """[K8] strict sütunlarında birebir aynı olan kayıtlardan yalnız biri tutulur.
    strict sütunları base sütunlarının alt kümesi olduğu için bu maske iki modda da
    train–test kopyasını önler ve iki mod aynı kayıtlarla çalışır."""
    if name not in DEDUP_CACHE:
        df, ys, _ = raw_frame(name)
        cols, _, _ = candidate_cols(name, 'strict')
        # Aynı öznitelik vektörü farklı etiketlerle de geçebilir; o zaman çoğunluk
        # etiketi alınır (eşitlikte saldırı) ve vektör yine bir kez tutulur. Böylece
        # aynı vektör hem train'e hem test'e düşemez.
        g = pd.DataFrame({'k': _row_hash(df, cols), 'y': ys})
        share = g.groupby('k')['y'].transform('mean').values
        maj = (share >= 0.5).astype(np.int64)
        first = g[g.y.values == maj].drop_duplicates('k').index.values
        keep_u = np.zeros(len(ys), bool); keep_u[first] = True
        n_conf = int(g.loc[(share > 0) & (share < 1), 'k'].nunique())
        del g, share, maj
        DEDUP_CACHE[name] = keep_u
        DEDUP_INFO[name] = dict(records=int(len(ys)), unique=int(keep_u.sum()),
                                vectors_with_both_labels=n_conf,
                                attack_share_all=round(float(ys.mean()), 4),
                                attack_share_unique=round(float(ys[keep_u].mean()), 4))
        print(f"  [tekrar ayıklama] {name:<9} {len(ys)} → {int(keep_u.sum())} benzersiz vektör "
              f"(iki etiketle de geçen: {n_conf}) | saldırı payı %{ys.mean()*100:.1f} → %{ys[keep_u].mean()*100:.1f}")
    return DEDUP_CACHE[name]

def _process_split(name, mode, X, y, types, drop, text_dropped, n_raw, test_keep, only_dup):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=CFG['TEST_FRAC'], random_state=CFG['DATA_SEED'], stratify=y)
    tr, va = train_test_split(tr, test_size=CFG['VAL_FRAC'], random_state=CFG['DATA_SEED'], stratify=y[tr])

    cat = list(X.select_dtypes(include='object').columns)
    Xtr, Xva, Xte = X.iloc[tr].copy(), X.iloc[va].copy(), X.iloc[te].copy()
    for c in cat:                                    # train-only encoding
        le = LabelEncoder().fit(Xtr[c].astype(str)); unk = len(le.classes_)
        m = {k: i for i, k in enumerate(le.classes_)}
        for D in (Xtr, Xva, Xte):
            D[c] = D[c].astype(str).map(lambda v: m.get(v, unk))
    to_np = lambda D: D.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(0).values.astype(np.float64)
    Atr, Ava, Ate = to_np(Xtr), to_np(Xva), to_np(Xte)

    tr_rows = set(map(lambda r: r.tobytes(), Atr))
    dup_te = np.array([r.tobytes() in tr_rows for r in Ate])
    if only_dup:
        return dup_te
    keep = ~dup_te if test_keep is None else test_keep
    Ate, yte, tte = Ate[keep], y[te][keep], types[te][keep]

    sc0 = StandardScaler().fit(Atr)
    F, _ = f_classif(sc0.transform(Atr), y[tr])
    F = np.nan_to_num(F, nan=0.0)
    k = min(CFG['N_FEATURES'], Atr.shape[1])
    sel = np.sort(np.argsort(F)[::-1][:k])
    sc = StandardScaler().fit(Atr[:, sel])
    f32 = lambda A: np.clip(sc.transform(A[:, sel]), -10, 10).astype(np.float32)
    pad = lambda A: np.hstack([A, np.zeros((len(A), CFG['N_FEATURES'] - A.shape[1]), np.float32)]) if A.shape[1] < CFG['N_FEATURES'] else A
    feats = [list(X.columns)[i] for i in sel]
    fscore_order = np.argsort(-F[sel], kind='stable')      # [R8] F-skoruna göre sıra

    # [M1] Modelin gördüğü 20 sütunda train'de birebir bulunan test satırları
    tr_lab = {}
    for r_, l_ in zip(Atr[:, sel], y[tr]):
        tr_lab.setdefault(r_.tobytes(), set()).add(int(l_))
    te_keys = [r_.tobytes() for r_ in Ate[:, sel]]
    dup_sel = np.array([k_ in tr_lab for k_ in te_keys], dtype=bool)
    dup_conf = np.array([k_ in tr_lab and int(l_) not in tr_lab[k_] for k_, l_ in zip(te_keys, yte)], dtype=bool)
    te_novel = ~dup_sel

    # [R3] tek-özellik AUC taraması (sadece train)
    auc = {}
    for j, fname in zip(sel, feats):
        col = Atr[:, j]
        if np.unique(col).size > 1:
            a = roc_auc_score(y[tr], col); auc[fname] = round(float(max(a, 1 - a)), 4)
        else:
            auc[fname] = 0.5
    rep = dict(records_raw=int(n_raw), records_after_dedup=int(DEDUP_INFO.get(name, {}).get('unique', n_raw)),
               attack_share_train=round(float(y[tr].mean()), 4),            # [K1]
               attack_share_val=round(float(y[va].mean()), 4),
               attack_share_test_before_dedup=round(float(y[te].mean()), 4),
               attack_share_test_used=round(float(yte.mean()), 4),
               identifier_like_columns_left=identifier_like(X.columns),
               test_rows=int(len(te)), duplicates_of_train=int(dup_te.sum()),
               removed_common=int((~keep).sum()), test_rows_used=int(keep.sum()),
               dropped_columns=drop, dropped_text_columns=text_dropped,
               n_candidate_columns=int(X.shape[1]),
               top_single_feature_auc=dict(sorted(auc.items(), key=lambda kv: -kv[1])[:5]),
               features_auc_ge_0_99=[f for f, a in auc.items() if a >= 0.99],
               test_dup_in_selected=int(dup_sel.sum()),                       # [M1]
               test_dup_in_selected_share=round(float(dup_sel.mean()), 4),
               test_dup_in_selected_other_label=int(dup_conf.sum()),
               attack_share_test_novel=round(float(yte[te_novel].mean()), 4) if te_novel.any() else None)
    data = dict(Xtr=pad(f32(Atr)), ytr=y[tr], ttr=types[tr],
                Xval=pad(f32(Ava)), yval=y[va],
                Xte=pad(f32(Ate)), yte=yte, tte=tte, te_novel=te_novel,
                features=feats, raw_columns=list(X.columns), fscore_order=fscore_order)
    print(f"  [{mode}] {name:<9} aday sütun {X.shape[1]:>3} | train {len(tr):>6} | val {len(va):>5} | "
          f"test {len(yte):>5} (bu modda kopya: {int(dup_te.sum())}, ortak çıkarılan: {int((~keep).sum())}) | "
          f"attack train %{y[tr].mean()*100:.1f} | test (kopyalar atılmadan) %{y[te].mean()*100:.1f} | test %{yte.mean()*100:.1f}")
    print(f"  [{mode}] {name:<9} [M1] seçilen {len(sel)} özellikte train'de birebir olan test satırı: "
          f"{int(dup_sel.sum())}/{len(dup_sel)} (%{dup_sel.mean()*100:.1f}); bunların train'deki etiketi farklı olan: "
          f"{int(dup_conf.sum())}")
    return data, rep

BUNDLES = {}   # mode → dict(DATA, LEAK, XTE, YTE, DTE, XVA, YVA, DVA, DOMAINS)
print('=' * 70); print('  VERİ YÜKLENİYOR (v7: base + strict)'); print('=' * 70)
# [R6] ortak test maskesi: herhangi bir modda train kopyası olan test satırı herkesten çıkar
TEST_KEEP = {}
for n in PATHS:
    dups = [process(n, m, only_dup=True) for m in CFG['FEATURE_MODES']]
    TEST_KEEP[n] = ~np.logical_or.reduce(dups)
    print(f"  [ortak test] {n:<9} " + ' | '.join(f"{m}: kopya {int(d.sum())}" for m, d in zip(CFG['FEATURE_MODES'], dups))
          + f" → kullanılan test satırı {int(TEST_KEEP[n].sum())}/{len(TEST_KEEP[n])}")
for mode in CFG['FEATURE_MODES']:
    D_, L_ = {}, {}
    for n in PATHS:
        D_[n], L_[n] = process(n, mode, test_keep=TEST_KEEP[n])
    doms = list(D_.keys())
    BUNDLES[mode] = dict(
        DATA=D_, LEAK=L_, DOMAINS=doms,
        XTE=np.vstack([D_[d]['Xte'] for d in doms]), YTE=np.hstack([D_[d]['yte'] for d in doms]),
        DTE=np.hstack([[d] * len(D_[d]['yte']) for d in doms]),
        XVA=np.vstack([D_[d]['Xval'] for d in doms]), YVA=np.hstack([D_[d]['yval'] for d in doms]),
        DVA=np.hstack([[d] * len(D_[d]['yval']) for d in doms]),
        NOV=np.hstack([D_[d]['te_novel'] for d in doms]))                 # [M1]

# ── [v6] Veri parmak izi: sonuç klasöründeki CSV'ler bu veriyle mi üretildi? ──
import hashlib
def data_fingerprint():
    h = hashlib.sha256()
    for mode in CFG['FEATURE_MODES']:
        B = BUNDLES[mode]
        for d in B['DOMAINS']:
            D = B['DATA'][d]
            h.update(f"{mode}|{d}|{D['features']}|{len(D['ytr'])}|{int(D['ytr'].sum())}|".encode())
            for k in ('Xtr', 'Xval', 'Xte', 'yte'):
                h.update(np.ascontiguousarray(D[k]).tobytes())
    return h.hexdigest()[:16]
FINGERPRINT = data_fingerprint()
_fp_path = f'{RESULTS_DIR}/data_fingerprint.json'
_existing = sorted(os.path.basename(f) for f in glob.glob(f'{RESULTS_DIR}/*.csv') + glob.glob(f'{RESULTS_DIR}/best_lr_*.json'))
_saved = json.load(open(_fp_path)).get('fingerprint') if os.path.exists(_fp_path) else None
if _existing and _saved != FINGERPRINT:
    raise RuntimeError(
        f"{RESULTS_DIR} klasöründe BAŞKA bir veriyle üretilmiş sonuçlar var "
        f"(kayıtlı parmak izi: {_saved}, şimdiki: {FINGERPRINT}).\n   Dosyalar: {_existing}\n"
        "   Bu dosyalar okunursa tablolar eski deneyden gelir. Klasörü silin ya da başka adla "
        "taşıyın, sonra yeniden çalıştırın.")
json.dump({'fingerprint': FINGERPRINT, 'dedup_before_split': CFG['DEDUP_BEFORE_SPLIT'],
           'nbaiot': NBAIOT_INFO}, open(_fp_path, 'w'))
print(f'  Veri parmak izi: {FINGERPRINT} (sonuç klasörüyle uyumlu)')
# Ham tablolar artık gerekmiyor (CIC_IoT ve Edge-IIoTset birkaç GB tutuyor)
import gc
RAW_CACHE.clear(); LABEL_CACHE.clear(); DEDUP_CACHE.clear(); gc.collect()

# ── [R5] Özellik hizalama / ortak sütun raporu ──
OVERLAP_LINES = []
def overlap_report(mode):
    D_ = BUNDLES[mode]['DATA']; doms = list(D_)
    raw = {d: set(map(norm_col, D_[d]['raw_columns'])) for d in doms}
    sel = {d: set(map(norm_col, D_[d]['features'])) for d in doms}
    OVERLAP_LINES.append(f'[{mode}] Aynı adlı ham sütunlar (normalize edilmiş adlar):')
    for i, a in enumerate(doms):
        for b in doms[i + 1:]:
            ra, sa = sorted(raw[a] & raw[b]), sorted(sel[a] & sel[b])
            OVERLAP_LINES.append(f'   {a} ∩ {b}: ham {len(ra)} {ra[:8]} | seçilen 20 içinde {len(sa)} {sa}')
    allc = sorted(set.intersection(*raw.values()))
    OVERLAP_LINES.append(f'   Dört veri setinin hepsinde ortak ham sütun: {len(allc)} {allc}')
    pos = []
    for j in range(CFG['N_FEATURES']):
        names = [D_[d]['features'][j] if j < len(D_[d]['features']) else '(pad)' for d in doms]
        same = len(set(map(norm_col, names))) == 1
        pos.append(same)
    OVERLAP_LINES.append(f'   Giriş vektöründe dört domain için aynı özelliği taşıyan pozisyon sayısı: '
                         f'{sum(pos)}/{CFG["N_FEATURES"]}')
for mode in CFG['FEATURE_MODES']:
    overlap_report(mode)
    print(f'\n  [{mode}] LEAKAGE:', json.dumps(BUNDLES[mode]['LEAK'], ensure_ascii=False))
    for d in BUNDLES[mode]['DOMAINS']:
        print(f"   {d}: {BUNDLES[mode]['DATA'][d]['features']}")
print('\n'.join(OVERLAP_LINES))

# Aktif mod: fonksiyonlar aşağıdaki global değişkenleri kullanır
def activate(mode):
    global MODE, DATA, DOMAINS, XTE, YTE, DTE, XVA, YVA, DVA, NOV
    B = BUNDLES[mode]; MODE = mode; NOV = B['NOV']
    DATA, DOMAINS = B['DATA'], B['DOMAINS']
    XTE, YTE, DTE, XVA, YVA, DVA = B['XTE'], B['YTE'], B['DTE'], B['XVA'], B['YVA'], B['DVA']
activate(CFG['FEATURE_MODES'][0])

def feature_perm(src, d, name):
    """[R8] Bir veri setinin seçilen nitelikleri için giriş vektörü sırası."""
    n = len(src['features'])
    if name == 'column':
        return np.arange(n)
    if name == 'fscore':
        return np.asarray(src['fscore_order'])
    k = int(name.replace('random', ''))
    return np.random.RandomState(5000 + 100 * k + DOMAIN_NAMES.index(d)).permutation(n)

def activate_features(mode, name):
    """[R8] mode'un verisini, nitelik sütunları 'name' sırasına göre dizilmiş olarak etkinleştirir."""
    global DATA, XTE, XVA
    activate(mode)
    B = BUNDLES[mode]; D2 = {}
    for d in DOMAINS:
        src = B['DATA'][d]; p = feature_perm(src, d, name)
        full = np.concatenate([p, np.arange(len(p), CFG['N_FEATURES'])])
        D2[d] = dict(src)
        for key in ('Xtr', 'Xval', 'Xte'):
            D2[d][key] = np.ascontiguousarray(src[key][:, full])
        D2[d]['features'] = [src['features'][i] for i in p]
    DATA = D2
    XTE = np.vstack([DATA[d]['Xte'] for d in DOMAINS]); XVA = np.vstack([DATA[d]['Xval'] for d in DOMAINS])

def eval_set(split):
    return (XTE, YTE, DTE) if split == 'test' else (XVA, YVA, DVA)

def eval_novel(split):
    """[M1] test kümesinde: 20 özellikte train'de bulunmayan satırlar; doğrulamada yok."""
    return NOV if split == 'test' else None
print('✅ Hücre 2')


# ██████████████████████████████████████████████████████████████
# HÜCRE 3 — CLIENT ATAMASI, AKIŞ PLANI  [R1]
# ██████████████████████████████████████████████████████████████
CLIENT_ORDER = list(DOMAIN_NAMES)   # [R7] aktif veri seti sırası
FOG_MODE = 'contiguous'             # [R7] 'contiguous' | 'interleaved'

def make_clients(domains=None, n_edge=CFG['N_EDGE'], drift=False, seed=0):
    """[R7] Her veri setinin bölünmesi kendi üretecini kullanır (sıra değişince
    bir veri setinin client parçaları DEĞİŞMEZ). Her client'ın kalıcı kimliği sid,
    akış planı (kayıp/dropout) client sırasına değil sid'e bağlıdır."""
    domains = CLIENT_ORDER if domains is None else domains
    per = n_edge // len(domains)
    clients, drift_types = [], {}
    for d in domains:
        rng = np.random.RandomState(1000 + seed + 7919 * (DOMAIN_NAMES.index(d) + 1))
        X, y, t = DATA[d]['Xtr'], DATA[d]['ytr'], DATA[d]['ttr']
        order = rng.permutation(len(y))
        parts = np.array_split(order, per)
        held = None
        if drift:
            att = pd.Series(t[y == 1]).value_counts()
            att = att[att >= 30]
            held = att.index[len(att) // 2] if len(att) else None
            drift_types[d] = held
        for part, p in enumerate(parts):
            if drift and held is not None:
                late = p[t[p] == held]; early = p[t[p] != held]
                half = CFG['ROUNDS'] * CFG['RECORDS_PER_ROUND'] // 2
                early_part, rest = early[:half], early[half:]
                p = np.concatenate([early_part, rng.permutation(np.concatenate([late, rest]))])
            clients.append(dict(domain=d, X=X[p], y=y[p], part=part,
                                sid=100 * (DOMAIN_NAMES.index(d) + 1) + part))
    return clients, drift_types

def fog_groups(clients, n_fog=CFG['N_FOG']):
    """contiguous: client listesi sırayla ikiye bölünür (v4/v5 davranışı).
    interleaved: her veri setinin i'inci parçası fog (i mod n_fog)'a gider."""
    n = len(clients)
    if FOG_MODE == 'interleaved':
        return [[c for c in range(n) if clients[c]['part'] % n_fog == f] for f in range(n_fog)]
    return [list(a) for a in np.array_split(np.arange(n), n_fog)]

def stream_plan(seed, clients, rounds):
    """[R1] Her client için ayrı, sabit üreteç: paket kaybı maskesi ve dropout
    için uniform sayı. Yönteme, topolojiye ve ağ modeline bağlı DEĞİL."""
    k = CFG['RECORDS_PER_ROUND']; n_clients = len(clients)
    keep = np.zeros((rounds, n_clients, k), bool); u_drop = np.zeros((rounds, n_clients))
    for c in range(n_clients):
        rs = np.random.RandomState(100_000 + 997 * seed + clients[c]['sid'])
        keep[:, c, :] = rs.rand(rounds, k) >= CFG['PACKET_LOSS']
        u_drop[:, c] = rs.rand(rounds)
    return keep, u_drop
print('✅ Hücre 3')


# ██████████████████████████████████████████████████████████████
# HÜCRE 4 — MODEL
# ██████████████████████████████████████████████████████████████
class Net(nn.Module):
    """use_adapters=False → tek ortak giriş katmanı (v3/v4 modeliyle aynı).
    forward'a domain olarak bir dizi verilirse (karışık batch) her örnek kendi
    domain'inin adapter'ından geçer."""
    def __init__(self, domains, use_adapters, d_in=CFG['N_FEATURES'], h=CFG['HIDDEN']):
        super().__init__()
        keys = list(domains) if use_adapters else ['shared']
        self.use_adapters, self.h = use_adapters, h
        self.adapters = nn.ModuleDict({k: nn.Sequential(nn.Linear(d_in, h), nn.LayerNorm(h),
                                                        nn.ReLU(), nn.Dropout(0.3)) for k in keys})
        self.body = nn.Sequential(nn.Linear(h, h // 2), nn.LayerNorm(h // 2), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(h // 2, 2))
    def forward(self, x, domain):
        if not self.use_adapters:
            return self.body(self.adapters['shared'](x))
        if isinstance(domain, str):
            return self.body(self.adapters[domain](x))
        domain = np.asarray(domain)
        parts, order = [], []
        for d in np.unique(domain):
            ii = np.where(domain == d)[0]
            parts.append(self.adapters[d](x[torch.from_numpy(ii)])); order.append(ii)
        h = torch.cat(parts)
        inv = torch.from_numpy(np.argsort(np.concatenate(order)))
        return self.body(h[inv])

def norm_keys(model):
    ks = []
    for n, m in model.named_modules():
        if isinstance(m, nn.LayerNorm):
            ks += [f'{n}.weight', f'{n}.bias']
    return set(ks)

def keyset(model, part, domain=None):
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
print('✅ Hücre 4')


# ██████████████████████████████████████████████████████████████
# HÜCRE 5 — AĞ MODELİ, METRİKLER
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
        out[m] = model(torch.from_numpy(X[m]), str(d)).argmax(1).numpy()
    return out

def full_metrics(Y, D, pred, nov=None):
    res = metrics(Y, pred)
    if nov is not None:                               # [M1] kopyasız test alt kümesi
        res['n_novel'] = int(nov.sum())
        if nov.any():
            mn = metrics(Y[nov], pred[nov])
            res.update(acc_novel=mn['acc'], bacc_novel=mn['bacc'], f1_macro_novel=mn['f1_macro'], mcc_novel=mn['mcc'])
    for d in DOMAINS:
        m = D == d
        if m.sum():
            res[f'acc_{d}'] = accuracy_score(Y[m], pred[m])
            res[f'f1m_{d}'] = f1_score(Y[m], pred[m], average='macro', zero_division=0)
    pr, rc, f1, _ = precision_recall_fscore_support(Y, pred, labels=[0, 1], zero_division=0)
    res.update(prec_normal=pr[0], rec_normal=rc[0], f1_normal=f1[0],
               prec_attack=pr[1], rec_attack=rc[1], f1_attack=f1[1])
    return res

def majority():
    m = {d: float(max(DATA[d]['yte'].mean(), 1 - DATA[d]['yte'].mean())) for d in DOMAINS}
    m['GLOBAL'] = float(max(YTE.mean(), 1 - YTE.mean()))
    return m
print('✅ Hücre 5')


# ██████████████████████████████████████████████████████████████
# HÜCRE 6 — FL SİMÜLASYONU, LOCAL, MERKEZİ  [R1, R4]
# ██████████████████████████████████████████████████████████████
ALGOS = {
    'FedAvg'   : ('fedavg', False, 'sgd',  False),
    'FedProx'  : ('fedavg', False, 'sgd',  True),
    'Streaming': ('fedavg', False, 'adam', False),
    'FedBN'    : ('fedbn',  False, 'sgd',  False),
    'HFL-DA'   : ('da',     True,  'sgd',  False),
}

def class_weights(y, on=True):
    c = np.bincount(y, minlength=2)
    if not on or c.min() == 0:
        return torch.ones(2)
    return torch.tensor([len(y) / (2.0 * c[0]), len(y) / (2.0 * c[1])], dtype=torch.float32)

def local_update(model, opt, X, y, domain, steps, prox_ref, cw_on, bs=None):
    """domain: str (tek domain) ya da dizi (karışık batch, merkezi model)."""
    model.train()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    lossf = nn.CrossEntropyLoss(weight=class_weights(y, cw_on))
    bs = min(bs or CFG['BATCH'], len(y))
    for _ in range(steps):
        idx = torch.randperm(len(y))[:bs]
        dom = domain if isinstance(domain, str) else domain[idx.numpy()]
        opt.zero_grad()
        loss = lossf(model(Xt[idx], dom), yt[idx])
        if prox_ref is not None:
            loss = loss + CFG['FEDPROX_MU'] / 2 * sum(((p - prox_ref[n]) ** 2).sum()
                                                       for n, p in model.named_parameters() if n in prox_ref)
        loss.backward(); opt.step()

def make_opt(model, optname, lr):
    if optname == 'adam':
        return torch.optim.Adam(model.parameters(), lr=lr)
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)

def _members(clients):
    mem = defaultdict(list)
    for i, c in enumerate(clients):
        mem[c['domain']].append(i)
    return mem

def n_members(clients):
    return max(len(v) for v in _members(clients).values())

def predict_global(models, clients, X, D, j=0):
    """[M2] Her test örneği kendi domain'inin j'inci client modeliyle tahmin edilir
    (j, o domain'in client sayısına göre mod alınır). Görülmemiş domain (LODO):
    j'inci client modeli (paylaşılan giriş katmanı)."""
    out = np.empty(len(X), dtype=np.int64)
    mem = _members(clients)
    for d in np.unique(D):
        m = D == d
        mdl = models[mem[d][j % len(mem[d])]] if d in mem else models[j % len(models)]
        key = str(d) if mdl.use_adapters else 'shared'
        if mdl.use_adapters and key not in mdl.adapters:
            raise ValueError(f'{d} için adapter yok')
        mdl.eval()
        with torch.no_grad():
            out[m] = mdl(torch.from_numpy(X[m]), key).argmax(1).numpy()
    return out

def eval_global(models, clients, X, Y, D, nov=None):
    """[M2] Metrikler her domain'in bütün client modelleriyle hesaplanır ve ortalaması
    alınır. Client'ları aynı modeli taşıyan yöntemlerde (FedAvg, HFL-DA ...) sonuç
    tek modelle ölçülenle aynıdır; LocalOnly ve FedBN'de iki client da ölçülür."""
    rs = [full_metrics(Y, D, predict_global(models, clients, X, D, j), nov) for j in range(n_members(clients))]
    keys = [k for k in rs[0] if all(k in r for r in rs)]
    return {k: float(np.mean([r[k] for r in rs])) for k in keys}

def run_fl(algo, arch, clients, seed, lr, rounds=None, window=None, steps_mode='per_window',
           fixed_steps=12, cw_on=True, dropout=None, track_type=None, eval_domains=None, split='test'):
    set_seed(seed)                                   # torch: init + mini-batch sırası
    net_rng = np.random.RandomState(300_000 + seed)  # [R1] sadece ağ gecikmesi
    trn_rng = np.random.RandomState(200_000 + seed)  # [R1] sadece fixed_steps örneklemesi
    agg, use_ad, optname, prox = ALGOS[algo]
    rounds = rounds or CFG['ROUNDS']; W = window or CFG['WINDOW']
    p_drop = CFG['CLIENT_DROPOUT'] if dropout is None else dropout
    doms = sorted(set(c['domain'] for c in clients))
    glob_model = Net(doms, use_ad)
    n = len(clients)
    keep_plan, u_drop = stream_plan(seed, clients, rounds)
    models = [copy.deepcopy(glob_model) for _ in range(n)]
    opts = [make_opt(m, optname, lr) for m in models]
    fogs = fog_groups(clients)
    nk = norm_keys(glob_model)
    sd0 = glob_model.state_dict()
    if agg == 'fedavg':
        cloud_keys = keyset(glob_model, 'all')
    elif agg == 'fedbn':
        cloud_keys = [k for k in keyset(glob_model, 'all') if k not in nk]
    else:
        cloud_keys = keyset(glob_model, 'body')
    up_keys = lambda c: cloud_keys + (keyset(glob_model, 'adapter', clients[c]['domain']) if agg == 'da' else [])
    ptr = [0] * n; buf = [[] for _ in range(n)]
    bytes_up = defaultdict(int); bytes_down = defaultdict(int)
    lat_hist, lost_records, drop_events, type_curve = [], 0, 0, []

    for r in range(rounds):
        online, weights = [], {}
        for c in range(n):
            cl = clients[c]; k = CFG['RECORDS_PER_ROUND']
            idx = np.arange(ptr[c], ptr[c] + k) % len(cl['y']); ptr[c] += k
            keep = keep_plan[r, c]; lost_records += int((~keep).sum())
            buf[c].extend(idx[keep].tolist())
            if u_drop[r, c] < p_drop:
                drop_events += 1; continue
            used = 0
            ref = {kk: v.detach().clone() for kk, v in models[c].named_parameters()} if prox else None
            if steps_mode == 'per_window':
                while len(buf[c]) >= W:
                    win = buf[c][:W]; buf[c] = buf[c][W:]
                    local_update(models[c], opts[c], cl['X'][win], cl['y'][win], cl['domain'],
                                 CFG['LOCAL_EPOCHS'], ref, cw_on); used += len(win)
            else:
                if len(buf[c]) >= W:
                    data = np.array(buf[c]); buf[c] = []
                    for _ in range(fixed_steps):
                        b = trn_rng.choice(data, W, replace=len(data) < W)
                        local_update(models[c], opts[c], cl['X'][b], cl['y'][b], cl['domain'],
                                     1, ref, cw_on, bs=W)
                    used += len(data)
            if used > 0:
                online.append(c); weights[c] = used

        t_round = 0.0
        if online:
            sd_c = {c: models[c].state_dict() for c in online}
            if arch == 'flat':
                ups = []
                for c in online:
                    b = nbytes(up_keys(c), sd0); bytes_up['edge_cloud'] += b
                    ups.append(link_time(net_rng, 'edge_cloud', b, len(online), NET['cloud_ingress_mbps']))
                new = avg_states([sd_c[c] for c in online], [weights[c] for c in online], cloud_keys)
                ad_new = {}
                if agg == 'da':
                    for d in doms:
                        cs = [c for c in online if clients[c]['domain'] == d]
                        if cs:
                            ad_new.update(avg_states([sd_c[c] for c in cs], [weights[c] for c in cs],
                                                     keyset(glob_model, 'adapter', d)))
                downs = []
                for c in range(n):
                    upd = dict(new)
                    if agg == 'da':
                        ks = keyset(glob_model, 'adapter', clients[c]['domain'])
                        upd.update({k: v for k, v in ad_new.items() if k in ks})
                    b = nbytes(list(upd.keys()), sd0); bytes_down['edge_cloud'] += b
                    downs.append(link_time(net_rng, 'edge_cloud', b))
                    models[c].load_state_dict({**models[c].state_dict(), **upd})
                t_round = max(ups) + max(downs)
            else:
                fog_states, fog_w, t_up_fog = {}, {}, []
                for f, g in enumerate(fogs):
                    on = [c for c in g if c in online]
                    if not on:
                        continue
                    tf = []
                    for c in on:
                        b = nbytes(up_keys(c), sd0); bytes_up['edge_fog'] += b
                        tf.append(link_time(net_rng, 'edge_fog', b, len(on), NET['fog_ingress_mbps']))
                    fog_states[f] = avg_states([sd_c[c] for c in on], [weights[c] for c in on], cloud_keys)
                    if agg == 'da':
                        for d in doms:
                            cs = [c for c in on if clients[c]['domain'] == d]
                            if cs:
                                fog_states[f].update(avg_states([sd_c[c] for c in cs], [weights[c] for c in cs],
                                                                keyset(glob_model, 'adapter', d)))
                    fog_w[f] = sum(weights[c] for c in on)
                    t_up_fog.append(max(tf))
                fl = list(fog_states)
                t_fc = []
                for f in fl:
                    b = nbytes(cloud_keys, sd0); bytes_up['fog_cloud'] += b
                    t_fc.append(link_time(net_rng, 'fog_cloud', b, len(fl), NET['cloud_ingress_mbps']))
                new = avg_states([fog_states[f] for f in fl], [fog_w[f] for f in fl], cloud_keys)
                t_cf, t_fe = [], []
                for f, g in enumerate(fogs):
                    b = nbytes(cloud_keys, sd0); bytes_down['cloud_fog'] += b
                    t_cf.append(link_time(net_rng, 'fog_cloud', b))
                    for c in g:
                        upd = dict(new)
                        if agg == 'da' and f in fog_states:
                            ks = keyset(glob_model, 'adapter', clients[c]['domain'])
                            upd.update({k: v for k, v in fog_states[f].items() if k in ks})
                        b2 = nbytes(list(upd.keys()), sd0); bytes_down['fog_edge'] += b2
                        t_fe.append(link_time(net_rng, 'edge_fog', b2))
                        models[c].load_state_dict({**models[c].state_dict(), **upd})
                t_round = max(t_up_fog) + max(t_fc) + max(t_cf) + max(t_fe)
        lat_hist.append(t_round * 1000)

        if track_type is not None:      # drift: round round recall
            rec = []
            for d, tt in track_type.items():
                if tt is None:
                    continue
                tmask = DATA[d]['tte'] == tt
                if tmask.sum():
                    Dm = np.array([d] * int(tmask.sum()))
                    rec.append(float(np.mean([predict_global(models, clients, DATA[d]['Xte'][tmask], Dm, j).mean()
                                              for j in range(n_members(clients))])))   # [M2]
            type_curve.append(float(np.mean(rec)) if rec else np.nan)

    X_, Y_, D_ = eval_set(split); NV = eval_novel(split)
    mask = np.isin(D_, eval_domains) if eval_domains is not None else np.ones(len(Y_), bool)
    res = eval_global(models, clients, X_[mask], Y_[mask], D_[mask], None if NV is None else NV[mask])   # [M2]
    tot = lambda dct: sum(dct.values()) / 2 ** 20
    res.update(
        bw_total_MiB=tot(bytes_up) + tot(bytes_down),
        bw_cloud_MiB=(bytes_up['fog_cloud'] + bytes_down['cloud_fog'] + bytes_up['edge_cloud'] + bytes_down['edge_cloud']) / 2 ** 20,
        bw_edgefog_MiB=(bytes_up['edge_fog'] + bytes_down['fog_edge']) / 2 ** 20,
        lat_ms_mean=float(np.mean(lat_hist)), lat_ms_median=float(np.median(lat_hist)),
        client_dropout_events=drop_events, lost_records=lost_records, type_curve=type_curve)
    return res

def run_local_only(clients, seed, lr, split='test'):
    """Her client sadece kendi akışıyla (iletişim yok, dolayısıyla dropout yok)."""
    set_seed(seed)
    n = len(clients); keep_plan, _ = stream_plan(seed, clients, CFG['ROUNDS'])
    doms = sorted(set(c['domain'] for c in clients))
    models = [Net(doms, False) for _ in clients]
    opts = [make_opt(m, 'sgd', lr) for m in models]
    ptr = [0] * n; buf = [[] for _ in clients]
    for r in range(CFG['ROUNDS']):
        for c, cl in enumerate(clients):
            k = CFG['RECORDS_PER_ROUND']; idx = np.arange(ptr[c], ptr[c] + k) % len(cl['y']); ptr[c] += k
            buf[c].extend(idx[keep_plan[r, c]].tolist())
            while len(buf[c]) >= CFG['WINDOW']:
                w = buf[c][:CFG['WINDOW']]; buf[c] = buf[c][CFG['WINDOW']:]
                local_update(models[c], opts[c], cl['X'][w], cl['y'][w], cl['domain'], CFG['LOCAL_EPOCHS'], None, True)
    X_, Y_, D_ = eval_set(split)
    res = eval_global(models, clients, X_, Y_, D_, eval_novel(split))                     # [M2]
    res.update(bw_total_MiB=0.0, bw_cloud_MiB=0.0, bw_edgefog_MiB=0.0, lat_ms_mean=0.0)
    return res

CENTRAL = {   # name : (mode, use_adapters)
    'Central_seq_shared'      : ('sequential', False),   # v4 yöntemi (sadece karşılaştırma)
    'Central_seq_adapters'    : ('sequential', True),
    'Central_mixed_shared'    : ('mixed',      False),   # [R4] düzeltilmiş akış merkezi
    'Central_mixed_adapters'  : ('mixed',      True),
    'Central_offline_shared'  : ('offline',    False),   # [R4] klasik üst sınır
    'Central_offline_adapters': ('offline',    True),
}

def run_centralized(name, seed, lr, split='test'):
    mode, use_ad = CENTRAL[name]
    set_seed(seed)
    clients, _ = make_clients(seed=seed)
    n = len(clients); keep_plan, _ = stream_plan(seed, clients, CFG['ROUNDS'])
    doms = sorted(DOMAINS)
    model = Net(doms, use_ad); opt = make_opt(model, 'sgd', lr)
    W, k = CFG['WINDOW'], CFG['RECORDS_PER_ROUND']
    pool_rng = np.random.RandomState(400_000 + seed)
    steps = 0
    if mode == 'offline':
        X = np.vstack([DATA[d]['Xtr'] for d in doms]); y = np.hstack([DATA[d]['ytr'] for d in doms])
        D = np.hstack([[d] * len(DATA[d]['ytr']) for d in doms])
        model.train(); lossf = nn.CrossEntropyLoss(weight=class_weights(y))
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
        for ep in range(CFG['OFFLINE_EPOCHS']):
            perm = pool_rng.permutation(len(y))
            for s in range(0, len(y), CFG['OFFLINE_BATCH']):
                b = perm[s:s + CFG['OFFLINE_BATCH']]
                opt.zero_grad(); lossf(model(Xt[b], D[b]), yt[b]).backward(); opt.step(); steps += 1
    else:
        ptr = [0] * n; buf = [[] for _ in clients]; pool = []
        for r in range(CFG['ROUNDS']):
            for c, cl in enumerate(clients):
                idx = np.arange(ptr[c], ptr[c] + k) % len(cl['y']); ptr[c] += k
                kept = idx[keep_plan[r, c]].tolist()
                if mode == 'sequential':
                    buf[c].extend(kept)
                    while len(buf[c]) >= W:
                        w = buf[c][:W]; buf[c] = buf[c][W:]
                        local_update(model, opt, cl['X'][w], cl['y'][w], cl['domain'], CFG['LOCAL_EPOCHS'], None, True)
                        steps += CFG['LOCAL_EPOCHS']
                else:
                    pool.extend((c, i) for i in kept)
            if mode == 'mixed':
                # o round'a gelen bütün kayıtlar karıştırılır; aynı pencere/adım bütçesi
                pool = [pool[j] for j in pool_rng.permutation(len(pool))]
                while len(pool) >= W:
                    win, pool = pool[:W], pool[W:]
                    Xw = np.stack([clients[c]['X'][i] for c, i in win])
                    yw = np.array([clients[c]['y'][i] for c, i in win])
                    Dw = np.array([clients[c]['domain'] for c, _ in win])
                    local_update(model, opt, Xw, yw, Dw, CFG['LOCAL_EPOCHS'], None, True)
                    steps += CFG['LOCAL_EPOCHS']
    X_, Y_, D_ = eval_set(split)
    res = full_metrics(Y_, D_, predict(model, X_, D_), eval_novel(split))
    res.update(bw_total_MiB=np.nan, bw_cloud_MiB=np.nan, bw_edgefog_MiB=np.nan, lat_ms_mean=np.nan,
               sgd_steps=steps)
    return res
print('✅ Hücre 6')


# ██████████████████████████████████████████████████████████████
# HÜCRE 7 — ÖĞRENME ORANI SEÇİMİ, HER YÖNTEM AYRI  [R2]
# ██████████████████████████████████████████████████████████████
def val_score(method, lr):
    sc = []
    for s in CFG['TUNE_SEEDS']:
        if method in ALGOS:
            cl, _ = make_clients(seed=s); r = run_fl(method, 'hier', cl, s, lr, split='val')
        elif method == 'Local':
            cl, _ = make_clients(seed=s); r = run_local_only(cl, s, lr, split='val')
        else:
            r = run_centralized(method, s, lr, split='val')
        sc.append(r['f1_macro'])
    return float(np.mean(sc))

def tune(mode):
    # [v6] Yalnızca bu sürümün kendi klasöründeki seçim okunur. N-BaIoT örneği ve
    # strict sütunları değiştiği için doğrulama kümesi de değişti; v5'in
    # öğrenme oranlarını kullanmak yanlış olurdu.
    path = f'{RESULTS_DIR}/best_lr_{mode}.json'
    if RESUME and os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        if saved.get('_grid') == CFG['LR_GRID'] and saved.get('_quick') == QUICK:
            CFG['FEDPROX_MU'] = saved['_mu']
            print(f'  [{mode}] lr seçimi dosyadan okundu: {path}')
            return {k: v for k, v in saved.items() if not k.startswith('_')}, saved.get('_lines', [])
    path = f'{RESULTS_DIR}/best_lr_{mode}.json'
    best, lines = {}, []
    for m in list(ALGOS) + ['Local'] + list(CENTRAL):
        scores = {lr: val_score(m, lr) for lr in CFG['LR_GRID']}
        best[m] = max(scores, key=scores.get)
        edge = ' (ızgara ucunda!)' if best[m] in (CFG['LR_GRID'][0], CFG['LR_GRID'][-1]) else ''
        ln = f"  [{mode}] {m:<25} " + ' | '.join(f'{k}: {v:.4f}' for k, v in scores.items()) + f'  → {best[m]}{edge}'
        print(ln); lines.append(ln)
    mu_scores = {}
    for mu in CFG['MU_GRID']:
        CFG['FEDPROX_MU'] = mu; mu_scores[mu] = val_score('FedProx', best['FedProx'])
    CFG['FEDPROX_MU'] = max(mu_scores, key=mu_scores.get)
    ln = f"  [{mode}] FedProx μ " + ' | '.join(f'{k}: {v:.4f}' for k, v in mu_scores.items()) + f"  → {CFG['FEDPROX_MU']}"
    print(ln); lines.append(ln)
    with open(path, 'w') as f:
        json.dump({**best, '_mu': CFG['FEDPROX_MU'], '_grid': CFG['LR_GRID'], '_quick': QUICK, '_lines': lines}, f)
    return best, lines
print('✅ Hücre 7')


# ██████████████████████████████████████████████████████████████
# HÜCRE 8 — ANA DENEYLER (her özellik modu için, 10 seed)
# ██████████████████████████████████████████████████████████████
SCEN = [('FedAvg', 'flat'), ('FedAvg', 'hier'), ('FedProx', 'hier'), ('Streaming', 'hier'),
        ('FedBN', 'hier'), ('HFL-DA', 'flat'), ('HFL-DA', 'hier')]
RESULTS = {}   # mode → dict(MAIN, BEST_LR, MU, LR_LINES, MAJORITY)

for mode in CFG['FEATURE_MODES']:
    activate(mode)
    print('=' * 70); print(f'  MOD: {mode} | öğrenme oranı seçimi (doğrulama macro-F1)'); print('=' * 70)
    BEST_LR, lr_lines = tune(mode)
    path = f'{RESULTS_DIR}/main_results_{mode}.csv'
    prev = pd.read_csv(path) if (RESUME and os.path.exists(path)) else pd.DataFrame()
    done = set(prev.seed.unique()) if len(prev) else set()
    rows = prev.to_dict('records') if len(prev) else []
    print(f'  [{mode}] ANA DENEYLER ({len(CFG["MAIN_SEEDS"])} seed; tamamlanmış: {sorted(done)})')
    for s in CFG['MAIN_SEEDS']:
        if s in done:
            continue
        cl, _ = make_clients(seed=s)
        for a, arch in SCEN:
            r = run_fl(a, arch, cl, s, BEST_LR[a])
            rows.append(dict(scenario=f'{a}_{arch}', seed=s, **{k: v for k, v in r.items() if k != 'type_curve'}))
        rows.append(dict(scenario='LocalOnly', seed=s, **run_local_only(cl, s, BEST_LR['Local'])))
        for cname in CENTRAL:
            rows.append(dict(scenario=cname, seed=s, **run_centralized(cname, s, BEST_LR[cname])))
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f'   seed {s} tamam')
    RESULTS[mode] = dict(MAIN=pd.DataFrame(rows), BEST_LR=BEST_LR, MU=CFG['FEDPROX_MU'],
                         LR_LINES=lr_lines, MAJORITY=majority())
print('✅ Hücre 8')


# ██████████████████████████████████████████████████████████████
# HÜCRE 9 — İSTATİSTİK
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
    lo = d.mean() - tc * se if n > 1 else d.mean(); hi = d.mean() + tc * se if n > 1 else d.mean()
    return d.mean(), lo, hi, p, p_tost

PAIRS = [('FedAvg_hier', 'FedAvg_flat'), ('HFL-DA_hier', 'HFL-DA_flat'), ('HFL-DA_hier', 'FedAvg_hier'),
         ('HFL-DA_hier', 'FedBN_hier'), ('FedProx_hier', 'FedAvg_hier'), ('Streaming_hier', 'FedAvg_hier'),
         ('HFL-DA_hier', 'LocalOnly'), ('HFL-DA_hier', 'Central_mixed_adapters'),
         ('FedAvg_hier', 'Central_mixed_shared'), ('Central_mixed_shared', 'Central_seq_shared'),
         ('Central_mixed_adapters', 'Central_seq_adapters')]

def stat_lines(MAIN):
    L = []; alpha_b = 0.05 / len(PAIRS)
    for metric in ['acc', 'f1_macro'] + (['f1_macro_novel'] if 'f1_macro_novel' in MAIN else []):
        for a, b in PAIRS:
            A = MAIN[MAIN.scenario == a].sort_values('seed')[metric].values
            B = MAIN[MAIN.scenario == b].sort_values('seed')[metric].values
            if len(A) != len(B) or not len(A):
                continue
            md, lo, hi, p, pt = paired(A, B)
            L.append(f"{metric:<8} {a} − {b}: Δ={md*100:+.2f} puan [%95 GA {lo*100:+.2f}, {hi*100:+.2f}] "
                     f"p={p:.4f} ({'anlamlı' if p < alpha_b else 'anlamlı değil'} @α={alpha_b:.4f}) | "
                     f"TOST(±{CFG['TOST_MARGIN']*100:.0f}) p={pt:.4f} → {'EŞDEĞER' if pt < alpha_b else 'eşdeğerlik gösterilemedi'}")   # eşdeğerlik de Bonferroni eşiğiyle
    # [K4] flat varyantların hier ile gerçekten aynı olduğu kontrol edilir; değilse uyarılır
    same = True
    for a in ['FedAvg', 'HFL-DA']:
        f_ = MAIN[MAIN.scenario == f'{a}_flat'].sort_values('seed').f1_macro.values
        h_ = MAIN[MAIN.scenario == f'{a}_hier'].sort_values('seed').f1_macro.values
        if len(f_) and (len(f_) != len(h_) or not np.allclose(f_, h_)):
            same = False
            L.append(f"⚠️  {a}_flat ile {a}_hier aynı değil (en büyük |ΔF1m| = {np.abs(f_ - h_).max()*100:.3f} puan; "
                     f"kayan nokta yuvarlaması, yüksek öğrenme oranında round'lar boyunca büyür).")
    why = ('FedAvg_flat ve HFL-DA_flat hier ile aynı olduğu için hariç' if same else
           'flat varyantlar hier ile matematiksel olarak aynı modeli verir; farklar yalnız yuvarlamadan, hariç')
    # [M3] eşleştirilmiş tasarım: aynı seed'ler → tekrarlı ölçüm ANOVA + Friedman
    W_ = (MAIN[MAIN.scenario.isin(ANOVA_SCEN)]
          .pivot_table(index='seed', columns='scenario', values='f1_macro')
          .reindex(columns=ANOVA_SCEN).dropna())
    if len(W_) > 1 and W_.shape[1] > 1:
        long = W_.reset_index().melt(id_vars='seed', var_name='method', value_name='f1')
        try:
            from statsmodels.stats.anova import AnovaRM
            t_ = AnovaRM(long, 'f1', 'seed', within=['method']).fit().anova_table
            L.append(f"Tekrarlı ölçüm ANOVA (macro-F1, {W_.shape[1]} FL yöntemi: {', '.join(ANOVA_SCEN)}; seed = blok; {why}): "
                     f"F({t_['Num DF'].iloc[0]:.0f}, {t_['Den DF'].iloc[0]:.0f}) = {t_['F Value'].iloc[0]:.4f}, "
                     f"p = {t_['Pr > F'].iloc[0]:.3e}")
        except Exception as e:                                  # statsmodels yoksa
            L.append(f"Tekrarlı ölçüm ANOVA hesaplanamadı ({e}); Friedman testine bakın.")
        chi, p_fr = stats.friedmanchisquare(*[W_[c].values for c in ANOVA_SCEN])
        L.append(f"Friedman (macro-F1, aynı {W_.shape[1]} yöntem, {len(W_)} seed): χ²({W_.shape[1] - 1}) = {chi:.4f}, p = {p_fr:.3e}")
        F_, p_an = stats.f_oneway(*[W_[c].values for c in ANOVA_SCEN])
        L.append(f"(Karşılaştırma için, eşleştirmeyi yok sayan one-way ANOVA: "
                 f"F({W_.shape[1] - 1}, {W_.size - W_.shape[1]}) = {F_:.4f}, p = {p_an:.3e})")
    return L

for mode in CFG['FEATURE_MODES']:
    RESULTS[mode]['STAT'] = stat_lines(RESULTS[mode]['MAIN'])
    print(f'[{mode}]'); print('\n'.join(RESULTS[mode]['STAT']))
print('✅ Hücre 9')


# ██████████████████████████████████████████████████████████████
# HÜCRE 10 — ABLATION, PENCERE, DRIFT (EXTRA_MODE özellik kümesinde)
# ██████████████████████████████████████████████████████████████
activate(CFG['EXTRA_MODE'])
BEST_LR = RESULTS[MODE]['BEST_LR']; CFG['FEDPROX_MU'] = RESULTS[MODE]['MU']

def resumable(name, seeds, fn):
    path = f'{RESULTS_DIR}/{name}_{MODE}.csv'
    prev = pd.read_csv(path) if (RESUME and os.path.exists(path)) else pd.DataFrame()
    done = set(prev.seed.unique()) if len(prev) else set()
    rows = prev.to_dict('records') if len(prev) else []
    for s in seeds:
        if s in done:
            continue
        rows.extend(fn(s)); pd.DataFrame(rows).to_csv(path, index=False)
        print(f'   {name} seed {s} tamam')
    return pd.DataFrame(rows)

def abl_seed(s):
    out = []
    cl, _ = make_clients(seed=s)
    for name, kw in [('Full (HFL-DA, hier)', dict(algo='HFL-DA', arch='hier')),
                     ('No class weighting', dict(algo='HFL-DA', arch='hier', cw_on=False)),
                     ('No hierarchy (flat)', dict(algo='HFL-DA', arch='flat')),
                     ('No adapters (=FedAvg hier)', dict(algo='FedAvg', arch='hier')),
                     ('No client dropout', dict(algo='HFL-DA', arch='hier', dropout=0.0))]:
        a = kw.pop('algo'); arch = kw.pop('arch')
        r = run_fl(a, arch, cl, s, BEST_LR[a], **kw)
        out.append(dict(config=name, seed=s, acc=r['acc'], f1_macro=r['f1_macro'], bacc=r['bacc']))
    for d in DOMAINS:
        cl1, _ = make_clients([d], seed=s)
        r_in = run_fl('HFL-DA', 'hier', cl1, s, BEST_LR['HFL-DA'], eval_domains=[d])
        r_glob = run_fl('FedAvg', 'hier', cl1, s, BEST_LR['FedAvg'])
        out.append(dict(config=f'Single-domain {d}', seed=s, acc=r_glob['acc'], f1_macro=r_glob['f1_macro'],
                        bacc=r_glob['bacc'], acc_in_domain=r_in['acc'], f1m_in_domain=r_in['f1_macro']))
    for d in DOMAINS:
        rest = [x for x in DOMAINS if x != d]
        n_e = (CFG['N_EDGE'] // len(rest)) * len(rest)
        clL, _ = make_clients(rest, n_edge=n_e, seed=s)
        r = run_fl('FedAvg', 'hier', clL, s, BEST_LR['FedAvg'], eval_domains=[d])
        out.append(dict(config=f'LODO held-out {d}', seed=s, acc=r['acc'], f1_macro=r['f1_macro'], bacc=r['bacc']))
    return out

def win_seed(s):
    out = []
    cl, _ = make_clients(seed=s)
    for Wv in [5, 10, 20, 30, 50]:
        for mode_ in ['per_window', 'fixed_steps']:
            r = run_fl('HFL-DA', 'hier', cl, s, BEST_LR['HFL-DA'], window=Wv, steps_mode=mode_)
            out.append(dict(W=Wv, mode=mode_, seed=s, acc=r['acc'], f1_macro=r['f1_macro']))
    return out

def drift_seed(s):
    out = []
    cl, held = make_clients(drift=True, seed=s)
    for a in ['FedAvg', 'Streaming', 'HFL-DA']:
        r = run_fl(a, 'hier', cl, s, BEST_LR[a], track_type=held)
        tc = np.array(r['type_curve']); half = CFG['ROUNDS'] // 2
        out.append(dict(algo=a, seed=s, held_types=json.dumps(held), recall_before=np.nanmean(tc[:half]),
                        recall_after=np.nanmean(tc[half:]), recall_final=tc[-1], acc=r['acc'], f1_macro=r['f1_macro']))
    return out

if CFG['RUN_EXTRA']:
    print('=' * 70); print(f'  ABLATION / PENCERE / DRIFT  (mod: {MODE})'); print('=' * 70)
    ABL = resumable('ablation', CFG['ABL_SEEDS'], abl_seed)
    WIN = resumable('window', CFG['ABL_SEEDS'], win_seed)
    DRIFT = resumable('drift', CFG['ABL_SEEDS'], drift_seed)

# ── [R7] VERİ SETİ SIRASI / FOG ATAMASI DENEYİ ──
def set_order(name):
    global CLIENT_ORDER, FOG_MODE
    CLIENT_ORDER, FOG_MODE = list(ORDERS[name][0]), ORDERS[name][1]

def order_seed_fn(oname):
    def fn(s):
        set_order(oname); out = []
        cl, _ = make_clients(seed=s)
        fogs = fog_groups(cl)
        fog_desc = ' / '.join('+'.join(f"{cl[c]['domain']}#{cl[c]['part']}" for c in g) for g in fogs)
        for a, arch in ORDER_SCEN:
            r = run_fl(a, arch, cl, s, BEST_LR[a])
            out.append(dict(order=oname, scenario=f'{a}_{arch}', seed=s, fogs=fog_desc,
                            **{k: v for k, v in r.items() if k != 'type_curve'}))
        for cname in ORDER_CENTRAL:
            out.append(dict(order=oname, scenario=cname, seed=s, fogs=fog_desc,
                            **run_centralized(cname, s, BEST_LR[cname])))
        return out
    return fn

print('=' * 70); print(f'  SIRA / FOG ATAMASI DENEYİ (mod: {MODE})'); print('=' * 70)
ORD = []
for oname in ORDERS:
    ORD.append(resumable(f'order_{oname}', CFG['ORDER_SEEDS'], order_seed_fn(oname)))
ORD = pd.concat(ORD, ignore_index=True)
set_order('v4_order')

# ── [R8] NİTELİK SIRASI SHUFFLE DENEYİ ──
def feat_seed_fn(fname):
    def fn(s):
        activate_features(CFG['EXTRA_MODE'], fname); out = []
        cl, _ = make_clients(seed=s)
        for a, arch in FEAT_SCEN:
            r = run_fl(a, arch, cl, s, BEST_LR[a])
            out.append(dict(forder=fname, scenario=f'{a}_{arch}', seed=s, **{k: v for k, v in r.items() if k != 'type_curve'}))
        out.append(dict(forder=fname, scenario='LocalOnly', seed=s, **run_local_only(cl, s, BEST_LR['Local'])))
        for cname in FEAT_CENTRAL:
            out.append(dict(forder=fname, scenario=cname, seed=s, **run_centralized(cname, s, BEST_LR[cname])))
        return out
    return fn

print('=' * 70); print(f'  NİTELİK SIRASI SHUFFLE DENEYİ (mod: {MODE})'); print('=' * 70)
FEAT = []; FEAT_LISTS = {}
for fname in FEATURE_ORDERS:
    activate_features(CFG['EXTRA_MODE'], fname)
    FEAT_LISTS[fname] = {d: list(DATA[d]['features']) for d in DOMAINS}
    FEAT.append(resumable(f'feat_{fname}', CFG['ORDER_SEEDS'], feat_seed_fn(fname)))
FEAT = pd.concat(FEAT, ignore_index=True)
activate(CFG['EXTRA_MODE'])
print('✅ Hücre 10')


# ██████████████████████████████████████████████████████████████
# HÜCRE 11 — ÖZET RAPOR v7 (bunu kopyalayıp gönderin)
# ██████████████████████████████████████████████████████████████
def ms(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return f'{x.mean():.4f} ± {x.std(ddof=1):.4f}' if len(x) > 1 else (f'{x[0]:.4f}' if len(x) else '—')

out = []; P = out.append
P('=' * 100); P('ÖZET RAPOR — v7'); P('=' * 100)
P('CFG: ' + json.dumps({k: v for k, v in CFG.items() if k != 'FEDPROX_MU'}, ensure_ascii=False))
P('NET: ' + json.dumps(NET))
P('\n[N-BaIoT] ÖRNEKLEME [K7]: ' + json.dumps(NBAIOT_INFO, ensure_ascii=False))
P(f"[K8] TEKRAR AYIKLAMA (bölmeden önce: {CFG['DEDUP_BEFORE_SPLIT']}): " + json.dumps(DEDUP_INFO, ensure_ascii=False))
P(f'VERİ PARMAK İZİ: {FINGERPRINT}')
P('\n[T1] SALDIRI PAYI (Tablo 1 için) [K1]')
P(f"{'mod':<8}{'veri seti':<11}{'train':>9}{'val':>9}{'test (kopyalar atılmadan)':>28}{'test (kullanılan)':>20}{'test satırı':>13}")
for mode in CFG['FEATURE_MODES']:
    for d in BUNDLES[mode]['DOMAINS']:
        r_ = BUNDLES[mode]['LEAK'][d]
        P(f"{mode:<8}{d:<11}{r_['attack_share_train']*100:>8.1f}%{r_['attack_share_val']*100:>8.1f}%"
          f"{r_['attack_share_test_before_dedup']*100:>27.1f}%{r_['attack_share_test_used']*100:>19.1f}%{r_['test_rows_used']:>13}")
P('\n[M1] SEÇİLEN 20 ÖZELLİKTE TRAIN İLE BİREBİR AYNI TEST SATIRLARI')
P(f"{'mod':<8}{'veri seti':<11}{'test satırı':>12}{'20 özellikte kopya':>20}{'pay':>8}{'farklı etiketli':>17}{'kopyasız test, saldırı payı':>30}")
for mode in CFG['FEATURE_MODES']:
    for d in BUNDLES[mode]['DOMAINS']:
        r_ = BUNDLES[mode]['LEAK'][d]
        sh = r_['attack_share_test_novel']
        P(f"{mode:<8}{d:<11}{r_['test_rows_used']:>12}{r_['test_dup_in_selected']:>20}{r_['test_dup_in_selected_share']*100:>7.1f}%"
          f"{r_['test_dup_in_selected_other_label']:>17}{('—' if sh is None else f'{sh*100:.1f}%'):>30}")
P('\n[0] ÖZELLİK HİZALAMA / ORTAK SÜTUNLAR [R5]'); out.extend(OVERLAP_LINES)
cols = ['acc', 'bacc', 'f1_macro', 'mcc', 'bw_total_MiB', 'bw_cloud_MiB', 'lat_ms_mean']
for mode in CFG['FEATURE_MODES']:
    activate(mode); R = RESULTS[mode]; MAIN = R['MAIN']
    P('\n' + '#' * 100); P(f'# ÖZELLİK MODU: {mode}'); P('#' * 100)
    P('LEAKAGE: ' + json.dumps(BUNDLES[mode]['LEAK'], ensure_ascii=False))
    P('ORTAK TEST SATIRI: ' + json.dumps({n: int(TEST_KEEP[n].sum()) for n in TEST_KEEP}))
    P('SEÇİLEN ÖZELLİKLER: ' + json.dumps({d: DATA[d]['features'] for d in DOMAINS}, ensure_ascii=False))
    P('MAJORITY: ' + json.dumps({k: round(v, 4) for k, v in R['MAJORITY'].items()}))
    P(f"BEST_LR: {json.dumps(R['BEST_LR'])} | FedProx μ={R['MU']}")
    P('LR seçim tablosu (doğrulama macro-F1):'); out.extend(R['LR_LINES'])
    P(f'\n[A] ANA SONUÇLAR (mean ± std, {MAIN.seed.nunique()} seed)')
    P(f"{'scenario':<26}" + ''.join(f'{c:>20}' for c in cols))
    for sc in MAIN.scenario.unique():
        g = MAIN[MAIN.scenario == sc]
        P(f'{sc:<26}' + ''.join(f'{ms(g[c]) if c in g else "—":>20}' for c in cols))
    if 'f1_macro_novel' in MAIN:
        nv = ['acc_novel', 'bacc_novel', 'f1_macro_novel', 'mcc_novel']
        P(f'\n[A2] KOPYASIZ TEST ALT KÜMESİ [M1] (20 özellikte train\'de bulunmayan {int(NOV.sum())}/{len(NOV)} test satırı; mean ± std)')
        P(f"{'scenario':<26}" + ''.join(f'{c:>20}' for c in nv))
        for sc in MAIN.scenario.unique():
            g = MAIN[MAIN.scenario == sc]
            P(f'{sc:<26}' + ''.join(f'{ms(g[c]) if c in g else "—":>20}' for c in nv))
    P('\n[B] DOMAIN BAZLI ACCURACY / MACRO-F1')
    for sc in MAIN.scenario.unique():
        g = MAIN[MAIN.scenario == sc]
        P(f'{sc:<26}' + ' | '.join(f"{d}: acc {ms(g[f'acc_{d}'])}, F1m {ms(g[f'f1m_{d}'])}" for d in DOMAINS if f'acc_{d}' in g))
    P('\n[C] SINIF BAZLI (normal / attack)')
    for sc in MAIN.scenario.unique():
        g = MAIN[MAIN.scenario == sc]
        P(f"{sc:<26} normal P {ms(g.prec_normal)} R {ms(g.rec_normal)} | attack P {ms(g.prec_attack)} R {ms(g.rec_attack)}")
    P('\n[D] KONTROL: aynı koşullarda topolojiler (beklenen: doğruluk metrikleri aynı) [R1]')
    for a in ['FedAvg', 'HFL-DA']:
        f_ = MAIN[MAIN.scenario == f'{a}_flat'].sort_values('seed'); h_ = MAIN[MAIN.scenario == f'{a}_hier'].sort_values('seed')
        if len(f_) and len(f_) == len(h_):
            dif = np.abs(f_.acc.values - h_.acc.values).max()
            P(f'   {a}: seed bazında en büyük |acc_flat − acc_hier| = {dif:.6f} | dropout olayı flat {f_.client_dropout_events.mean():.1f} / hier {h_.client_dropout_events.mean():.1f} | kayıp kayıt flat {f_.lost_records.mean():.1f} / hier {h_.lost_records.mean():.1f}')
    if 'sgd_steps' in MAIN:
        P('   Merkezi modellerin SGD adım sayısı (ortalama): ' + ', '.join(
            f"{c}: {MAIN[MAIN.scenario == c].sgd_steps.mean():.0f}" for c in CENTRAL if (MAIN.scenario == c).any()))
    P('\n[E] İSTATİSTİK'); out.extend(R['STAT'])

if len(CFG['FEATURE_MODES']) > 1:
    a_, b_ = CFG['FEATURE_MODES'][0], CFG['FEATURE_MODES'][1]
    P('\n' + '#' * 100); P(f'# LEAKAGE ETKİSİ: {b_} − {a_} (aynı seed\'ler, puan) [R3]'); P('#' * 100)
    MA, MB = RESULTS[a_]['MAIN'], RESULTS[b_]['MAIN']
    leak_fam = CFG['LEAK_TABLE'] or [sc for sc in MA.scenario.unique() if not sc.endswith('_flat')]
    alpha_leak = 0.05 / len(leak_fam)
    P(f"Bonferroni (macro-F1): {len(leak_fam)} karşılaştırma → α = 0.05/{len(leak_fam)} = {alpha_leak:.5f} | aile: {leak_fam}")
    for sc in MA.scenario.unique():
        A = MA[MA.scenario == sc].sort_values('seed'); B = MB[MB.scenario == sc].sort_values('seed')
        if len(A) != len(B) or not len(A):
            continue
        parts = []
        for m in ['acc', 'f1_macro']:
            md, lo, hi, p, _ = paired(B[m].values, A[m].values)
            mark = ''
            if m == 'f1_macro' and sc in leak_fam:
                mark = ' ✓ Bonferroni ile anlamlı' if p < alpha_leak else ' Bonferroni ile anlamlı değil'
            parts.append(f'{m} {a_} {A[m].mean():.4f} → {b_} {B[m].mean():.4f} (Δ {md*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}], p={p:.6f}{mark})')
        dom = ' | '.join(f"{d} acc Δ {(B[f'acc_{d}'].mean() - A[f'acc_{d}'].mean())*100:+.2f}" for d in BUNDLES[a_]['DOMAINS'] if f'acc_{d}' in A)
        P(f'{sc:<26} ' + ' ; '.join(parts)); P(f"{'':<26} {dom}")

if CFG['RUN_EXTRA']:
    P('\n' + '#' * 100); P(f'# ABLATION / PENCERE / DRIFT (mod: {CFG["EXTRA_MODE"]})'); P('#' * 100)
    P('[F] ABLATION (mean ± std)')
    for c in ABL.config.unique():
        g = ABL[ABL.config == c]
        extra = f" | in-domain acc {ms(g.acc_in_domain)}, F1m {ms(g.f1m_in_domain)}" if 'acc_in_domain' in g and g.acc_in_domain.notna().any() else ''
        P(f'{c:<30} acc {ms(g.acc)} | F1m {ms(g.f1_macro)} | bacc {ms(g.bacc)}{extra}')
    base = ABL[ABL.config == 'Full (HFL-DA, hier)'].sort_values('seed')
    nab = [c for c in ABL.config.unique() if c != 'Full (HFL-DA, hier)' and not c.startswith(('Single', 'LODO'))]
    for c in nab:
        g = ABL[ABL.config == c].sort_values('seed')
        if len(g) == len(base) and len(g) > 1 and not np.allclose(g.f1_macro.values, base.f1_macro.values):
            p = stats.ttest_rel(g.f1_macro.values, base.f1_macro.values).pvalue
            P(f'   {c:<28} ΔF1m={(g.f1_macro.mean()-base.f1_macro.mean())*100:+.2f} puan, p={p:.4f} (Bonferroni α={0.05/len(nab):.4f})')
        elif len(g) == len(base):
            P(f'   {c:<28} ΔF1m={(g.f1_macro.mean()-base.f1_macro.mean())*100:+.2f} puan')
    P('\n[G] PENCERE BOYUTU (mean ± std)')
    for (Wv, mode_), g in WIN.groupby(['W', 'mode']):
        P(f'W={Wv:<3} {mode_:<12} acc {ms(g.acc)} | F1m {ms(g.f1_macro)}')
    P("\n[H] DRIFT (geciken saldırı tipinin recall'u)")
    P('Geciktirilen tipler: ' + str(DRIFT.held_types.iloc[0]))
    for a, g in DRIFT.groupby('algo'):
        P(f'{a:<10} recall önce {ms(g.recall_before)} | sonra {ms(g.recall_after)} | son {ms(g.recall_final)} | acc {ms(g.acc)}')

P('\n' + '#' * 100); P(f'# [R7] SIRA / FOG ATAMASI DENEYİ (mod: {CFG["EXTRA_MODE"]}, {ORD.seed.nunique()} seed)'); P('#' * 100)
for oname in ORDERS:
    g0 = ORD[ORD.order == oname]
    if len(g0):
        P(f"{oname:<12} sıra {ORDERS[oname][0]} | fog: {g0.fogs.iloc[0]}")
P(f"{'scenario':<24}" + ''.join(f'{o:>34}' for o in ORDERS))
for sc in ORD.scenario.unique():
    row = f'{sc:<24}'
    for oname in ORDERS:
        g = ORD[(ORD.order == oname) & (ORD.scenario == sc)]
        row += f"{('acc ' + ms(g.acc) + ' F1 ' + f'{g.f1_macro.mean():.4f}') if len(g) else '—':>34}"
    P(row)
P('Eşleştirilmiş fark (sıra − v4_order, macro-F1, puan):')
for sc in ORD.scenario.unique():
    A = ORD[(ORD.order == 'v4_order') & (ORD.scenario == sc)].sort_values('seed')
    parts = []
    for oname in ORDERS:
        if oname == 'v4_order':
            continue
        B = ORD[(ORD.order == oname) & (ORD.scenario == sc)].sort_values('seed')
        if len(A) and len(A) == len(B):
            md, lo, hi, p, _ = paired(B.f1_macro.values, A.f1_macro.values)
            parts.append(f'{oname}: Δ {md*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}] p={p:.3f}')
    P(f'   {sc:<24} ' + ' | '.join(parts))
for oname in ORDERS:
    for a in ['HFL-DA']:
        f_ = ORD[(ORD.order == oname) & (ORD.scenario == f'{a}_flat')].sort_values('seed')
        h_ = ORD[(ORD.order == oname) & (ORD.scenario == f'{a}_hier')].sort_values('seed')
        if len(f_) and len(f_) == len(h_):
            P(f'   {oname:<12} {a}: en büyük |acc_flat − acc_hier| = {np.abs(f_.acc.values - h_.acc.values).max():.6f}')

P('\n' + '#' * 100); P(f'# [R8] NİTELİK SIRASI SHUFFLE DENEYİ (mod: {CFG["EXTRA_MODE"]}, {FEAT.seed.nunique()} seed)'); P('#' * 100)
P('Giriş vektöründeki ilk 5 pozisyon (her sıra ve veri seti için):')
for fname in FEATURE_ORDERS:
    P(f'  {fname:<8} ' + ' | '.join(f"{d}: {FEAT_LISTS[fname][d][:5]}" for d in FEAT_LISTS[fname]))
P(f"{'scenario':<24}" + ''.join(f'{f:>10}' for f in FEATURE_ORDERS) + f"{'aralık':>10}")
for sc in FEAT.scenario.unique():
    vals = [FEAT[(FEAT.forder == f) & (FEAT.scenario == sc)].f1_macro.mean() for f in FEATURE_ORDERS]
    P(f'{sc:<24}' + ''.join(f'{v*100:>10.2f}' for v in vals) + f'{(max(vals)-min(vals))*100:>10.2f}')
P(f'(değerler macro-F1 %, {FEAT.seed.nunique()} seed ortalaması; aralık = en yüksek − en düşük)')
P('Eşleştirilmiş fark (sıra − column, macro-F1, puan):')
for sc in FEAT.scenario.unique():
    A = FEAT[(FEAT.forder == 'column') & (FEAT.scenario == sc)].sort_values('seed')
    parts = []
    for fname in FEATURE_ORDERS[1:]:
        Bq = FEAT[(FEAT.forder == fname) & (FEAT.scenario == sc)].sort_values('seed')
        if len(A) and len(A) == len(Bq):
            md, lo, hi, p, _ = paired(Bq.f1_macro.values, A.f1_macro.values)
            parts.append(f'{fname}: {md*100:+.2f} (p={p:.3f})')
    P(f'   {sc:<24} ' + ' | '.join(parts))
P(f'Accuracy (%, {FEAT.seed.nunique()} seed ortalaması):')
for sc in FEAT.scenario.unique():
    P(f'   {sc:<24} ' + ' '.join(f"{FEAT[(FEAT.forder == f) & (FEAT.scenario == sc)].acc.mean()*100:.2f}" for f in FEATURE_ORDERS))

REPORT = '\n'.join(out)
print(REPORT)
with open(f'{RESULTS_DIR}/OZET_RAPOR_v7.txt', 'w', encoding='utf-8') as f:
    f.write(REPORT)
print(f'\n✅ Bitti. Rapor: {RESULTS_DIR}/OZET_RAPOR_v7.txt')