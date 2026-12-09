# v4 → v5 Karşılaştırma Raporu

> **Güncel sonuçlar:** ortak test kümesi, shuffle'lı merkezi modeller ve sıra/fog deneyini içeren son çalıştırmanın tabloları `results/v5/FL_v5_Sonuc_Tablolari.docx` dosyasındadır. Bu rapor ilk v5 çalıştırmasına aittir.

**Hazırlayan:** Ramil Hasanov · 10 Aralık 2026
**Kaynak:** v4 için `results/OZET_RAPOR.txt` (makaledeki sonuçlar), v5 için `results/v5/OZET_RAPOR_v5.txt`. Bütün sayılar 10 seed ortalamasıdır.

---

## 1. Kısa özet

1. **Ana sonuç olarak `strict` kümesini öneriyorum.** `strict`, hocamın listesindeki şüpheli sütunların (port, stream, checksum, URI/metin alanları) çıkarıldığı kümedir. `base` yalnızca v4 ile karşılaştırma için tutuldu; v4'teki sütunların aynısıdır.
2. **HFL-DA'nın üstünlüğü, öğrenme oranı her yönteme ayrı seçildikten sonra da sürüyor.** HFL-DA, FedAvg'den macro-F1'de base'de +1,53 puan, strict'te +1,73 puan yüksek. Base'deki fark Bonferroni düzeltmesinden sonra da anlamlı. Strict'teki fark sınırda kalıyor: p = 0,0051, eşik α = 0,0045.
3. **Merkezi model artık beklendiği gibi federeden iyi.** v4'te merkezi model FedAvg'den kötüydü. Bunun iki nedeni vardı:
   - Merkezi modele FedAvg'in öğrenme oranı (0,05) verilmişti.
   - Client'lar sabit sırayla işlendiği için her batch tek bir veri setinden geliyordu.

   v5'te düzeltilmiş merkezi model (karışık batch'li) FedAvg'den macro-F1'de 1,31 puan yüksek (p < 0,001). Bütün train verisiyle eğitilen offline merkezi model ise üst sınırı veriyor: accuracy 0,988.
4. **Edge→cloud ve hiyerarşik topoloji aynı koşullarda birebir aynı doğruluğu veriyor.** Ağırlıklı ortalamaların ağırlıklı ortalaması, düz ağırlıklı ortalamaya eşittir; bu beklenen sonuç. Fark yalnızca iletişimde:
   - Cloud trafiği 6,42 MiB'den 1,69 MiB'e (FedAvg) ve 1,01 MiB'e (HFL-DA) iniyor.
   - Round gecikmesi 166 ms'den 127–130 ms'ye düşüyor.
5. **Dört veri setinin ortak niteliği yok.** Seçilen 20 niteliğin hiçbiri iki veri setinde birden bulunmuyor. Bu, her veri setine kendi giriş katmanını veren HFL-DA tasarımının gerekçesi.
6. **Dikkat edilmesi gereken iki nokta var (bkz. Bölüm 7):**
   - v5'te base ve strict farklı test satırlarıyla ölçüldü.
   - Edge-IIoTset'te `dns.qry.name.len` tek başına etiketi neredeyse tamamen ele veriyor (AUC 0,999).

   İlki için v6 kodu hazırlandı, ikincisi için karar gerekiyor.

---

## 2. v4'ten v5'e ne değişti?

| # | Hocamın itirazı | v5'te yapılan |
|---|---|---|
| R1 | Tablo 4'te hiyerarşik ve doğrudan FedAvg'in ortalamaları aynı, std'leri farklı | Paket kaybı ve client dropout her client için ayrı, sabit bir rastgele üreteçten geliyor. Bütün yöntemler ve iki topoloji aynı seed'de aynı koşulları görüyor. |
| R2 | HFL-DA'ya 0,01, diğerlerine 0,05 öğrenme oranı verilmiş | Local-only ve bütün merkezi modeller dahil her yöntemin öğrenme oranı doğrulama kümesinde ayrı seçiliyor. Izgara: 0,001–0,1; seçim 2 seed ortalaması. |
| R3 | Data leakage (port, stream, checksum, metin alanları) | Her deney iki nitelik kümesiyle koşuyor: `base` (v4 ile aynı) ve `strict` (şüpheli sütunlar çıkarılmış). |
| R4 | Merkezi model federeden kötü; client'lar sabit sırayla işleniyor | Üç merkezi model koşuluyor: `seq` (v4 yöntemi), `mixed` (aynı akış ve adım sayısı, karışık batch) ve `offline` (bütün train verisi, karışık batch). |
| R5 | Veri setlerinin ortak nitelikleri var mı? | Rapor, ortak sütunları ve giriş vektöründe hizalı pozisyonları sayıyor. |

---

## 3. Ana sonuçlar: v4, v5-base, v5-strict

Accuracy / macro-F1, 10 seed ortalaması:

| Yöntem | v4 (makale) | v5 base | v5 strict (önerilen ana sonuç) |
|---|---|---|---|
| FedAvg, edge→cloud | 0,9654 / 0,9585 | 0,9637 / 0,9564 | 0,9583 / 0,9286 |
| FedAvg, hiyerarşik | 0,9654 / 0,9585 | 0,9637 / 0,9565 | 0,9583 / 0,9286 |
| FedProx, hiyerarşik | 0,9678 / 0,9613 | 0,9628 / 0,9555 | 0,9591 / 0,9298 |
| Streaming (Adam), hiyerarşik | 0,9580 / 0,9497 | 0,9634 / 0,9562 | 0,9618 / 0,9330 |
| FedBN, hiyerarşik | 0,9705 / 0,9645 | 0,9727 / 0,9673 | 0,9627 / 0,9354 |
| **HFL-DA, edge→cloud** | 0,9772 / 0,9725 | 0,9765 / 0,9718 | 0,9691 / 0,9459 |
| **HFL-DA, hiyerarşik** | 0,9756 / 0,9706 | 0,9765 / 0,9718 | **0,9691 / 0,9459** |
| Local-only | 0,9691 / 0,9629 | 0,9683 / 0,9623 | 0,9636 / 0,9368 |
| Merkezi, sıralı, ortak giriş (v4 yöntemi) | 0,9612 / 0,9533 | 0,9689 / 0,9628 | 0,9588 / 0,9294 |
| Merkezi, sıralı, adapter'lı (v4 yöntemi) | 0,9716 / 0,9660 | 0,9769 / 0,9722 | 0,9676 / 0,9435 |
| Merkezi, karışık batch, ortak giriş | — | 0,9748 / 0,9695 | 0,9684 / 0,9438 |
| Merkezi, karışık batch, adapter'lı | — | 0,9807 / 0,9766 | 0,9744 / 0,9541 |
| Merkezi, offline (üst sınır), ortak giriş | — | 0,9881 / 0,9855 | 0,9821 / 0,9673 |
| Merkezi, offline (üst sınır), adapter'lı | — | 0,9890 / 0,9865 | 0,9840 / 0,9706 |

Çoğunluk sınıfı (hep "saldırı" deme) accuracy'si: v4 ve base 0,7156, strict 0,8423. Strict'te bu değerin yükselmesinin nedeni test setinin değişmesi (Bölüm 7.1).

**İletişim ve gecikme.** Bu değerler base ve strict'te aynı:

| Yöntem | Toplam trafik (MiB) | Cloud trafiği (MiB) | Round gecikmesi (ms) |
|---|---|---|---|
| FedAvg, edge→cloud | 6,42 | 6,42 | 166,5 |
| FedAvg, hiyerarşik | 8,10 | 1,69 | 130,1 |
| FedBN, hiyerarşik | 7,68 | 1,60 | 129,0 |
| HFL-DA, edge→cloud | 6,41 | 6,41 | 166,5 |
| HFL-DA, hiyerarşik | 7,42 | 1,01 | 127,1 |

---

## 4. Önemli karşılaştırmalar (eşleştirilmiş t-testi, 10 seed)

Δ macro-F1 puan cinsindendir; köşeli parantez %95 güven aralığıdır. Bonferroni eşiği v4'te α = 0,0083, v5'te α = 0,0045.

| Karşılaştırma | v4 | v5 base | v5 strict |
|---|---|---|---|
| HFL-DA hiyerarşik − FedAvg hiyerarşik | +1,21 [+0,81, +1,62], p = 0,0001 | **+1,53** [+0,93, +2,13], p = 0,0003 | **+1,73** [+0,66, +2,79], p = 0,0051 |
| HFL-DA hiyerarşik − FedBN hiyerarşik | +0,62, p = 0,094 | +0,45, p = 0,099 | +1,05, p = 0,017 |
| HFL-DA hiyerarşik − Local-only | — | +0,95, p = 0,0043 | +0,91, p = 0,094 |
| HFL-DA hiyerarşik − Merkezi karışık adapter'lı | — | −0,48, p = 0,041 | −0,82, p = 0,23 |
| FedAvg hiyerarşik − Merkezi karışık ortak giriş | — | **−1,31**, p < 0,001 | −1,52, p = 0,053 |
| Merkezi karışık − merkezi sıralı (ortak giriş) | — | +0,67, p = 0,0075 | +1,44, p = 0,0063 |
| Hiyerarşik − edge→cloud (FedAvg ve HFL-DA) | −0,00 / −0,19 | 0,00 (birebir aynı) | 0,00 (birebir aynı) |

**Bu tablodan çıkan yorumlar:**

- **HFL-DA'nın üstünlüğü öğrenme oranı dengesizliğinden kaynaklanmıyor.** Her yönteme kendi oranı verildiğinde FedAvg'e karşı fark büyüdü. Doğrulamada HFL-DA base'de 0,01'i, strict'te 0,05'i seçti.
- **Merkezi model artık federe öğrenmeden iyi; FL mantığıyla uyumlu.** v4'teki merkezi modelin zayıflığının iki nedeni vardı ve ikisinin payı yaklaşık eşit:
  - Merkezi modele FedAvg'in öğrenme oranı (0,05) verilmesi. Kendi oranı (0,005) verilince sıralı model base'de 0,9612'den 0,9689'a çıkıyor.
  - Sabit sırayla eğitim. Batch'ler karıştırılınca accuracy base'de +0,59, strict'te +0,96 puan daha artıyor. Bu, hocamın catastrophic forgetting açıklamasıyla uyumlu. Ancak 10 seed'de Bonferroni eşiğinin hemen üstünde kalıyor (p ≈ 0,005–0,007).
- **HFL-DA, karışık batch'li merkezi modele yaklaşıyor.** Base'de 0,5 puan, strict'te 0,8 puan geride; base'de TOST ±1 puanla eşdeğer.
- **Topoloji doğruluğu değiştirmiyor, iletişimi azaltıyor.** Makaledeki iddia bu şekilde yazılmalı.

---

## 5. Ortak nitelikler

Ham sütunlar (ad normalize edilerek, örneğin büyük/küçük harf ve noktalama farkı yok sayılarak) karşılaştırıldı:

| Veri seti çifti | Aynı adlı ham sütun | Seçilen 20 nitelik içinde ortak |
|---|---|---|
| TON_IoT ∩ CIC_IoT | 1 (`duration`) | 0 |
| Diğer 5 çift | 0 | 0 |
| Dört veri setinin hepsinde | 0 | 0 |

Giriş vektöründe dört veri seti için aynı niteliği taşıyan pozisyon sayısı **0/20**. Örneğin strict kümesinde 3. pozisyon TON'da `conn_state`, CIC'de `ack_flag_number`, Edge'de `http.request.method`, N-BaIoT'ta bir zaman penceresi istatistiği.

**Strict kümesinde seçilen nitelikler (ANOVA-F, yalnızca train verisiyle):**

| Veri seti | Seçilen 20 nitelik |
|---|---|
| TON_IoT | dst_port, proto, conn_state, src_pkts, src_ip_bytes, dns_qclass, dns_qtype, dns_rcode, dns_AA, dns_RD, dns_RA, dns_rejected, ssl_version, ssl_cipher, ssl_resumed, ssl_established, http_trans_depth, http_method, http_version, weird_notice |
| N-BaIoT | MI_dir_L5/L3/L1/L0.1/L0.01_weight, H_L5/L3/L1/L0.1/L0.01_weight, HH_L3/L1/L0.1/L0.01_std, HH_L0.01_radius, HH_jit_L0.01_mean, HpHp_L3/L1/L0.1/L0.01_std |
| CICIoT2023 | Header_Length, Duration, ack_flag_number, syn_count, urg_count, rst_count, HTTPS, TCP, Tot sum, Max, AVG, Std, Tot size, IAT, Number, Magnitue, Radius, Covariance, Variance, Weight |
| Edge-IIoTset | icmp.seq_le, http.content_length, http.request.method, http.request.version, http.response, tcp.connection.syn, tcp.flags, tcp.flags.ack, tcp.seq, dns.qry.name.len, mqtt.conack.flags, mqtt.conflag.cleansess, mqtt.conflags, mqtt.hdrflags, mqtt.len, mqtt.msgtype, mqtt.proto_len, mqtt.protoname, mqtt.topic_len, mqtt.ver |

Bunun neden önemli olduğunu iki deney gösteriyor:

- **Ortak giriş katmanlı model görmediği veri setinde neredeyse rastgele tahmin yapıyor.** Leave-one-domain-out (LODO) testinde macro-F1 0,12 ile 0,57 arasında.
- **Tek veri setiyle eğitilen model diğer veri setlerinde de neredeyse rastgele.** Macro-F1 0,35 ile 0,75 arasında.

HFL-DA her veri setine kendi giriş katmanını vererek bu uyuşmazlığı soğuruyor. Feyza Hocam'ın revizyon dosyası için önerdiği gerekçe ("semantically aligned schema covers only a small part … absorbed the mismatch with domain adapters") bu sayılarla destekleniyor. LODO testi benzer çalışmalarda (INFOCOM 2026 PFAE, Tajgardan 2026) bulunmuyor.

---

## 6. Data leakage (base → strict)

**Strict'te ek olarak çıkarılan sütunlar:**

- **Edge-IIoTset:** udp.stream, tcp.ack_raw, tcp.ack, tcp.checksum, icmp.checksum, tcp.options, tcp.dstport, tcp.srcport, tcp.payload, http.request.uri.query, http.referer, mqtt.msg, mqtt.topic
- **TON_IoT:** src_port, dns_query, http_uri

**Etki (strict − base, accuracy / macro-F1, puan):**

| Yöntem | Δ accuracy | Δ macro-F1 | En çok etkilenen veri seti |
|---|---|---|---|
| FedAvg hiyerarşik | −0,53 | −2,78 | TON −1,84 |
| FedBN hiyerarşik | −1,00 | −3,19 | TON −2,84 |
| HFL-DA hiyerarşik | −0,74 | −2,59 | TON −2,41 |
| Local-only | −0,48 | −2,55 | TON −2,70 |
| Merkezi karışık adapter'lı | −0,63 | −2,25 | TON −2,24 |
| Merkezi offline adapter'lı | −0,49 | −1,59 | TON −1,42 |

**Yorum:**

- Şüpheli sütunlar çıkınca bütün yöntemler biraz düşüyor. En çok etkilenen veri seti TON_IoT (port ve DNS sorgusu çıktı).
- Yöntemlerin sıralaması değişmiyor: HFL-DA strict'te de en iyi federe yöntem.
- **Ancak bu tablo dikkatle okunmalı (Bölüm 7.1):** macro-F1 düşüşünün bir kısmı test setinin değişmesinden geliyor.

---

## 7. Açık konular

### 7.1 Base ve strict farklı test satırlarıyla ölçüldü

v5, train'in birebir kopyası olan test satırlarını testten çıkarıyor. Strict'te kimlik benzeri sütunlar çıkınca birçok satır birbirinin aynısı hale geldi:

| Veri seti | base'de kullanılan test satırı | strict'te kullanılan test satırı |
|---|---|---|
| TON_IoT | 2823 / 3000 | 1789 / 3000 |
| N-BaIoT | 2970 / 3000 | 2970 / 3000 |
| CICIoT2023 | 3000 / 3000 | 3000 / 3000 |
| Edge-IIoTset | 2986 / 3000 | **704 / 3000** |

Edge-IIoTset'teki test satırlarının %77'si, stream/port/checksum sütunları dışında train'deki bir satırla tamamen aynı. Bu iki şey gösteriyor:

- Bu sütunlar fiilen kayıt kimliği gibi davranıyordu; hocamın leakage şüphesini destekliyor.
- Base ve strict'in macro-F1 farkı, kısmen farklı test setlerinden kaynaklanıyor.

**Çözüm (v6 kodu):** Bir test satırı herhangi bir modda train'in kopyasıysa iki moddan da çıkarılıyor. Böylece base ve strict aynı test satırlarıyla karşılaştırılıyor.

### 7.2 `dns.qry.name.len` (Edge-IIoTset)

Bu nitelik tek başına etiketi AUC 0,999 ile ayırıyor ve strict'te de duruyor. DNS sorgu adının kendisi atıldı, ama uzunluğu kaldı. Jüriden gelebilecek bir eleştiri. Çıkarılması için hocamın onayı gerekiyor; kodda tek satırlık bir değişiklik.

### 7.3 Ablation'da sınıf ağırlığı (strict)

Sınıf ağırlıklandırması kapatılınca macro-F1 +2,22 puan arttı (p = 0,033, Bonferroni eşiğinin üstünde). Strict'te test setinin dengesi değiştiği için bu sonuç da 7.1 düzeltmesinden sonra yeniden kontrol edilmeli.

---

## 8. Veri seti sırası ve fog ataması (Mehmet Hocam'ın sorusu)

**v4'te de sıra aynıydı.** Sıra her zaman TON → N-BaIoT → CIC → Edge'di; fog 0 = TON + N-BaIoT, fog 1 = CIC + Edge.

v6 kodu aynı seed'lerle dört düzeni karşılaştırıyor:

| Ad | Sıra | Fog 0 | Fog 1 |
|---|---|---|---|
| v4_order | TON, N-BaIoT, CIC, Edge | TON + N-BaIoT | CIC + Edge |
| ton_last | Edge, CIC, N-BaIoT, TON | Edge + CIC | N-BaIoT + TON |
| other_pairs | CIC, TON, Edge, N-BaIoT | CIC + TON | Edge + N-BaIoT |
| interleaved | v4 sırası | her veri setinden 1 client | her veri setinden 1 client |

Koşulan yöntemler: FedAvg ve FedBN (hiyerarşik), HFL-DA (edge→cloud ve hiyerarşik), dört sıralı/karışık merkezi model. Veri setinin client'lara bölünmesi ve kayıp/dropout deseni sıradan bağımsız tutuldu; böylece yalnızca sıranın etkisi ölçülüyor.

**Beklenen:** Ağırlıklı ortalama sıradan bağımsız olduğu için federe yöntemlerde yalnızca seed gürültüsü düzeyinde fark çıkmalı. Sıra asıl olarak sıralı merkezi modeli etkilemeli. Interleaved düzende bir veri setinin iki client'ı farklı fog'larda olduğu için HFL-DA'nın adapter'ları ayrı ayrı toplanıyor. Bu düzen, hiyerarşinin doğruluğu gerçekten etkilediği tek durum.

**Sonuç:** v6 çalıştırması bekleniyor.

---

## 9. Dosyalar

| Dosya | İçerik |
|---|---|
| `code/Ramil_FL_v4.py`, `.ipynb` | Makaledeki sonuçların kodu (değiştirilmedi) |
| `code/Ramil_FL_v5.py`, `.ipynb` | v5 kodu ve çalıştırma çıktısı |
| `code/Ramil_FL_v6.py` | v5 + ortak test seti (7.1) + sıra/fog deneyi (8) |
| `results/OZET_RAPOR.txt` | v4 ham çıktı |
| `results/v5/OZET_RAPOR_v5.txt` | v5 ham çıktı |
| `results/v5/KARSILASTIRMA_RAPORU.md` | Bu rapor |
