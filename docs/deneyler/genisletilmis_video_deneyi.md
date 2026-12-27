# Şeride giriş tahmini ve uyarı kurallarının karşılaştırılması

Ön kamera görüntüsünde komşu şeritteki bir aracın kamera aracının şeridine ne zaman gireceği tahmin edildi. Tahminin ne zaman üretildiği, hesaplanan geçiş zamanının hatası ve sürücüye uyarı verilmesi üç ayrı sonuç olarak ölçüldü.

## Yöntem

YOLO11s araç kutularını, YOLOPv2 şerit sınırlarını, ByteTrack araç izlerini üretti. Her araç kutusunun alt orta noktası, aynı görüntü satırındaki şerit sınırlarına göre normalize edildi. İz boyunca bu konumun değişiminden en yakın şerit sınırına kalan süre hesaplandı. Boyuna yaklaşma için araç kutusu yüksekliğinin tersinin zamanla değişiminden çarpışmaya kalan süre (TTC) kestirildi. Giriş tahmini ile TTC aynı izden gelen iki farklı ölçümdür.

Üç kural aynı tespitler ve izler üzerinde yürütüldü.

| Kural | Uyarı koşulu |
|---|---|
| Eski risk kuralı | Mevcut risk puanı eşiğini aşan şerit içi hedef |
| Yalnız TTC | Şerit içi hedefte 0 < TTC ≤ 3,0 sn |
| TTC + şeride giriş | Şerit içi TTC koşulu veya şerit dışındaki hedefte 0 < giriş süresi ≤ 1,2 sn, 0 < TTC ≤ 3,0 sn ve giriş süresi < TTC |

Çalıştırmada hazır `yolo11s.pt`, `yolopv2.pt` ve 0,35 tespit güven eşiği kullanıldı. BDD100K pilotunda eğitilen alt orta nokta kayıplı ağırlıklar bu deneyin dışında tutuldu.

## Deney düzeni

PREVENTION Record 4 / Drive 3 ön kamera kaydının (4.735 kare, 10 kare/sn) 18 şerit değişimi etiketi görüntü üzerinden incelendi. Bunların yedisinde hedef araç kamera aracının şeridine girdi. Etiketli sınır geçiş karesi `f1` ve o karedeki referans araç kutusu kullanıldı. Hedef iz, aynı karede en az 0,50 kutu örtüşme oranıyla (IoU) eşleştirildi. İlk uyarı, etiketli geçişten 3 saniye önce başlayan ve 2 saniye sonra biten aralıkta arandı. Geometrik tahmin için bu aralığın geçiş öncesi bölümü kullanıldı. [Referans verisi](prevention/record4_drive3_referans.csv) · [PREVENTION etiketleri](https://prevention-dataset.uah.es/#lane-change-labeling--lane_changestxt) · [Veri seti makalesi](https://doi.org/10.1109/ITSC.2019.8917433)

PREVENTION kaydından üç, gündüz demosundan iki kontrol aralığı kullanıldı. Kontrollerin toplam süresi 28,87 saniyeydi. Bu aralıklarda kamera aracının şeridine giriş gözlenmedi. Duran trafik aralığı gündüz demosunun 45–51. saniyelerindeydi. [Deney listesi](adas_deney_listesi.csv) · [Gündüz referansı](../../ADAS_Dashcam_Referans.csv)

## Bulgular

| Kural | Geçişten önce | Geçiş anında veya sonrasında | Hedefe uyarı yok | Uyarı görülen kontrol | Kontrollerde tetik |
|---|---:|---:|---:|---:|---:|
| Eski risk kuralı | 2/7 | 2/7 | 3/7 | 1/5 | 4 |
| Yalnız TTC | 0/7 | 0/7 | 7/7 | 0/5 | 0 |
| TTC + şeride giriş | 0/7 | 0/7 | 7/7 | 0/5 | 0 |

Yedi hedefin tamamı model izleriyle eşleşti. Geometrik tahmin üç girişte geçişten önce oluştu. İlk tahminin medyan erkenliği **0,90 sn**, bu üç tahmindeki ortalama mutlak geçiş zamanı hatası **0,476 sn** idi. Eski kuralın erken uyarı verdiği iki girişte uyarı, geçişten **0,20 sn** önce geldi. Kontrollerdeki dört tetik de duran trafik aralığındaydı.

| Referans hedef | Etiketli geçiş (sn) | İlk tahminin erkenliği (sn) | Geçiş zamanı hatası (sn) | İlk tahmindeki TTC (sn) |
|---|---:|---:|---:|---:|
| 1510 | 156,5 | 0,30 | +0,219 | 5,11 |
| 2117 | 190,7 | 0,90 | −0,581 | Hesaplanamadı |
| 2042 | 190,8 | Tahmin oluşmadı | — | — |
| 2181 | 196,7 | Tahmin oluşmadı | — | — |
| 2581 | 231,0 | Tahmin oluşmadı | — | — |
| 2779 | 249,0 | Tahmin oluşmadı | — | — |
| 2995 | 286,9 | 1,00 | −0,629 | Hesaplanamadı |

Örnek videodaki 2995 numaralı hedef için sistem 285,90. saniyede bir tahmin üretti ve geçiş anını 286,27. saniye olarak hesapladı. Etiketli geçiş 286,90. saniyedeydi. Bu hedef için birleşik kuralın uyarısı oluşmadı. Üç erken giriş tahmininin ikisinde ilk tahminde TTC hesaplanamadı. Kalan örnekte TTC 3 sn eşiğinin üzerindeydi. Örnek klipte PREVENTION kaydına araç kutusu ve zaman çizelgesi eklendi. [PREVENTION kaynak kaydı](https://prevention-dataset.uah.es/) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

## Katkı ve sınır

Projede şerit sınırına göre normalize edilmiş yanal harekete dayalı giriş zamanı kestirimi, boyuna TTC ile birleştirildi. Aynı takip verisi üzerindeki üç kurallı karşılaştırma, geometrik giriş tahmininin uyarıya dönüşmediği koşulları ve duran trafikteki uyarı davranışını olay bazında gösterdi. BDD100K pilotunda alt orta nokta kayıp terimi ayrıca denendi. İki modelin de eşleştirdiği 1.265 kutuda ortalama nokta hatası 5,95 pikselden 6,08 piksele çıktı. Bu pilotta terimin nokta konumlandırmasına faydası ölçülmedi.

Etiketli geçişlerin hepsi tek PREVENTION sürüşündendi. Giriş etiketi yanal geçişi gösterir. Hangi olayın çarpışma uyarısı gerektirdiğini belirlemek için ayrıca tehlike etiketi gerekir. Bu deney, genel yanlış alarm oranı veya birleşik kuralın çarpışma önleme başarısı hakkında sonuç çıkarmaya yetmez.

## Tekrar çalıştırma

Komutları çalıştırdıktan sonra `suite_summary.json` dosyası toplu sayıları, `geometry_metrics.csv` giriş tahminlerini ve `reference_metrics.csv` olay bazındaki uyarıları verir. [Çalıştırma komutları](../../README.md#genişletilmiş-video-değerlendirmesi)

| Ağırlık | SHA-256 |
|---|---|
| `yolo11s.pt` | `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` |
| `yolopv2.pt` | `f2a8c8374203ae3e67ff9c184e931f763957de92a993b23269e4e721627f1f8c` |
