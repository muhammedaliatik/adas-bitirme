# İki riskli vakada eksik şerit ve yaklaşma ölçümleri

Karşılaştırma, önceki deneyde kullanılan beş CCD klibi ile aynı gündüz kaydında yapıldı. YOLO11s ve YOLOPv2 ağırlıkları, tespit güven eşiği, ana TTC eşiği, sahne kesimleri ve referans işaretleri aynıdır. Yeni ölçüm seçeneği, önceki iz kurtarma, şerit tamamlama ve erken onay seçeneklerine eklendi. [Önceki deney](ttc_acil_giris_deneyi.md) · [CCD referans kareleri](ccd_riskli_giris_etiketleri.csv)

## İki uyarı neden oluşmamıştı?

| Klip | Araç ve yaklaşma ölçümü | Şerit ölçümü |
|---|---|---|
| `001036` | Aynı otomobil önce 10 numaralı izdeydi. 34–36. karelerde bu iz ölçüme girecek kutu alamadı. 37. karede araç yeni kimlikle döndü. Yeni kimlikte olaydan önceki üç gözlem, TTC için gereken süreyi ve örnek sayısını doldurmadı. | 33–35. karelerde YOLOPv2 şerit maskesi boştu. 36–38. karelerde aracın yakınındaki kesik sınır göründü, ikinci sınır ölçülemedi. |
| `001254` | Minibüsün izi optik akışla sürdü. 32–34. karelerde YOLO11s kutuyu ağırlıklı olarak `train` sınıfında verdi. Bu kutular elenince boyut geçmişi kesildi. | Çizgiler yolun yakın kısmında görüldü. Aracın altındaki satırda iki sınır yeterli biçimde ölçülemedi ve yol bağlantısında sol çizginin desteği zayıfladı. |

## Uygulanan ölçüm desteği

- Mevcut bir araç izinin çevresinde normal tespit yetersiz kalırsa aynı YOLO11s modeli hafif yumuşatılmış kareye de uygulanır. Yeni kutu yalnızca doğrulanmış bir izle eşleşebiliyorsa izleme girdisine eklenir. Takipçinin kimlik vermediği geçerli araç kutuları da kısa kesintilerde mevcut ize bağlanabilir.
- Sınıfı hatalı olabilecek bir kutunun geometrisi yalnızca önceden doğrulanmış araç izine ve aynı karedeki optik akış kutusuna benzersiz olarak uyuyorsa TTC geçmişine alınır. Uyarının tek çizgiyle verilmesi için güncel kutunun ByteTrack'ten doğrulanması gerekir.
- Tam şerit konumu ölçülemiyorsa mevcut çizgi parçalarından araca yakın sınır hesaplanır. Araç kutusunun içe doğru taşan kısmı iki yakın ölçümde artmalı, kutunun yüksekliği en az %15 büyümeli ve TTC en fazla 2 saniye olmalıdır. Bu kol `boundary_intrusion` olayı kaydeder ve tahmini şeride giriş süresi üretmez.

## Beş riskli klipte ölçüm

| Klip | Önceki birleşik uyarı | Yeni birleşik uyarı | Uyarıdan kaza etiketine kalan süre |
|---|---:|---:|---:|
| `000339` | 0,60 sn | 0,60 sn | 3,20 sn |
| `000923` | 2,40 sn | 2,40 sn | 0,60 sn |
| `001008` | 1,90 sn | 1,90 sn | 1,90 sn |
| `001036` | — | 3,70 sn | 0,50 sn |
| `001254` | — | 3,50 sn | 0,70 sn |

Kaza etiketinden önce birleşik uyarı alan hedef sayısı 3/5'ten 5/5'e çıktı. Elle işaretlenen şerit girişinden önce uyarı alan hedef sayısı her iki deneyde de 3/5. İki yeni uyarı da işaretlenen şerit girişinden 0,10 saniye sonra, araç sınırı geçerken oluştu. Yalnız TTC kuralı 2/5 hedefte kaza etiketinden önce uyardı. Aynı klipler geliştirme ve tekrar ölçümünde kullanıldı. Sonuçlar bu pilot örneklemle sınırlıdır.

Kaza etiketinden önce eşleşen hedefte geçerli TTC bulunan kare sayısı `001036` için 0'dan 14'e, `001254` için 0'dan 6'ya çıktı. Her iki klipte de dörder karede araca yakın şerit sınırı ölçüldü.

## Gündüz kontrol kaydı

| Aralık | Eski risk puanı | Yalnız TTC, önceki ve yeni | TTC + şeride giriş, önceki ve yeni |
|---|---:|---:|---:|
| Duran trafik, 45–51. saniyeler | 4 | 0 → 0 | 0 → 0 |
| Komşu şeritte kalan araç, 34,40–36,27. saniyeler | 0 | 0 → 0 | 0 → 0 |

1.932 karenin tamamında eski risk puanı 9, yalnız TTC 2 ve birleşik kural 2 uyarı üretti. İki sürümde de uyarılar aynı karelere denk geldi. 41,408. saniyedeki TTC tahmini 2,18'den 2,16 saniyeye değişti. [Gündüz kontrol aralıkları](../../ADAS_Dashcam_Referans.csv)

## Tekrar çalıştırma

```powershell
py -3 adas_video_experiment.py --input 001036.mp4 --output-dir outputs/ttc-olcum-demo --complete-lane --recover-tracks --urgent-cut-in --refine-measurements --warning-audio --no-summary
```

`events.csv` her uyarının zamanını ve gerekçesini verir. `tracks.csv` içindeki `boundary_side` ve `boundary_intrusion` tek çizgi ölçümünü, `track_source` ise kutunun kaynağını gösterir. Önceki deneyi tekrarlamak için aynı komut `--refine-measurements` seçeneği çıkarılarak kullanılabilir.
