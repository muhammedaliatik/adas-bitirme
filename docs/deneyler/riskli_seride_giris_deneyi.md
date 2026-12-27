# Kamera aracını içeren riskli şeride giriş deneyi

Önceki PREVENTION deneyinde şerit geçişi kayıtlıydı. Bu deneyde kamera aracının da dahil olduğu, kaza karesi etiketli olaylarda üç uyarı kuralının zamanlaması ölçüldü. [Önceki PREVENTION deneyi](genisletilmis_video_deneyi.md)

## Veri ve seçim

Car Crash Dataset (CCD) arşivindeki gündüz, normal hava ve `egoinvolve=Yes` etiketli klipler tarandı. İlk kaza işaretinden önce en az 25 kare bulunan kayıtlar arasından, sabit rastgele seçimle her kaynak video kimliğinden bir klip alındı. Bu ölçütlerle çıkan 123 klipte, kazaya karışan hedefin yandan kamera aracının şeridine girdiği ve giriş çizgisinin görüntüde izlenebildiği örnekler arandı. Beş klip seçildi. Üçünde giriş komşu şeritten, ikisinde yol kenarı veya bağlantı yolundandı. [CCD veri seti ve etiket açıklaması](https://github.com/Cogito2012/CarCrashDataset) · [Akademik makale](https://doi.org/10.1145/3394171.3413827)

Klipler 50 kare, 10 kare/sn ve 1280 × 720 çözünürlüktedir. Her klipte giriş karesi, hedefin öndeki tekerleğinin görünür sınırı geçmeye başladığı yaklaşık ilk kare olarak elle işaretlendi. Giriş çizgisi araç tarafından örtüldüğünde görünen çizgi parçasının uzantısı kullanıldı. Kaza etiketi zamanı CCD'nin ilk `1` karesinden alındı. Giriş zamanı ve eşleştirme kutusu model çıktıları alınmadan kaydedildi. Kaynak ve giriş kareleri sıfırdan başlar. Değerlendirme kodu eşleştirme karesini birden saydığı için referans dosyasına bir eklenir. [Elle işaretlenen referanslar](ccd_riskli_giris_etiketleri.csv)

## Karşılaştırma

Hazır `yolo11s.pt`, `yolopv2.pt`, ByteTrack, 0,35 tespit eşiği, 3,0 sn TTC eşiği ve 1,2 sn giriş eşiği kullanıldı. Eski risk kuralı, yalnızca şerit içi TTC kuralı ve TTC ile şeride giriş süresini kullanan birleşik kural aynı tespitler üzerinde çalıştırıldı. Model izi, bağımsız araç kutusuyla seçili eşleştirme karesinde en az 0,50 IoU üzerinden bağlandı. Tam klip tarandı. Hedef araç için ilk uyarının manuel girişten ve resmî kaza etiketinden ne kadar önce olduğu ayrı hesaplandı. Diğer araçlara verilen uyarılar hedefe isabet sayılmadı.

## Sonuçlar

| Uyarı kuralı | Girişten önce | Kaza etiketinden önce | Kaza etiketinde veya sonrasında | Eşleşti, uyarı yok | Hedef eşleşmedi |
|---|---:|---:|---:|---:|---:|
| Eski risk kuralı | 0/5 | 0/5 | 0 | 3 | 2 |
| Yalnız TTC | 1/5 | 1/5 | 0 | 2 | 2 |
| TTC + şeride giriş | 1/5 | 1/5 | 0 | 2 | 2 |

| CCD klibi | Giriş (sn) | Kaza etiketi (sn) | Geometrik giriş tahmini | Hedef uyarısı |
|---|---:|---:|---|---|
| `000339` | 2,7 | 3,8 | Hedef eşleşmedi | Hedef eşleşmedi |
| `000923` | 2,9 | 3,0 | 2,3 sn, girişten 0,6 sn önce | Uyarı yok |
| `001008` | 3,6 | 3,8 | Tahmin oluşmadı | İki TTC kuralı 1,9 sn'de uyardı |
| `001036` | 3,6 | 4,2 | Tahmin oluşmadı | Uyarı yok |
| `001254` | 3,4 | 4,2 | Hedef eşleşmedi | Hedef eşleşmedi |

- **`001008`.** Hedef araç için uyarı, görünür giriş çizgisinden 1,7 sn, CCD'nin kaza etiketinden 1,9 sn önce verildi. Her iki TTC kuralı da aracın model tarafından şerit içinde değerlendirilmesiyle tetiklendi (`in_lane_ttc`). Bu klipte uyarının zamanlaması ile görüntüden işaretlenen şerit üyeliği arasında fark vardı.
- **`000923`.** İlk geometrik tahmin, etiketli girişten 0,6 sn önce üretildi. Bir sonraki karede, 2,4 sn'de 0,327 sn giriş süresi ve 0,786 sn TTC ile şerit dışı uyarı koşulu sağlandı. Koşul ardışık üç kare boyunca sağlanmadığı için alarm oluşmadı. Hedefin kaza öncesi 28 takip karesinin 8'inde şeride göre konum ölçülebildi.
- **`001036`.** Eşleşen iz giriş karesinde başladı. Kaza etiketinden önce eşleşen izde üç gözlem vardı ve bu gözlemlerde TTC veya şeride göre konum hesaplanamadı.
- **`000339` ve `001254`.** Önceden seçilen kare ve kutularda hedef, 0,50 IoU ile eşleşmedi. `000339` için o karede araç izi yoktu. `001254` için o karedeki tek araç izi, yolun diğer tarafındaki araca aitti.

Beş vakada birleşik kuralın şerit dışındaki giriş tahmininden ürettiği uyarı sayısı **0** oldu. Önceki gündüz/PREVENTION kontrol aralıklarından gelen sonuçlarla birlikte bakıldığında, yeni deney TTC'nin bazı riskli hedeflerde işe yaradığını, şeride giriş dalının ise kesintili ölçümlere duyarlı kaldığını gösteriyor. Beş seçilmiş gündüz vakasından genel başarı oranı veya kaza önleme sonucu çıkarılamaz. Geçişler elle işaretlendiği için, özellikle bir karelik (0,1 sn) farklar hassasiyet sınırındadır.

Yerel deney çıktıları `outputs/riskli-seride-giris/rapor` altında saklandı. `risk_warnings.csv` ilk uyarının kuralını ve iki referansa uzaklığını, `risk_diagnostics.csv` hedefin şerit/TTC ölçüm sayısını, `risk_summary.json` toplu sayıları verir. `outputs/riskli-seride-giris/kosular` altında her klibin özgün deney günlükleri ve işlenmiş önizlemesi bulunur.
