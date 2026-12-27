# Görünür çizgi parçalarından şerit tamamlama

## Yöntem

Her araç için önce kutunun alt hizasındaki özgün YOLOPv2 şerit sınırı ölçümü aranır. Bu ölçüm eksikse, aynı görüntünün farklı satırlarındaki çizgi piksellerinden sol ve sağ sınır için aykırı noktalara dayanıklı doğrusal uyum hesaplanır. En az beş uyumlu örneğin görüntü yüksekliğinin en az %10'una yayılması gerekir. Uydurulan sınır, desteklenen satır aralığının en fazla görüntü yüksekliğinin %6'sı kadar dışına uygulanır. İki sınırın örtüştüğü bölümde şerit genişliğinin görüntünün altına doğru artması beklenir. [Şerit sınırı hipotezleri ve eksik çizgilerin takibi](https://escholarship.org/content/qt50n0c8cg/qt50n0c8cg.pdf) · [Şerit sınırlarında yol geometrisi kısıtları](https://openaccess.thecvf.com/content_WACV_2020/papers/Khan_Lane_detection_using_lane_boundary_marker_network_with_road_geometry_WACV_2020_paper.pdf)

Tek sınır görünüyorsa, yalnızca son 0,35 saniyede iki sınırdan ölçülmüş ve mevcut çizgiyle uyumlu bir şerit genişliği profili varsa diğer sınır kestirilir. Karede hiçbir sınır için yeterli çizgi parçası bulunmadığında şerit konumu belirsiz kalır. Sahne kesiminde genişlik profili sıfırlanır. Satır bazlı sonuçlar `lane_source` alanında `raw`, `spatial_pair`, `spatial_width` ve `missing` olarak kaydedilir. Deney seçeneği `adas_video_experiment.py --complete-lane` ile açılır.

## Aynı beş riskli CCD klibi

Karşılaştırmada önceki elle işaretlenmiş geçişler, kaza kareleri ve hedef kutuları kullanıldı. Her sürümde 0,35 tespit güveni, 3,0 saniye TTC eşiği, 1,2 saniye giriş süresi eşiği ve ardışık üç kare doğrulaması uygulandı. [CCD referansları](ccd_riskli_giris_etiketleri.csv) · [Önceki zamansal filtre deneyi](serit_kararliligi_deneyi.md)

| Ölçüm | Kare bazlı sınır | Zamansal filtre | Çizgi tamamlama |
|---|---:|---:|---:|
| Şerit konumu ölçülen araç iz gözlemi | 109/488 | 79/488 | 189/488 |
| Hedefi eşleşen vaka | 3/5 | 3/5 | 3/5 |
| Geçişten önce geometrik tahmin | 1/5 | 1/5 | 1/5 |
| `000923` giriş tahmininin erkenliği | 0,6 sn | 0,2 sn | 0,6 sn |
| Kaza etiketinden önce birleşik uyarı | 1/5 | 1/5 | 1/5 |
| Şerit dışı giriş tahmininden doğan erken uyarı | 0/5 | 0/5 | 0/5 |

Ek 80 ölçümün tamamı `000339` klibinde aynı karedeki iki çizgiye uydurulan sınırlar sayesinde hesaplandı. Bu klipte elle işaretlenmiş hedef kutusu ile model izi eşleşemedi. Artan gözlem sayısı bu nedenle doğru hedefe veya daha doğru şerit konumuna bağlanamaz. Tek çizgiden genişlikle tamamlama bu beş klipte kullanılmadı. Üç sürümdeki erken uyarı `001008` klibinde şerit içi TTC koşuluyla, CCD kaza etiketinden 1,9 saniye önce oluştu.

## Duran trafik ve gündüz kontrolü

| Ölçüm | Kare bazlı sınır | Zamansal filtre | Çizgi tamamlama |
|---|---:|---:|---:|
| Duran trafikte eski risk uyarısı (45–51 sn) | 4 | 4 | 4 |
| Duran trafikte yalnız TTC uyarısı (45–51 sn) | 0 | 0 | 0 |
| Duran trafikte birleşik uyarı (45–51 sn) | 0 | 0 | 0 |
| Tüm gündüz kaydında birleşik uyarı | 2 | 3 | 2 |
| Tüm gündüz kaydında şerit konumu ölçülen araç iz gözlemi | 1.373/8.697 | 1.351/8.697 | 1.395/8.697 |

Komşu şeritte geçiş kontrolünde (34,40–36,27 sn) tüm sürümler ve kurallar sıfır uyarı verdi. Çizgi tamamlama, 64,464 saniyelik gündüz kaydında 15 iki çizgili ve 7 tek çizgili olmak üzere 22 ek ölçüm üretti. Kare bazlı yöntemle çizgi tamamlamanın tüm gündüz uyarı kayıtları aynıydı. Zamansal filtrenin 60,527. saniyedeki ek uyarısı çizgi tamamlama ile oluşmadı. [Gündüz kontrol etiketleri](../../ADAS_Dashcam_Referans.csv)

Çizgi tamamlama, başlangıçtaki şerit konumu ölçümlerini korurken bazı eksik satırları tamamladı. Bu küçük örneklemde hedef eşleşmesi ve erken uyarı sayısı değişmedi. Yöntem araç tespiti veya takip kopukluğuna müdahale etmediği için hedef eşleşmesini iyileştirmek ayrı bir çalışma gerektirir. Yerel karşılaştırma tabloları `outputs/serit-tamamlama` klasöründe bulunur.
