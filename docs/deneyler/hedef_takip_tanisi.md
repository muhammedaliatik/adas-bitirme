# İki kaçan hedefte tespit ve takip tanısı

İnceleme için CCD `000339` ve `001254` kliplerinde önceki eşleştirme kareleri korundu. Her hedef için dört ek kare ham görüntüden elle işaretlendi. Bu kutulara %50 kesişim/birleşim oranıyla (IoU) uyan dedektör kutuları ve ByteTrack çıktıları ayrı incelendi. Ham dedektör taramasında aynı YOLO11s ağırlığı kullanıldı ve düşük puanlı kutuları görebilmek için güven tabanı 0,05'e çekildi. [Elle işaretlenen tanı kutuları](ccd_hedef_takip_kutulari.csv) · [CCD olay referansları](ccd_riskli_giris_etiketleri.csv)

| Klip | Daha önce doğru araç izi | Önceden seçilen eşleştirme karesinde YOLO11s | Eşleştirme karesindeki sonuç |
|---|---|---|---|
| `000339` | 27. ve 28. karelerde araç izi 8 | 29. karede hedefle yeterli örtüşen tek kutu `train`, güven 0,120, IoU 0,583 | Uygun araç kutusu bulunmadığı için iz koptu |
| `001254` | 30. ve 31. karelerde araç izi 5 | 35. karede `truck` kutusu, güven 0,313, IoU 0,915. Aynı bölgede `train`, güven 0,461, IoU 0,913 | Kamyon kutusu 0,35 eşiğinde elendi. Tren sınıfı araç kurallarının dışında kaldı |

Her iki vakada iz daha önce başlamıştı. İlk kopma araç tespiti ve sınıflandırma aşamasında görüldü. `001254` için 36. karede kuvvetli araç tespiti gelince önceki çalıştırma yeni bir kimlik verdi. Büyütülmüş giriş, parlaklık düzeltmesi ve kırpılmış görüntülerden oluşan tanı taramasında `001254` için daha güçlü kutular görüldü. `000339` için eşleştirme karesinde 0,35'i geçen uygun araç kutusu bulunamadı.

## Uygulanan iz kurtarma

`adas_video_experiment.py --recover-tracks` seçeneğiyle etkinleşir. En az iki karede normal ByteTrack çıktısı bulunan araçlarda, dedektör kutuyu kaybettiğinde kutunun içinden görüntü noktaları ileri ve geri optik akışla doğrulanır. Önce ölçek ve dönmeyi birleştiren benzerlik dönüşümü denenir. Destek yetersizse iki eksende farklı ölçeklenmeye izin veren sınırlı afin dönüşüm kullanılır. Geçerli noktaların çoğunluğu, kutunun içinde yayılan destek, ölçek, dönme ve kayma denetimleri aranır.

Kurtarma, son normal tespitten itibaren en fazla 0,45 saniye kutu üretir. Akışla bulunan kutu yeterince örtüşüyorsa 0,15 ile 0,35 arasındaki araç tespiti mevcut kimliğe bağlanabilir. Tek başına akışla taşınan kutu takip kaydına yazılır, TTC hesabına ve uyarıya girmez. Zayıf bir tespitten sonra doğrulanan yeni kimlik, tek ve güçlü bir örtüşme eşleşmesi varsa 0,55 saniye içinde önceki kimliğe bağlanabilir. Düşük puanlı kutular yeni kimlik açmaz. [ByteTrack düşük güvenli kutu yaklaşımı](https://arxiv.org/abs/2110.06864) · [Ultralytics takip ayarları](https://docs.ultralytics.com/modes/track/)

Karşılaştırmada her iki sürüm `--complete-lane` ile çalışır. YOLO11s ve YOLOPv2 ağırlıkları, normal tespit eşiği (0,35), TTC ve giriş eşikleri, sahne kesimleri ve referans etiketleri aynıdır. Yeni yöntem ayrı bir deney seçeneğidir. Bu iki vaka tanıda kullanıldığı için yeni aynı-klip ölçümleri bağımsız bir başarı testi sayılmaz.

## Aynı beş riskli klipte sonuç

| Ölçüm | Önceki sürüm | İz kurtarma |
|---|---:|---:|
| Özgün eşleştirme karesinde iz bulunan hedef | 3/5 | 5/5 |
| Kaza etiketinden önce hedefe bağlanan TTC uyarısı | 1/5 | 2/5 |
| Geçişten önce geometrik şeride giriş tahmini | 1/5 | 1/5 |
| Şerit dışı giriş tahmininden doğan erken uyarı | 0/5 | 0/5 |
| Beş klipte üretilen birleşik uyarı toplamı | 2 | 2 |

`000339` klibinde 29. karede iz 8 yalnız optik akışla kurtarıldı (IoU 0,830). Bu sayede daha önce 0,6. saniyede aynı iz için kaydedilmiş TTC uyarısı hedefe bağlandı. Uyarı, CCD kaza etiketinden 3,2 saniye önce gelmişti ve şerit içi TTC koşuluna dayanıyordu. İz daha sonra yeniden koptu ve 33. karede hedef bulunamadı.

`001254` klibinde 35. karede güveni 0,313 olan kamyon kutusu iz 5'e bağlandı (IoU 0,915). Ardından normal tespit döndüğünde aynı kimlik sürdürüldü. 30–39. kareler boyunca hedef izi kesintisiz kaydedildi. Kaza etiketinden önce bu izde şerit konumu ve TTC üretilemediği için uyarı oluşmadı. Beş klibin uyarı günlükleri iki sürümde de aynıydı. Değişen sayaç, önceden kaydedilmiş uyarıların hangi hedefe bağlanabildiğini gösterir.

## Duran trafik kontrolü

| Kural | Önceki sürüm, 45–51 sn | İz kurtarma, 45–51 sn |
|---|---:|---:|
| Eski risk puanı | 4 | 4 |
| Yalnız TTC | 0 | 0 |
| TTC + şeride giriş | 0 | 0 |

34,40–36,27. saniyelerdeki komşu şeritte geçiş kontrolünde tüm kurallar sıfır uyarı verdi. Tam gündüz kaydında 9 eski risk, 2 yalnız TTC ve 2 birleşik uyarı her iki sürümde de aynı karede ve aynı iz için oluştu. 41,408. saniyedeki iki TTC uyarısında hesaplanan TTC yaklaşık 2,14'ten 2,18 saniyeye değişti. Kurtarma bu kayıtta 126 düşük güvenli araç gözlemi ve 104 yalnızca optik akışla taşınan araç kutusu ekledi. [Gündüz kontrol zamanları](../../ADAS_Dashcam_Referans.csv)

Kopma karelerinin görsel karşılaştırması, kare bazlı eşleşmeler ve kontrol uyarıları `outputs/hedef-takip-karsilastirma` klasöründe bulunur.
