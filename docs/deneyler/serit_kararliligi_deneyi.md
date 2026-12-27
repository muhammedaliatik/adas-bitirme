# Şerit sınırı kararlılığı ve uyarı tekrarı

## Denenen yöntem

YOLOPv2'nin verdiği sol ve sağ şerit sınırları görüntüdeki 35 sabit satırda örneklendi. Son ölçüm ile yeni ölçüm arasında 0,10 saniye zaman sabitli üstel filtre uygulandı. Son geçerli sınır, ölçüm düştüğünde en fazla 0,25 saniye kullanılabildi. Sınırın bir karede görüntü genişliğinin %10'undan fazla sıçraması da geçici ölçüm kaybı sayıldı. Araç konumu komşu iki satırın geçerli sınırları arasında hesaplandı. Sahne kesiminde filtre sıfırlandı. Filtre yalnızca önceki ve mevcut kareleri kullanır.

Filtre `adas_video_experiment.py --stabilize-lane` ile açılır. Bu deneyde her eşleştirilmiş araç gözleminde dedektör kutuları, iz kimlikleri ve TTC değerleri iki çalıştırma arasında birebir aynıydı. Tespit güveni 0,35, TTC eşiği 3,0 saniye, şeride giriş eşiği 1,2 saniye, uyarı doğrulaması ardışık üç kare olarak uygulandı. Eski risk puanı karşılaştırmada ayrı bir kural olarak yürütüldü.

## Beş riskli CCD klibi

| Ölçüm | Kare bazlı sınır | Zamansal filtre |
|---|---:|---:|
| Beş hedefte başarılı iz eşleştirmesi | 3/5 | 3/5 |
| Geçişten önce geometrik giriş tahmini | 1/5 | 1/5 |
| `000923` tahmininin erkenliği | 0,6 sn | 0,2 sn |
| Eski risk kuralıyla kaza etiketinden önce uyarı | 0/5 | 0/5 |
| Yalnız TTC ile kaza etiketinden önce uyarı | 1/5 | 1/5 |
| TTC + şeride giriş ile kaza etiketinden önce uyarı | 1/5 | 1/5 |
| Şerit dışı giriş tahmininden doğan erken uyarı | 0/5 | 0/5 |
| Şerit konumu hesaplanan araç gözlemi | 109/488 | 79/488 |

`001008` klibinde TTC kuralları her iki sürümde de aynı hedef için kaza etiketinden 1,9 saniye önce uyardı. `000923` klibinde iki sürümün de ölçüm verdiği beş ardışık araç-kare çiftinde, şerit genişliğine bölünmüş konum adımının medyanı 0,103'ten 0,035'e düştü. Bu sayı konum dizisindeki değişimi ölçer. Mutlak şerit konumu hatası için kare bazlı doğru konum etiketi gerekir. Filtre bu örnekte hareketi yumuşatırken ilk tahmini 0,4 saniye geciktirdi. [CCD kliplerinin etiketleri ve önceki sonuçları](riskli_seride_giris_deneyi.md)

## Duran trafik kontrolü

| Kural | 45–51 sn, kare bazlı sınır | 45–51 sn, zamansal filtre |
|---|---:|---:|
| Eski risk kuralı | 4 | 4 |
| Yalnız TTC | 0 | 0 |
| TTC + şeride giriş | 0 | 0 |

34,40–36,27. saniyelerdeki komşu şeritte geçiş kontrolünde de üç kuralın tamamı sıfır uyarıda kaldı. Gündüz kaydının tamamında iki TTC kuralı ikişer uyarıdan üçer uyarıya çıktı. Ek uyarı 60,527. saniyede, duran trafik kontrol penceresinin dışında oluştu. Bu ek uyarının doğruluğu için o anın ayrıca etiketlenmesi gerekir. [Gündüz referans aralıkları](../../ADAS_Dashcam_Referans.csv)

Bu pilotta zamansal filtre ek bir erken uyarı sağlamadı ve geçerli şerit ölçümlerini azalttı. Sonuçlar beş seçilmiş CCD klibi ile iki gündüz kontrol aralığına aittir.

## Gündüz, gece, yağmur ve sis kesitleri

Dört kısa ön kamera kesiti 20 kare/sn ve 960 × 540 çözünürlükte iki sürümle çalıştırıldı. Gündüz kesiti `dashcam_kırp.mp4` dosyasının 20–28. saniyelerinden, gece kesiti `gece.mp4` dosyasının 8. saniyesinden itibaren alındı. Yağmur ve sis için RoadData.AI'nin gerçek kayıt olarak işaretlediği `wx_14` ve `wx_21` kullanıldı. Bu iki örneğin görüntüleri iç değerlendirme lisansına tabidir. [RoadData.AI hava arşivi](https://catalog.roaddata.ai/weather/) · [Kullanım koşulları](https://catalog.roaddata.ai/terms.html)

| Kesit | Süre | Toplam araç iz gözlemi | Şerit konumu var, kare bazlı | Şerit konumu var, filtreli | Birleşik uyarı, iki sürüm |
|---|---:|---:|---:|---:|---:|
| Gündüz | 8,00 sn | 359 | 103 (%28,7) | 87 (%24,2) | 0 / 0 |
| Gece | 7,95 sn | 124 | 68 (%54,8) | 63 (%50,8) | 0 / 0 |
| Yağmur | 8,00 sn | 895 | 46 (%5,1) | 36 (%4,0) | 0 / 0 |
| Sis | 6,50 sn | 498 | 61 (%12,2) | 65 (%13,1) | 0 / 0 |

Şerit konumu oranı, konum hesaplanabilen araç iz gözlemlerinin toplam araç iz gözlemlerine oranıdır. Bu kesitlerin yol, trafik yoğunluğu ve kamera özellikleri farklıdır. Kesitlerde uyarının gerekliliğini ve şerit konumunun doğruluğunu belirleyen referans etiketler bulunmadığından, sayılar koşula göre doğruluk veya yanlış alarm oranı olarak yorumlanamaz.

### Sunum kayıtları

Sunum videosunda gündüz ve gece için yukarıdaki proje kesitleri kullanıldı. Yağmur ve sis gösterimi Pexels lisanslı iki ayrı 6,5 saniyelik kayıttan işlendi. Yağmur örneğinde 339, sis örneğinde 62 araç iz gözlemi oluştu. Her iki örnekte de iki sürümün şerit konumu ölçüm sayısı ve birleşik uyarı sayısı sıfırdı. Yağmur örneğinde araç içinin bir parçası da hatalı biçimde araç olarak kutulandı. Video görüntüsü kare bazlı sürümü, kutu renkleri mevcut risk puanını, yan panel ise birleşik kuralın uyarı sayılarını ve iki sürümdeki şerit konumu ölçümlerini gösterir. [Yağmur görüntüsü, Ayşenaz Bilgin](https://www.pexels.com/video/a-view-from-inside-a-car-on-a-rainy-day-15660166/) · [Sis görüntüsü, Talha Uğuz](https://www.pexels.com/video/foggy-highway-drive-through-autumn-scenery-34942920/) · [Pexels lisansı](https://www.pexels.com/license/)
