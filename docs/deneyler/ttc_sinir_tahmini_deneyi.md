# Tek şerit sınırıyla geçişi önceden tahmin etme

Önceki deneyde `001036` ve `001254` için araç boyutu ve tek şerit sınırı ölçümü geri kazanıldı. İlk uyarılar işaretlenen girişten bir kare sonra geldi. Bu deney, görünür sınıra göre son ölçümlerin değişimini kullanarak uyarıyı girişten önce verebilmek için yapıldı. Şerit giriş ve kaza zamanları önceki deneydeki referanslardan alındı. [Önceki ölçüm deneyi](ttc_olcum_dogrulama_deneyi.md) · [CCD referans kareleri](ccd_riskli_giris_etiketleri.csv)

## Yöntem

- Her ölçümde aracın altına yakın şerit çizgisi ile araç kutusunun içeri bakan kısmı arasındaki yatay uzaklık, kutu genişliğine bölünür. İki çizginin ölçülmesi gerekmez. Segmentasyon çizgisinin koptuğu önceki karelerde, çevresinden daha parlak olan dar çizgi parçaları üzerinden konum ölçümü yapılabilir. Uyarı anındaki son sınır ölçümü YOLOPv2'den gelmelidir.
- Son 0,30 saniye içinde aynı sınır yönünde en az üç ölçüm aranır. Bunlar en az 0,18 saniyeyi kapsamalı ve her iki aralıkta araç sınırın içine doğru ilerlemelidir. Görüntüde ani yer değiştiren sınırlar ve yeterince büyümeyen araç kutuları elenir.
- Ölçülen yanal hızla kutu genişliğinin %14'üne karşılık gelen giriş eşiğine kalan süre tahmin edilir. Birleşik uyarı için tahmin en fazla 0,35 saniye, TTC en fazla 1,25 saniye olmalı ve TTC ile giriş tahmini arasında en az 0,20 saniye kalmalıdır. Kullanıcının daha düşük TTC veya giriş eşikleri de uygulanır. Mevcut uyarı bölümü aynı araç için yinelenen bipleri birleştirir.

## Beş riskli klipte sonuç

| Klip | İşaretlenen giriş | Önceki ilk uyarı | Yeni ilk uyarı | Girişten önce kalan süre |
|---|---:|---:|---:|---:|
| `000339` | 2,70 sn | 0,60 sn | 0,60 sn | 2,10 sn |
| `000923` | 2,90 sn | 2,40 sn | 2,40 sn | 0,50 sn |
| `001008` | 3,60 sn | 1,90 sn | 1,90 sn | 1,70 sn |
| `001036` | 3,60 sn | 3,70 sn | 3,50 sn | 0,10 sn |
| `001254` | 3,40 sn | 3,50 sn | 3,30 sn | 0,10 sn |

Birleşik kuralın girişten önce uyardığı hedef sayısı 3/5'ten 5/5'e çıktı. Şerit dışından giriş tahminiyle verilen uyarı sayısı 1'den 3'e çıktı. `001036` ve `001254`'teki bipler işaretlenen girişten birer kare önce duyuldu. Bu iki klip 10 kare/saniye hızında olduğu için ölçülen fark 0,10 saniye. Önceki uyarıya göre iki klipte de 0,20 saniye kazanıldı.

Uyarı anında girişe kalan süre tahmini `001036` için 0,14, `001254` için 0,08 saniyeydi. Uyarılar kaza etiketinden sırasıyla 0,70 ve 0,90 saniye önce geldi. Aynı klipler geliştirmede de kullanıldı. Elde edilen süreler bu pilot deneye aittir.

## Gündüz kontrol kaydı

| Aralık | Eski risk puanı | Yalnız TTC, önceki ve yeni | Birleşik kural, önceki ve yeni |
|---|---:|---:|---:|
| Duran trafik, 45–51. saniyeler | 4 | 0 → 0 | 0 → 0 |
| Komşu şeritte kalan araç, 34,40–36,27. saniyeler | 0 | 0 → 0 | 0 → 0 |

1.932 karelik gündüz kaydında önceki ve yeni sürümün uyarı günlükleri bire bir eşleşti. Tek sınır tahmini bu kayda ek uyarı getirmedi. [Gündüz kontrol aralıkları](../../ADAS_Dashcam_Referans.csv)

## Tekrar çalıştırma

```powershell
py -3 adas_video_experiment.py --input 001036.mp4 --output-dir outputs/ttc-giris-demo --complete-lane --recover-tracks --urgent-cut-in --refine-measurements --forecast-boundary --warning-audio --no-summary
```

`events.csv` içinde `boundary_forecast` yeni tahminin verdiği uyarıyı gösterir. `tracks.csv` içindeki `forecast_boundary_source`, `forecast_boundary_intrusion` ve `forecast_boundary_entry_s` alanları ölçüm kaynağını, normalleştirilmiş yanal ilerlemeyi ve tahmin edilen giriş süresini verir.
