# Hibrit ADAS Projesi

Bu proje, YOLOPv2 ile şerit/sürüş alanı segmentasyonu ve YOLO11s ile nesne
tespitini aynı video akışında birleştirir. Güncel pipeline aşağıdaki bileşenleri
destekler:

- Pinhole kamera modeliyle yaklaşık monoküler mesafe tahmini
- ByteTrack ile nesnelerin kareler arası takip kimliği
- Takip edilen nesnenin yaklaşık yaklaşma hızı
- Mesafe, hız ve nesne sınıfına dayalı açıklanabilir risk skoru
- Yüksek risk devam ettiğinde aralıklı bip-bip uyarısı
- Kare bazlı ölçümlerin `*_metrics.csv` dosyasına kaydedilmesi

Mesafe ve hız değerleri kamera kalibrasyonu ve nesne boyutu varsayımlarına
dayandığı için yaklaşık değerlerdir; risk skoru kesin çarpışma olasılığı olarak
yorumlanmamalıdır.

## Çalıştırma

Gerekli dosyalar aynı klasörde bulunmalıdır:

- Giriş videosu (ör. `test.mp4`)
- `yolopv2.pt`
- `yolo11s.pt`

```powershell
py -3 hybrid_adas.py --input test.mp4 --output test_hibrit.mp4
```

Çalıştırma sonunda çıktı videosuna ek olarak aynı adla bir ölçüm dosyası oluşur:

```text
test_hibrit_metrics.csv
```

Sesli uyarının çıktı MP4'üne eklenebilmesi için sistemde FFmpeg bulunmalıdır.
Sesli uyarıyı kapatmak için:

```powershell
py -3 hybrid_adas.py --input test.mp4 --output test_hibrit.mp4 --no-audio
```

Kısa test için:

```powershell
py -3 hybrid_adas.py --max-frames 100
```

Notebook, deney ve görselleştirme için korunmuştur. Tekrarlanabilir ana
pipeline ise `hybrid_adas.py` dosyasındadır.

## Test Videosu

[Bip sesinin duyulduğu dashcam test videosu](dashcam_ego_ses.mp4)

Bu video, ADAS pipeline'ının test kaydı üzerinde oluşturduğu çıktıdır. Görüntü
üzerindeki tespit ve risk bilgilerine ek olarak, risk koşulu oluştuğunda sistemin
ürettiği aralıklı bip-bip uyarıları MP4'e ses kanalı olarak eklenmiştir.
