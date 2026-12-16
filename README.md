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

## Çevrimdışı Video Deneyi

`adas_video_experiment.py`, ham görüntüden elde edilen aynı nesne ve takip
sonuçlarını kullanarak üç kuralı karşılaştırır.

| Kural | Karar |
| --- | --- |
| `legacy` | Pinhole mesafesi, yaklaşma hızı ve araç sınıfından risk skoru hesaplar. Ego şeridinde yüksek skor sürerse uyarı üretir. |
| `ttc_only` | Ego şeridindeki araç için tahmini çarpışma süresi (TTC) eşiğini kullanır. |
| `ttc_and_cut_in` | Şeride giriş süresini TTC ile birlikte değerlendirir. |

Önceki prototipin sürümü [3452ede](https://github.com/muhammedaliatik/adas-bitirme/tree/3452ede)
üzerinden açılabilir. [İlk notebook](ADAS_Sistemi.ipynb), [sesli demo](dashcam_ego_ses.mp4)
ve [dashcam](dashcam_son_test_metrics.csv), [gece](gece_son_metrics.csv) ve
[test](test_son_metrics.csv) ölçümleri tez karşılaştırmaları için kaynak oluşturur.

```powershell
py -3 adas_video_experiment.py --input dashcam_kırp.mp4 --output-dir outputs/video_experiment_dashcam --scene-start-frame 564 1154 1541
py -3 adas_video_evaluation.py --output-dir outputs/video_experiment_dashcam --reference ADAS_Dashcam_Referans.csv
```

`preview.mp4` deneysel uyarıyı gösterir. `events.csv` uyarı zamanlarını,
`tracks.csv` nesne başına ölçümleri, `summary.json` çalıştırma özetini içerir.
TTC, kutu yüksekliğinin tersinin değişiminden hesaplanır. Şeride giriş süresi,
kutunun alt orta noktasının tahmini şerit genişliğine göre yanal hareketinden
hesaplanır. Gerçek olayların etiketleri, erken uyarı süresini ve yanlış alarmı
değerlendirmek için ayrıca kullanılır.

[BDD100K pilot notebook’u](BDD100K_YOLO11s_Pilot_Colab.ipynb), standart YOLO11s ile
kutu alt orta noktası kaybı eklenen YOLO11s’i aynı veri üzerinde eğitir.
[Ortak kutu hücresi](BDD100K_Ortak_Kutu_Colab_Hucresi.py), iki modelin de eşleştiği
aynı doğrulama kutularındaki konum hatasını karşılaştırır.

[Video deneyi notebook’u](ADAS_Video_Deneyi_Colab.ipynb), pilotta kaydedilen
`standard_last.pt` ve `bottom_center_last.pt` dosyalarıyla çalışır. Yeni bir pilot
koşusu için notebook’taki `pilot` klasörünü kendi çıktı klasörünüze göre ayarlayın.
Ham video ve YOLOPv2 ağırlığıyla Colab paketini oluşturun.

```powershell
py -3 prepare_colab_bundles.py dashcam --video dashcam_kırp.mp4 --lane-model yolopv2.pt
```

Gerçek şerit geçişi deneyi için [PREVENTION](https://prevention-dataset.uah.es/)
Record 4 / Drive 3 ön kamera videosu (`video_camera1.mp4`, 10 FPS) kullanılır.
Referanslar veri setinin `f1` geçiş karesini ve hedef araç kutusunu içerir.

```powershell
py -3 prepare_colab_bundles.py prevention --video video_camera1.mp4
```

Oluşan ZIP dosyalarını Drive’daki `BDD100K` klasörüne yükleyin.
[PREVENTION Colab hücresini](ADAS_PREVENTION_Colab_Hucresi.py) video deneyi
notebook’unun sonuna ekleyerek üç klibi iki kayıtlı ağırlıkla çalıştırın.

### Pilot Sonuçları

- BDD100K pilotunda 1.000 eğitim ve 250 doğrulama görseli kullanıldı. İki modelin
  eşleştiği 1.265 kutuda ortalama alt orta nokta hatası 5,95 ve 6,08 piksel oldu.
  Alt orta nokta kaybıyla mAP@50–95 %16,38’den %17,56’ya çıktı. Konum hatası azalması ölçülmedi.
- Gündüz videosunda iki aracın da durduğu 45–51. saniye aralığında mevcut kural
  dört kez tetiklendi. TTC kullanan kurallar tetiklenmedi. Alt orta nokta kayıplı
  modelin ürettiği tek ek şeride giriş adayı, yan şeritte kalan bir araçtı.
  [TTC videosu](docs/deneyler/dashcam_ttc_demo.mp4) · [Referans ölçümü](docs/deneyler/dashcam_uyari_karsilastirmasi.csv)
- Etiketli üç gerçek geçişte iki pilot model de ikişer giriş tahmini üretti.
  Tahminler geçişten 0,4 ve 0,9 saniye önce oluştu. TTC ve şeride giriş kuralı
  bu üç geçişte alarm üretmedi. [Hazır YOLO11s ile ilk PREVENTION ölçümleri](docs/deneyler/prevention_giris_tahmini.csv)

## Test Videosu

[Bip sesinin duyulduğu dashcam test videosu](dashcam_ego_ses.mp4)

Bu video, ADAS pipeline'ının test kaydı üzerinde oluşturduğu çıktıdır. Görüntü
üzerindeki tespit ve risk bilgilerine ek olarak, risk koşulu oluştuğunda sistemin
ürettiği aralıklı bip-bip uyarıları MP4'e ses kanalı olarak eklenmiştir.
