# ADAS sunumu

[Birleşik video](ADAS_Sunum_Yeni_Tasarim.mp4) · [Arayüz önizlemesi](Gunduz_Arayuz_Onizleme.jpg)

Gündüz, gece, kar, yağmur ve nesne sınıfları bölümleri ayrı oynatma başlıklarıyla
erişilebilir. Nesne etiketleri, takip kimliği, tahmini mesafe ve risk puanı
önceki deneyin kayıtlı gözlemlerinden gelir. Bazı sunum etiketleri görsel olarak
doğrulanıp düzeltilmiştir. Nesne sayımı karşılaştırması modelin ham sınıflarını
kullanır.

## Ölçüm sonuçları

| Gündüz sınıfı | Elle sayılan | Doğru bulunan |
| --- | ---: | ---: |
| Araba | 30 | 25 |
| Trafik ışığı | 2 | 2 |

Gündüzün üç kesitinde 0,2 saniye arayla 106 kare tarandı ve 211 görünüm
elle işaretlendi. Aynı nesne bir kez sayıldı. Doğru bulunan bir nesnenin,
işaretli karelerinden en az birinde aynı sınıfla ve en az %50 kutu kesişim
oranıyla (IoU) eşleşmesi gerekiyordu. Belirsiz veya çok küçük nesneler
kapsam dışındadır. İkinci inceleyici doğrulaması yapılmadı.

- [Gündüz envanteri](gunduz/Nesne_Envanteri.csv), [elle işaretlenen kutular](gunduz/Elle_Isaretlenen_Kutular.csv),
  [taranan kareler](gunduz/Taranan_Kareler.csv), [kare eşleşmeleri](gunduz/Kare_Eslesmeleri.csv) ve [sayım özeti](gunduz/Gunduz_Sayim_Ozeti.csv)
- [İlk örnek kare sayımları](Nesne_Sayim_Ozeti.csv). Gündüz kartında bu ilk örnek yerine yukarıdaki 106 karelik tarama kullanılır.
- [Uyarı zamanları](Uyari_Olay_Karsilastirmasi.csv). Bağımsız CCD olay etiketine
  göre gündüz, kar ve yağmurda sırasıyla 0,60 sn, 1,20 sn ve 0,10 sn önce
  uyarı verildi. Diğer iki uyarı için bağımsız olay zamanı işaretlenmemiştir.

## Sunumu yeniden üretme

Windows’ta Python bağımlılıkları, FFmpeg ve yerel model ağırlıklarını kurun.
Bir klasöre sunumda kullanılan özgün video dosyalarını aşağıdaki adlarla koyun.

- Gündüz ve gece · `dashcam_kırp.mp4`, `gece.mp4`
- Islak yol · `pexels-yagmur.mp4`
- [CCD](https://github.com/Cogito2012/CarCrashDataset) kesitleri ·
  `000923.mp4`, `001350.mp4`, `000642.mp4`, `001166.mp4`, `000076.mp4`,
  `001495.mp4`, `000218.mp4`, `000763.mp4`, `000098.mp4`, `000942.mp4`,
  `001408.mp4`, `000360.mp4`

Depo kökünden çalıştırın.

```powershell
py -3 -m pip install -r requirements.txt
py -3 -m sunum.sunumu_yenile --girdi sunum-girdileri --cikti outputs/sunum
```

`--ornek` ile her kesitin ilk karesi ve sonuç kartları üretilir.
`sunum/gozlemler.json.gz` kayıtlı kutuları, takip kimliklerini, deney
uyarılarını ve montaj zamanlarını içerir. Üretim komutu bunları kullanır,
şerit ve sürülebilir alanı YOLOPv2 ile işler.
