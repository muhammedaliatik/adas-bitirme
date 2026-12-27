# TTC ve şeride giriş uyarısında erken onay

Gündüz kaydının 45–51. saniyelerinde eski risk puanı kuralı dört kez uyardı. Öndeki hedef için hesaplanabilen en düşük TTC 16,2 saniyeydi. Bu değer 3 saniyelik uyarı eşiğinin üzerinde kaldı. Bu deneyde TTC, kutu yüksekliğinin zamanla değişiminden elde edilen koşullu bir çarpışma süresi tahminidir. [FHWA TTC tanımı](https://www.fhwa.dot.gov/publications/research/safety/08051/02.cfm)

CCD `000923` klibinde araç 2,4. saniyede şeride doğru ilerlerken tahmini TTC 0,79 saniye, şeride giriş süresi 0,33 saniyeydi. Standart birleşik kuralın bütün koşulları bir karede sağlandı. Kural üç ardışık kare beklediği için uyarı oluşmadı.

## Yöntem

`--urgent-cut-in` açıldığında birleşik kural, TTC en fazla 1,0 saniye ve şeride giriş tahmini en fazla 0,60 saniye olan adaylarda erken onayı değerlendirir. Bu iki tahmin arasında en az 0,20 saniye fark aranır. Son 0,35 saniyede doğrudan tespitten ve mevcut şerit çizgilerinden en az dört gözlem kullanılmalıdır. İzin aynı taraftan içeri yönelmesi ve kutu yüksekliğinin en az %12 artması gerekir.

YOLOPv2 sürülebilir alan maskesi, araç kutusunun alt orta noktası ile şeridin araca yakın iç kısmı arasında örneklenir. En az iki satırda iki uçta %60, aradaki kesitte %80 yol desteği aranır. Şerit merkezindeki geçici bir görüntü örtülmesi böylece tek başına kararı belirlemez. Standart üç kareli onay, diğer adaylar için kullanılmaya devam eder.

## Pilot sonuçları

| Ölçüm | Standart birleşik kural | İlk erken onay | Son erken onay |
|---|---:|---:|---:|
| CCD olayından önce uyarılan hedef | 2/5 | 3/5 | 3/5 |
| Şerit dışındayken giriş tahmininden doğan erken uyarı | 0/5 | 1/5 | 1/5 |
| Duran trafik, 45–51. saniyeler | 0 | 0 | 0 |
| Komşu şeritte kalan araç, 34,40–36,27. saniyeler | 0 | 1 | 0 |
| PREVENTION sürüşünde önceki kayda eklenen uyarı | 0 | 2 | 0 |

CCD `000923` uyarısı elle işaretlenen şerit geçişinden 0,50 saniye, CCD olay etiketinden 0,60 saniye önce oluştu. `001036` klibinde tehlike öncesinde hedefe ait TTC ve şerit ölçümü yetersizdi. `001254` klibinde hedef izlendi, ancak uyarı için gerekli yaklaşma ve şerit ölçümleri oluşmadı. [CCD referans kareleri](ccd_riskli_giris_etiketleri.csv) · [Gündüz kontrol aralıkları](../../ADAS_Dashcam_Referans.csv)

PREVENTION karşılaştırmasında kayıtlı izler üzerinde kararlar tekrar oynatıldı ve uygun aday karelerinde sürülebilir alan maskesi görüntüden tekrar çıkarıldı. İlk erken onayda eklenen iki uyarı, bariyerin ötesindeki araçlara aitti. Son çalıştırmada toplam uyarı sayısı eski çalıştırmadaki gibi 9 kaldı. Bu klipler kuralı geliştirmek için kullanıldı. Bağımsız görüntülerde başarı ve yanlış uyarı oranları ayrıca ölçülebilir. [PREVENTION kontrol aralıkları](prevention/record4_drive3_referans.csv)

## Çalıştırma

```powershell
py -3 adas_video_experiment.py --input 000923.mp4 --output-dir outputs/ttc-acil-demo --complete-lane --recover-tracks --urgent-cut-in --warning-audio --no-summary
```

`events.csv` dosyasında `confirmation=urgent_history` erken onayı gösterir. `tracks.csv` ölçümleri, `preview.mp4` ise uyarının görüntüsünü ve `--warning-audio` seçildiyse bip sesini içerir. Karşılaştırma için aynı komutu `--urgent-cut-in` seçeneğini kaldırarak çalıştırın.
