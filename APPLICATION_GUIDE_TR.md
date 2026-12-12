# Beşiktaş Duygu Analizi ve Yorum Etiketleme Kılavuzu

Proje, Beşiktaş hakkında yazılmış Türkçe futbol yorumlarını Olumlu, Olumsuz ve Nötr olarak sınıflandırır. 8501 numaralı porttaki pano, kayıtlı modelle tahmin yapar ve deney raporlarını gösterir. 8502 numaralı porttaki uygulama, gerçek maç yorumlarını toplamak ve elle etiketlemek için kullanılır.

## Yerelde çalıştırma

Proje dizininde sanal ortamı etkinleştirin. Ortam ve bağımlılıklar henüz kurulmadıysa kurulum adımlarını izleyin. [Proje kurulumu](README.md#local-setup)

Bir terminalde panoyu başlatın ve tarayıcıdan [localhost:8501](http://localhost:8501) adresini açın.

```sh
source .venv/bin/activate
streamlit run app.py --server.port 8501
```

İkinci terminalde etiketleme uygulamasını başlatın ve [localhost:8502](http://localhost:8502) adresini açın.

```sh
source .venv/bin/activate
streamlit run annotate.py --server.port 8502
```

Uygulamalar aynı proje dizinindeki dosyaları okur. Etiketleme ekranı açılmazsa önce maç dosyasının varlığını kontrol edin. Pano, ilgili model veya rapor dosyası eksik olduğunda o bölümde bilgi verir.

Dosya yükleyicinin dosya seçme ve sürükle-bırak metinleri gibi Streamlit'in kendi bileşen metinleri İngilizce görünebilir.

### Bu çalışma kopyasındaki sonuçlar

| Kaynak | Mevcut durum | Ekrana yansıması |
| --- | --- | --- |
| `data/matches.csv` | Tamamlanan Süper Lig ve UEFA Avrupa Ligi lig aşaması maçlarının yerel kaydıdır. | Maç Panosu'ndaki sezon sayıları ve maç tablosu bu dosyadan gelir. |
| `data/raw_comments.csv` ve `data/labeled_comments.csv` | İçe aktarılan yorumları ve sonradan elle verilen duygu etiketlerini saklar. | Yorum kapsamı maçtan maça değişir. Pano, ham yorumları bir maçla eşleştirerek tahmin yapar ve yüklenen bir yorum dosyasını ayrıca analiz edebilir. |
| `models/best_model.joblib` | FSMTSAD ve BilTweetNews ile eğitilmiş, sözcük TF-IDF özelliklerini kullanan `LinearSVC`. | Tek yorum, toplu yorum ve maç yorumu tahminlerinde kullanılan Temel modeldir. |
| `models/best_feature_model.joblib` | Sözcük ve karakter TF-IDF özelliklerini birlikte kullanan, özellik deneyinin kazananı `LinearSVC`. | Hata Analizi raporunda ve Model Açıklanabilirliği sekmesinde Hibrit model olarak yer alır. |
| Akademik deney ve hata raporları | Doğrulama, akademik test ve hata analizi sonuçları kaydedilmiş. | Model Performansı ve Hata Analizi sekmelerindeki akademik puanlar bu raporlardan gelir. |
| `results/domain_adaptation/` | Kayıtlı futbol alan uyarlaması raporu bulunmuyor. | Futbola özel doğrulama ve bağımsız futbol test puanları henüz gösterilemez. |
| `results/error_analysis/challenge/` | Ek dilsel zorluk raporu bulunmuyor. | Hata Analizi sekmesinin son bölümünde dosya hazırlama bilgisi görünür. |

## 8501 · Beşiktaş Duygu Analizi

Sayfanın sağ üstündeki **Tahmin modeli** alanı o anda yüklü sınıflandırıcıyı ve model dosyasını gösterir. Beş sekme yorum analizi, maç inceleme, akademik deney sonuçları, model hataları ve tahmin açıklamalarını birbirinden ayırır. Üç duygu sınıfı grafikte ve tablolarda yeşil, pembe-kırmızı ve gri renklerle sırasıyla Olumlu, Olumsuz ve Nötr olarak gösterilir.

### Duygu Analizi

**Tek yorum.** **Türkçe yorum** alanına bir yorum yazın ve **Yorumu Analiz Et** düğmesine basın. **Tahmin edilen duygu** kartı modelin seçtiği duygu sınıfını gösterir. Yorum boşsa veya ön işleme sonunda kullanılabilir metin kalmazsa uyarı görünür.

**Toplu analiz.** **Girdi yöntemi** seçicisi iki biçim sunar.

- **Yorum yapıştır** seçeneğinde **Yorumlar** alanına her satırda bir yorum olacak şekilde metin girin.
- **CSV yükle** seçeneğinde **Toplu yorum CSV dosyası** alanına `text` başlıklı bir sütunu olan dosyayı yükleyin. Form, yorum metnini o sütundan okur.
- **Yorumları Analiz Et** düğmesi kullanılabilir satırlara sırayla tahmin uygular. Kullanılabilir metin kalmayan satırlar atlanır. **Toplu analiz sonuçları** bölümü atlanan satır sayısını bildirir.
- Üç duygu kartındaki sayı, o sınıfa atanan yorum sayısıdır. Altındaki yüzde, bu sayının analiz edilen yorumların toplamına oranıdır. Yüzdeleri yorum grubunun tahmin dağılımı olarak okuyun.
- Halka grafiğin merkezinde analiz edilen yorum sayısı bulunur. Renkli dilimlerin büyüklüğü duygu oranını gösterir. İmleci bir dilime getirdiğinizde duygu, yorum sayısı ve oran görünür.
- Sonuç tablosunun **Yorum** sütunu girdi metnini, **Tahmin** sütunu modelin sınıfını gösterir. **Tahminleri CSV Olarak İndir** düğmesi `sentiment_predictions.csv` dosyasını verir. İndirilen dosyanın başlıkları `text,sentiment`, sınıf değerleri `positive`, `negative` ve `neutral` biçimindedir.

Her iki form da `models/best_model.joblib` dosyasındaki kayıtlı işlem hattını kullanır. Bu işlem hattı metni ön işler, sayısal özelliklere dönüştürür ve sınıfı tahmin eder.

### Maç Panosu

Pano maç tarihini, rakip ve skor bilgilerini `data/matches.csv` dosyasından okur. Skorun ilk sayısı Beşiktaş'ın golüdür. Maç sonuçlarının kaynağı yerelde hazırlanmış sezon dosyasıdır. [Maç verisi hazırlama adımları](README.md#prepare-matches-and-import-comments)

**Sezon özeti.** Tamamlanan maç sayısı ile galibiyet, beraberlik ve mağlubiyet sayıları yerel maç dosyasının tamamını özetler. Atılan ve yenilen goller ilgili maçlardaki gol sayılarının toplamıdır. Galibiyet oranı, galibiyet sayısının tamamlanan maç sayısına bölümüdür. Aşağıdaki filtreler özetin altındaki bölümleri daraltır. Özet kartları yerel dosyanın tamamına göre kalır.

| Filtre veya giriş | Kullanımı |
| --- | --- |
| Maçlar | Tarih ve rakip adıyla görünen bir veya daha fazla maçı seçin. |
| Rakip | Seçili rakiplerin maçlarını gösterin. |
| Maç sonucu | Beşiktaş açısından galibiyet, beraberlik veya mağlubiyet seçin. |
| Turnuva | Süper Lig veya UEFA Avrupa Ligi maçlarını seçin. |
| Saha | İç saha, deplasman veya tarafsız saha seçin. |
| Tarih aralığı | Başlangıç ve bitiş tarihini seçin. Aralık iki uç tarihi de içerir. |
| Maç yorumları CSV dosyası | İsteğe bağlı olarak `raw_comments.csv` şemasına uyan bir dosya yükleyin. Yükleme varsa ekrandaki analiz o dosyayı kullanır. Diğer durumda `data/raw_comments.csv` okunur. |

Birden fazla alan doldurulduğunda maçın tüm filtrelere uyması gerekir. Bir çoklu seçim alanı boş olduğunda o alan için kısıt uygulanmaz. Maç yorumları için zorunlu başlıklar `comment_id,match_id,match_date,opponent,match_result,source,text` olur. Eşleştirme `match_id` ile yapılır. Maç listesinde bulunmayan kimlikler atlanır ve adetleri bildirilir. Yükleme yalnızca bu panodaki analiz için kullanılır. Yerel yorum dosyasına ekleme işlemi 8502 numaralı uygulamada yapılır.

**Maç sonuçları ve yorum kapsamı.** Tabloda maçın tarihi, rakibi, skoru, sonucu ve saha bilgisiyle birlikte gelen yorum sayısı, analiz edilen yorum sayısı ve duygu verisinin durumu gösterilir. Gelen yorum sayısı maçla eşleşen satırları sayar. Analiz edilen sayı, kullanılabilir metni olan ve modelden tahmin alınan satırların sayısıdır. Örneğin üç eşleşen yorumdan biri yalnızca ön işlemede kaldırılan bir bağlantı içeriyorsa analiz edilen sayı iki olabilir. Bilinen boş bir yorum listesinde sayı sıfırdır. Dosya okunamıyorsa veya yorum varken model yüklenemiyorsa hesaplanamayan alanlar boş gösterilir. Bu tablonun üstündeki özet, kaç maçın gösterildiğini ve yorum tahminlerinin kapsamını belirtir.

**Maç yorumlarının duygu analizi.** Analiz edilen yorumların ve en az bir tahmini olan maçların toplamı görünür. Duygu kartları seçili maçlardaki analiz edilmiş tüm yorumlar üzerinden adet ve oran verir.

- Maça göre duygu dağılımı grafiğinde her yatay çubuk bir maçı, renkli dilimler o maçın duygu oranlarını gösterir. Yatay eksen yüzde ölçeğidir. İmleçle maç, duygu ve oran okunur. Yorum tahmini olmayan maç için çubuk çizilmez.
- Maç tarihine göre duygu eğilimi grafiği aynı maç oranlarını tarihe göre bağlar. Yatay eksen tarih, dikey eksen o maçta analiz edilen yorumlar içindeki orandır. Çizgi için en az iki farklı maç tarihi gerekir. Tek bir maçta yeterli yorum olsa bile ikinci bir tarih gerekir.

**Maç ayrıntıları.** **Bir maç seçin** menüsü üstteki filtrelere uyan maçları listeler. Seçili maç için Beşiktaş skoru, rakip, tarih, saha ve sonuç görünür. Analiz edilmiş yorum varsa kartlar sadece o maça ait duygu sayılarını ve oranlarını hesaplar. Tahmin yoksa bilgi mesajı kapsam tablosundaki nedeni gösterir.

**Maç sonucuna göre duygu dağılımı.** Kapsam tablosu her maç sonucu için maç sayısını, en az bir tahmini olan maç sayısını ve analiz edilen yorum sayısını gösterir. Alttaki iki tablo ve yatay yığılmış grafikler aynı üç duyguya iki farklı ağırlıkla bakar.

- **Maç başına eşit ağırlıklı ortalama** önce her maçın duygu oranını bulur, sonra oranları ortalar. Analiz edilebilen her maç aynı ağırlığı taşır.
- **Tüm yorumlar bir arada** hesabında her yorum aynı ağırlığı taşır. Daha fazla yorumu olan maçın etkisi artar.
- Örneğin bir galibiyet maçında 10 yorumun tamamı, başka bir galibiyet maçında 90 yorumun yarısı olumluysa eşit ağırlıklı olumlu oran %75, yorumları birleştiren oran %55 olur. Bunlar hesaplama örneğidir. Boş oranlar kullanılabilir duygu verisi bulunmadığını gösterir.

**Yorum inceleme.** Tahminler varsa **Yorumun ait olduğu maç** ve **Tahmin edilen duygu** filtrelerini, ayrıca **Yorum metninde ara** alanını kullanabilirsiniz. Arama yazdığınız metni büyük ve küçük harf ayrımı yapmadan arar. Üstteki maç filtreleri geçerli kalır. Tablo yorum metni, tahmin, kaynak, yorum ve maç kimliği, maç tarihi, rakip, saha, skor ve sonuç bilgilerini gösterir. **Filtrelenen Tahminleri CSV Olarak İndir** düğmesi `match_predictions.csv` dosyasını verir. Bu filtreler yorum tablosu ve indirme için geçerlidir. Üstteki maç grafiklerini belirleyen seçimler sayfanın başındaki filtrelerdir.

### Model Performansı

Bu sekme önceden kaydedilmiş deneyleri okur. Doğrulama kümesi modelleri karşılaştırmaya ve deney seçmeye, bağımsız test kümesi seçilen modelin ayrılmış verideki performansını ölçmeye yarar.

| Ölçüt | Nasıl okunur |
| --- | --- |
| Doğruluk | Doğru tahminlerin bütün tahminlere oranı. |
| Kesinlik | Bir sınıf için modelin o sınıfa atadığı yorumlardan ne kadarının gerçekten o sınıfa ait olduğu. |
| Duyarlılık | Bir sınıf için o sınıfa ait gerçek yorumlardan ne kadarının model tarafından bulunduğu. |
| F1 | Kesinlik ve duyarlılığın harmonik ortalaması. İki değerden biri düşükse F1 de düşer. |
| Makro ortalama | Her duygu için ayrı hesaplanan puanların eşit ağırlıklı ortalaması. Az örnekli bir duygu da çok örnekli bir duygu kadar ağırlık alır. Makro F1, her sınıfın F1 değerinin ortalamasıdır. |
| Destek ve ağırlıklı ortalama | Destek, sınıfa ait gerçek örnek sayısıdır. Ağırlıklı ortalama her sınıfın puanına destek sayısı kadar ağırlık verir. |
| Yüzde puan | Yüzde olarak verilen iki puanın farkı. %88 ile %86 arasındaki fark +2 yüzde puandır. |

**Deneylere genel bakış.** Kullanımdaki model, veri kümesi büyüklüğü ile eğitim, doğrulama ve test boyutları görünür. Akademik bölmede 11.491 eğitim, 2.462 doğrulama ve 2.463 test örneği vardır. Toplam 16.416 örnektir. Temel modelin doğrulama Makro F1 değeri %86,78, özellik deneyinin kazananı olan Hibrit modelin değeri %88,28'dir. İki değerin farkı yuvarlanmamış puanlarla +1,50 yüzde puandır. FSMTSAD'deki üretilmiş ve artırılmış metinlerin benzer varyantları farklı bölümlerde kalmış olabilir. Bu olası veri sızıntısı akademik puanları iyimser gösterebilir.

**Doğrulamada algoritma karşılaştırması.** Nokta grafiğinde yatay eksen akademik doğrulama Makro F1 değerini, dikey eksen sınıflandırıcıyı gösterir. Renk eğitim yapılandırmasını ayırır. Noktanın üzerine gelince sınıflandırıcı, eğitim verisi ve skor görünür. Genel tablo her yapılandırma ve sınıflandırıcı için doğruluk, makro kesinlik, makro duyarlılık, Makro F1, yorum sayısı ve eğitim örneği sayısını verir. İki eğitim yapılandırması FSMTSAD ve FSMTSAD + BilTweetNews olur. Her biri `MultinomialNB`, `LogisticRegression` ve `LinearSVC` ile denenmiştir. **Kaynağa göre algoritma doğrulama skorları** bölümü FSMTSAD ve BilTweetNews doğrulama yorumlarını ayrı gösterir. **Kayıtlı algoritma karşılaştırma grafiği** bölümü aynı genel Makro F1 puanlarını çubuk grafik olarak gösterir. Kaynak dosyalar `results/metrics.csv` ve `results/model_comparison.png` olur.

`MultinomialNB`, hangi özelliklerin her sınıfta ne kadar sık görüldüğünden hareketle sınıfları karşılaştırır. `LogisticRegression` özelliklerden bir sınıfın tahminine katkı veren ağırlıklar öğrenir. `LinearSVC` sınıfları özellik uzayında doğrusal sınırlarla ayırır ve eğitim örnekleriyle sınır arasındaki açıklığı gözetir.

**Doğrulamada özellik çıkarımı.** Ekran başında bütün özellik deneyleri arasındaki kazanan görülür. **Sınıflandırıcılar** seçimi matris sütunlarını ve alt tabloyu daraltır. **Matriste gösterilecek ölçüt** seçicisinde doğruluk, makro kesinlik, makro duyarlılık veya Makro F1 seçilebilir. Satır özellik yöntemini, sütun sınıflandırıcıyı gösterir. Açık renkli hücreler seçili ölçütte daha yüksek değeri gösterir. Alt tablodaki sıra her zaman genel doğrulama Makro F1 sırasıdır. Tablo ayrıca yöntem, sınıflandırıcı, Makro F1, özellik sayısı, eğitim süresi ve yakınsama uyarısını gösterir. Eğitim süresi özellik çıkarıcı ile sınıflandırıcının uyum sürelerinin toplamıdır. Yakınsama uyarısı, eğitimdeki eniyileme işleminin durma koşulu için bir uyarı kaydedildiğini belirtir.

| Özellik yöntemi | Metni nasıl temsil eder |
| --- | --- |
| Sözcük torbası (1,2) | Tek sözcüklerin ve art arda gelen iki sözcüklü parçaların sayıları. |
| Sözcük TF-IDF (1,1) | Tek sözcüklerin TF-IDF ağırlıkları. |
| Sözcük TF-IDF (1,2) | Tek sözcüklerin ve art arda gelen iki sözcüklü parçaların TF-IDF ağırlıkları. |
| Karakter TF-IDF (3,5) | Sözcük sınırları içinde 3, 4 ve 5 karakter uzunluğundaki parçaların TF-IDF ağırlıkları. |
| Hibrit TF-IDF | Sözcük TF-IDF (1,2) ve Karakter TF-IDF (3,5) özelliklerinin birleşimi. |

N-gram, ardışık *n* metin biriminden oluşan parçadır. Örneğin iki sözcüklü N-gram, bir sözcüğü hemen sonrasındaki sözcükle birlikte temsil eder. TF-IDF, bir parçanın yorum içindeki sıklığını ve eğitim metinlerinin genelinde ne kadar yaygın olduğunu birlikte hesaba katar. Beş özellik yöntemi ve üç sınıflandırıcı 15 eşleşme oluşturur. `results/feature_comparison.csv` dosyasındaki deneyde 200.606 özellik kullanan Hibrit TF-IDF ve `LinearSVC` birinci sıradadır.

**Kaynağa göre doğrulama performansı.** Temel model ve özellik deneyinin kazananı için FSMTSAD ve BilTweetNews Makro F1 değerleri yan yana verilir. Fark sütunu, FSMTSAD değerinden BilTweetNews değerinin çıkarılmasıyla yüzde puan cinsinden elde edilir. Bu kopyada Temel model FSMTSAD'de %87,96 ve BilTweetNews'te %64,42, Hibrit model aynı kaynaklarda %89,33 ve %67,72 Makro F1 almıştır. FSMTSAD doğrulamasında 2.339, BilTweetNews doğrulamasında 123 örnek vardır. Kaynak farkını örnek sayıları, sınıf dağılımı ve metin kaynaklarıyla birlikte değerlendirin.

**Temel modelin akademik test değerlendirmesi.** Akademik doğrulamayla seçilen Temel model, ayrılmış 2.463 akademik test örneğinde %86,52 doğruluk, %86,49 makro kesinlik, %86,49 makro duyarlılık ve %86,48 Makro F1 almıştır. Sınıflandırma raporu her duygu için kesinlik, duyarlılık, F1 ve örnek sayısını, ardından makro ve ağırlıklı ortalamaları gösterir. Karışıklık matrisinde satırlar gerçek etiket, sütunlar tahmindir. Köşegen doğru tahmin sayısını verir. Köşegenin dışındaki her hücre, satırdaki gerçek duygudan sütundaki duyguya kaç yanlış tahmin yapıldığını gösterir. Kaynak dosyalar `results/test_metrics.json`, `results/classification_report.csv` ve `results/confusion_matrix.png` olur.

**Futbola özel değerlendirme.** Bu çalışma kopyasında ilgili rapor henüz bulunmuyor. `results/domain_adaptation/` altında rapor üretildiğinde aşağıdaki bölümler açılır.

- **Futbol geliştirme kümesinde doğrulama** 11 yapılandırmanın sırasını verir. Geliştirme maçlarından her seferinde biri ayrılır. Tüm ayrılmış geliştirme yorumlarına ait tahminler bir araya getirilir ve Makro F1 bu tahminlerin tamamı üzerinde hesaplanır. Tabloda eğitim verisi, özellik yöntemi, sınıflandırıcı, kat ve örnek sayıları, sınıf destekleri ve değerlendirme puanları bulunur. **Maça göre doğrulama skorları ve sınıf örnek sayıları** bölümünde ayrılan maçın kimliği, doğrulama yorumları ve varsa o katta eğitimde kullanılan futbol yorumlarının sayıları ve sınıf destekleri incelenebilir.
- **Bağımsız test sonuçları** ayrılmış futbol testindeki aday ile karşılaştırma deneylerini ve seçilen yapılandırmanın sabit akademik test sonucunu listeler. **Alan uyarlaması test raporları ve karışıklık matrisleri** bölümünde **Alan uyarlaması test kümesi** ve **Alan uyarlaması test deneyi** seçicileri yer alır. Deney, eğitim yapılandırması, özellik çıkarımı ve sınıflandırıcı bileşimidir. Sağdaki matriste gerçek ve tahmin edilen sınıflar, soldaki sınıflandırma raporunda sınıf puanları ve destekleri görünür.
- **Eşleştirilmiş uyarlama karşılaştırmaları** aynı sınıflandırıcı ve özellik ayarlarına sahip dört çift üzerinden, yalnız akademik verili ve futbol yorumlarıyla uyarlanmış modelleri karşılaştırır. Geliştirme doğrulaması ile bağımsız futbol testi ayrı satırlardadır. Kazanım, uyarlanmış model ile yalnız akademik modelin Makro F1 farkıdır ve yüzde puanla gösterilir.

### Hata Analizi

Sekme `results/error_analysis/` altındaki raporları okur. Temel model ve Hibrit model aynı 2.462 etiketli akademik doğrulama yorumu üzerinden karşılaştırılır. İlk tablo her modelin dosya adını, doğruluğunu, makro kesinliğini, makro duyarlılığını ve Makro F1 değerini verir. Dört kart ve yatay çubuk grafik, iki tahmini gerçek etikete göre gruplar. Grafik yatay eksende yorum sayısını gösterir. İmleci çubuğa getirdiğinizde karşılaştırma sonucu ve sayı görünür.

| Karşılaştırma sonucu | Anlamı | Yerel rapordaki sayı |
| --- | --- | ---: |
| İki model de doğru | İki model de gerçek etiketi buldu. | 2.084 |
| Hibrit model düzeltti | Temel model yanıldı, Hibrit model doğru tahmin etti. | 90 |
| Hibrit model hata yaptı | Temel model doğru tahmin etti, Hibrit model yanıldı. | 53 |
| İki model de yanlış | İki model de gerçek etiketten farklı bir sınıf tahmin etti. | 235 |

**Karışıklık matrisleri.** İki modelin matrisleri ortak renk ölçeğiyle gösterilir. Satır gerçek duygu, sütun tahmindir. Alt tablo her model için en sık görülen üç yanlış gerçek etiket ve tahmin çiftini hata adediyle gösterir. Bu kayıtlı raporda Nötr sınıfını Olumsuz tahmin etmek iki modelin de en sık yaptığı hatadır.

**Kaynağa ve metin uzunluğuna göre hata oranları.** Sol tablo FSMTSAD ve BilTweetNews gruplarını karşılaştırır. Sağ tablo ön işleme sonrasında 1–5, 6–15, 16–30 ve 31 ya da daha fazla metin birimi içeren yorumları karşılaştırır. Sözcükler, noktalama işaretleri ve emojiler ayrı metin birimleri olabilir. Her satırda örnek sayısı, iki modelin hata sayıları ve hata oranları bulunur. Hata oranı, gruptaki yanlış tahminlerin grup örnek sayısına bölümüdür. Küçük gruplarda tek yorumun orana etkisi daha büyüktür.

**Türkçede olumsuzluk.** Açılır bölüm kullanılan olumsuzluk belirteçlerini listeler. Yerel raporda `değil`, `yok`, `asla` ve `hiç` gibi 17 belirteç kullanılmıştır. Tablo, listeden en az bir birim bulunan ve bulunmayan yorumlar için örnek, hata ve oran bilgilerini verir. Tespit tam birim eşleşmesine dayanır. Olumsuzluk eklerini, ironiyi ve ifadenin bağlamını değerlendirmek için yorumu elle inceleyin.

**Tahmin ve hata inceleme.** **Doğrulama kaynağı**, **Gerçek duygu** ve **Karşılaştırma sonucu** birlikte filtrelenebilir. **Doğrulama metninde ara** alanı girilen ifadeyi büyük ve küçük harf ayrımı yapmadan arar. Tabloda metin, kaynak, gerçek duygu, iki modelin tahminleri ve doğru tahmin işaretleri, metin birimi sayısı, uzunluk grubu, olumsuzluk işareti ve karşılaştırma sonucu bulunur. Eşleşen satır sayısı tablonun üstündedir. **Filtrelenen Hata Raporunu CSV Olarak İndir** düğmesi filtrelenen satırları `validation_predictions.csv` olarak verir. Alttaki iki açılır bölüm Hibrit modelin düzelttiği ve yeni hata yaptığı gruplardan filtrelere uyan en fazla beşer örnek gösterir.

**Elle etiketlenmiş dilsel zorluk örnekleri.** İsteğe bağlı rapor üretildiğinde aynı model puanları, karşılaştırma grafiği ve kategoriye göre hata sayısı ile oranı görünür. Kategori değerlerini veri hazırlayan kişi belirler. İroni, olumsuzluk, futbol terimleri ve karışık duygu olası kategorilerdir. UTF-8 giriş CSV'sinin başlıkları `text,sentiment,category` olur. Duygu değerleri `positive`, `negative` veya `neutral` olmalıdır. Sonuçlar, seçilen örneklerin özelliklerine bağlıdır. Rapor oluşturma komutuna kendi dosyanızın yolunu verin.

```sh
python -m src.error_analysis --challenge /dosya/yolu/dilsel_zorluk.csv
```

### Model Açıklanabilirliği

Bu sekme, açıklanabilir yapay zekâ yani XAI kapsamında kayıtlı `LinearSVC` modellerinin öğrendiği katsayıları gösterir. Temel model `models/best_model.joblib`, Hibrit model `models/best_feature_model.joblib` dosyasından gelir.

**Genel özellik ağırlıkları.** **Açıklanacak model** menüsünden modeli, **Duygu sınıfı** menüsünden sınıfı ve **Genel özellik türü** menüsünden türü belirleyin. Temel model Sözcük, Hibrit model Sözcük ve Karakter özellikleri sunar. **Tümü** seçeneği mevcut türleri birlikte gösterir. **Pozitif ve negatif özellik sayısı (her biri)** kaydırıcısı, pozitif ve negatif yönde gösterilecek en güçlü özelliklerin sayısını ayrı ayrı 1 ile 30 arasında ayarlar. Varsayılan değer 10'dur. Çubuk grafiğinde sıfırın iki tarafı seçili sınıfın karar puanını artıran ve azaltan katsayıları gösterir. İmleci çubuğa getirdiğinizde özellik, türü ve katsayısı okunur. **Katsayı değerleri** bölümünde pozitif ve negatif grupların tabloları vardır. `␠` işareti karakter özelliği içindeki boşluğu gösterir. Büyük bir katsayı modelin öğrendiği bir ilişkiyi anlatır. Tek yorum üzerindeki katkıyı görmek için aynı özelliğin o yorumdaki TF-IDF değeri de hesaba katılır.

**Yoruma özel karar açıklaması.** **Yorum kaynağı** alanında kendiniz bir yorum yazabilir veya kayıtlı doğrulama hata örneklerinden birini seçebilirsiniz. Örnek seçeneğinde **Doğrulamadaki hata sonucu** filtresi grubu, **Doğrulama yorumu** seçicisi örneği belirler. Seçilen örneğin tam metni, gerçek etiketi ve iki kayıtlı tahmini gösterilir. Kendi metninizi **Açıklanacak yorum** alanına yazabilirsiniz.

- Tahmin, en yüksek ham karar skorunu alan sınıftır. İkinci sıradaki sınıf bir sonraki en yüksek skoru alır. Alt tablo üç sınıfın ham karar skorlarını gösterir. Bunlar `LinearSVC` karar puanlarıdır ve olasılık olarak kalibre edilmemiştir.
- Karar farkı, tahmin edilen sınıfın skorundan ikinci sıradaki sınıfın skoru çıkarılarak bulunur. Özellik katkılarının toplamı ve sabit terim farkı kartları bu farkın iki bileşenidir. Yeniden hesaplanan fark, iki bileşenin toplamıdır. Mutlak hata, bu toplamla modelin karar farkı arasındaki sayısal farktır.
- Bir özelliğin katkısı, yorumdaki TF-IDF değeri ile tahmin edilen sınıf ve ikinci sınıf arasındaki katsayı farkının çarpımıdır. Pozitif katkı tahmin edilen sınıfa, negatif katkı ikinci sınıfa doğru etki eder.
- Yoruma özel özellik türü seçimi katkı grafiğini ve etkin özellik tablosunu daraltır. Karar farkı kartları tüm özelliklerle hesaplanır. Grafik sıfır çizgisi etrafında filtreye uyan en güçlü sekize kadar pozitif ve sekize kadar negatif katkıyı gösterir. Açılır etkin özellik tablosunda özellik, tür, TF-IDF değeri, katsayı farkı ve katkı bulunur. Etkin özellik, model sözlüğünde yorumla eşleşen ve sıfırdan farklı TF-IDF değeri alan bir özelliktir.

**Aynı yorum için model karşılaştırması.** İki model de yüklenebildiyse yan yana paneller her modelin tahminini, ikinci sınıfını, karar farkını, etkin özellik sayısını ve mutlak katkısı en yüksek beş özelliğini gösterir. Her panelde katkı yönü o modelin kendi ikinci sınıfına göredir. Ham skor farklarını karar puanı ölçeğinde okuyun.

## 8502 · Beşiktaş Yorum Etiketleme

Bu uygulama gerçek maç yorumlarına insan etiketi üretir. **Maç** seçicisinde `data/matches.csv` dosyasındaki maçlardan birini tarih ve rakip adıyla seçin. Aynı seçim üç sekmeyi de etkiler. İlerleme çubuğu, seçili maçta etiketlenen yorum sayısını toplam içe aktarılmış yorum sayısına böler. Olumlu, Olumsuz ve Nötr kartları kayıtlı etiketleri sayar. **Maç bazında ilerleme** tablosu her karşılaşma için **Toplanan**, **Etiketlenen** ve **Hedef** sütunlarını gösterir. Maç başına hedef 50 yorumdur.

### Yorumları İçe Aktar

1. Yorumun ait olduğu **Maç** alanını seçin.
2. **Toplama yöntemi** alanında **Elle toplama** veya **Gönüllü gönderim** seçin.
3. **Kaynak bilgisi** alanına kaynak URL'sini veya anonim gönderim grubu kimliğini yazın. Bu bilgi yorumla birlikte saklanır.
4. **Yorumlar** alanına her satırda bir gerçek Türkçe yorum olacak şekilde metin yapıştırın.
5. **Yorumları İçe Aktar** düğmesine basın. Sonuç mesajı, eklenen yorumları ve yinelendiği için atlanan satırları sayar.

Uygulama boş satırları atlar ve aynı maçtaki tekrarları engeller. Maç bilgilerini yorumla birleştirip `data/raw_comments.csv` dosyasına yazar. Yorum kimliği uygulama tarafından oluşturulur. Toplu toplamada maç başına 200–300 ham yorum ve elle incelemeden sonra 100 uygun yorum hedeflenir. Etiketleme tablosundaki 50 yorum göstergesi önceki etiketleme planının ölçütüdür. Yorumları izinli kaynaklardan veya gönüllü gönderimlerden toplayın ve gereksiz kişisel tanımlayıcıları çıkartın. [Yerel yorum toplama ve inceleme](README.md#collect-and-screen-youtube-comments-locally)

### Etiketle

Ekran seçili maç için sıradaki etiketsiz yorumu ve kaynağını gösterir. Yorumun Beşiktaş veya performansı hakkında ifade ettiği duyguyu esas alın.

| Seçim | Ne zaman kullanılır |
| --- | --- |
| Olumlu | Övgü, destek, memnuniyet veya beğeni baskınsa. |
| Olumsuz | Eleştiri, hayal kırıklığı veya hoşnutsuzluk baskınsa. |
| Nötr | Yorum bilgi veriyorsa veya belirgin biçimde baskın bir duygu ifade etmiyorsa. |
| Atla | Yorumun bağlamı, hedefi veya ironisi belirsizse ve daha sonra incelemek istiyorsanız. |

Etiketi yorumun anlamına göre belirleyin. Bir galibiyetten sonra yazılan performans eleştirisi Olumsuz olabilir. Bir duygu düğmesine basınca etiket hemen `data/labeled_comments.csv` dosyasına kaydedilir ve sıradaki yorum gösterilir. **Atla**, yorum için yalnızca oturumda geçerli bir işaret koyar. Kalan yorumların tümü atlanmışsa **Atlanan Yorumlara Dön** düğmesi yeniden gösterilmelerini sağlar. Daha önce kaydedilen etiketler yeni oturumda dosyadan okunur.

### Gözden Geçir

**Etiketlenmiş yorum** menüsünden seçili maça ait bir yorum seçin. Açılır satır, yorumu tanıyabilmeniz için başını ve yorum kimliğinin son kısmını gösterir. Tam metni ve kayıtlı etiketi kontrol edin. **Düzeltilmiş duygu etiketi** alanında uygun sınıfı seçin ve **Düzeltmeyi Kaydet** düğmesine basın. Aynı yorumun etiket kaydı güncellenir. İnceleme sırasında başka bir işlem etiketi değiştirdiyse uygulama güncel etiketi yeniden kontrol etmenizi ister. Etiketleme ekranı insan etiketleriyle çalışır. Model tahminlerini 8501 numaralı panodan inceleyebilirsiniz.

## Baştan sona veri akışı

| Aşama | Girdi | Çıktı ve kullanım |
| --- | --- | --- |
| Akademik veri hazırlama | FSMTSAD ve BilTweetNews | Hazırlanmış akademik CSV'ler eğitim ve değerlendirme komutlarına girer. `academic_split_manifest.csv` örneklerin eğitim, doğrulama ve test üyeliğini sabitler. |
| Maç hazırlama | Yerel sezon sonuçları veya maç hazırlama komutunun okuduğu sezon dosyası | `data/matches.csv` iki uygulamanın maç listesini besler. |
| İçe aktarma | Seçili maç, gerçek yorum metni ve kaynak bilgisi | 8502, ham yorumları `data/raw_comments.csv` dosyasına yazar. 8501 bu dosyayı maç duygusu tahminlerinde kullanabilir. |
| Etiketleme ve düzeltme | Ham yorumlar ve insan kararı | 8502, `data/labeled_comments.csv` dosyasına örneğin gerçek duygu etiketini ekler. |
| Futbol bölme | Etiketli yorumlar, maç kimlikleri ve akademik veri | `data/football_train.csv` geliştirme için, `data/football_test.csv` bağımsız test için hazırlanır. |
| Eğitim ve değerlendirme | Akademik bölümler ve kullanılan deneydeki uygun futbol bölümleri | Kayıtlı modeller ve `results/` altındaki raporlar üretilir. |
| Gösterim | 8501 için kayıtlı model, maç ve rapor dosyaları veya kullanıcı girdileri | Canlı tahminler, önceden ölçülmüş performans ve açıklamalar panoda görünür. |

Akademik giriş dosyaları `data/fsmtsad.csv` ve `data/biltweetnews.csv` olarak kullanılır. Sabit akademik bölme yaklaşık %70 eğitim, %15 doğrulama ve %15 test ayırır. Bölme, kaynak ve duygu dağılımını gözetir. Tam eşleşen normalize metinler elenir. [Akademik veri hazırlama ve sabit bölme](README.md#preserve-the-academic-split)

Ön işleme HTML karakter kodlarını çözer, bağlantıları ve kullanıcı adlarını temizler, konu etiketi işaretini kaldırırken sözcüğü korur ve Türkçe büyük küçük harf kurallarıyla metni düzenler. Sözcük, emoji ve noktalama gibi metin birimleri TF-IDF için kullanılır. Futbol bölme adımında boş, çelişkili etiket taşıyan ve akademik metinlerle çakışan örnekler elenir. Aynı normalleştirilmiş metin geliştirme ve testte geçiyorsa testteki kopyaya öncelik verilir. Bir maçın yorumları iki kümeye dağılmaz.

Bağımsız futbol testine bir galibiyet, bir beraberlik ve bir mağlubiyet maçı ayrılır. Geliştirme tarafında en az iki maç kalır. Her iki bölüm de üç duygu sınıfını içermelidir. Koşulları sağlayan gerçek yorumlar etiketlendiğinde futbol kümeleri hazırlanır. Sabit bir test karşılaştırması için seçilen maç kimliklerini kaydedin. [Futbol veri bölme komutu](README.md#split-football-comments-by-match)

Akademik Temel model eğitimi, özellik çıkarımı karşılaştırması, hata analizi ve futbol alan uyarlaması ayrı komutlardır. İnsan etiketleri sonraki çevrimdışı eğitim ve değerlendirme çalışmaları için veri sağlar. Panonun tahminleri kayıtlı model dosyasından gelir.

```sh
python -m src.train --verify-academic-split
python -m src.domain_adaptation
```

İlk komut sabit akademik bölmeyi doğrular. İkinci komut, futbol bölümleri hazırlandıktan sonra çalıştırılır. Futbol geliştirme kümesinde her katta bir maç tamamen doğrulamaya ayrılır. Futbol verisi kullanan deney, o katta yalnızca kalan geliştirme maçlarının futbol yorumlarını eğitime alır. Doğrulamada en yüksek Makro F1 alan yapılandırma seçilir ve geliştirme verisinin tamamını kullanmaya izin verilen biçimiyle yeniden eğitilir. Ayrı futbol testi, model seçiminden sonra aday ve önceden belirlenmiş karşılaştırma çiftleri için kullanılır. Adayın sabit akademik testteki sonucu da raporlanır. Aday `models/best_domain_model.joblib` dosyasına yazılır. 8501 panosunda tahmin yapan dosya `models/best_model.joblib` olur.

Raporların gösterilebilmesi için ilgili model, rapor ve varsa bütünlük dosyalarını birlikte saklayın. Pano dosya parmak izlerini kontrol eder ve eşleşmeyen raporlar için uyarı gösterir. Bir deney raporu yoksa bölüm bir hazırlama bilgisi gösterir. Maç yorumlarında görülen duygu dağılımı kayıtlı modelin tahmin dağılımıdır. Performans ölçütü elde etmek için tahminleri ayrılmış ve insan tarafından etiketlenmiş doğrulama veya test örnekleriyle karşılaştırmak gerekir.
