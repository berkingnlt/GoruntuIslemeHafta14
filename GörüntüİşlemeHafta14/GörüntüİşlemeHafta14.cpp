// ============================================================================
//  Goruntu Isleme - Caltech-101 Siniflandirma Odevi
//  ADIM 5: degerlendirme, ozellik karsilastirmasi, yanlis siniflandirilan resimler (Adim 1-4 dahildir)
//
//  ADIM 1 - Veri kumesi secimi ve %70 / %30 ayirma
//
//  - Siniflar: airplanes, Motorbikes, watch, bonsai, butterfly
//  - Her siniftan en fazla 100 resim alinir
//  - Egitim / test ayrimi sinif bazinda (katmanli) yapilir: her sinifin %70'i egitim, %30'u test
//  - Rastgelelik tohumu sabittir (SEED = 42), ayni veriyle her calistirmada ayni ayrim cikar
//  - Test resimleri egitimde, ozellik olceklemede ve model secimde KULLANILMAZ
//  - Ayrim bolunme.csv dosyasina yazilir
//
//  ADIM 2 - Her resim icin 128x128 ROI; renk histogrami (HSV 8x4x4 = 128) + LBP (uniform, 59) + HOG (1764)
//           her grup ayri ayri normalize edilip uc uca eklenir (toplam 1951 boyut)
//           egitim ve test icin CV_32F ozellik matrisi (n x 1951) ve CV_32S etiket vektoru (n x 1)
//
//  ADIM 3 - Kendi en yakin komsu (kNN) siniflandiricimiz: gecen haftaki yakinlik olcutleri (Oklid ve diger 5 olcut)
//           ayni egitim/test verisiyle cv::ml::KNearest (k = 1, 3, 5) ile dogruluk, sure ve tahmin uyumu karsilastirilir
//           NOT: cv::ml modulu gerekir -> OpenCV 4.x (OpenCV 5.0 derlemelerinde ml yok)
//
//  ADIM 4 - cv::ml::SVM (C_SVC, dogrusal ve RBF cekirdek; C ve gamma trainAuto ile egitim kumesi uzerinde secilir)
//           ve cv::ml::RTrees (300 agac) egitilir, model_*.xml dosyalarina KAYDEDILIR, dosyadan YUKLENIR
//           ve test kumesi yuklenen modellerle siniflandirilir
//
//  ADIM 5 - Test kumesinde dogruluk ve karisiklik matrisi (her model icin)
//           En iyi model YALNIZ egitim kumesi uzerindeki capraz dogrulamayla secilir (test kumesi kullanilmaz)
//           En iyi model yalniz renk / yalniz LBP / yalniz HOG / hepsi ile yeniden egitilir, tablo yazdirilir
//           En az 5 yanlis siniflandirilan resim gosterilir (yanlis_siniflandirilanlar.png) ve olasi nedenler icin ipuclari yazdirilir
//
//  Veri: 101_ObjectCategories klasoru proje klasorune acilmis olmalidir.
// ============================================================================

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

#if defined(__has_include)
#if !__has_include(<opencv2/ml.hpp>)
#error "Bu OpenCV surumunde cv::ml modulu yok. OpenCV 4.x (ornegin 4.6) kullanin."
#endif
#endif

#include <opencv2/opencv.hpp>
#include <opencv2/ml.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <utility>
#include <random>
#include <chrono>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// Visual Studio: OpenCV kutuphanesini surume gore otomatik bagla (opencv_world460 / opencv_world460d)
#if defined(_MSC_VER)
#define CALTECH_LIBVER CVAUX_STR(CV_VERSION_MAJOR) CVAUX_STR(CV_VERSION_MINOR) CVAUX_STR(CV_VERSION_REVISION)
#ifdef _DEBUG
#pragma comment(lib, "opencv_world" CALTECH_LIBVER "d.lib")
#else
#pragma comment(lib, "opencv_world" CALTECH_LIBVER ".lib")
#endif
#endif

using namespace cv;

// ----------------------------------------------------------------------------
//  Ayarlar
// ----------------------------------------------------------------------------
static const char*   SINIFLAR[5] = { "airplanes", "Motorbikes", "watch", "bonsai", "butterfly" };
static const int     SINIF_SAYISI = 5;
static const int     MAKS_RESIM = 100;          // sinif basina en fazla resim
static const double  EGITIM_ORANI = 0.70;       // %70 egitim, %30 test
#ifdef PENCERESIZ_TEST
static const bool PENCERE_GOSTER = false;
#else
static const bool PENCERE_GOSTER = true;
#endif
static const unsigned SEED = 42;                // rastgelelik tohumu (sabit)
static const int     ROI_BOYUT = 128;           // 128x128 ROI
static const int     CV_KAT = 5;                // SVM trainAuto icin egitim kumesi uzerinde capraz dogrulama kat sayisi
using Ozellik = std::vector<float>;
static const std::string VERI_KOKU_ELLE = "";   // bos: otomatik bulunur. Gerekirse tam yol yazin

static std::string f2(double v, int hane = 4)
{
    std::ostringstream o; o << std::fixed << std::setprecision(hane) << v; return o.str();
}
static double ms_gecen(const std::chrono::steady_clock::time_point& t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static void baslik(const std::string& s)
{
    std::cout << "\n==============================================================\n" << s
              << "\n==============================================================\n";
}

// ============================================================================
//  MADDE 1 - Veri kumesi: secim ve %70/%30 ayirma
// ============================================================================
struct Ornek { std::string yol; int etiket; };
struct Bolunme { std::vector<Ornek> egitim, test; };

// Klasor yoksa OpenCV (Windows) glob icinde hata firlatir; bunu bos liste olarak ele aliyoruz.
static std::vector<std::string> guvenli_glob(const std::string& desen)
{
    std::vector<std::string> f;
    try { glob(desen, f, false); }
    catch (const cv::Exception&) { f.clear(); }
    return f;
}

static std::string veri_kok_bul()
{
    std::vector<std::string> adaylar;
    if (!VERI_KOKU_ELLE.empty()) adaylar.push_back(VERI_KOKU_ELLE);
    const char* g[] = { "101_ObjectCategories", "veri/101_ObjectCategories", "caltech-101/101_ObjectCategories",
                        "101_ObjectCategories/101_ObjectCategories" };
    const char* on[] = { "", "../", "../../", "../../../" };
    for (const char* o : on) for (const char* x : g) adaylar.push_back(std::string(o) + x);
    for (const std::string& a : adaylar) {
        std::vector<std::string> f = guvenli_glob(a + "/" + SINIFLAR[0] + "/*.jpg");
        if (!f.empty()) return a;
    }
    return "";
}

// mt19937 cikti dizisi standarttir; std::shuffle derleyiciye gore farkli sonuc verebildigi icin
// kendi Fisher-Yates karistirmamizi kullaniyoruz. Boylece ayrim her derleyicide ayni olur.
static void karistir(std::vector<std::string>& v, std::mt19937& rng)
{
    for (size_t i = v.size(); i > 1; --i) {
        size_t j = static_cast<size_t>(rng() % static_cast<unsigned>(i));
        std::swap(v[i - 1], v[j]);
    }
}

static Bolunme veriyi_ayir(const std::string& kok)
{
    Bolunme b;
    std::mt19937 rng(SEED);
    std::cout << std::left << std::setw(12) << "Sinif" << std::setw(12) << "Klasorde" << std::setw(10) << "Alinan"
              << std::setw(10) << "Egitim" << "Test\n";
    int topA = 0, topE = 0, topT = 0;
    for (int c = 0; c < SINIF_SAYISI; ++c) {
        std::vector<std::string> dosyalar = guvenli_glob(kok + "/" + SINIFLAR[c] + "/*.jpg");
        if (dosyalar.empty()) throw std::runtime_error(std::string("Sinif klasoru bos/bulunamadi: ") + SINIFLAR[c]);
        std::sort(dosyalar.begin(), dosyalar.end());               // glob sirasi sisteme gore degisebilir -> sirala
        const int toplam = static_cast<int>(dosyalar.size());
        karistir(dosyalar, rng);                                   // rastgele sira (seed sabit)
        const int n = std::min(MAKS_RESIM, toplam);                // en fazla 100 resim
        const int nEgitim = static_cast<int>(std::lround(EGITIM_ORANI * n));
        for (int i = 0; i < n; ++i)                                // ilk nEgitim resim egitim, kalani test
            (i < nEgitim ? b.egitim : b.test).push_back({ dosyalar[static_cast<size_t>(i)], c });
        std::cout << std::left << std::setw(12) << SINIFLAR[c] << std::setw(12) << toplam << std::setw(10) << n
                  << std::setw(10) << nEgitim << (n - nEgitim) << "\n";
        topA += n; topE += nEgitim; topT += n - nEgitim;
    }
    std::cout << std::left << std::setw(12) << "TOPLAM" << std::setw(12) << "" << std::setw(10) << topA
              << std::setw(10) << topE << topT << "\n";

    std::ofstream csv("bolunme.csv");
    if (!csv) throw std::runtime_error("bolunme.csv yazilamadi");
    csv << "yol,sinif,kume\n";
    for (const Ornek& o : b.egitim) csv << o.yol << "," << SINIFLAR[o.etiket] << ",egitim\n";
    for (const Ornek& o : b.test) csv << o.yol << "," << SINIFLAR[o.etiket] << ",test\n";
    return b;
}

// Kontroller: egitim ve test kumeleri kesisiyor mu, her resim okunabiliyor mu?
static void bolunmeyi_dogrula(const Bolunme& b)
{
    std::set<std::string> egitimYollari;
    for (const Ornek& o : b.egitim) egitimYollari.insert(o.yol);
    int ortak = 0;
    for (const Ornek& o : b.test) if (egitimYollari.count(o.yol)) ++ortak;
    std::cout << "\nKontrol 1 - egitim ve testte ortak resim sayisi: " << ortak << (ortak == 0 ? "  (dogru: ayrik)" : "  (HATA)") << "\n";

    int okunamayan = 0;
    for (const Ornek& o : b.egitim) if (imread(o.yol, IMREAD_COLOR).empty()) ++okunamayan;
    for (const Ornek& o : b.test) if (imread(o.yol, IMREAD_COLOR).empty()) ++okunamayan;
    std::cout << "Kontrol 2 - okunamayan resim sayisi: " << okunamayan << (okunamayan == 0 ? "  (dogru)" : "  (HATA)") << "\n";

    std::cout << "Kontrol 3 - sinif oranlari (egitim/test):\n";
    for (int c = 0; c < SINIF_SAYISI; ++c) {
        int e = 0, t = 0;
        for (const Ornek& o : b.egitim) if (o.etiket == c) ++e;
        for (const Ornek& o : b.test) if (o.etiket == c) ++t;
        std::cout << "  " << std::left << std::setw(12) << SINIFLAR[c] << e << " / " << t
                  << "  (egitim orani " << std::fixed << std::setprecision(2) << (e + t > 0 ? 100.0 * e / (e + t) : 0.0) << "%)\n";
    }
}

// ============================================================================
//  MADDE 2 - Ozellikler: renk histogrami, LBP, HOG
// ============================================================================
static void l1_normalize(Ozellik& v)
{
    double s = 0;
    for (float x : v) s += x;
    if (s > 0) for (float& x : v) x = static_cast<float>(x / s);
}
static void l2_normalize(Ozellik& v)
{
    double s = 0;
    for (float x : v) s += static_cast<double>(x) * x;
    s = std::sqrt(s);
    if (s > 1e-12) for (float& x : v) x = static_cast<float>(x / s);
}

// HSV 3 boyutlu renk histogrami: H:8, S:4, V:4 = 128 bin
static Ozellik renk_histogrami(const Mat& roiBGR, int hB = 8, int sB = 4, int vB = 4)
{
    Mat hsv;
    cvtColor(roiBGR, hsv, COLOR_BGR2HSV);
    Ozellik h(static_cast<size_t>(hB) * sB * vB, 0.f);
    for (int y = 0; y < hsv.rows; ++y)
        for (int x = 0; x < hsv.cols; ++x) {
            const Vec3b& p = hsv.at<Vec3b>(y, x);
            int hi = std::min(hB - 1, p[0] * hB / 180);
            int si = std::min(sB - 1, p[1] * sB / 256);
            int vi = std::min(vB - 1, p[2] * vB / 256);
            h[static_cast<size_t>((hi * sB + si) * vB + vi)] += 1.f;
        }
    l1_normalize(h);
    return h;
}

// Uniform LBP (3x3, 8 komsu): 58 uniform desen + 1 "diger" = 59 bin
static const std::vector<int>& uniform_tablo()
{
    static std::vector<int> t;
    if (t.empty()) {
        t.assign(256, 58);
        int idx = 0;
        for (int c = 0; c < 256; ++c) {
            int gecis = 0;
            for (int i = 0; i < 8; ++i) if (((c >> i) & 1) != ((c >> ((i + 1) % 8)) & 1)) ++gecis;
            if (gecis <= 2) t[static_cast<size_t>(c)] = idx++;
        }
    }
    return t;
}
static Ozellik lbp_histogrami(const Mat& roiBGR)
{
    Mat gri; cvtColor(roiBGR, gri, COLOR_BGR2GRAY);
    const std::vector<int>& tablo = uniform_tablo();
    const int dy[8] = { -1, -1, -1, 0, 1, 1, 1, 0 };
    const int dx[8] = { -1, 0, 1, 1, 1, 0, -1, -1 };
    Ozellik h(59, 0.f);
    for (int y = 1; y < gri.rows - 1; ++y)
        for (int x = 1; x < gri.cols - 1; ++x) {
            uchar m = gri.at<uchar>(y, x);
            int kod = 0;
            for (int i = 0; i < 8; ++i)
                if (gri.at<uchar>(y + dy[i], x + dx[i]) >= m) kod |= (1 << i);
            h[static_cast<size_t>(tablo[static_cast<size_t>(kod)])] += 1.f;
        }
    l1_normalize(h);
    return h;
}

// HOG: 64x64'e kucult, 8x8 hucre, 9 yonelim kutusu, 2x2 hucrelik bloklar, L2-Hys -> 7*7*36 = 1764 boyut
static Ozellik hog_ozniteligi(const Mat& roiBGR)
{
    const int N = 64, HUCRE = 8, KUTU = 9, NH = N / HUCRE;
    Mat gri, kucuk, f;
    cvtColor(roiBGR, gri, COLOR_BGR2GRAY);
    resize(gri, kucuk, Size(N, N), 0, 0, (gri.cols > N) ? INTER_AREA : INTER_LINEAR);
    kucuk.convertTo(f, CV_32F, 1.0 / 255.0);
    Mat gx, gy;
    Sobel(f, gx, CV_32F, 1, 0, 1, 1, 0, BORDER_REPLICATE);
    Sobel(f, gy, CV_32F, 0, 1, 1, 1, 0, BORDER_REPLICATE);
    std::vector<float> hucre(static_cast<size_t>(NH * NH * KUTU), 0.f);
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x) {
            float dx = gx.at<float>(y, x), dy = gy.at<float>(y, x);
            float mag = std::sqrt(dx * dx + dy * dy);
            float aci = std::atan2(dy, dx) * 180.0f / static_cast<float>(CV_PI);
            if (aci < 0) aci += 180.0f;
            if (aci >= 180.0f) aci -= 180.0f;
            float pos = aci / 20.0f - 0.5f;
            int b0 = static_cast<int>(std::floor(pos));
            float w1 = pos - static_cast<float>(b0);
            int b1 = (b0 + 1 + KUTU) % KUTU;
            b0 = (b0 + KUTU) % KUTU;
            size_t o = static_cast<size_t>(((y / HUCRE) * NH + (x / HUCRE)) * KUTU);
            hucre[o + static_cast<size_t>(b0)] += mag * (1.0f - w1);
            hucre[o + static_cast<size_t>(b1)] += mag * w1;
        }
    Ozellik hog;
    for (int by = 0; by < NH - 1; ++by)
        for (int bx = 0; bx < NH - 1; ++bx) {
            std::vector<float> blok;
            for (int cy = 0; cy < 2; ++cy)
                for (int cx = 0; cx < 2; ++cx) {
                    size_t o = static_cast<size_t>(((by + cy) * NH + (bx + cx)) * KUTU);
                    blok.insert(blok.end(), hucre.begin() + static_cast<long>(o), hucre.begin() + static_cast<long>(o) + KUTU);
                }
            for (int pas = 0; pas < 2; ++pas) {              // L2-Hys
                double s = 1e-6;
                for (float v : blok) s += static_cast<double>(v) * v;
                float n = static_cast<float>(std::sqrt(s));
                for (float& v : blok) { v /= n; if (pas == 0) v = std::min(v, 0.2f); }
            }
            hog.insert(hog.end(), blok.begin(), blok.end());
        }
    return hog;
}


// ============================================================================
//  MADDE 2 - Ozellik matrisi (CV_32F) ve etiket vektoru (CV_32S)
// ============================================================================
static const int D_RENK = 128, D_LBP = 59, D_HOG = 1764, D_TOPLAM = D_RENK + D_LBP + D_HOG;
enum class Kume { Renk, LBP, HOG, Hepsi };
static const char* kume_adi(Kume k)
{
    switch (k) { case Kume::Renk: return "yalniz renk"; case Kume::LBP: return "yalniz LBP"; case Kume::HOG: return "yalniz HOG"; default: return "hepsi birlikte"; }
}
static Range kume_araligi(Kume k)
{
    switch (k) {
    case Kume::Renk: return Range(0, D_RENK);
    case Kume::LBP:  return Range(D_RENK, D_RENK + D_LBP);
    case Kume::HOG:  return Range(D_RENK + D_LBP, D_TOPLAM);
    default:         return Range(0, D_TOPLAM);
    }
}
static Mat alt_kume(const Mat& X, Kume k) { return X.colRange(kume_araligi(k)).clone(); }

// Bir resim -> 128x128 ROI -> [renk | LBP | HOG]; her grup ayri ayri birim L2 normuna getirilir
// (boylece HOG'un 1764 boyutu digerlerini ezmez; histogramlar once L1 normalize edilmistir)
static Ozellik resim_ozellikleri(const Mat& bgr)
{
    Mat roi;
    resize(bgr, roi, Size(ROI_BOYUT, ROI_BOYUT), 0, 0, INTER_AREA);
    Ozellik r = renk_histogrami(roi), l = lbp_histogrami(roi), h = hog_ozniteligi(roi);
    l2_normalize(r); l2_normalize(l); l2_normalize(h);
    Ozellik hepsi;
    hepsi.reserve(static_cast<size_t>(D_TOPLAM));
    hepsi.insert(hepsi.end(), r.begin(), r.end());
    hepsi.insert(hepsi.end(), l.begin(), l.end());
    hepsi.insert(hepsi.end(), h.begin(), h.end());
    return hepsi;
}

struct Veri { Mat X; Mat y; std::vector<std::string> yollar; };
static Veri matris_olustur(const std::vector<Ornek>& ornekler)
{
    Veri v;
    v.X.create(static_cast<int>(ornekler.size()), D_TOPLAM, CV_32F);
    v.y.create(static_cast<int>(ornekler.size()), 1, CV_32S);
    for (size_t i = 0; i < ornekler.size(); ++i) {
        Mat im = imread(ornekler[i].yol, IMREAD_COLOR);
        if (im.empty()) throw std::runtime_error("Resim okunamadi: " + ornekler[i].yol);
        Ozellik f = resim_ozellikleri(im);
        if (static_cast<int>(f.size()) != D_TOPLAM) throw std::runtime_error("Beklenmeyen oznitelik boyutu");
        std::copy(f.begin(), f.end(), v.X.ptr<float>(static_cast<int>(i)));
        v.y.at<int>(static_cast<int>(i), 0) = ornekler[i].etiket;
        v.yollar.push_back(ornekler[i].yol);
    }
    return v;
}


// ============================================================================
//  MADDE 3 - Yakinlik (uzaklik) olcutleri
// ============================================================================
// ---- Yakinlik (uzaklik) olcutleri: gecen hafta yazdigimiz 6 olcut (0 = ayni, buyudukce uzak) ----
enum class Olcut { Oklid, Manhattan, Kosinus, KiKare, Kesisim, Bhattacharyya };
static const Olcut TUM_OLCUTLER[6] = { Olcut::Oklid, Olcut::Manhattan, Olcut::Kosinus, Olcut::KiKare, Olcut::Kesisim, Olcut::Bhattacharyya };
static const char* olcut_adi(Olcut o)
{
    switch (o) {
    case Olcut::Oklid:     return "Oklid (L2)";
    case Olcut::Manhattan: return "Manhattan (L1)";
    case Olcut::Kosinus:   return "Kosinus";
    case Olcut::KiKare:    return "Ki-kare";
    case Olcut::Kesisim:   return "Hist. kesisimi";
    default:               return "Bhattacharyya";
    }
}
static double mesafe(const float* a, const float* b, int n, Olcut olcut)
{
    switch (olcut) {
    case Olcut::Oklid: {
        double s = 0;
        for (int i = 0; i < n; ++i) { double d = static_cast<double>(a[i]) - b[i]; s += d * d; }
        return std::sqrt(s);
    }
    case Olcut::Manhattan: {
        double s = 0;
        for (int i = 0; i < n; ++i) s += std::fabs(static_cast<double>(a[i]) - b[i]);
        return s;
    }
    case Olcut::Kosinus: {
        double ab = 0, aa = 0, bb = 0;
        for (int i = 0; i < n; ++i) { ab += static_cast<double>(a[i]) * b[i]; aa += static_cast<double>(a[i]) * a[i]; bb += static_cast<double>(b[i]) * b[i]; }
        if (aa <= 0 || bb <= 0) return 1.0;
        return std::max(0.0, 1.0 - ab / std::sqrt(aa * bb));
    }
    case Olcut::KiKare: {
        double s = 0;
        for (int i = 0; i < n; ++i) {
            double t = static_cast<double>(a[i]) + b[i];
            if (t > 1e-12) { double d = static_cast<double>(a[i]) - b[i]; s += d * d / t; }
        }
        return 0.5 * s;
    }
    case Olcut::Kesisim: {
        double mn = 0, sa = 0, sb = 0;
        for (int i = 0; i < n; ++i) { mn += std::min(a[i], b[i]); sa += a[i]; sb += b[i]; }
        double payda = std::min(sa, sb);
        return payda > 0 ? 1.0 - mn / payda : 1.0;
    }
    default: {
        double bc = 0, sa = 0, sb = 0;
        for (int i = 0; i < n; ++i) { bc += std::sqrt(static_cast<double>(a[i]) * b[i]); sa += a[i]; sb += b[i]; }
        if (sa <= 0 || sb <= 0) return 1.0;
        return std::sqrt(std::max(0.0, 1.0 - bc / std::sqrt(sa * sb)));
    }
    }
}

// ============================================================================
//  MADDE 3 - Kendi en yakin komsu siniflandiricimiz (uzaklik olcutleri yukarida)
// ============================================================================
class KendiKNN {
public:
    void egit(const Mat& X, const Mat& y) { X_ = X.clone(); y_ = y.clone(); }
    // x: tek ornek (satir), k komsu, olcut: yakinlik olcutu
    int tahmin(const float* x, int k, Olcut olcut) const
    {
        const int n = X_.rows, d = X_.cols;
        std::vector<std::pair<double, int>> uz(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) uz[static_cast<size_t>(i)] = { mesafe(x, X_.ptr<float>(i), d, olcut), y_.at<int>(i, 0) };
        const size_t kk = static_cast<size_t>(std::min(k, n));
        std::partial_sort(uz.begin(), uz.begin() + static_cast<long>(kk), uz.end());   // (uzaklik, etiket) ciftleri siralanir
        std::map<int, std::pair<int, double>> oy;                                      // etiket -> (oy sayisi, uzaklik toplami)
        for (size_t i = 0; i < kk; ++i) { oy[uz[i].second].first++; oy[uz[i].second].second += uz[i].first; }
        int en = -1, enOy = -1; double enUz = 0;
        for (const auto& p : oy)                                                       // cogunluk oyu; esitlikte uzaklik toplami kucuk olan
            if (p.second.first > enOy || (p.second.first == enOy && p.second.second < enUz)) { en = p.first; enOy = p.second.first; enUz = p.second.second; }
        return en;
    }
    std::vector<int> tahmin(const Mat& Xte, int k, Olcut olcut) const
    {
        std::vector<int> t;
        for (int i = 0; i < Xte.rows; ++i) t.push_back(tahmin(Xte.ptr<float>(i), k, olcut));
        return t;
    }
private:
    Mat X_, y_;
};

// ============================================================================
//  Degerlendirme: dogruluk + karisiklik matrisi
// ============================================================================
struct Sonuc {
    std::string ad;
    std::vector<int> tahmin;
    double dogruluk = 0;
    Mat karisiklik;            // satir: gercek sinif, sutun: tahmin
    double egitimMs = 0, tahminMs = 0;
};
static Sonuc sonuc_hesapla(const std::string& ad, const std::vector<int>& tahmin, const Mat& yTest)
{
    Sonuc s; s.ad = ad; s.tahmin = tahmin;
    s.karisiklik = Mat::zeros(SINIF_SAYISI, SINIF_SAYISI, CV_32S);
    int dogru = 0;
    for (int i = 0; i < yTest.rows; ++i) {
        int g = yTest.at<int>(i, 0), t = tahmin[static_cast<size_t>(i)];
        s.karisiklik.at<int>(g, t)++;
        if (g == t) ++dogru;
    }
    s.dogruluk = static_cast<double>(dogru) / yTest.rows;
    return s;
}
// Matris kontrolleri: tip, boyut, NaN/Inf, grup normlari
static void matrisi_dogrula(const std::string& ad, const Veri& v)
{
    std::cout << ad << ": X " << v.X.rows << "x" << v.X.cols << " tip " << (v.X.type() == CV_32F ? "CV_32F" : "BASKA")
              << ", y " << v.y.rows << "x" << v.y.cols << " tip " << (v.y.type() == CV_32S ? "CV_32S" : "BASKA") << "\n";
    bool gecerli = true;
    double enKucukNorm = 1e9, enBuyukNorm = 0;
    for (int i = 0; i < v.X.rows; ++i) {
        const float* p = v.X.ptr<float>(i);
        for (int j = 0; j < v.X.cols; ++j) if (!std::isfinite(p[j])) gecerli = false;
        const int bas[3] = { 0, D_RENK, D_RENK + D_LBP }, son[3] = { D_RENK, D_RENK + D_LBP, D_TOPLAM };
        for (int g = 0; g < 3; ++g) {
            double s = 0;
            for (int j = bas[g]; j < son[g]; ++j) s += static_cast<double>(p[j]) * p[j];
            s = std::sqrt(s);
            enKucukNorm = std::min(enKucukNorm, s); enBuyukNorm = std::max(enBuyukNorm, s);
        }
    }
    std::cout << "  NaN/Inf yok: " << (gecerli ? "evet" : "HAYIR")
              << " | grup L2 normu en kucuk/en buyuk: " << std::fixed << std::setprecision(4) << enKucukNorm << " / " << enBuyukNorm << "\n";
    std::cout << "  Sinif basina ornek sayisi: ";
    for (int c = 0; c < SINIF_SAYISI; ++c) {
        int n = 0;
        for (int i = 0; i < v.y.rows; ++i) if (v.y.at<int>(i, 0) == c) ++n;
        std::cout << SINIFLAR[c] << "=" << n << (c + 1 < SINIF_SAYISI ? ", " : "\n");
    }
}

// ============================================================================
//  MADDE 4 - cv::ml modelleri
// ============================================================================
enum class ModelTuru { SVMDogrusal, SVMRBF, RTrees };
static const char* model_adi(ModelTuru m)
{
    switch (m) { case ModelTuru::SVMDogrusal: return "SVM dogrusal"; case ModelTuru::SVMRBF: return "SVM RBF"; default: return "RTrees"; }
}
static const char* model_dosyasi(ModelTuru m)
{
    switch (m) { case ModelTuru::SVMDogrusal: return "model_svm_dogrusal"; case ModelTuru::SVMRBF: return "model_svm_rbf"; default: return "model_rtrees"; }
}

static Ptr<ml::StatModel> model_egit(ModelTuru tur, const Mat& X, const Mat& y, int svmKat, std::string* bilgi = nullptr)
{
    setRNGSeed(static_cast<int>(SEED));
    Ptr<ml::TrainData> veri = ml::TrainData::create(X, ml::ROW_SAMPLE, y);
    if (tur == ModelTuru::RTrees) {
        Ptr<ml::RTrees> rt = ml::RTrees::create();
        rt->setMaxDepth(25);
        rt->setMinSampleCount(2);
        rt->setRegressionAccuracy(0.f);
        rt->setUseSurrogates(false);
        rt->setMaxCategories(SINIF_SAYISI + 1);
        rt->setCalculateVarImportance(false);
        rt->setActiveVarCount(0);                                         // 0 -> sqrt(boyut)
        rt->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER, 300, 0)); // 300 agac
        rt->train(veri);
        if (bilgi) *bilgi = "300 agac, maksDerinlik=25";
        return rt;
    }
    Ptr<ml::SVM> svm = ml::SVM::create();
    svm->setType(ml::SVM::C_SVC);
    svm->setKernel(tur == ModelTuru::SVMDogrusal ? ml::SVM::LINEAR : ml::SVM::RBF);
    svm->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER + TermCriteria::EPS, 2000, 1e-6));
    svm->trainAuto(veri, svmKat);                                         // C (ve RBF icin gamma) egitim kumesi uzerinde capraz dogrulamayla secilir
    if (bilgi) *bilgi = "trainAuto(" + std::to_string(svmKat) + " kat): C=" + f2(svm->getC(), 4) +
                        (tur == ModelTuru::SVMRBF ? ", gamma=" + f2(svm->getGamma(), 5) : "");
    return svm;
}
static std::vector<int> model_tahmin(const Ptr<ml::StatModel>& m, const Mat& X)
{
    Mat out;
    m->predict(X, out);
    Mat o32; out.convertTo(o32, CV_32S);
    std::vector<int> t;
    for (int i = 0; i < o32.rows; ++i) t.push_back(o32.at<int>(i, 0));
    return t;
}

// Egit -> dosyaya kaydet -> dosyadan yukle -> testte yuklenen modeli kullan
static Sonuc egit_kaydet_yukle_test(ModelTuru tur, const std::string& dosyaEki, const Mat& Xtr, const Mat& ytr, const Mat& Xte, const Mat& yte,
                                    std::string* bilgi = nullptr)
{
    const std::string dosya = std::string(model_dosyasi(tur)) + dosyaEki + ".xml";
    auto t0 = std::chrono::steady_clock::now();
    Ptr<ml::StatModel> m = model_egit(tur, Xtr, ytr, CV_KAT, bilgi);
    double egitMs = ms_gecen(t0);
    m->save(dosya);
    Ptr<ml::StatModel> yuklenen;
    if (tur == ModelTuru::RTrees) yuklenen = ml::RTrees::load(dosya);
    else                          yuklenen = ml::SVM::load(dosya);
    if (yuklenen.empty()) throw std::runtime_error("Model dosyadan yuklenemedi: " + dosya);
    t0 = std::chrono::steady_clock::now();
    std::vector<int> t = model_tahmin(yuklenen, Xte);
    double tahMs = ms_gecen(t0);
    Sonuc s = sonuc_hesapla(std::string(model_adi(tur)) + (dosyaEki.empty() ? "" : " " + dosyaEki), t, yte);
    s.egitimMs = egitMs; s.tahminMs = tahMs;
    return s;
}

static void karisiklik_yaz(const Sonuc& s)
{
    std::cout << "  Karisiklik matrisi [" << s.ad << "]  (satir: gercek, sutun: tahmin)\n      " << std::left;
    for (int c = 0; c < SINIF_SAYISI; ++c) std::cout << std::setw(11) << SINIFLAR[c];
    std::cout << "\n";
    for (int g = 0; g < SINIF_SAYISI; ++g) {
        std::cout << "  " << std::setw(11) << SINIFLAR[g];
        for (int t = 0; t < SINIF_SAYISI; ++t) std::cout << std::setw(11) << s.karisiklik.at<int>(g, t);
        std::cout << "\n";
    }
}

// ---- Model secimi icin SADECE egitim kumesi uzerinde katmanli k-kat capraz dogrulama ----
static double egitim_cv_dogrulugu(ModelTuru tur, const Mat& X, const Mat& y)
{
    std::vector<std::vector<int>> sinifIdx(SINIF_SAYISI);
    for (int i = 0; i < y.rows; ++i) sinifIdx[static_cast<size_t>(y.at<int>(i, 0))].push_back(i);
    std::vector<int> kat(static_cast<size_t>(y.rows), 0);
    for (auto& v : sinifIdx) for (size_t j = 0; j < v.size(); ++j) kat[static_cast<size_t>(v[j])] = static_cast<int>(j % CV_KAT);   // her sinif katlara esit dagitilir
    int dogru = 0;
    for (int f = 0; f < CV_KAT; ++f) {
        std::vector<int> tr, va;
        for (int i = 0; i < y.rows; ++i) (kat[static_cast<size_t>(i)] == f ? va : tr).push_back(i);
        Mat Xt(static_cast<int>(tr.size()), X.cols, CV_32F), yt(static_cast<int>(tr.size()), 1, CV_32S);
        Mat Xv(static_cast<int>(va.size()), X.cols, CV_32F);
        for (size_t i = 0; i < tr.size(); ++i) { X.row(tr[i]).copyTo(Xt.row(static_cast<int>(i))); yt.at<int>(static_cast<int>(i), 0) = y.at<int>(tr[i], 0); }
        for (size_t i = 0; i < va.size(); ++i) X.row(va[i]).copyTo(Xv.row(static_cast<int>(i)));
        Ptr<ml::StatModel> m = model_egit(tur, Xt, yt, 3);                // ic trainAuto: 3 kat (sure icin)
        std::vector<int> t = model_tahmin(m, Xv);
        for (size_t i = 0; i < va.size(); ++i) if (t[i] == y.at<int>(va[i], 0)) ++dogru;
    }
    return static_cast<double>(dogru) / y.rows;
}

// ============================================================================
//  MADDE 5 - Yanlis siniflandirilan resimlerin gosterimi
// ============================================================================
struct Hata { std::string yol; int gercek, tahmin; std::string model; };

static void yanlislari_goster(const std::vector<Hata>& hatalar)
{
    if (hatalar.empty()) { std::cout << "Hic yanlis siniflandirma yok.\n"; return; }
    const int W = 220, H = 170, SUT = 4;
    const int n = static_cast<int>(hatalar.size());
    const int satir = (n + SUT - 1) / SUT;
    Mat tuval(satir * (H + 44), SUT * W, CV_8UC3, Scalar(255, 255, 255));
    std::cout << "\nYanlis siniflandirilan resimler ve ipuclari:\n"
              << std::left << std::setw(4) << "#" << std::setw(34) << "Gercek -> Tahmin (model)" << std::setw(10) << "Boyut" << std::setw(9) << "Gri mi" << std::setw(11) << "Parlaklik"
              << std::setw(11) << "Kontrast" << "Kenar yog.\n";
    for (int i = 0; i < n; ++i) {
        const Hata& h = hatalar[static_cast<size_t>(i)];
        Mat im = imread(h.yol, IMREAD_COLOR);
        Mat kucuk; resize(im, kucuk, Size(W - 6, H - 6), 0, 0, INTER_AREA);
        int x0 = (i % SUT) * W, y0 = (i / SUT) * (H + 44);
        kucuk.copyTo(tuval(Rect(x0 + 3, y0 + 3, W - 6, H - 6)));
        rectangle(tuval, Rect(x0 + 1, y0 + 1, W - 2, H - 2), Scalar(0, 0, 220), 2);
        putText(tuval, std::string("#") + std::to_string(i + 1) + " gercek: " + SINIFLAR[h.gercek], Point(x0 + 4, y0 + H + 14), FONT_HERSHEY_SIMPLEX, 0.42, Scalar(0, 120, 0), 1);
        putText(tuval, std::string("tahmin: ") + SINIFLAR[h.tahmin], Point(x0 + 4, y0 + H + 29), FONT_HERSHEY_SIMPLEX, 0.42, Scalar(0, 0, 200), 1);
        putText(tuval, h.model, Point(x0 + 4, y0 + H + 42), FONT_HERSHEY_SIMPLEX, 0.36, Scalar(90, 90, 90), 1);
        // olasi neden icin basit istatistikler
        std::vector<Mat> k; split(im, k);
        bool gri = norm(k[0], k[1], NORM_INF) == 0 && norm(k[1], k[2], NORM_INF) == 0;
        Mat g; cvtColor(im, g, COLOR_BGR2GRAY);
        Scalar ort, sd; meanStdDev(g, ort, sd);
        Mat gx, gy, mag; Sobel(g, gx, CV_32F, 1, 0); Sobel(g, gy, CV_32F, 0, 1); magnitude(gx, gy, mag);
        std::cout << std::left << std::setw(4) << (i + 1) << std::setw(34) << (std::string(SINIFLAR[h.gercek]) + " -> " + SINIFLAR[h.tahmin] + " (" + h.model + ")").substr(0, 33)
                  << std::setw(10) << (std::to_string(im.cols) + "x" + std::to_string(im.rows)) << std::setw(9) << (gri ? "evet" : "hayir")
                  << std::setw(11) << f2(ort[0], 1) << std::setw(11) << f2(sd[0], 1) << f2(mean(mag)[0], 1) << "\n";
        std::cout << "     dosya: " << h.yol << "\n";
    }
    imwrite("yanlis_siniflandirilanlar.png", tuval);
    if (PENCERE_GOSTER) { imshow("Yanlis siniflandirilan resimler", tuval); waitKey(0); destroyAllWindows(); }
}

int main()
{
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    try {
        std::cout << "OpenCV surumu: " << CV_VERSION << "\n";

        baslik("ADIM 1: Veri kumesi (Caltech-101, 5 sinif) - seed=" + std::to_string(SEED) + ", %70 egitim / %30 test");
        std::string kok = veri_kok_bul();
        if (kok.empty()) throw std::runtime_error("101_ObjectCategories klasoru bulunamadi. Veriyi proje klasorune acin.");
        std::cout << "Veri klasoru: " << kok << "\n";
        Bolunme bol = veriyi_ayir(kok);
        bolunmeyi_dogrula(bol);
        std::cout << "\nBolunme dosyasi: bolunme.csv (test resimleri egitimde ve model secimde kullanilmaz)\n";

        baslik("ADIM 2: Ozellik cikarimi (128x128 ROI: renk HSV 128 + LBP 59 + HOG 1764)");
        auto t0 = std::chrono::steady_clock::now();
        Veri tr = matris_olustur(bol.egitim);
        Veri te = matris_olustur(bol.test);
        std::cout << "Ozellik cikarma suresi: " << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " sn\n";
        matrisi_dogrula("Egitim", tr);
        matrisi_dogrula("Test  ", te);
        std::cout << "Sutun duzeni: [0," << D_RENK << ") renk, [" << D_RENK << "," << D_RENK + D_LBP << ") LBP, ["
                  << D_RENK + D_LBP << "," << D_TOPLAM << ") HOG; her grup birim L2 normlu\n";
        std::cout << "Ilk egitim resminin ozellik vektoru (ilk 8 deger): ";
        for (int j = 0; j < 8; ++j) std::cout << std::setprecision(4) << tr.X.at<float>(0, j) << (j < 7 ? " " : "\n");

        baslik("ADIM 3: Kendi en yakin komsu siniflandiricimiz (Oklid) <-> cv::ml::KNearest");
        KendiKNN kendi; kendi.egit(tr.X, tr.y);
        std::vector<Sonuc> tumSonuclar;
        const int ks[3] = { 1, 3, 5 };
        std::cout << std::left << std::setw(22) << "Yontem" << std::setw(10) << "Dogruluk" << std::setw(16) << "Sure (ms)" << "Kendi <-> OpenCV ayni tahmin\n";
        for (int k : ks) {
            auto a = std::chrono::steady_clock::now();
            std::vector<int> tk = kendi.tahmin(te.X, k, Olcut::Oklid);
            double msK = ms_gecen(a);
            Ptr<ml::KNearest> knn = ml::KNearest::create();
            knn->setAlgorithmType(ml::KNearest::BRUTE_FORCE);
            knn->setIsClassifier(true);
            knn->setDefaultK(k);
            knn->train(tr.X, ml::ROW_SAMPLE, tr.y);
            a = std::chrono::steady_clock::now();
            Mat out; knn->findNearest(te.X, k, out);
            double msC = ms_gecen(a);
            std::vector<int> tc;
            for (int i = 0; i < out.rows; ++i) tc.push_back(cvRound(out.at<float>(i, 0)));
            int ayni = 0;
            for (size_t i = 0; i < tk.size(); ++i) if (tk[i] == tc[i]) ++ayni;
            Sonuc sk = sonuc_hesapla("Kendi kNN k=" + std::to_string(k), tk, te.y);
            Sonuc sc = sonuc_hesapla("cv KNearest k=" + std::to_string(k), tc, te.y);
            std::cout << std::left << std::setw(22) << sk.ad << std::setw(10) << f2(sk.dogruluk, 4) << std::setw(16) << f2(msK, 1) << "\n";
            std::cout << std::left << std::setw(22) << sc.ad << std::setw(10) << f2(sc.dogruluk, 4) << std::setw(16) << f2(msC, 1)
                      << ayni << " / " << tk.size() << " test resminde ayni tahmin\n";
            tumSonuclar.push_back(sk); tumSonuclar.push_back(sc);
        }
        std::cout << "\nEk: kendi kNN ile farkli yakinlik olcutleri (test dogrulugu):\n" << std::left << std::setw(18) << "Olcut";
        for (int k : ks) std::cout << std::setw(10) << ("k=" + std::to_string(k));
        std::cout << "\n";
        for (Olcut o : TUM_OLCUTLER) {
            std::cout << std::left << std::setw(18) << olcut_adi(o);
            for (int k : ks) std::cout << std::setw(10) << f2(sonuc_hesapla("", kendi.tahmin(te.X, k, o), te.y).dogruluk, 4);
            std::cout << "\n";
        }

        baslik("ADIM 4: cv::ml::SVM (dogrusal, RBF; trainAuto) ve cv::ml::RTrees - dosyaya kaydet, yukleyip test et");
        const ModelTuru modeller[3] = { ModelTuru::SVMDogrusal, ModelTuru::SVMRBF, ModelTuru::RTrees };
        std::cout << "Egitim: " << tr.X.rows << " resim, test: " << te.X.rows << " resim (test kumesi egitimde ve trainAuto'da kullanilmaz)\n\n";
        std::vector<Sonuc> mlSonuclari;
        for (ModelTuru m : modeller) {
            std::string bilgi;
            Sonuc s = egit_kaydet_yukle_test(m, "", tr.X, tr.y, te.X, te.y, &bilgi);
            std::cout << std::left << std::setw(14) << model_adi(m) << " " << bilgi << "\n   egitim " << f2(s.egitimMs / 1000.0, 1) << " sn, kaydedilen dosya: "
                      << model_dosyasi(m) << ".xml, dosyadan yuklenip test edildi; test dogrulugu = " << f2(s.dogruluk, 4) << "\n";
            mlSonuclari.push_back(s);
            tumSonuclar.push_back(s);
        }
        std::cout << "\nOzet (test kumesi, " << te.X.rows << " resim):\n" << std::left << std::setw(16) << "Model" << std::setw(16) << "Test dogrulugu" << std::setw(21) << "Egitim suresi (sn)" << "Tahmin suresi (ms)\n";
        for (const Sonuc& s : mlSonuclari)
            std::cout << std::left << std::setw(16) << s.ad << std::setw(16) << f2(s.dogruluk, 4) << std::setw(21) << f2(s.egitimMs / 1000.0, 1) << f2(s.tahminMs, 1) << "\n";

        // ===================== ADIM 5 =====================
        baslik("ADIM 5: Test kumesi - dogruluk ve karisiklik matrisleri");
        std::cout << "Test resim sayisi: " << te.X.rows << "\n\n" << std::left << std::setw(24) << "Model" << "Test dogrulugu\n";
        for (const Sonuc& s : tumSonuclar) std::cout << std::left << std::setw(24) << s.ad << f2(s.dogruluk, 4) << "\n";
        std::cout << "\n";
        for (const Sonuc& s : tumSonuclar) {
            // k=1,3,5 icin kendi/cv ayni ciktiyi verdigi icin her ikisini de yazmak yerine yalniz tum modeller listelenir
            karisiklik_yaz(s);
        }

        // En iyi model: yalniz EGITIM kumesi uzerinde capraz dogrulama dogruluguna gore secilir (test kumesi kullanilmaz)
        std::cout << "\nEn iyi model secimi (" << CV_KAT << "-kat capraz dogrulama, YALNIZ egitim kumesi, test kumesi kullanilmaz):\n";
        ModelTuru en = ModelTuru::SVMDogrusal; double enCV = -1;
        for (ModelTuru m : modeller) {
            double d = egitim_cv_dogrulugu(m, tr.X, tr.y);
            std::cout << "   " << std::left << std::setw(14) << model_adi(m) << " egitim CV dogrulugu = " << f2(d, 4) << "\n";
            if (d > enCV) { enCV = d; en = m; }
        }
        std::cout << "   -> Secilen en iyi model: " << model_adi(en) << "\n";

        // Oznitelik kumesi karsilastirmasi (en iyi model her kume icin yeniden egitilir)
        std::cout << "\nOznitelik kumesi karsilastirmasi - model: " << model_adi(en) << " (yeniden egitilir, test kumesinde olculur)\n"
                  << std::left << std::setw(18) << "Oznitelik" << std::setw(8) << "Boyut" << std::setw(16) << "Test dogrulugu" << "Egitim suresi\n";
        std::vector<Sonuc> kumeSonuclari;
        const Kume kumeler[4] = { Kume::Renk, Kume::LBP, Kume::HOG, Kume::Hepsi };
        for (Kume k : kumeler) {
            Mat Xtr = alt_kume(tr.X, k), Xte = alt_kume(te.X, k);
            Sonuc s = egit_kaydet_yukle_test(en, std::string("_") + (k == Kume::Renk ? "renk" : k == Kume::LBP ? "lbp" : k == Kume::HOG ? "hog" : "hepsi"),
                                             Xtr, tr.y, Xte, te.y);
            s.ad = std::string(model_adi(en)) + " / " + kume_adi(k);
            std::cout << std::left << std::setw(18) << kume_adi(k) << std::setw(8) << Xtr.cols << std::setw(16) << f2(s.dogruluk, 4) << f2(s.egitimMs / 1000.0, 1) << " sn\n";
            kumeSonuclari.push_back(s);
        }
        {
            std::ofstream csv("oznitelik_karsilastirmasi.csv");
            csv << "oznitelik,boyut,test_dogrulugu\n";
            for (size_t i = 0; i < 4; ++i) csv << kume_adi(kumeler[i]) << "," << (kume_araligi(kumeler[i]).end - kume_araligi(kumeler[i]).start) << "," << kumeSonuclari[i].dogruluk << "\n";
        }
        std::cout << "\n";
        for (const Sonuc& s : kumeSonuclari) karisiklik_yaz(s);

        // Yanlis siniflandirilanlar: once en iyi modelin (hepsi birlikte) hatalari, en az 5 resme tamamlanana kadar diger modellerin hatalari
        std::vector<Hata> hatalar;
        std::set<std::string> gorulen;
        auto ekle = [&](const Sonuc& s) {
            for (size_t i = 0; i < s.tahmin.size(); ++i) {
                int g = te.y.at<int>(static_cast<int>(i), 0);
                if (s.tahmin[i] != g && gorulen.insert(te.yollar[i]).second) hatalar.push_back({ te.yollar[i], g, s.tahmin[i], s.ad });
            }
        };
        ekle(kumeSonuclari[3]);
        const size_t enModelHata = hatalar.size();
        std::vector<const Sonuc*> digerleri;
        for (const Sonuc& s : kumeSonuclari) digerleri.push_back(&s);
        for (const Sonuc& s : tumSonuclar) digerleri.push_back(&s);
        std::sort(digerleri.begin(), digerleri.end(), [](const Sonuc* a, const Sonuc* b) { return a->dogruluk > b->dogruluk; });
        for (const Sonuc* s : digerleri) { if (hatalar.size() >= 8) break; ekle(*s); }
        // Cok hata varsa okunabilirlik icin gercek sinif basina en fazla 3 resim goster
        {
            std::vector<Hata> secilen; int sayac[SINIF_SAYISI] = { 0, 0, 0, 0, 0 };
            for (const Hata& h : hatalar) if (sayac[h.gercek]++ < 3) secilen.push_back(h);
            if (secilen.size() >= 5) hatalar.swap(secilen);
        }
        std::cout << "\nEn iyi modelin (" << kumeSonuclari[3].ad << ") test kumesinde yaptigi hata sayisi: " << enModelHata
                  << (enModelHata < 5 ? "  (5'ten az oldugu icin diger modellerin hatalari da gosteriliyor)" : "") << "\n";
        yanlislari_goster(hatalar);

        std::cout << "\nKaydedilen dosyalar: bolunme.csv, model_*.xml, oznitelik_karsilastirmasi.csv, yanlis_siniflandirilanlar.png\n";
    }
    catch (const cv::Exception& e) {
        std::cerr << "OpenCV hatasi: " << e.what() << "\n";
        std::cout << "\nKapatmak icin Enter'a basin...\n";
        std::cin.get();
        return 1;
    }
    catch (const std::exception& e) {
        std::cerr << "HATA: " << e.what() << "\n";
        std::cout << "\nKapatmak icin Enter'a basin...\n";
        std::cin.get();
        return 1;
    }
    std::cout << "\nKapatmak icin Enter'a basin...\n";
    std::cin.get();
    return 0;
}
