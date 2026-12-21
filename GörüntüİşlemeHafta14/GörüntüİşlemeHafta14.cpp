// ============================================================================
//  Goruntu Isleme - Caltech-101 Siniflandirma Odevi
//  ADIM 1: Veri kumesi secimi ve %70 / %30 ayirma
//
//  - Siniflar: airplanes, Motorbikes, watch, bonsai, butterfly
//  - Her siniftan en fazla 100 resim alinir
//  - Egitim / test ayrimi sinif bazinda (katmanli) yapilir: her sinifin %70'i egitim, %30'u test
//  - Rastgelelik tohumu sabittir (SEED = 42), ayni veriyle her calistirmada ayni ayrim cikar
//  - Test resimleri egitimde, ozellik olceklemede ve model secimde KULLANILMAZ
//  - Ayrim bolunme.csv dosyasina yazilir
//
//  Veri: 101_ObjectCategories klasoru proje klasorune acilmis olmalidir.
// ============================================================================

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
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
static const unsigned SEED = 42;                // rastgelelik tohumu (sabit)
static const std::string VERI_KOKU_ELLE = "";   // bos: otomatik bulunur. Gerekirse tam yol yazin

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
