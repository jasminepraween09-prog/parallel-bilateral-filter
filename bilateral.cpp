// Parallel Bilateral Filtering for Image Noise Reduction - Phase 1 prototype
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

// ---------- Image: grayscale float pixels (0..255) ----------
class Image {
public:
    int width, height;
    std::vector<float> data;

    Image(int w, int h) : width(w), height(h), data(static_cast<size_t>(w) * h, 0.f) {}
    float& at(int x, int y) { return data[static_cast<size_t>(y) * width + x]; }
    float at(int x, int y) const { return data[static_cast<size_t>(y) * width + x]; }

    // Saves as 24-bit BMP (opens on Windows/Mac/Linux image viewers)
    void saveBMP(const std::string& path) const {
        int rowSize = (width * 3 + 3) / 4 * 4;
        uint32_t imgSize = static_cast<uint32_t>(rowSize) * height;
        std::ofstream f(path, std::ios::binary);
        auto w32 = [&](uint32_t v) { f.write(reinterpret_cast<char*>(&v), 4); };
        auto w16 = [&](uint16_t v) { f.write(reinterpret_cast<char*>(&v), 2); };
        f.put('B'); f.put('M');
        w32(54 + imgSize); w32(0); w32(54);
        w32(40); w32(width); w32(height); w16(1); w16(24);
        w32(0); w32(imgSize); w32(2835); w32(2835); w32(0); w32(0);
        std::vector<unsigned char> row(rowSize, 0);
        for (int y = height - 1; y >= 0; --y) {
            for (int x = 0; x < width; ++x) {
                float v = std::min(255.f, std::max(0.f, at(x, y)));
                unsigned char b = static_cast<unsigned char>(v + 0.5f);
                row[3 * x] = row[3 * x + 1] = row[3 * x + 2] = b;
            }
            f.write(reinterpret_cast<char*>(row.data()), rowSize);
        }
    }
};

// ---------- NoiseGenerator: test image + Gaussian noise ----------
class NoiseGenerator {
public:
    // Dark background with a bright square and a mid-gray circle (sharp edges)
    static Image makeTestImage(int size) {
        Image img(size, size);
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x) {
                float v = 60.f;
                if (x > size / 8 && x < size / 2 && y > size / 8 && y < size / 2) v = 200.f;
                float dx = x - 0.7f * size, dy = y - 0.65f * size;
                if (dx * dx + dy * dy < (0.2f * size) * (0.2f * size)) v = 140.f;
                img.at(x, y) = v;
            }
        return img;
    }
    static Image addGaussian(const Image& in, float sigma, unsigned seed = 42) {
        Image out = in;
        std::mt19937 gen(seed);
        std::normal_distribution<float> dist(0.f, sigma);
        for (auto& p : out.data) p = std::min(255.f, std::max(0.f, p + dist(gen)));
        return out;
    }
};

// ---------- Filter interface + shared bilateral math ----------
class Filter {
public:
    virtual ~Filter() = default;
    virtual Image apply(const Image& in) const = 0;
};

class BilateralFilter : public Filter {
protected:
    int radius;
    float sigmaRange;
    std::vector<float> spatial;  // precomputed spatial Gaussian weights

    // Filters rows [y0, y1). Reads only 'in', writes only its own rows of 'out'.
    void processRows(const Image& in, Image& out, int y0, int y1) const {
        const int side = 2 * radius + 1;
        const float inv2sr = 1.f / (2.f * sigmaRange * sigmaRange);
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < in.width; ++x) {
                const float center = in.at(x, y);
                float sum = 0.f, norm = 0.f;
                for (int dy = -radius; dy <= radius; ++dy) {
                    int yy = std::min(in.height - 1, std::max(0, y + dy));
                    for (int dx = -radius; dx <= radius; ++dx) {
                        int xx = std::min(in.width - 1, std::max(0, x + dx));
                        float v = in.at(xx, yy);
                        float d = v - center;
                        float w = spatial[(dy + radius) * side + (dx + radius)] *
                                  std::exp(-d * d * inv2sr);  // range weight
                        sum += w * v;
                        norm += w;
                    }
                }
                out.at(x, y) = sum / norm;
            }
    }

public:
    BilateralFilter(int r, float sigmaSpatial, float sigmaR) : radius(r), sigmaRange(sigmaR) {
        const int side = 2 * r + 1;
        spatial.resize(side * side);
        for (int dy = -r; dy <= r; ++dy)
            for (int dx = -r; dx <= r; ++dx)
                spatial[(dy + r) * side + (dx + r)] =
                    std::exp(-(dx * dx + dy * dy) / (2.f * sigmaSpatial * sigmaSpatial));
    }
};

// ---------- Sequential implementation ----------
class SequentialFilter : public BilateralFilter {
public:
    using BilateralFilter::BilateralFilter;
    Image apply(const Image& in) const override {
        Image out(in.width, in.height);
        processRows(in, out, 0, in.height);
        return out;
    }
};

// ---------- Parallel implementation: rows split across threads ----------
class ParallelFilter : public BilateralFilter {
    int numThreads;
public:
    ParallelFilter(int r, float ss, float sr, int threads)
        : BilateralFilter(r, ss, sr), numThreads(std::max(1, threads)) {}

    Image apply(const Image& in) const override {
        Image out(in.width, in.height);
        std::vector<std::thread> pool;
        int rowsPer = (in.height + numThreads - 1) / numThreads;
        for (int t = 0; t < numThreads; ++t) {
            int y0 = t * rowsPer, y1 = std::min(in.height, y0 + rowsPer);
            if (y0 >= y1) break;
            pool.emplace_back([&, y0, y1] { processRows(in, out, y0, y1); });
        }
        for (auto& th : pool) th.join();
        return out;
    }
};

// ---------- Metrics: quality + timing ----------
class Metrics {
public:
    static double psnr(const Image& a, const Image& b) {
        double mse = 0;
        for (size_t i = 0; i < a.data.size(); ++i) {
            double d = a.data[i] - b.data[i];
            mse += d * d;
        }
        mse /= a.data.size();
        return mse == 0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
    }
    static float maxAbsDiff(const Image& a, const Image& b) {
        float m = 0;
        for (size_t i = 0; i < a.data.size(); ++i) m = std::max(m, std::fabs(a.data[i] - b.data[i]));
        return m;
    }
    template <typename F>
    static double timeSeconds(F&& fn) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
};

// ---------- main ----------
int main(int argc, char** argv) {
    int size = argc > 1 ? std::stoi(argv[1]) : 1024;
    int radius = argc > 2 ? std::stoi(argv[2]) : 5;
    int threads = argc > 3 ? std::stoi(argv[3]) : static_cast<int>(std::thread::hardware_concurrency());
    if (threads < 1) threads = 4;
    const float sigmaSpatial = 3.f, sigmaRange = 25.f, noiseSigma = 20.f;

    Image clean = NoiseGenerator::makeTestImage(size);
    Image noisy = NoiseGenerator::addGaussian(clean, noiseSigma);

    SequentialFilter seq(radius, sigmaSpatial, sigmaRange);
    ParallelFilter par(radius, sigmaSpatial, sigmaRange, threads);

    Image outSeq(size, size), outPar(size, size);
    double tSeq = Metrics::timeSeconds([&] { outSeq = seq.apply(noisy); });
    double tPar = Metrics::timeSeconds([&] { outPar = par.apply(noisy); });

    std::cout << "Image " << size << "x" << size << ", radius " << radius << "\n";
    std::cout << "Sequential:        " << tSeq << " s\n";
    std::cout << "Parallel (" << threads << " thr): " << tPar << " s\n";
    std::cout << "Speedup:           " << tSeq / tPar << "x\n";
    std::cout << "Max diff seq vs par: " << Metrics::maxAbsDiff(outSeq, outPar) << "\n";
    std::cout << "PSNR noisy    vs clean: " << Metrics::psnr(clean, noisy) << " dB\n";
    std::cout << "PSNR filtered vs clean: " << Metrics::psnr(clean, outPar) << " dB\n";

    clean.saveBMP("clean.bmp");
    noisy.saveBMP("noisy.bmp");
    outPar.saveBMP("filtered.bmp");
    std::cout << "Saved clean.bmp, noisy.bmp, filtered.bmp\n";
}
