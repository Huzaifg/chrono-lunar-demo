// Stream little-endian float elevation blocks and sample in double-precision map coordinates.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

/// Bilinear DEM sampler with a four-block LRU. Use one instance per simulation thread.
/// Elevations include the supplied local crater field and deterministic fine relief.
class HeightGrid {
  public:
    explicit HeightGrid(const char* file, const char* features) : stream(file, std::ios::binary) {
        char magic[4];
        stream.read(magic, 4);
        Read(nx);
        Read(ny);
        Read(x0);
        Read(y0);
        Read(pitch);
        if (!stream || std::memcmp(magic, "LRO1", 4) || nx < 2 || ny < 2 || !std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(pitch) || pitch <= 0 || nx > 100000000 ||
            ny > 100000000)
            throw std::runtime_error("Invalid elevation header");
        stream.seekg(0, std::ios::end);
        if (stream.tellg() != std::streamoff(header + uint64_t(nx) * ny * sizeof(float)))
            throw std::runtime_error("Incorrect elevation file size");
        std::ifstream in(features);
        if (!in)
            throw std::runtime_error("Missing crater file");

        while (in >> std::ws && in.peek() != EOF) {
            Crater c;
            if (!(in >> c.x >> c.y >> c.radius >> c.depth >> c.rim) || !(c.radius > 0) || !std::isfinite(c.x) || !std::isfinite(c.y) || c.depth < 0 || c.rim < 0)
                throw std::runtime_error("Invalid crater");
            craters.push_back(c);
        }
    }

    double operator()(double x, double y) const {
        double u = (x - x0) / pitch;
        double v = (y - y0) / pitch;
        if (!(u >= 0 && u <= nx - 1 && v >= 0 && v <= ny - 1))
            throw std::out_of_range("Terrain window outside DEM");
        uint32_t i = std::min(uint32_t(u), nx - 2);
        uint32_t j = std::min(uint32_t(v), ny - 2);
        double a = (x - (x0 + i * pitch)) / pitch;
        double b = (y - (y0 + j * pitch)) / pitch;
        double h0 = (1 - a) * Get(i, j) + a * Get(i + 1, j);
        double h1 = (1 - a) * Get(i, j + 1) + a * Get(i + 1, j + 1);
        return (1 - b) * h0 + b * h1 + Detail(x, y);
    }

    uint64_t Reads() const { return misses; }
    static constexpr size_t CacheBytes() { return sizeof(blocks); }

  private:
    static constexpr unsigned side = 8;
    static constexpr unsigned header = 36;
    struct Block {
        uint32_t x = 0, y = 0;
        uint64_t age = 0;
        std::array<float, side * side> z;
    };
    struct Crater {
        double x, y, radius, depth, rim;
    };

    template <class T>
    void Read(T& value) {
        stream.read(reinterpret_cast<char*>(&value), sizeof(value));
    }

    double Get(uint32_t i, uint32_t j) const {
        auto x = i / side * side;
        auto y = j / side * side;
        Block* slot = &blocks[0];
        for (auto& b : blocks) {
            if (b.age && b.x == x && b.y == y) {
                slot = &b;
                break;
            }
            if (b.age < slot->age)
                slot = &b;
        }
        if (!slot->age || slot->x != x || slot->y != y) {
            slot->age = 0;
            ++misses;
            for (unsigned k = 0; k < std::min(side, ny - y); ++k) {
                stream.seekg(header + (uint64_t(y + k) * nx + x) * sizeof(float));
                if (!stream.read(reinterpret_cast<char*>(slot->z.data() + k * side), std::min(side, nx - x) * sizeof(float)))
                    throw std::runtime_error("Cannot read elevation block");
            }
            slot->x = x;
            slot->y = y;
        }
        slot->age = ++visits;
        double z = slot->z[(j - y) * side + i - x];
        if (!std::isfinite(z) || std::abs(z) > 10000)
            throw std::runtime_error("Missing elevation sample");
        return z;
    }

    double Detail(double x, double y) const {
        double z = .0013 * std::sin(3.44 * x + .77 * y) * std::cos(2.2 * y - .38 * x) + .0008 * std::sin(7.6 * y + 5.3 * x);
        auto square = [](double a) { return a * a; };
        for (const auto& c : craters) {
            double a = x - c.x;
            double b = y - c.y;
            if (std::max(std::abs(a), std::abs(b)) >= 1.45 * c.radius)
                continue;
            double phi = std::atan2(b, a);
            double t = std::hypot(a, b) / c.radius * (1 + .024 * std::cos(5 * phi + c.x) + .016 * std::sin(3 * phi - c.y));
            z += c.rim * square(std::max(1 - square((t - 1) / .30), 0.)) - c.depth * square(std::max(1 - t * t, 0.));
        }
        return z;
    }

    mutable std::ifstream stream;
    mutable std::array<Block, 4> blocks{};
    mutable uint64_t misses = 0, visits = 0;
    uint32_t nx, ny;
    double x0, y0, pitch;
    std::vector<Crater> craters;
};
