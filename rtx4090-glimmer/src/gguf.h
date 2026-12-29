// Minimal read-only GGUF v3 reader (mmap).
#pragma once
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct GTensor {
    std::vector<uint64_t> ne;
    uint32_t type;
    const uint8_t * data;
};

struct GGUF {
    std::map<std::string, GTensor> t;
    std::map<std::string, double> num;
    std::map<std::string, std::vector<double>> arr;
    uint8_t * base = nullptr;
    size_t size = 0;

    explicit GGUF(const std::string & path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st;
        fstat(fd, &st);
        size = st.st_size;
        base = (uint8_t *)mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        const uint8_t * p = base;
        auto need = [&](size_t n) {
            if ((size_t)(p - base) + n > size) throw std::runtime_error("truncated GGUF: " + path);
        };
        auto u32 = [&] {
            need(4);
            uint32_t v;
            memcpy(&v, p, 4);
            p += 4;
            return v;
        };
        auto u64 = [&] {
            need(8);
            uint64_t v;
            memcpy(&v, p, 8);
            p += 8;
            return v;
        };
        auto str = [&] {
            uint64_t n = u64();
            need(n);
            std::string s((const char *)p, n);
            p += n;
            return s;
        };
        static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        auto scalar = [&](uint32_t ty) -> double {
            if (ty > 12 || !sz[ty]) throw std::runtime_error("bad GGUF value type");
            need(sz[ty]);
            double r = 0;
            switch (ty) {
            case 0:
            case 7: r = *p; break;
            case 1: r = *(const int8_t *)p; break;
            case 2: {
                uint16_t v;
                memcpy(&v, p, 2);
                r = v;
                break;
            }
            case 3: {
                int16_t v;
                memcpy(&v, p, 2);
                r = v;
                break;
            }
            case 4: {
                uint32_t v;
                memcpy(&v, p, 4);
                r = v;
                break;
            }
            case 5: {
                int32_t v;
                memcpy(&v, p, 4);
                r = v;
                break;
            }
            case 6: {
                float v;
                memcpy(&v, p, 4);
                r = v;
                break;
            }
            case 10: {
                uint64_t v;
                memcpy(&v, p, 8);
                r = v;
                break;
            }
            case 11: {
                int64_t v;
                memcpy(&v, p, 8);
                r = v;
                break;
            }
            case 12: memcpy(&r, p, 8); break;
            }
            p += sz[ty];
            return r;
        };
        if (u32() != 0x46554747 || u32() != 3) throw std::runtime_error("not a GGUF v3 file: " + path);
        uint64_t nt = u64(), nk = u64();
        for (uint64_t i = 0; i < nk; ++i) {
            std::string k = str();
            uint32_t ty = u32();
            if (ty == 8)
                str();
            else if (ty == 9) {
                uint32_t et = u32();
                uint64_t n = u64();
                if (et == 8) {
                    for (uint64_t j = 0; j < n; ++j) str();
                } else {
                    auto & a = arr[k];
                    for (uint64_t j = 0; j < n; ++j) a.push_back(scalar(et));
                }
            } else
                num[k] = scalar(ty);
        }
        std::vector<std::pair<std::string, uint64_t>> off;
        for (uint64_t i = 0; i < nt; ++i) {
            std::string n = str();
            GTensor g;
            uint32_t nd = u32();
            for (uint32_t d = 0; d < nd; ++d) g.ne.push_back(u64());
            g.type = u32();
            off.push_back({n, u64()});
            t[n] = g;
        }
        size_t al = num.count("general.alignment") ? (size_t)num["general.alignment"] : 32,
               d0 = ((p - base) + al - 1) / al * al;
        for (auto & o : off) {
            if (d0 + o.second > size) throw std::runtime_error("bad tensor offset");
            t[o.first].data = base + d0 + o.second;
        }
    }

    ~GGUF() {
        if (base) munmap(base, size);
    }

    const GTensor & get(const std::string & n, uint32_t type) const {
        auto it = t.find(n);
        if (it == t.end()) throw std::runtime_error("missing tensor " + n);
        if (it->second.type != type) throw std::runtime_error("unexpected type for tensor " + n);
        return it->second;
    }
};

enum { GT_F32 = 0, GT_Q4_K = 12, GT_BF16 = 30 };
