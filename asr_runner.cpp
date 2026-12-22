// Native Windows runner for Cohere Transcribe 2.0 Nano.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

static constexpr int SR = 16000;
static constexpr double MAX_CHUNK_S = 28.0;
static constexpr int B_ENC = 32;
static constexpr int B_PRE = 16;
static constexpr int B_DEC = 384;
static constexpr int MEGA_BATCH = 384;
static constexpr int MAX_K1_DEFAULT = 192;
static int g_max_k1 = MAX_K1_DEFAULT;
static constexpr int MAX_K2 = 518;
static constexpr int H2D = 1;
static constexpr int D2H = 2;
static constexpr int D2D = 3;

// Paths stay UTF-16 inside the program; messages are printed as UTF-8.
static std::string utf8(const fs::path& path) {
    const std::wstring& w = path.native();
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t)std::max(n, 0), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

static inline size_t al256(size_t n) { return (n + 255) & ~size_t(255); }

static const char* cuda_hint(int rc) {
    switch (rc) {
        case 2: return "Not enough free GPU memory. Close other programs that use the GPU and retry.";
        case 35: return "The NVIDIA driver is too old for CUDA 12.4. Update the driver and retry.";
        case 100: return "No NVIDIA GPU was found.";
        case 209: return "The generated kernels do not support this GPU.";
        default: return nullptr;
    }
}

static void ck(int rc, const char* what) {
    if (rc != 0) {
        fprintf(stderr, "FATAL: %s failed with code %d\n", what, rc);
        if (const char* hint = cuda_hint(rc)) fprintf(stderr, "%s\n", hint);
        std::exit(1);
    }
}

// ============================================================================
// Minimal self-contained JSON parser (handles UTF-8 & \uXXXX surrogates)
// ============================================================================
struct JVal {
    enum Type { JNull, JBool, JInt, JDbl, JStr, JArr, JObj };
    Type type = JNull;
    bool b = false;
    int64_t iv = 0;
    double dv = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::unordered_map<std::string, JVal> obj;

    int64_t as_i64(int64_t def = 0) const {
        if (type == JInt) return iv;
        if (type == JDbl) return (int64_t)dv;
        return def;
    }
    double as_f64(double def = 0.0) const {
        if (type == JDbl) return dv;
        if (type == JInt) return (double)iv;
        return def;
    }
    const JVal* get(const std::string& k) const {
        if (type != JObj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

struct JsonParser {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back((char)cp);
        } else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t parse_hex4() {
        if (p + 4 > end) throw std::runtime_error("JSON bad \\uXXXX");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else throw std::runtime_error("JSON bad hex");
        }
        return v;
    }

    std::string parse_str() {
        if (p >= end || *p != '"') throw std::runtime_error("JSON expected string");
        ++p;
        std::string out;
        while (p < end) {
            char c = *p++;
            if (c == '"') return out;
            if (c == '\\') {
                if (p >= end) throw std::runtime_error("JSON eof in escape");
                char e = *p++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON unterminated string");
    }

    JVal parse_val() {
        skip_ws();
        if (p >= end) throw std::runtime_error("JSON unexpected eof");
        char c = *p;
        if (c == '"') {
            JVal v; v.type = JVal::JStr; v.s = parse_str(); return v;
        }
        if (c == '{') {
            ++p;
            JVal v; v.type = JVal::JObj;
            skip_ws();
            if (p < end && *p == '}') { ++p; return v; }
            while (p < end) {
                skip_ws();
                std::string k = parse_str();
                skip_ws();
                if (p >= end || *p != ':') throw std::runtime_error("JSON expected ':'");
                ++p;
                v.obj.emplace(std::move(k), parse_val());
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return v; }
                throw std::runtime_error("JSON expected ',' or '}'");
            }
            throw std::runtime_error("JSON unterminated obj");
        }
        if (c == '[') {
            ++p;
            JVal v; v.type = JVal::JArr;
            skip_ws();
            if (p < end && *p == ']') { ++p; return v; }
            while (p < end) {
                v.arr.push_back(parse_val());
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return v; }
                throw std::runtime_error("JSON expected ',' or ']'");
            }
            throw std::runtime_error("JSON unterminated arr");
        }
        if (c == 't' && p + 4 <= end && std::memcmp(p, "true", 4) == 0) {
            p += 4; JVal v; v.type = JVal::JBool; v.b = true; return v;
        }
        if (c == 'f' && p + 5 <= end && std::memcmp(p, "false", 5) == 0) {
            p += 5; JVal v; v.type = JVal::JBool; v.b = false; return v;
        }
        if (c == 'n' && p + 4 <= end && std::memcmp(p, "null", 4) == 0) {
            p += 4; JVal v; v.type = JVal::JNull; return v;
        }
        const char* start = p;
        bool is_float = false;
        if (*p == '-') ++p;
        while (p < end && *p >= '0' && *p <= '9') ++p;
        if (p < end && *p == '.') { is_float = true; ++p; while (p < end && *p >= '0' && *p <= '9') ++p; }
        if (p < end && (*p == 'e' || *p == 'E')) {
            is_float = true; ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        if (p == start) throw std::runtime_error("JSON unexpected char");
        std::string num(start, p);
        JVal v;
        if (is_float) {
            v.type = JVal::JDbl;
            v.dv = std::strtod(num.c_str(), nullptr);
        } else {
            v.type = JVal::JInt;
            v.iv = std::strtoll(num.c_str(), nullptr, 10);
            v.dv = (double)v.iv;
        }
        return v;
    }
};

static std::string read_text_file(const fs::path& path) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("Failed to open text file: " + utf8(path));
    LARGE_INTEGER sz{};
    GetFileSizeEx(h, &sz);
    std::string out((size_t)sz.QuadPart, '\0');
    DWORD got = 0;
    size_t off = 0;
    while (off < out.size()) {
        DWORD chunk = (DWORD)std::min<size_t>(out.size() - off, 64 * 1024 * 1024);
        if (!ReadFile(h, out.data() + off, chunk, &got, nullptr) || got == 0) {
            CloseHandle(h);
            throw std::runtime_error("Failed reading text file: " + utf8(path));
        }
        off += got;
    }
    CloseHandle(h);
    return out;
}

struct RawBuf {
    uint8_t* ptr = nullptr;
    size_t sz = 0;
    RawBuf() = default;
    explicit RawBuf(size_t n) { alloc(n); }
    RawBuf(const RawBuf&) = delete;
    RawBuf& operator=(const RawBuf&) = delete;
    RawBuf(RawBuf&& o) noexcept : ptr(o.ptr), sz(o.sz) { o.ptr = nullptr; o.sz = 0; }
    RawBuf& operator=(RawBuf&& o) noexcept {
        if (this != &o) { free(); ptr = o.ptr; sz = o.sz; o.ptr = nullptr; o.sz = 0; }
        return *this;
    }
    ~RawBuf() { free(); }
    void alloc(size_t n) {
        free();
        if (n > 0) {
            ptr = reinterpret_cast<uint8_t*>(VirtualAlloc(nullptr, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            if (!ptr) throw std::bad_alloc();
            sz = n;
        }
    }
    void free() {
        if (ptr) { VirtualFree(ptr, 0, MEM_RELEASE); ptr = nullptr; sz = 0; }
    }
    uint8_t* data() const { return ptr; }
    size_t size() const { return sz; }
    bool empty() const { return sz == 0; }
};

static RawBuf read_binary_exact(const fs::path& path, size_t expected_bytes) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("Failed to open binary file: " + utf8(path));
    RawBuf buf(expected_bytes);
    size_t off = 0;
    while (off < expected_bytes) {
        DWORD want = (DWORD)std::min<size_t>(expected_bytes - off, 128 * 1024 * 1024);
        DWORD got = 0;
        if (!ReadFile(h, buf.data() + off, want, &got, nullptr) || got == 0) {
            CloseHandle(h);
            throw std::runtime_error("Short read on " + utf8(path));
        }
        off += got;
    }
    CloseHandle(h);
    return buf;
}

static JVal parse_json_file(const fs::path& path) {
    std::string txt = read_text_file(path);
    JsonParser jp{txt.data(), txt.data() + txt.size()};
    return jp.parse_val();
}

struct LayoutData {
    size_t total_bytes = 0;
    std::unordered_map<std::string, uint64_t> offsets;
};

static LayoutData parse_layout_fast(const fs::path& path) {
    std::string txt = read_text_file(path);
    LayoutData ld;
    const char* p = txt.data();
    const char* end = p + txt.size();
    auto skip_ws = [&]() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; };
    auto read_key = [&]() -> std::string {
        if (*p != '"') throw std::runtime_error("Layout JSON expected string");
        ++p;
        const char* s = p;
        while (p < end && *p != '"') { if (*p == '\\') ++p; ++p; }
        std::string k(s, p);
        if (p < end) ++p;
        return k;
    };
    auto read_u64 = [&]() -> uint64_t {
        uint64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + (uint64_t)(*p - '0'); ++p; }
        return v;
    };
    auto skip_balanced = [&](char open_c, char close_c) {
        int depth = 1; ++p;
        while (p < end && depth > 0) {
            if (*p == '"') { ++p; while (p < end && *p != '"') { if (*p == '\\') ++p; ++p; } if (p < end) ++p; }
            else if (*p == open_c) { ++depth; ++p; }
            else if (*p == close_c) { --depth; ++p; }
            else ++p;
        }
    };
    // Parse top-level {"total_bytes": ..., "tensors": {"name": {"offset": ...}, ...}}
    skip_ws();
    if (p < end && *p == '{') ++p;
    while (p < end) {
        skip_ws();
        if (*p == '}') break;
        if (*p == ',') { ++p; continue; }
        std::string top_k = read_key();
        skip_ws(); if (p < end && *p == ':') ++p; skip_ws();
        if (top_k == "total_bytes") {
            ld.total_bytes = (size_t)read_u64();
        } else if (top_k == "tensors" && p < end && *p == '{') {
            ++p;
            ld.offsets.reserve(1024);
            while (p < end) {
                skip_ws();
                if (*p == '}') { ++p; break; }
                if (*p == ',') { ++p; continue; }
                std::string tname = read_key();
                skip_ws(); if (p < end && *p == ':') ++p; skip_ws();
                if (p < end && *p == '{') {
                    ++p;
                    uint64_t off_v = 0;
                    while (p < end) {
                        skip_ws();
                        if (*p == '}') { ++p; break; }
                        if (*p == ',') { ++p; continue; }
                        std::string fk = read_key();
                        skip_ws(); if (p < end && *p == ':') ++p; skip_ws();
                        if (fk == "offset") off_v = read_u64();
                        else if (*p == '"') { ++p; while (p < end && *p != '"') { if (*p == '\\') ++p; ++p; } if (p < end) ++p; }
                        else if (*p == '[') skip_balanced('[', ']');
                        else if (*p == '{') skip_balanced('{', '}');
                        else while (p < end && *p != ',' && *p != '}') ++p;
                    }
                    ld.offsets.emplace(std::move(tname), off_v);
                }
            }
        } else {
            if (*p == '{') skip_balanced('{', '}');
            else if (*p == '[') skip_balanced('[', ']');
            else if (*p == '"') { ++p; while (p < end && *p != '"') { if (*p == '\\') ++p; ++p; } if (p < end) ++p; }
            else while (p < end && *p != ',' && *p != '}') ++p;
        }
    }
    return ld;
}

// ============================================================================
// Dynamic CUDA / cuBLAS / Driver API bindings
// ============================================================================
struct CudaApi {
    HMODULE h_rt = nullptr;
    HMODULE h_cu = nullptr;

    // cudart
    int (*cudaSetDevice)(int) = nullptr;
    int (*cudaFree)(void*) = nullptr;
    int (*cudaMalloc)(void**, size_t) = nullptr;
    int (*cudaHostAlloc)(void**, size_t, unsigned int) = nullptr;
    int (*cudaFreeHost)(void*) = nullptr;
    int (*cudaStreamCreate)(void**) = nullptr;
    int (*cudaStreamCreateWithFlags)(void**, unsigned int) = nullptr;
    int (*cudaStreamDestroy)(void*) = nullptr;
    int (*cudaStreamSynchronize)(void*) = nullptr;
    int (*cudaStreamWaitEvent)(void*, void*, unsigned int) = nullptr;
    int (*cudaEventCreateWithFlags)(void**, unsigned int) = nullptr;
    int (*cudaEventRecord)(void*, void*) = nullptr;
    int (*cudaEventSynchronize)(void*) = nullptr;
    int (*cudaEventDestroy)(void*) = nullptr;
    int (*cudaMemcpyAsync)(void*, const void*, size_t, int, void*) = nullptr;
    int (*cudaMemcpy2DAsync)(void*, size_t, const void*, size_t, size_t, size_t, int, void*) = nullptr;
    int (*cudaMemsetAsync)(void*, int, size_t, void*) = nullptr;
    int (*cudaStreamBeginCapture)(void*, int) = nullptr;
    int (*cudaStreamEndCapture)(void*, void**) = nullptr;
    int (*cudaGraphInstantiateWithFlags)(void**, void*, unsigned long long) = nullptr;
    int (*cudaGraphLaunch)(void*, void*) = nullptr;
    int (*cudaGraphExecDestroy)(void*) = nullptr;
    int (*cudaGraphDestroy)(void*) = nullptr;

    // nvcuda
    int (*cuInit)(unsigned int) = nullptr;
    int (*cuDeviceGet)(int*, int) = nullptr;
    int (*cuDeviceGetAttribute)(int*, int, int) = nullptr;
    int (*cuLinkCreate_v2)(unsigned int, int*, void**, void**) = nullptr;
    int (*cuLinkAddData_v2)(void*, int, void*, size_t, const char*, unsigned int, int*, void**) = nullptr;
    int (*cuLinkComplete)(void*, void**, size_t*) = nullptr;
    int (*cuLinkDestroy)(void*) = nullptr;
    int (*cuModuleLoadData)(void**, const void*) = nullptr;
    int (*cuModuleGetFunction)(void**, void*, const char*) = nullptr;
    int (*cuFuncSetAttribute)(void*, int, int) = nullptr;
    int (*cuLaunchKernel)(void*, unsigned int, unsigned int, unsigned int,
                          unsigned int, unsigned int, unsigned int,
                          unsigned int, void*, void**, void**) = nullptr;

    template <typename T>
    static void load_sym(HMODULE m, const char* nm, T& fn) {
        fn = reinterpret_cast<T>(GetProcAddress(m, nm));
        if (!fn) throw std::runtime_error(std::string("Missing CUDA symbol: ") + nm);
    }

    void init(const fs::path& sol_dir) {
        std::vector<fs::path> candidates = {
            sol_dir / ".venv" / "Lib" / "site-packages" / "torch" / "lib",
        };
        if (const char* cp = std::getenv("CUDA_PATH")) {
            candidates.push_back(fs::path(cp) / "bin");
        }
        fs::path chosen;
        for (const auto& d : candidates) {
            if (fs::is_regular_file(d / "cudart64_12.dll")) { chosen = d; break; }
        }
        if (chosen.empty()) throw std::runtime_error("Could not locate cudart64_12.dll");
        SetDllDirectoryW(chosen.c_str());

        h_rt = LoadLibraryExW((chosen / "cudart64_12.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        h_cu = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!h_rt || !h_cu) throw std::runtime_error("Failed to load CUDA/nvcuda DLLs");

        load_sym(h_rt, "cudaSetDevice", cudaSetDevice);
        load_sym(h_rt, "cudaFree", cudaFree);
        load_sym(h_rt, "cudaMalloc", cudaMalloc);
        load_sym(h_rt, "cudaHostAlloc", cudaHostAlloc);
        load_sym(h_rt, "cudaFreeHost", cudaFreeHost);
        load_sym(h_rt, "cudaStreamCreate", cudaStreamCreate);
        load_sym(h_rt, "cudaStreamCreateWithFlags", cudaStreamCreateWithFlags);
        load_sym(h_rt, "cudaStreamDestroy", cudaStreamDestroy);
        load_sym(h_rt, "cudaStreamSynchronize", cudaStreamSynchronize);
        load_sym(h_rt, "cudaStreamWaitEvent", cudaStreamWaitEvent);
        load_sym(h_rt, "cudaEventCreateWithFlags", cudaEventCreateWithFlags);
        load_sym(h_rt, "cudaEventRecord", cudaEventRecord);
        load_sym(h_rt, "cudaEventSynchronize", cudaEventSynchronize);
        load_sym(h_rt, "cudaEventDestroy", cudaEventDestroy);
        load_sym(h_rt, "cudaMemcpyAsync", cudaMemcpyAsync);
        load_sym(h_rt, "cudaMemcpy2DAsync", cudaMemcpy2DAsync);
        load_sym(h_rt, "cudaMemsetAsync", cudaMemsetAsync);
        load_sym(h_rt, "cudaStreamBeginCapture", cudaStreamBeginCapture);
        load_sym(h_rt, "cudaStreamEndCapture", cudaStreamEndCapture);
        load_sym(h_rt, "cudaGraphInstantiateWithFlags", cudaGraphInstantiateWithFlags);
        load_sym(h_rt, "cudaGraphLaunch", cudaGraphLaunch);
        load_sym(h_rt, "cudaGraphExecDestroy", cudaGraphExecDestroy);
        load_sym(h_rt, "cudaGraphDestroy", cudaGraphDestroy);

        load_sym(h_cu, "cuInit", cuInit);
        load_sym(h_cu, "cuDeviceGet", cuDeviceGet);
        load_sym(h_cu, "cuDeviceGetAttribute", cuDeviceGetAttribute);
        load_sym(h_cu, "cuLinkCreate_v2", cuLinkCreate_v2);
        load_sym(h_cu, "cuLinkAddData_v2", cuLinkAddData_v2);
        load_sym(h_cu, "cuLinkComplete", cuLinkComplete);
        load_sym(h_cu, "cuLinkDestroy", cuLinkDestroy);
        load_sym(h_cu, "cuModuleLoadData", cuModuleLoadData);
        load_sym(h_cu, "cuModuleGetFunction", cuModuleGetFunction);
        load_sym(h_cu, "cuFuncSetAttribute", cuFuncSetAttribute);
        load_sym(h_cu, "cuLaunchKernel", cuLaunchKernel);
    }
};

static CudaApi g_cu;

struct GpuBuf {
    uint64_t ptr = 0;
    size_t cap = 0;
    GpuBuf() = default;
    explicit GpuBuf(size_t nb) { ensure(nb); }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    GpuBuf(GpuBuf&& o) noexcept : ptr(o.ptr), cap(o.cap) { o.ptr = 0; o.cap = 0; }
    GpuBuf& operator=(GpuBuf&& o) noexcept {
        if (this != &o) { free(); ptr = o.ptr; cap = o.cap; o.ptr = 0; o.cap = 0; }
        return *this;
    }
    ~GpuBuf() { free(); }

    uint64_t ensure(size_t nb) {
        if (nb > cap) {
            free();
            void* p = nullptr;
            ck(g_cu.cudaMalloc(&p, nb), "cudaMalloc");
            ptr = reinterpret_cast<uint64_t>(p);
            cap = nb;
        }
        return ptr;
    }
    void free() {
        if (ptr) {
            g_cu.cudaFree(reinterpret_cast<void*>(ptr));
            ptr = 0;
            cap = 0;
        }
    }
};

struct PinnedBuf {
    void* host = nullptr;
    uint64_t ptr = 0;
    size_t cap = 0;
    PinnedBuf() = default;
    explicit PinnedBuf(size_t nb) { ensure(nb); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
    ~PinnedBuf() { free(); }

    void ensure(size_t nb) {
        if (nb > cap) {
            free();
            ck(g_cu.cudaHostAlloc(&host, nb, 0), "cudaHostAlloc");
            ptr = reinterpret_cast<uint64_t>(host);
            cap = nb;
        }
    }
    void free() {
        if (host) {
            g_cu.cudaFreeHost(host);
            host = nullptr;
            ptr = 0;
            cap = 0;
        }
    }
};

static int64_t file_mtime_ns(const fs::path& p) {
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (!GetFileAttributesExW(p.c_str(), GetFileExInfoStandard, &fad)) return -1;
    uint64_t ticks = ((uint64_t)fad.ftLastWriteTime.dwHighDateTime << 32) | fad.ftLastWriteTime.dwLowDateTime;
    return (int64_t)((ticks - 116444736000000000ULL) * 100ULL);
}

static JVal ensure_engines(const fs::path& sol_dir, const fs::path& engines_dir,
                           const fs::path& gguf_path, const fs::path& vad_path) {
    static const char* req[] = {
        "meta.json", "kernels.ptx",
        "fe_weights.bin", "fe_layout.json",
        "enc_weights.bin", "enc_layout.json",
        "dec_weights.bin", "dec_layout.json"
    };
    bool need_build = false;
    for (const char* f : req) {
        if (!fs::is_regular_file(engines_dir / f)) { need_build = true; break; }
    }
    JVal meta;
    if (!need_build) {
        try {
            meta = parse_json_file(engines_dir / "meta.json");
            WIN32_FILE_ATTRIBUTE_DATA gs{}, vs{};
            if (!GetFileAttributesExW(gguf_path.c_str(), GetFileExInfoStandard, &gs) ||
                !GetFileAttributesExW(vad_path.c_str(), GetFileExInfoStandard, &vs)) {
                need_build = true;
            } else {
                int64_t gsz = ((int64_t)gs.nFileSizeHigh << 32) | gs.nFileSizeLow;
                int64_t vsz = ((int64_t)vs.nFileSizeHigh << 32) | vs.nFileSizeLow;
                int64_t gm = file_mtime_ns(gguf_path);
                int64_t vm = file_mtime_ns(vad_path);
                const JVal* fv = meta.get("format_ver");
                const JVal* m_gs = meta.get("gguf_size");
                const JVal* m_gm = meta.get("gguf_mtime");
                const JVal* m_vs = meta.get("vad_size");
                const JVal* m_vm = meta.get("vad_mtime");
                if (!fv || fv->as_i64() != 16 ||
                    !m_gs || m_gs->as_i64() != gsz ||
                    !m_gm || m_gm->as_i64() != gm ||
                    !m_vs || m_vs->as_i64() != vsz ||
                    !m_vm || m_vm->as_i64() != vm) {
                    need_build = true;
                }
            }
        } catch (...) {
            need_build = true;
        }
    }
    if (!need_build) return meta;

    fs::path py = sol_dir / ".venv" / "Scripts" / "python.exe";
    if (!fs::is_regular_file(py)) throw std::runtime_error("Run setup.cmd first to create the local Python environment.");
    fs::path script = sol_dir / "prepare_engines.py";
    std::wstring cmd = L"\"" + py.wstring() + L"\" \"" + script.wstring() + L"\" \"" +
                       gguf_path.wstring() + L"\" \"" + vad_path.wstring() + L"\" \"" +
                       engines_dir.wstring() + L"\"";
    STARTUPINFOW si{}; si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, sol_dir.c_str(), &si, &pi)) {
        throw std::runtime_error("Failed to launch prepare_engines.py for cold engine build");
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    if (exit_code != 0) throw std::runtime_error("prepare_engines.py failed");
    return parse_json_file(engines_dir / "meta.json");
}

static void* load_kernel_module(const fs::path& engines_dir) {
    fs::path ptx_path = engines_dir / "kernels.ptx";
    int dev = 0, maj = 0, min_ = 0;
    if (g_cu.cuDeviceGet(&dev, 0) == 0 &&
        g_cu.cuDeviceGetAttribute(&maj, 75, dev) == 0 &&
        g_cu.cuDeviceGetAttribute(&min_, 76, dev) == 0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "kernels_sm%d%d.cubin", maj, min_);
        fs::path cubin_path = engines_dir / buf;
        if (fs::is_regular_file(cubin_path) && file_mtime_ns(cubin_path) >= file_mtime_ns(ptx_path)) {
            std::string cubin = read_text_file(cubin_path);
            void* mod = nullptr;
            if (g_cu.cuModuleLoadData(&mod, cubin.data()) == 0) return mod;
        }
        std::string ptx = read_text_file(ptx_path);
        void* ls = nullptr;
        if (g_cu.cuLinkCreate_v2(0, nullptr, nullptr, &ls) == 0) {
            bool ok = (g_cu.cuLinkAddData_v2(ls, 1, ptx.data(), ptx.size(), "kernels.ptx", 0, nullptr, nullptr) == 0);
            void* cp = nullptr; size_t csz = 0;
            if (ok && g_cu.cuLinkComplete(ls, &cp, &csz) == 0) {
                std::vector<uint8_t> cbytes((const uint8_t*)cp, (const uint8_t*)cp + csz);
                g_cu.cuLinkDestroy(ls);
                try {
                    std::ofstream out(cubin_path, std::ios::binary);
                    out.write(reinterpret_cast<const char*>(cbytes.data()), (std::streamsize)cbytes.size());
                } catch (...) {}
                void* mod = nullptr;
                if (g_cu.cuModuleLoadData(&mod, cbytes.data()) == 0) return mod;
            } else {
                g_cu.cuLinkDestroy(ls);
            }
        }
        ptx.push_back('\0');
        void* mod = nullptr;
        ck(g_cu.cuModuleLoadData(&mod, ptx.data()), "cuModuleLoadData");
        return mod;
    }
    std::string ptx = read_text_file(ptx_path);
    ptx.push_back('\0');
    void* mod = nullptr;
    ck(g_cu.cuModuleLoadData(&mod, ptx.data()), "cuModuleLoadData");
    return mod;
}

static RawBuf read_wav_int16(const fs::path& path) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open WAV: " + utf8(path));
    LARGE_INTEGER fsz{};
    GetFileSizeEx(h, &fsz);
    if (fsz.QuadPart < 44) { CloseHandle(h); throw std::runtime_error("WAV too small"); }

    uint8_t hdr[12];
    DWORD got = 0;
    if (!ReadFile(h, hdr, 12, &got, nullptr) || got != 12 ||
        std::memcmp(hdr, "RIFF", 4) != 0 || std::memcmp(hdr + 8, "WAVE", 4) != 0) {
        CloseHandle(h); throw std::runtime_error("Not a RIFF WAVE file");
    }

    bool got_fmt = false;
    uint16_t fmt_tag = 0, ch = 0, bps = 0;
    uint32_t sr = 0;
    RawBuf samples;

    while (true) {
        uint8_t chdr[8];
        if (!ReadFile(h, chdr, 8, &got, nullptr) || got == 0) break;
        if (got != 8) { CloseHandle(h); throw std::runtime_error("Truncated WAV chunk header"); }
        uint32_t csize = 0;
        std::memcpy(&csize, chdr + 4, 4);
        if (std::memcmp(chdr, "fmt ", 4) == 0) {
            if (csize < 16 || csize > 65536) { CloseHandle(h); throw std::runtime_error("Invalid WAV fmt chunk"); }
            std::vector<uint8_t> fbuf(csize);
            if (!ReadFile(h, fbuf.data(), csize, &got, nullptr) || got != csize) {
                CloseHandle(h); throw std::runtime_error("Invalid WAV fmt chunk");
            }
            std::memcpy(&fmt_tag, fbuf.data() + 0, 2);
            std::memcpy(&ch, fbuf.data() + 2, 2);
            std::memcpy(&sr, fbuf.data() + 4, 4);
            std::memcpy(&bps, fbuf.data() + 14, 2);
            got_fmt = true;
            if (csize & 1) { LARGE_INTEGER z{}; z.QuadPart = 1; SetFilePointerEx(h, z, nullptr, FILE_CURRENT); }
        } else if (std::memcmp(chdr, "data", 4) == 0) {
            // Streamed WAVs carry a placeholder size, so never read past the end of the file.
            LARGE_INTEGER zero{}, pos{}, end{};
            if (!SetFilePointerEx(h, zero, &pos, FILE_CURRENT) || !GetFileSizeEx(h, &end)) {
                CloseHandle(h); throw std::runtime_error("Cannot read WAV size");
            }
            uint64_t left = (uint64_t)std::max<LONGLONG>(0, end.QuadPart - pos.QuadPart);
            if (csize > left && csize < 0xFFFFFF00u && csize < 0x7FFFFF00u) {
                fprintf(stderr, "Warning: the WAV ends early. Transcribing the audio that is present.\n");
            }
            size_t tot = (size_t)(std::min<uint64_t>(csize, left) / 2) * 2;
            samples.alloc(tot);
            size_t off = 0;
            uint8_t* dst = samples.data();
            while (off < tot) {
                DWORD want = (DWORD)std::min<size_t>(tot - off, 128 * 1024 * 1024);
                if (!ReadFile(h, dst + off, want, &got, nullptr) || got == 0) {
                    CloseHandle(h); throw std::runtime_error("Short read on WAV data");
                }
                off += got;
            }
            break;
        } else {
            LARGE_INTEGER skip{};
            skip.QuadPart = (LONGLONG)csize + (csize & 1);
            SetFilePointerEx(h, skip, nullptr, FILE_CURRENT);
        }
    }
    CloseHandle(h);
    if (!got_fmt || fmt_tag != 1 || ch != 1 || sr != SR || bps != 16) {
        throw std::runtime_error("WAV must be 16kHz mono 16-bit PCM");
    }
    return samples;
}

static inline void launch(void* fn, unsigned gx, unsigned gy, unsigned gz,
                          unsigned bx, unsigned by, unsigned bz, void* stream, void** args) {
    ck(g_cu.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, stream, args, nullptr), "cuLaunchKernel");
}

struct EncLayerPtrs {
    uint64_t norm_ff1, ff1_gu_wi, ff1_gu_sc, ff1_gu_b, ff1_dn_wi, ff1_dn_sc, ff1_dn_b;
    uint64_t norm_attn, qkv_wi, qkv_sc, qn, kn, out_wi, out_sc, out_b;
    uint64_t norm_conv, pw1_wi, pw1_sc, pw1_b, dw_w, dw_b, pw2_wi, pw2_sc, pw2_b;
    uint64_t norm_ff2, ff2_gu_wi, ff2_gu_sc, ff2_gu_b, ff2_dn_wi, ff2_dn_sc, ff2_dn_b;
};

struct EncPtrs {
    uint64_t cos, sin, final_norm, proj_wi, proj_sc;
    EncLayerPtrs l[24];
    static EncPtrs from_map(const std::unordered_map<std::string, uint64_t>& m) {
        EncPtrs e{};
        e.cos = m.at("enc_cos"); e.sin = m.at("enc_sin");
        e.final_norm = m.at("enc_final_norm");
        e.proj_wi = m.at("enc_proj_wi"); e.proj_sc = m.at("enc_proj_sc");
        for (int i = 0; i < 24; ++i) {
            std::string p = "e" + std::to_string(i) + "_";
            auto& L = e.l[i];
            L.norm_ff1 = m.at(p + "norm_ff1");
            L.ff1_gu_wi = m.at(p + "ff1_gu_wi"); L.ff1_gu_sc = m.at(p + "ff1_gu_sc"); L.ff1_gu_b = m.at(p + "ff1_gu_b");
            L.ff1_dn_wi = m.at(p + "ff1_dn_wi"); L.ff1_dn_sc = m.at(p + "ff1_dn_sc"); L.ff1_dn_b = m.at(p + "ff1_dn_b");
            L.norm_attn = m.at(p + "norm_attn");
            L.qkv_wi = m.at(p + "qkv_wi"); L.qkv_sc = m.at(p + "qkv_sc"); L.qn = m.at(p + "qn"); L.kn = m.at(p + "kn");
            L.out_wi = m.at(p + "out_wi"); L.out_sc = m.at(p + "out_sc"); L.out_b = m.at(p + "out_b");
            L.norm_conv = m.at(p + "norm_conv");
            L.pw1_wi = m.at(p + "pw1_wi"); L.pw1_sc = m.at(p + "pw1_sc"); L.pw1_b = m.at(p + "pw1_b");
            L.dw_w = m.at(p + "dw_w"); L.dw_b = m.at(p + "dw_b");
            L.pw2_wi = m.at(p + "pw2_wi"); L.pw2_sc = m.at(p + "pw2_sc"); L.pw2_b = m.at(p + "pw2_b");
            L.norm_ff2 = m.at(p + "norm_ff2");
            L.ff2_gu_wi = m.at(p + "ff2_gu_wi"); L.ff2_gu_sc = m.at(p + "ff2_gu_sc"); L.ff2_gu_b = m.at(p + "ff2_gu_b");
            L.ff2_dn_wi = m.at(p + "ff2_dn_wi"); L.ff2_dn_sc = m.at(p + "ff2_dn_sc"); L.ff2_dn_b = m.at(p + "ff2_dn_b");
        }
        return e;
    }
};

struct EncLayoutOffsets {
    size_t px_pack, i8_768, i8_2304, row_sc, row_sc_2304;
    size_t q, k, v, ao, glu, cu, tok_t, in_row, need;
};

struct FeLayoutOffsets {
    size_t mel, norm, c2, c3, c5, c6, need;
};

struct DecLayoutOffsets {
    uint64_t ck[4], cv[4], cks[4], cvs[4];
    uint64_t enc_i8, enc_sc;
    uint64_t sk[4], sv[4], sks[4], svs[4];
    size_t need;
};

struct AsrRunner {
    void* mod = nullptr;
    void* stream = nullptr;
    std::unordered_map<std::string, void*> fns;

    float pre_emp = 0.97f;
    float log_zero_guard = 0.0f;
    float normalize_eps = 1e-5f;
    float vad_head_b = 0.0f;
    float enc_eps = 1e-5f;
    float dec_eps = 1e-5f;
    int eos_id = 0;
    std::vector<int32_t> prompt;
    std::vector<std::string> vocab_cooked;
    std::vector<bool> vocab_skip;

    PinnedBuf pinned_meta{640 * 1024};
    PinnedBuf pinned_enc{16 * 65536};
    PinnedBuf pinned_seq{MAX_K2 * B_DEC * 4};
    PinnedBuf pinned_any{64};

    GpuBuf work_pool;
    GpuBuf starts_gpu{B_PRE * 8};
    GpuBuf lens_gpu{B_PRE * 4};
    GpuBuf fe_fl{B_PRE * 4};
    GpuBuf px_gpu;
    GpuBuf enc_el_gpu{B_DEC * 4};
    GpuBuf enc_mega;

    GpuBuf src_ptrs_gpu{B_DEC * 8};
    GpuBuf enc_starts_d{B_DEC * 4};
    GpuBuf el_d{B_DEC * 4};
    GpuBuf keep_gpu{B_DEC * 4};
    GpuBuf tok_d{B_DEC * 4};
    GpuBuf x_d{B_DEC * 1024 * 2};
    GpuBuf buf_i8_1024{B_DEC * 1024};
    GpuBuf buf_i8_3072{B_DEC * 3072};
    GpuBuf row_sc{B_DEC * 4};
    GpuBuf row_sc_3072{B_DEC * 48 * 4};
    GpuBuf buf_i32{B_DEC * 2048 * 4};
    GpuBuf lm_part_v{B_DEC * 256 * 4};
    GpuBuf lm_part_i{B_DEC * 256 * 4};
    GpuBuf q_b{B_DEC * 8 * 128 * 2};
    GpuBuf ao_b{B_DEC * 8 * 128 * 2};
    GpuBuf d_pos{4};
    GpuBuf active_d{B_DEC};
    GpuBuf act_ids_d{B_DEC * 4};
    GpuBuf seq_out{MAX_K1_DEFAULT * B_DEC * 4};
    GpuBuf any_act{4};
    GpuBuf pos_table_gpu{MAX_K2 * 4};
    GpuBuf prompt_table_gpu;

    AsrRunner(const JVal& meta, void* m, void* st) : mod(m), stream(st) {
        static const char* names[] = {
            "vad_stft_mag_im2col0_seq_f16", "vad_enc0_f16_act_im2col1",
            "vad_lstm_head_w8_contig", "f16_mma_gemm_bias_act", "f16_mma_128x64_2s",
            "stft_512_mel", "mel_log_norm_f16",
            "pre_conv0_dw2_fused", "pre_dwconv3x3_s2_256",
            "compact_rows_f16", "compact_rows_i32_col",
            "enc_pack_rmsnorm_q_768", "quant_768", "f16_rmsnorm_q_768",
            "ffn_gu_g64_128x64_2s",
            "gemm_s8_g64_64x128_res_f16", "gemm_s8_g64_128x128_res_f16",
            "gemm_s8_g64_64x64_res_f16", "gemm_s8_g64_32x64_res_f16",
            "qkv_norm_rope_s8_g64_128x96_v2",
            "flash_attn_d96_varlen", "pw1_glu_s8_g64_64x64",
            "dwconv9_silu_quant_768_varlen",
            "gather_enc_pack_1024", "gemm_s8_ckv_q8",
            "embed_rmsnorm_q_1024", "dec_qkv_rope_kvwrite",
            "self_attn_gqa_q8", "quant_1024",
            "i32_res_rmsnorm_q_1024", "f16_rmsnorm_q_1024", "dec_cq_norm_1024",
            "cross_attn_q8_dp4a", "dec_gemm_i8_i32_128x64", "dec_gemm_i8_i32_64x64",
            "dec_ffn_gu_swiglu_q_128x64", "dec_ffn_gu_swiglu_q_64x64",
            "dec_lm_tile_argmax_128x64", "dec_lm_reduce_argmax256",
            "inc_pos_only", "compact_active_state",
            "gather_rows_s8"
        };
        for (const char* nm : names) {
            void* fn = nullptr;
            ck(g_cu.cuModuleGetFunction(&fn, mod, nm), nm);
            fns[nm] = fn;
        }
        static const char* carve100[] = {
            "pre_conv0_dw2_fused", "ffn_gu_g64_128x64_2s", "gemm_s8_g64_64x128_res_f16",
            "gemm_s8_g64_128x128_res_f16", "qkv_norm_rope_s8_g64_128x96_v2", "flash_attn_d96_varlen",
            "pw1_glu_s8_g64_64x64", "gemm_s8_ckv_q8", "dec_gemm_i8_i32_128x64",
            "dec_ffn_gu_swiglu_q_128x64", "dec_lm_tile_argmax_128x64"
        };
        for (const char* nm : carve100) {
            g_cu.cuFuncSetAttribute(fns[nm], 9, 100);
        }

        pre_emp = (float)meta.get("pre_emphasis")->as_f64();
        log_zero_guard = (float)meta.get("log_zero_guard")->as_f64();
        normalize_eps = (float)meta.get("normalize_eps")->as_f64();
        vad_head_b = (float)meta.get("vad_head_b")->as_f64();
        enc_eps = (float)meta.get("enc_eps")->as_f64();
        dec_eps = (float)meta.get("dec_eps")->as_f64();
        eos_id = (int)meta.get("eos_id")->as_i64();

        for (const auto& x : meta.get("prompt_prefix")->arr) prompt.push_back((int32_t)x.as_i64());
        const std::string& def_style = meta.get("default_style")->s;
        prompt.push_back((int32_t)meta.get("style_map")->get(def_style)->as_i64());
        prompt.push_back((int32_t)meta.get("lang_map")->get("en")->as_i64());

        const auto& v_arr = meta.get("vocab")->arr;
        vocab_cooked.resize(v_arr.size());
        vocab_skip.resize(v_arr.size(), false);
        auto hex_val = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        for (size_t i = 0; i < v_arr.size(); ++i) {
            const std::string& tok = v_arr[i].s;
            if (tok.size() == 6 && tok.compare(0, 3, "<0x") == 0 && tok[5] == '>') {
                int hi = hex_val(tok[3]), lo = hex_val(tok[4]);
                if (hi >= 0 && lo >= 0) {
                    vocab_cooked[i].assign(1, (char)((hi << 4) | lo));
                    continue;
                }
            }
            if (tok.size() >= 4 && tok.compare(0, 2, "<|") == 0 && tok.compare(tok.size() - 2, 2, "|>") == 0) {
                vocab_skip[i] = true;
                continue;
            }
            std::string rep;
            rep.reserve(tok.size());
            for (size_t j = 0; j < tok.size();) {
                if (j + 2 < tok.size() && (uint8_t)tok[j] == 0xE2 && (uint8_t)tok[j + 1] == 0x96 && (uint8_t)tok[j + 2] == 0x81) {
                    rep.push_back(' ');
                    j += 3;
                } else {
                    rep.push_back(tok[j++]);
                }
            }
            vocab_cooked[i] = std::move(rep);
        }

        std::vector<int32_t> pos_h(MAX_K2);
        std::iota(pos_h.begin(), pos_h.end(), 0);
        ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(pos_table_gpu.ptr), pos_h.data(), MAX_K2 * 4, H2D, stream), "pos h2d");

        int P = (int)prompt.size();
        std::vector<int32_t> pr_h((size_t)P * B_DEC);
        for (int p = 0; p < P; ++p) std::fill_n(pr_h.data() + p * B_DEC, B_DEC, prompt[p]);
        prompt_table_gpu.ensure(pr_h.size() * 4);
        ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(prompt_table_gpu.ptr), pr_h.data(), pr_h.size() * 4, H2D, stream), "pr h2d");
    }

    static FeLayoutOffsets fe_offsets(int b_cur, int t_mel, int t1, int t2, int t_enc) {
        size_t mel_sz = al256((size_t)b_cur * t_mel * 128 * 4);
        size_t norm_sz = al256((size_t)b_cur * t_mel * 128 * 2);
        size_t c2_sz = al256((size_t)b_cur * t2 * 32 * 256 * 2);
        size_t c5_sz = al256((size_t)b_cur * t_enc * 16 * 256 * 2);
        size_t c2_off = norm_sz;
        size_t c3_off = c2_off + c2_sz;
        size_t c5_off = (2 * c5_sz <= c3_off) ? 0 : (c3_off + c2_sz);
        size_t c6_off = c5_off + c5_sz;
        size_t need = std::max({norm_sz + mel_sz, c3_off + c2_sz, c6_off + c5_sz});
        return {norm_sz, 0, c2_off, c3_off, c5_off, c6_off, need};
    }

    static EncLayoutOffsets enc_offsets(int B, int M_real) {
        EncLayoutOffsets o{};
        size_t cur = 0;
        auto alloc = [&](size_t sz) { size_t p = cur; cur += al256(sz); return p; };
        o.px_pack = alloc((size_t)M_real * 768 * 2);
        o.i8_768 = alloc((size_t)M_real * 768);
        o.i8_2304 = alloc((size_t)M_real * 2304);
        o.row_sc = alloc((size_t)12 * M_real * 4);
        o.row_sc_2304 = alloc((size_t)36 * M_real * 4);
        o.q = alloc((size_t)M_real * 768 * 2);
        o.k = alloc((size_t)M_real * 768 * 2);
        o.v = alloc((size_t)M_real * 768 * 2);
        o.ao = alloc((size_t)M_real * 768 * 2);
        o.glu = alloc((size_t)M_real * 768 * 2);
        o.cu = alloc((size_t)(B + 1) * 4);
        o.tok_t = alloc((size_t)M_real * 4);
        o.in_row = alloc((size_t)B * 4);
        o.need = cur;
        return o;
    }

    static DecLayoutOffsets dec_offsets(int B, int M_real) {
        DecLayoutOffsets o{};
        size_t ck_sz = al256((size_t)8 * M_real * 128);
        size_t cks_sz = al256((size_t)8 * M_real * 2);
        size_t sk_sz = al256((size_t)B * 4 * g_max_k1 * 128);
        size_t sks_sz = al256((size_t)B * 4 * g_max_k1 * 2);
        size_t cur = 0;
        for (int i = 0; i < 4; ++i) {
            o.ck[i] = cur; cur += ck_sz;
            o.cv[i] = cur; cur += ck_sz;
            o.cks[i] = cur; cur += cks_sz;
            o.cvs[i] = cur; cur += cks_sz;
        }
        o.enc_i8 = cur;
        o.enc_sc = o.enc_i8 + al256((size_t)M_real * 1024);
        size_t prep_end = o.enc_sc + al256((size_t)M_real * 4);
        size_t kv_cur = cur;
        for (int i = 0; i < 4; ++i) {
            o.sk[i] = kv_cur; kv_cur += sk_sz;
            o.sv[i] = kv_cur; kv_cur += sk_sz;
            o.sks[i] = kv_cur; kv_cur += sks_sz;
            o.svs[i] = kv_cur; kv_cur += sks_sz;
        }
        o.need = std::max(prep_end, kv_cur);
        return o;
    }

    void preallocate(int max_bp, int max_t_mel, int max_t_enc, int max_b_enc,
                     int max_m_pad, int max_m_real,
                     int max_b_dec, int max_m_dec_real, size_t max_tot_mega) {
        int t1 = (max_t_mel + 1) / 2, t2 = (t1 + 1) / 2;
        size_t fn = fe_offsets(max_bp, max_t_mel, t1, t2, max_t_enc).need;
        size_t en = enc_offsets(max_b_enc, max_m_real).need;
        size_t dn = dec_offsets(max_b_dec, max_m_dec_real).need;
        work_pool.ensure(std::max({fn, en, dn}));
        px_gpu.ensure((size_t)max_m_pad * 768 * 2);
        enc_mega.ensure(max_tot_mega * 2);
    }

    inline void mm_i8(uint64_t a, uint64_t bt, uint64_t c, int m, int k, int n) {
        void* args[] = {&a, &bt, &c, &m, &k, &n};
        if (m > 64) {
            launch(fns.at("dec_gemm_i8_i32_128x64"), (unsigned)((n + 63) / 64), (unsigned)((m + 127) / 128), 1, 256, 1, 1, stream, args);
        } else {
            launch(fns.at("dec_gemm_i8_i32_64x64"), (unsigned)((n + 63) / 64), (unsigned)((m + 63) / 64), 1, 256, 1, 1, stream, args);
        }
    }

    inline void mm_f16_mma(uint64_t a, uint64_t bt, uint64_t bias, uint64_t c,
                           int m, int k, int n, int act, int bias_f32, int out_f32) {
        void* args[] = {&a, &bt, &bias, &c, &m, &k, &n, &act, &bias_f32, &out_f32};
        if (k >= 1024 && m >= 128) {
            launch(fns.at("f16_mma_128x64_2s"), (unsigned)(n + 63) / 64, (unsigned)(m + 127) / 128, 1, 256, 1, 1, stream, args);
        } else {
            launch(fns.at("f16_mma_gemm_bias_act"), (unsigned)(n + 63) / 64, (unsigned)(m + 63) / 64, 1, 128, 1, 1, stream, args);
        }
    }

    std::string decode_tokens_str(const std::vector<int32_t>& ids) const {
        std::string raw;
        for (int32_t tid : ids) {
            if (!vocab_skip[tid]) raw += vocab_cooked[tid];
        }
        // Sanitize invalid UTF-8 sequences like Python .decode("utf-8", "replace")
        std::string san;
        san.reserve(raw.size());
        size_t i = 0, n = raw.size();
        auto is_cont = [](uint8_t c) { return (c & 0xC0) == 0x80; };
        while (i < n) {
            uint8_t c0 = (uint8_t)raw[i];
            if (c0 <= 0x7F) {
                san.push_back((char)c0);
                ++i;
            } else if (c0 >= 0xC2 && c0 <= 0xDF && i + 1 < n && is_cont((uint8_t)raw[i + 1])) {
                san.append(raw, i, 2);
                i += 2;
            } else if (((c0 == 0xE0 && i + 2 < n && (uint8_t)raw[i + 1] >= 0xA0 && (uint8_t)raw[i + 1] <= 0xBF) ||
                        (((c0 >= 0xE1 && c0 <= 0xEC) || (c0 >= 0xEE && c0 <= 0xEF)) && i + 2 < n && is_cont((uint8_t)raw[i + 1])) ||
                        (c0 == 0xED && i + 2 < n && (uint8_t)raw[i + 1] >= 0x80 && (uint8_t)raw[i + 1] <= 0x9F)) &&
                       is_cont((uint8_t)raw[i + 2])) {
                san.append(raw, i, 3);
                i += 3;
            } else if (((c0 == 0xF0 && i + 3 < n && (uint8_t)raw[i + 1] >= 0x90 && (uint8_t)raw[i + 1] <= 0xBF) ||
                        (c0 >= 0xF1 && c0 <= 0xF3 && i + 3 < n && is_cont((uint8_t)raw[i + 1])) ||
                        (c0 == 0xF4 && i + 3 < n && (uint8_t)raw[i + 1] >= 0x80 && (uint8_t)raw[i + 1] <= 0x8F)) &&
                       is_cont((uint8_t)raw[i + 2]) && is_cont((uint8_t)raw[i + 3])) {
                san.append(raw, i, 4);
                i += 4;
            } else {
                san += "\xEF\xBF\xBD";
                ++i;
            }
        }
        size_t s = 0, e = san.size();
        auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; };
        while (s < e && is_ws((unsigned char)san[s])) ++s;
        while (e > s && is_ws((unsigned char)san[e - 1])) --e;
        return san.substr(s, e - s);
    }

    void encode_batch(uint64_t pcm_gpu_ptr, const std::vector<std::pair<int64_t, int64_t>>& b_spans,
                      const std::unordered_map<std::string, uint64_t>& fe_ptrs,
                      const EncPtrs& enc_p,
                      uint64_t enc_dst_ptr, int batch_idx,
                      std::vector<int32_t>& cu_out, std::vector<int32_t>& el_out) {
        int B = (int)b_spans.size();
        std::vector<int32_t> lens(B), fl(B);
        el_out.resize(B);
        cu_out.resize(B + 1);
        cu_out[0] = 0;
        int max_n = 0, max_el = 0;
        for (int k = 0; k < B; ++k) {
            int ln = (int)(b_spans[k].second - b_spans[k].first);
            lens[k] = ln;
            max_n = std::max(max_n, ln);
            fl[k] = ln / 160 + 1;
            int ek = (((fl[k] + 1) / 2 + 1) / 2 + 1) / 2;
            el_out[k] = ek;
            max_el = std::max(max_el, ek);
            cu_out[k + 1] = cu_out[k] + ek;
        }
        int M_real = cu_out[B];
        int T_mel = std::max(max_n / 160 + 1, 9);
        int T1 = (T_mel + 1) / 2, T2 = (T1 + 1) / 2, T_enc = (T2 + 1) / 2;
        int M_pad = B * T_enc;

        FeLayoutOffsets fe_off = fe_offsets(std::min(B, B_PRE), T_mel, T1, T2, T_enc);
        EncLayoutOffsets eo = enc_offsets(B, M_real);
        work_pool.ensure(std::max(fe_off.need, eo.need));
        px_gpu.ensure((size_t)M_pad * 768 * 2);
        uint64_t wp = work_pool.ptr;

        std::vector<int32_t> in_row(B);
        int px_cur_rows = 0;
        void* fn_stft = fns.at("stft_512_mel");
        void* fn_mel = fns.at("mel_log_norm_f16");
        void* fn_c0 = fns.at("pre_conv0_dw2_fused");
        void* fn_dw3 = fns.at("pre_dwconv3x3_s2_256");

        uint64_t p_win = fe_ptrs.at("fe_win"), p_mfb = fe_ptrs.at("fe_mel_fb"), p_mr = fe_ptrs.at("fe_mel_rng");
        uint64_t p_c0w = fe_ptrs.at("fe_c0_w"), p_c0b = fe_ptrs.at("fe_c0_b");
        uint64_t p_c2w = fe_ptrs.at("fe_c2_w"), p_c2b = fe_ptrs.at("fe_c2_b");
        uint64_t p_c3w = fe_ptrs.at("fe_c3_w"), p_c3b = fe_ptrs.at("fe_c3_b");
        uint64_t p_c5w = fe_ptrs.at("fe_c5_w"), p_c5b = fe_ptrs.at("fe_c5_b");
        uint64_t p_c6w = fe_ptrs.at("fe_c6_w"), p_c6b = fe_ptrs.at("fe_c6_b");
        uint64_t p_ow = fe_ptrs.at("fe_ow"), p_ob = fe_ptrs.at("fe_ob");

        for (int s = 0, mi = 0; s < B; s += B_PRE, ++mi) {
            int b_cur = std::min(B_PRE, B - s);
            int max_ln_s = 0;
            for (int i = 0; i < b_cur; ++i) max_ln_s = std::max(max_ln_s, lens[s + i]);
            int t_mel_s = std::max(max_ln_s / 160 + 1, 9);
            int t1_s = (t_mel_s + 1) / 2, t2_s = (t1_s + 1) / 2, t_enc_s = (t2_s + 1) / 2;
            FeLayoutOffsets fo = fe_offsets(b_cur, t_mel_s, t1_s, t2_s, t_enc_s);
            uint64_t fe_mel = wp + fo.mel, fe_norm = wp + fo.norm;
            uint64_t fe_c2 = wp + fo.c2, fe_c3 = wp + fo.c3, fe_c5 = wp + fo.c5, fe_c6 = wp + fo.c6;

            size_t p_off = 32768 + (size_t)((batch_idx * 2 + mi) % 64) * 512;
            uint8_t* pbase = reinterpret_cast<uint8_t*>(pinned_meta.host) + p_off;
            auto* hm = reinterpret_cast<int64_t*>(pbase);
            auto* hl = reinterpret_cast<int32_t*>(pbase + 128);
            auto* hfl = reinterpret_cast<int32_t*>(pbase + 256);
            for (int i = 0; i < b_cur; ++i) {
                hm[i] = b_spans[s + i].first;
                hl[i] = lens[s + i];
                hfl[i] = fl[s + i];
                in_row[s + i] = px_cur_rows + i * t_enc_s;
            }
            ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(starts_gpu.ptr), pbase, b_cur * 8, H2D, stream), "st h2d");
            ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(lens_gpu.ptr), pbase + 128, b_cur * 4, H2D, stream), "ln h2d");
            ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(fe_fl.ptr), pbase + 256, b_cur * 4, H2D, stream), "fl h2d");

            void* a_stft[] = {&pcm_gpu_ptr, &starts_gpu.ptr, &lens_gpu.ptr, &p_win, &p_mfb, &p_mr, &fe_mel, &t_mel_s, &pre_emp};
            launch(fn_stft, (unsigned)t_mel_s, (unsigned)b_cur, 1, 128, 1, 1, stream, a_stft);
            void* a_mel[] = {&fe_mel, &fe_fl.ptr, &fe_norm, &t_mel_s, &log_zero_guard, &normalize_eps};
            launch(fn_mel, 4, (unsigned)b_cur, 1, 32, 8, 1, stream, a_mel);
            void* a_c0[] = {&fe_norm, &p_c0w, &p_c0b, &p_c2w, &p_c2b, &fe_c2, &fe_fl.ptr, &t_mel_s, &t1_s, &t2_s};
            launch(fn_c0, 4, (unsigned)((t2_s + 15) / 16), (unsigned)b_cur, 128, 1, 1, stream, a_c0);
            int m2 = b_cur * t2_s * 32;
            mm_f16_mma(fe_c2, p_c3w, p_c3b, fe_c3, m2, 256, 256, 2, 0, 0);
            int c32 = 32, c16 = 16;
            void* a_dw3[] = {&fe_c3, &p_c5w, &p_c5b, &fe_c5, &fe_fl.ptr, &t2_s, &c32, &t_enc_s, &c16};
            launch(fn_dw3, 16, (unsigned)t_enc_s, (unsigned)b_cur, 32, 1, 1, stream, a_dw3);
            int m3 = b_cur * t_enc_s * 16;
            mm_f16_mma(fe_c5, p_c6w, p_c6b, fe_c6, m3, 256, 256, 2, 0, 0);
            int me = b_cur * t_enc_s;
            uint64_t px_sub = px_gpu.ptr + (size_t)px_cur_rows * 768 * 2;
            mm_f16_mma(fe_c6, p_ow, p_ob, px_sub, me, 4096, 768, 0, 0, 0);
            px_cur_rows += me;
        }

        uint64_t enc_px_pack = wp + eo.px_pack, enc_i8_768 = wp + eo.i8_768, enc_i8_2304 = wp + eo.i8_2304;
        uint64_t enc_row_sc = wp + eo.row_sc, enc_row_sc_2304 = wp + eo.row_sc_2304;
        uint64_t enc_q = wp + eo.q, enc_k = wp + eo.k, enc_v = wp + eo.v, enc_ao = wp + eo.ao, enc_glu = wp + eo.glu;
        uint64_t enc_cu = wp + eo.cu, enc_tok_t = wp + eo.tok_t, enc_in_row = wp + eo.in_row;

        size_t cu_bytes = al256((size_t)(B + 1) * 4);
        size_t tok_bytes = (size_t)M_real * 4, tok_al = al256(tok_bytes), in_row_bytes = (size_t)B * 4;
        size_t need_meta = cu_bytes + tok_al + in_row_bytes;
        size_t slot_off = 0;
        if (need_meta <= 65536) {
            slot_off = (size_t)(batch_idx & 15) * 65536;
        } else {
            ck(g_cu.cudaStreamSynchronize(stream), "meta slot sync");
            pinned_enc.ensure(need_meta);
            slot_off = 0;
        }
        uint8_t* mbase = reinterpret_cast<uint8_t*>(pinned_enc.host) + slot_off;
        std::memcpy(mbase, cu_out.data(), (B + 1) * 4);
        auto* tok_h = reinterpret_cast<int32_t*>(mbase + cu_bytes);
        for (int k = 0; k < B; ++k) {
            for (int t = 0; t < el_out[k]; ++t) tok_h[cu_out[k] + t] = t;
        }
        std::memcpy(mbase + cu_bytes + tok_al, in_row.data(), in_row_bytes);
        ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(enc_cu), mbase, (B + 1) * 4, H2D, stream), "cu h2d");
        ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(enc_tok_t), mbase + cu_bytes, tok_bytes, H2D, stream), "tok_t h2d");
        ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(enc_in_row), mbase + cu_bytes + tok_al, in_row_bytes, H2D, stream), "in_row h2d");

        uint64_t norm0 = enc_p.l[0].norm_ff1;
        void* a_pack[] = {&px_gpu.ptr, &enc_cu, &enc_in_row, &norm0, &enc_px_pack, &enc_i8_768, &enc_row_sc, &enc_eps, &M_real};
        launch(fns.at("enc_pack_rmsnorm_q_768"), (unsigned)max_el, (unsigned)B, 1, 96, 1, 1, stream, a_pack);

        int gm128 = (M_real + 127) / 128, gm64 = (M_real + 63) / 64, n_qblk = (max_el + 63) / 64;
        uint64_t cos_ptr = enc_p.cos, sin_ptr = enc_p.sin;
        int k768 = 768, k2304 = 2304, n768 = 768, n2304 = 2304, n1024 = 1024;
        float f_half = 0.5f, f_one = 1.0f, f_zero = 0.0f;
        uint64_t u_zero = 0;

        void* fn_ffn = fns.at("ffn_gu_g64_128x64_2s");
        void* fn_g64 = fns.at("gemm_s8_g64_64x128_res_f16");
        void* fn_g128 = fns.at("gemm_s8_g64_128x128_res_f16");
        bool use_dn128 = (M_real > 128);
        void* fn_dn_enc = use_dn128 ? fn_g128 : fn_g64;
        int gm_dn_enc = use_dn128 ? gm128 : gm64;
        void* fn_rms = fns.at("f16_rmsnorm_q_768");
        void* fn_qkv = fns.at("qkv_norm_rope_s8_g64_128x96_v2");
        void* fn_fa = fns.at("flash_attn_d96_varlen");
        void* fn_q7 = fns.at("quant_768");
        void* fn_pw1 = fns.at("pw1_glu_s8_g64_64x64");
        void* fn_dw9 = fns.at("dwconv9_silu_quant_768_varlen");

        for (int i = 0; i < 24; ++i) {
            const auto& L = enc_p.l[i];
            void* a1[] = {&enc_i8_768, (void*)&L.ff1_gu_wi, &enc_row_sc, (void*)&L.ff1_gu_sc, (void*)&L.ff1_gu_b, &enc_i8_2304, &enc_row_sc_2304, &M_real, &k768, &n2304};
            launch(fn_ffn, 36, (unsigned)gm128, 1, 256, 1, 1, stream, a1);
            void* a3[] = {&enc_i8_2304, (void*)&L.ff1_dn_wi, &enc_row_sc_2304, (void*)&L.ff1_dn_sc, (void*)&L.ff1_dn_b, &enc_px_pack, &f_half, &M_real, &k2304, &n768};
            launch(fn_dn_enc, 6, (unsigned)gm_dn_enc, 1, 256, 1, 1, stream, a3);
            void* a4[] = {&enc_px_pack, (void*)&L.norm_attn, &enc_i8_768, &enc_row_sc, &enc_eps, &M_real};
            launch(fn_rms, (unsigned)M_real, 1, 1, 96, 1, 1, stream, a4);

            void* a5[] = {&enc_i8_768, (void*)&L.qkv_wi, &enc_row_sc, (void*)&L.qkv_sc, (void*)&L.qn, (void*)&L.kn, &cos_ptr, &sin_ptr, &enc_tok_t, &enc_q, &enc_k, &enc_v, &enc_eps, &M_real, &k768};
            launch(fn_qkv, 24, (unsigned)gm128, 1, 256, 1, 1, stream, a5);
            void* a6[] = {&enc_q, &enc_k, &enc_v, &enc_cu, &enc_ao, &M_real};
            launch(fn_fa, (unsigned)n_qblk, (unsigned)B, 8, 128, 1, 1, stream, a6);
            void* a7[] = {&enc_ao, &enc_i8_768, &enc_row_sc, &M_real};
            launch(fn_q7, (unsigned)M_real, 1, 1, 96, 1, 1, stream, a7);
            void* a8[] = {&enc_i8_768, (void*)&L.out_wi, &enc_row_sc, (void*)&L.out_sc, (void*)&L.out_b, &enc_px_pack, &f_one, &M_real, &k768, &n768};
            launch(fn_g64, 6, (unsigned)gm64, 1, 256, 1, 1, stream, a8);
            void* a9[] = {&enc_px_pack, (void*)&L.norm_conv, &enc_i8_768, &enc_row_sc, &enc_eps, &M_real};
            launch(fn_rms, (unsigned)M_real, 1, 1, 96, 1, 1, stream, a9);

            void* a10[] = {&enc_i8_768, (void*)&L.pw1_wi, &enc_row_sc, (void*)&L.pw1_sc, (void*)&L.pw1_b, &enc_glu, &M_real, &k768, &n768};
            launch(fn_pw1, 12, (unsigned)gm64, 1, 256, 1, 1, stream, a10);
            void* a11[] = {&enc_glu, (void*)&L.dw_w, (void*)&L.dw_b, &enc_cu, &enc_i8_768, &enc_row_sc, &M_real};
            launch(fn_dw9, (unsigned)max_el, (unsigned)B, 1, 96, 1, 1, stream, a11);
            void* a12[] = {&enc_i8_768, (void*)&L.pw2_wi, &enc_row_sc, (void*)&L.pw2_sc, (void*)&L.pw2_b, &enc_px_pack, &f_one, &M_real, &k768, &n768};
            launch(fn_g64, 6, (unsigned)gm64, 1, 256, 1, 1, stream, a12);
            void* a13[] = {&enc_px_pack, (void*)&L.norm_ff2, &enc_i8_768, &enc_row_sc, &enc_eps, &M_real};
            launch(fn_rms, (unsigned)M_real, 1, 1, 96, 1, 1, stream, a13);

            void* a14[] = {&enc_i8_768, (void*)&L.ff2_gu_wi, &enc_row_sc, (void*)&L.ff2_gu_sc, (void*)&L.ff2_gu_b, &enc_i8_2304, &enc_row_sc_2304, &M_real, &k768, &n2304};
            launch(fn_ffn, 36, (unsigned)gm128, 1, 256, 1, 1, stream, a14);
            void* a15[] = {&enc_i8_2304, (void*)&L.ff2_dn_wi, &enc_row_sc_2304, (void*)&L.ff2_dn_sc, (void*)&L.ff2_dn_b, &enc_px_pack, &f_half, &M_real, &k2304, &n768};
            launch(fn_dn_enc, 6, (unsigned)gm_dn_enc, 1, 256, 1, 1, stream, a15);
            uint64_t nxt_nw = (i < 23) ? enc_p.l[i + 1].norm_ff1 : enc_p.final_norm;
            void* a16[] = {&enc_px_pack, &nxt_nw, &enc_i8_768, &enc_row_sc, &enc_eps, &M_real};
            launch(fn_rms, (unsigned)M_real, 1, 1, 96, 1, 1, stream, a16);
        }

        void* a_proj[] = {&enc_i8_768, (void*)&enc_p.proj_wi, &enc_row_sc, (void*)&enc_p.proj_sc, &u_zero, &enc_dst_ptr, &f_zero, &M_real, &k768, &n1024};
        launch(fn_g64, 8, (unsigned)gm64, 1, 256, 1, 1, stream, a_proj);
    }

    void emit_dec_step(const std::unordered_map<std::string, uint64_t>& dec_ptrs,
                       int B_orig, int cur_B, int M_real, int max_k,
                       const uint64_t sk[4], const uint64_t sv[4], const uint64_t sks[4], const uint64_t svs[4],
                       const uint64_t ck_p[4], const uint64_t cv[4], const uint64_t cks[4], const uint64_t cvs[4],
                       uint64_t starts_ptr, uint64_t el_ptr, uint64_t seq_out_ptr, bool emit_lm) {
        uint64_t emb_w = dec_ptrs.at("emb_w"), nw0 = dec_ptrs.at("l0_norm_self");
        void* a_emb[] = {&tok_d.ptr, &emb_w, &nw0, &active_d.ptr, &x_d.ptr, &buf_i8_1024.ptr, &row_sc.ptr, &dec_eps};
        launch(fns.at("embed_rmsnorm_q_1024"), (unsigned)cur_B, 1, 1, 128, 1, 1, stream, a_emb);

        void* fn_qkv = fns.at("dec_qkv_rope_kvwrite");
        void* fn_sa = fns.at("self_attn_gqa_q8");
        void* fn_q1024 = fns.at("quant_1024");
        void* fn_res = fns.at("i32_res_rmsnorm_q_1024");
        void* fn_cq = fns.at("dec_cq_norm_1024");
        void* fn_ca = fns.at("cross_attn_q8_dp4a");
        void* fn_sw = (cur_B > 64) ? fns.at("dec_ffn_gu_swiglu_q_128x64") : fns.at("dec_ffn_gu_swiglu_q_64x64");
        int sw_gy = (cur_B > 64) ? ((cur_B + 127) / 128) : ((cur_B + 63) / 64);
        bool use_dn64 = (cur_B >= 48);
        void* fn_dn = use_dn64 ? fns.at("gemm_s8_g64_64x64_res_f16") : fns.at("gemm_s8_g64_32x64_res_f16");
        int dn_gy = use_dn64 ? ((cur_B + 63) / 64) : ((cur_B + 31) / 32);
        int dn_bx = use_dn64 ? 256 : 128;
        void* fn_r1024 = fns.at("f16_rmsnorm_q_1024");

        int k1024 = 1024, k3072 = 3072, n1024 = 1024, n3072 = 3072, n16384 = 16384;
        uint64_t cos_ptr = dec_ptrs.at("dec_cos"), sin_ptr = dec_ptrs.at("dec_sin");
        for (int li = 0; li < 4; ++li) {
            std::string lp = "l" + std::to_string(li) + "_";
            mm_i8(buf_i8_1024.ptr, dec_ptrs.at(lp + "self_qkv_wi"), buf_i32.ptr, cur_B, 1024, 2048);
            uint64_t qkv_sc = dec_ptrs.at(lp + "self_qkv_sc"), sqn = dec_ptrs.at(lp + "sqn"), skn = dec_ptrs.at(lp + "skn");
            uint64_t skp = sk[li], sksp = sks[li], svp = sv[li], svsp = svs[li];
            void* a_dqkv[] = {&buf_i32.ptr, &row_sc.ptr, &qkv_sc, &sqn, &skn, &cos_ptr, &sin_ptr,
                              &d_pos.ptr, &active_d.ptr, &act_ids_d.ptr, &q_b.ptr,
                              &skp, &sksp, &svp, &svsp, &dec_eps, &max_k};
            launch(fn_qkv, (unsigned)cur_B, 8, 1, 128, 1, 1, stream, a_dqkv);
            void* a_sa[] = {&q_b.ptr, &skp, &sksp, &svp, &svsp, &d_pos.ptr, &active_d.ptr, &act_ids_d.ptr, &ao_b.ptr, &max_k};
            launch(fn_sa, (unsigned)cur_B, 4, 1, 128, 1, 1, stream, a_sa);
            void* a_q0[] = {&ao_b.ptr, &active_d.ptr, &buf_i8_1024.ptr, &row_sc.ptr};
            launch(fn_q1024, (unsigned)cur_B, 1, 1, 128, 1, 1, stream, a_q0);

            mm_i8(buf_i8_1024.ptr, dec_ptrs.at(lp + "self_out_wi"), buf_i32.ptr, cur_B, 1024, 1024);
            uint64_t so_sc = dec_ptrs.at(lp + "self_out_sc"), nc = dec_ptrs.at(lp + "norm_cross");
            void* a_r0[] = {&buf_i32.ptr, &row_sc.ptr, &so_sc, &nc, &active_d.ptr, &x_d.ptr, &buf_i8_1024.ptr, &row_sc.ptr, &dec_eps};
            launch(fn_res, (unsigned)cur_B, 1, 1, 128, 1, 1, stream, a_r0);

            mm_i8(buf_i8_1024.ptr, dec_ptrs.at(lp + "cross_q_wi"), buf_i32.ptr, cur_B, 1024, 1024);
            uint64_t cq_sc = dec_ptrs.at(lp + "cross_q_sc"), cqn = dec_ptrs.at(lp + "cqn");
            void* a_cq[] = {&buf_i32.ptr, &row_sc.ptr, &cq_sc, &cqn, &active_d.ptr, &q_b.ptr, &dec_eps};
            launch(fn_cq, (unsigned)cur_B, 8, 1, 128, 1, 1, stream, a_cq);
            uint64_t ckp = ck_p[li], cksp = cks[li], cvp = cv[li], cvsp = cvs[li];
            void* a_ca[] = {&q_b.ptr, &ckp, &cksp, &cvp, &cvsp, &starts_ptr, &el_ptr, &active_d.ptr, &act_ids_d.ptr, &ao_b.ptr, &M_real};
            launch(fn_ca, (unsigned)cur_B, 8, 1, 128, 1, 1, stream, a_ca);
            launch(fn_q1024, (unsigned)cur_B, 1, 1, 128, 1, 1, stream, a_q0);

            mm_i8(buf_i8_1024.ptr, dec_ptrs.at(lp + "cross_out_wi"), buf_i32.ptr, cur_B, 1024, 1024);
            uint64_t co_sc = dec_ptrs.at(lp + "cross_out_sc"), nf = dec_ptrs.at(lp + "norm_ff");
            void* a_r1[] = {&buf_i32.ptr, &row_sc.ptr, &co_sc, &nf, &active_d.ptr, &x_d.ptr, &buf_i8_1024.ptr, &row_sc.ptr, &dec_eps};
            launch(fn_res, (unsigned)cur_B, 1, 1, 128, 1, 1, stream, a_r1);

            uint64_t ffgu_wi = dec_ptrs.at(lp + "ff_gu_wi"), ffgu_sc = dec_ptrs.at(lp + "ff_gu_sc");
            void* a_sw[] = {&buf_i8_1024.ptr, &ffgu_wi, &row_sc.ptr, &ffgu_sc, &active_d.ptr, &buf_i8_3072.ptr, &row_sc_3072.ptr, &cur_B, &k1024, &n3072};
            launch(fn_sw, 48, (unsigned)sw_gy, 1, 256, 1, 1, stream, a_sw);

            uint64_t ffdn_wi = dec_ptrs.at(lp + "ff_dn_wi"), ffdn_sc = dec_ptrs.at(lp + "ff_dn_sc");
            uint64_t nxt_nw = (li < 3) ? dec_ptrs.at("l" + std::to_string(li + 1) + "_norm_self") : dec_ptrs.at("final_norm");
            void* a_dn[] = {&buf_i8_3072.ptr, &ffdn_wi, &row_sc_3072.ptr, &ffdn_sc, &x_d.ptr, &cur_B, &k3072, &n1024};
            launch(fn_dn, 16, (unsigned)dn_gy, 1, (unsigned)dn_bx, 1, 1, stream, a_dn);
            void* a_r2[] = {&x_d.ptr, &nxt_nw, &active_d.ptr, &buf_i8_1024.ptr, &row_sc.ptr, &dec_eps};
            launch(fn_r1024, (unsigned)cur_B, 1, 1, 128, 1, 1, stream, a_r2);
        }

        if (emit_lm) {
            uint64_t lm_wi = dec_ptrs.at("lm_wi"), lm_sc = dec_ptrs.at("lm_sc");
            void* a_lmt[] = {&buf_i8_1024.ptr, &lm_wi, &lm_sc, &active_d.ptr, &lm_part_v.ptr, &lm_part_i.ptr, &cur_B, &k1024, &n16384};
            launch(fns.at("dec_lm_tile_argmax_128x64"), 256, (unsigned)((cur_B + 127) / 128), 1, 256, 1, 1, stream, a_lmt);
            ck(g_cu.cudaMemsetAsync(reinterpret_cast<void*>(any_act.ptr), 0, 4, stream), "zero any_act");
            void* a_lmr[] = {&lm_part_v.ptr, &lm_part_i.ptr, &d_pos.ptr, &active_d.ptr, &act_ids_d.ptr,
                             &tok_d.ptr, &seq_out_ptr, &any_act.ptr, &B_orig, &eos_id};
            launch(fns.at("dec_lm_reduce_argmax256"), (unsigned)cur_B, 1, 1, 256, 1, 1, stream, a_lmr);
        }
        void* a_inc[] = {&d_pos.ptr};
        launch(fns.at("inc_pos_only"), 1, 1, 1, 1, 1, 1, stream, a_inc);
    }

    std::pair<void*, void*> capture_dec_graph(
        const std::unordered_map<std::string, uint64_t>& dec_ptrs,
        int B_orig, int cur_B, int M_real, int max_k,
        const uint64_t sk[4], const uint64_t sv[4], const uint64_t sks[4], const uint64_t svs[4],
        const uint64_t ck_p[4], const uint64_t cv[4], const uint64_t cks[4], const uint64_t cvs[4],
        uint64_t starts_ptr, uint64_t el_ptr, uint64_t seq_out_ptr, bool emit_lm) {
        ck(g_cu.cudaStreamBeginCapture(stream, 0), "begin cap");
        emit_dec_step(dec_ptrs, B_orig, cur_B, M_real, max_k, sk, sv, sks, svs, ck_p, cv, cks, cvs, starts_ptr, el_ptr, seq_out_ptr, emit_lm);
        void* g = nullptr;
        ck(g_cu.cudaStreamEndCapture(stream, &g), "end cap");
        void* ge = nullptr;
        ck(g_cu.cudaGraphInstantiateWithFlags(&ge, g, 0), "inst graph");
        return {g, ge};
    }

    template <typename CleanupFn>
    std::vector<std::vector<int32_t>> decode_batch(
        const std::vector<std::pair<uint64_t, int32_t>>& enc_items,
        const std::unordered_map<std::string, uint64_t>& dec_ptrs,
        CleanupFn&& on_synced_cleanup) {
        int B = (int)enc_items.size();
        if (B == 0) return {};
        int T_enc = 0, M_real = 0;
        for (const auto& it : enc_items) { T_enc = std::max(T_enc, (int)it.second); M_real += it.second; }
        int P = (int)prompt.size();

        int alloc_B = std::max(B, 24);
        src_ptrs_gpu.ensure((size_t)alloc_B * 8);
        enc_starts_d.ensure((size_t)alloc_B * 4);
        el_d.ensure((size_t)alloc_B * 4);
        keep_gpu.ensure((size_t)alloc_B * 4);
        tok_d.ensure((size_t)alloc_B * 4);
        x_d.ensure((size_t)alloc_B * 1024 * 2);
        buf_i8_1024.ensure((size_t)alloc_B * 1024);
        buf_i8_3072.ensure((size_t)alloc_B * 3072);
        row_sc.ensure((size_t)alloc_B * 4);
        row_sc_3072.ensure((size_t)alloc_B * 48 * 4);
        buf_i32.ensure((size_t)alloc_B * 2048 * 4);
        lm_part_v.ensure((size_t)alloc_B * 256 * 4);
        lm_part_i.ensure((size_t)alloc_B * 256 * 4);
        q_b.ensure((size_t)alloc_B * 8 * 128 * 2);
        ao_b.ensure((size_t)alloc_B * 8 * 128 * 2);
        active_d.ensure((size_t)alloc_B);
        act_ids_d.ensure((size_t)alloc_B * 4);
        seq_out.ensure((size_t)g_max_k1 * B * 4);
        pinned_seq.ensure((size_t)MAX_K2 * B * 4);
        if ((size_t)B > prompt_table_gpu.cap / ((size_t)P * 4)) {
            std::vector<int32_t> pr_h((size_t)P * B);
            for (int p = 0; p < P; ++p) std::fill_n(pr_h.data() + p * B, B, prompt[p]);
            prompt_table_gpu.ensure(pr_h.size() * 4);
            ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(prompt_table_gpu.ptr), pr_h.data(), pr_h.size() * 4, H2D, stream), "pr_e h2d");
        }

        DecLayoutOffsets dec_off = dec_offsets(B, M_real);
        work_pool.ensure(dec_off.need);
        uint64_t wp = work_pool.ptr;
        uint64_t enc_i8_p = wp + dec_off.enc_i8, enc_sc_p = wp + dec_off.enc_sc;
        uint64_t ck_ptrs[4], cv_ptrs[4], cks_ptrs[4], cvs_ptrs[4];
        uint64_t sk_ptrs[4], sv_ptrs[4], sks_ptrs[4], svs_ptrs[4];
        for (int i = 0; i < 4; ++i) {
            ck_ptrs[i] = wp + dec_off.ck[i]; cv_ptrs[i] = wp + dec_off.cv[i];
            cks_ptrs[i] = wp + dec_off.cks[i]; cvs_ptrs[i] = wp + dec_off.cvs[i];
            sk_ptrs[i] = wp + dec_off.sk[i]; sv_ptrs[i] = wp + dec_off.sv[i];
            sks_ptrs[i] = wp + dec_off.sks[i]; svs_ptrs[i] = wp + dec_off.svs[i];
        }

        uint8_t* pbase = reinterpret_cast<uint8_t*>(pinned_meta.host);
        auto* ptrs_h = reinterpret_cast<uint64_t*>(pbase + 0);
        auto* el_h = reinterpret_cast<int32_t*>(pbase + 4096);
        auto* cu_h = reinterpret_cast<int32_t*>(pbase + 8192);
        auto* ids_h = reinterpret_cast<int32_t*>(pbase + 12288);
        std::vector<int32_t> starts_all(B), els_all(B);
        int32_t cur_off = 0;
        for (int i = 0; i < B; ++i) {
            ptrs_h[i] = enc_items[i].first;
            el_h[i] = enc_items[i].second;
            cu_h[i] = cur_off;
            starts_all[i] = cur_off;
            els_all[i] = enc_items[i].second;
            cur_off += enc_items[i].second;
            ids_h[i] = i;
        }
        ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(src_ptrs_gpu.ptr), pbase + 0, B * 8, H2D, stream), "ptrs h2d");
        ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(el_d.ptr), pbase + 4096, B * 4, H2D, stream), "dec el h2d");
        ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(enc_starts_d.ptr), pbase + 8192, B * 4, H2D, stream), "starts h2d");
        ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(act_ids_d.ptr), pbase + 12288, B * 4, H2D, stream), "ids h2d");

        void* a_gpack[] = {&src_ptrs_gpu.ptr, &el_d.ptr, &enc_starts_d.ptr, &enc_i8_p, &enc_sc_p};
        launch(fns.at("gather_enc_pack_1024"), (unsigned)T_enc, (unsigned)B, 1, 128, 1, 1, stream, a_gpack);

        if (M_real > 0) {
            int gy_ckv = (M_real + 63) / 64, k1024 = 1024;
            void* fn_ckv = fns.at("gemm_s8_ckv_q8");
            for (int li = 0; li < 4; ++li) {
                std::string lp = "l" + std::to_string(li) + "_";
                uint64_t wi = dec_ptrs.at(lp + "cross_kv_wi"), sc = dec_ptrs.at(lp + "cross_kv_sc"), ckn = dec_ptrs.at(lp + "ckn");
                uint64_t ckp = ck_ptrs[li], cksp = cks_ptrs[li], cvp = cv_ptrs[li], cvsp = cvs_ptrs[li];
                void* a_ckv[] = {&enc_i8_p, &wi, &enc_sc_p, &sc, &ckn,
                                 &ckp, &cksp, &cvp, &cvsp, &dec_eps, &M_real, &k1024};
                launch(fn_ckv, 16, (unsigned)gy_ckv, 1, 128, 1, 1, stream, a_ckv);
            }
        }

        auto [gp, gep] = capture_dec_graph(dec_ptrs, B, B, M_real, g_max_k1, sk_ptrs, sv_ptrs, sks_ptrs, svs_ptrs,
                                           ck_ptrs, cv_ptrs, cks_ptrs, cvs_ptrs, enc_starts_d.ptr, el_d.ptr, seq_out.ptr, false);
        int cur_B = B;
        auto [gs, ges] = capture_dec_graph(dec_ptrs, B, cur_B, M_real, g_max_k1, sk_ptrs, sv_ptrs, sks_ptrs, svs_ptrs,
                                           ck_ptrs, cv_ptrs, cks_ptrs, cvs_ptrs, enc_starts_d.ptr, el_d.ptr, seq_out.ptr, true);

        ck(g_cu.cudaMemsetAsync(reinterpret_cast<void*>(active_d.ptr), 1, B, stream), "act set");
        ck(g_cu.cudaMemsetAsync(reinterpret_cast<void*>(d_pos.ptr), 0, 4, stream), "pos zero");
        size_t pr_stride_bytes = prompt_table_gpu.cap / (size_t)P;
        for (int step = 0; step < P - 1; ++step) {
            ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(tok_d.ptr),
                                    reinterpret_cast<const void*>(prompt_table_gpu.ptr + (size_t)step * pr_stride_bytes),
                                    B * 4, D2D, stream), "pr cp");
            ck(g_cu.cudaGraphLaunch(gep, stream), "gp launch");
        }
        ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(tok_d.ptr),
                                reinterpret_cast<const void*>(prompt_table_gpu.ptr + (size_t)(P - 1) * pr_stride_bytes),
                                B * 4, D2D, stream), "pr cp");
        ck(g_cu.cudaGraphLaunch(ges, stream), "gs p-1");

        bool cleaned = false;
        int step = P;
        while (step < g_max_k1 - 1) {
            int batch_s = std::min(8, (g_max_k1 - 1) - step);
            for (int k = 0; k < batch_s; ++k) ck(g_cu.cudaGraphLaunch(ges, stream), "gs launch");
            step += batch_s;
            ck(g_cu.cudaMemcpyAsync(pinned_any.host, reinterpret_cast<const void*>(any_act.ptr), 4, D2H, stream), "any d2h");
            ck(g_cu.cudaStreamSynchronize(stream), "any sync");
            if (!cleaned) { on_synced_cleanup(); cleaned = true; }
            int n_act = *reinterpret_cast<const int32_t*>(pinned_any.host);
            if (n_act == 0) break;
            if (cur_B > 24 && n_act <= (int)(cur_B * 0.80)) {
                void* a_cmp[] = {&active_d.ptr, &act_ids_d.ptr, &tok_d.ptr, &cur_B};
                launch(fns.at("compact_active_state"), 1, 1, 1, 1, 1, 1, stream, a_cmp);
                cur_B = n_act;
                ck(g_cu.cudaGraphExecDestroy(ges), "dest ges_c");
                ck(g_cu.cudaGraphDestroy(gs), "dest gs_c");
                auto next_g = capture_dec_graph(dec_ptrs, B, cur_B, M_real, g_max_k1, sk_ptrs, sv_ptrs, sks_ptrs, svs_ptrs,
                                                ck_ptrs, cv_ptrs, cks_ptrs, cvs_ptrs, enc_starts_d.ptr, el_d.ptr, seq_out.ptr, true);
                gs = next_g.first; ges = next_g.second;
            }
        }

        int end_step = step;
        int nrows = end_step + 1 - P;
        auto* seq_h = reinterpret_cast<int32_t*>(pinned_seq.host);
        ck(g_cu.cudaMemcpyAsync(seq_h, reinterpret_cast<const void*>(seq_out.ptr + (size_t)P * B * 4), (size_t)nrows * B * 4, D2H, stream), "seq d2h");
        ck(g_cu.cudaStreamSynchronize(stream), "seq sync");
        if (!cleaned) { on_synced_cleanup(); cleaned = true; }

        ck(g_cu.cudaGraphExecDestroy(gep), "dest gep");
        ck(g_cu.cudaGraphDestroy(gp), "dest gp");
        ck(g_cu.cudaGraphExecDestroy(ges), "dest ges");
        ck(g_cu.cudaGraphDestroy(gs), "dest gs");

        std::vector<std::vector<int32_t>> results(B);
        std::vector<int32_t> unfin_local;
        for (int j = 0; j < B; ++j) {
            bool hit_eos = false;
            std::vector<int32_t> row;
            row.reserve(nrows);
            for (int r = 0; r < nrows; ++r) {
                int32_t v = seq_h[r * B + j];
                if (v == eos_id) { hit_eos = true; break; }
                row.push_back(v);
            }
            if (hit_eos) results[j] = std::move(row);
            else unfin_local.push_back(j);
        }

        if (!unfin_local.empty()) {
            int nu = (int)unfin_local.size();
            GpuBuf sk2[4], sv2[4], sks2[4], svs2[4];
            uint64_t sk2_p[4], sv2_p[4], sks2_p[4], svs2_p[4];
            for (int i = 0; i < 4; ++i) {
                sk2[i].ensure((size_t)nu * 4 * MAX_K2 * 128); sk2_p[i] = sk2[i].ptr;
                sv2[i].ensure((size_t)nu * 4 * MAX_K2 * 128); sv2_p[i] = sv2[i].ptr;
                sks2[i].ensure((size_t)nu * 4 * MAX_K2 * 2); sks2_p[i] = sks2[i].ptr;
                svs2[i].ensure((size_t)nu * 4 * MAX_K2 * 2); svs2_p[i] = svs2[i].ptr;
            }
            GpuBuf starts2((size_t)nu * 4), el2((size_t)nu * 4), seq2((size_t)MAX_K2 * nu * 4);

            size_t w_bytes = (size_t)g_max_k1 * 128, spitch = (size_t)g_max_k1 * 128, dpitch = (size_t)MAX_K2 * 128;
            size_t sw_bytes = (size_t)g_max_k1 * 2, sspitch = (size_t)g_max_k1 * 2, sdpitch = (size_t)MAX_K2 * 2;
            for (int i = 0; i < 4; ++i) {
                for (int b_n = 0; b_n < nu; ++b_n) {
                    int b_o = unfin_local[b_n];
                    ck(g_cu.cudaMemcpy2DAsync(reinterpret_cast<void*>(sk2_p[i] + (size_t)b_n * 4 * dpitch), dpitch,
                                              reinterpret_cast<const void*>(sk_ptrs[i] + (size_t)b_o * 4 * spitch), spitch,
                                              w_bytes, 4, D2D, stream), "sk2d");
                    ck(g_cu.cudaMemcpy2DAsync(reinterpret_cast<void*>(sv2_p[i] + (size_t)b_n * 4 * dpitch), dpitch,
                                              reinterpret_cast<const void*>(sv_ptrs[i] + (size_t)b_o * 4 * spitch), spitch,
                                              w_bytes, 4, D2D, stream), "sv2d");
                    ck(g_cu.cudaMemcpy2DAsync(reinterpret_cast<void*>(sks2_p[i] + (size_t)b_n * 4 * sdpitch), sdpitch,
                                              reinterpret_cast<const void*>(sks_ptrs[i] + (size_t)b_o * 4 * sspitch), sspitch,
                                              sw_bytes, 4, D2D, stream), "sks2d");
                    ck(g_cu.cudaMemcpy2DAsync(reinterpret_cast<void*>(svs2_p[i] + (size_t)b_n * 4 * sdpitch), sdpitch,
                                              reinterpret_cast<const void*>(svs_ptrs[i] + (size_t)b_o * 4 * sspitch), sspitch,
                                              sw_bytes, 4, D2D, stream), "svs2d");
                }
            }

            std::vector<std::vector<int32_t>> prefix_t(nu);
            auto* st2_h = reinterpret_cast<int32_t*>(pbase + 0);
            auto* el2_h = reinterpret_cast<int32_t*>(pbase + 4096);
            auto* tok2_h = reinterpret_cast<int32_t*>(pbase + 8192);
            auto* ids2_h = reinterpret_cast<int32_t*>(pbase + 12288);
            for (int k = 0; k < nu; ++k) {
                int j = unfin_local[k];
                prefix_t[k].resize(nrows);
                for (int r = 0; r < nrows; ++r) prefix_t[k][r] = seq_h[r * B + j];
                st2_h[k] = starts_all[j];
                el2_h[k] = els_all[j];
                tok2_h[k] = seq_h[(nrows - 1) * B + j];
                ids2_h[k] = k;
            }
            ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(starts2.ptr), pbase + 0, nu * 4, H2D, stream), "st2 h2d");
            ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(el2.ptr), pbase + 4096, nu * 4, H2D, stream), "el2 h2d");
            ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(tok_d.ptr), pbase + 8192, nu * 4, H2D, stream), "tok2 h2d");
            ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(act_ids_d.ptr), pbase + 12288, nu * 4, H2D, stream), "ids2 h2d");
            ck(g_cu.cudaMemsetAsync(reinterpret_cast<void*>(active_d.ptr), 1, nu, stream), "act2 set");
            ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(d_pos.ptr),
                                    reinterpret_cast<const void*>(pos_table_gpu.ptr + (size_t)end_step * 4), 4, D2D, stream), "pos2 set");

            int cur_u = nu;
            auto [g2, ge2] = capture_dec_graph(dec_ptrs, nu, cur_u, M_real, MAX_K2, sk2_p, sv2_p, sks2_p, svs2_p,
                                               ck_ptrs, cv_ptrs, cks_ptrs, cvs_ptrs, starts2.ptr, el2.ptr, seq2.ptr, true);
            int s2 = end_step;
            while (s2 < MAX_K2 - 1) {
                int batch2 = std::min(8, (MAX_K2 - 1) - s2);
                for (int k = 0; k < batch2; ++k) ck(g_cu.cudaGraphLaunch(ge2, stream), "gs2 launch");
                s2 += batch2;
                ck(g_cu.cudaMemcpyAsync(pinned_any.host, reinterpret_cast<const void*>(any_act.ptr), 4, D2H, stream), "any2 d2h");
                ck(g_cu.cudaStreamSynchronize(stream), "any2 sync");
                int n_act2 = *reinterpret_cast<const int32_t*>(pinned_any.host);
                if (n_act2 == 0) break;
                if (cur_u > 24 && n_act2 <= (int)(cur_u * 0.80)) {
                    void* a_cmp2[] = {&active_d.ptr, &act_ids_d.ptr, &tok_d.ptr, &cur_u};
                    launch(fns.at("compact_active_state"), 1, 1, 1, 1, 1, 1, stream, a_cmp2);
                    cur_u = n_act2;
                    ck(g_cu.cudaGraphExecDestroy(ge2), "dest ge2_c");
                    ck(g_cu.cudaGraphDestroy(g2), "dest g2_c");
                    auto ng2 = capture_dec_graph(dec_ptrs, nu, cur_u, M_real, MAX_K2, sk2_p, sv2_p, sks2_p, svs2_p,
                                                 ck_ptrs, cv_ptrs, cks_ptrs, cvs_ptrs, starts2.ptr, el2.ptr, seq2.ptr, true);
                    g2 = ng2.first; ge2 = ng2.second;
                }
            }
            int end2 = s2;
            int nr2 = end2 - end_step;
            if (nr2 > 0) {
                auto* sv2_h = reinterpret_cast<int32_t*>(pinned_seq.host);
                ck(g_cu.cudaMemcpyAsync(sv2_h, reinterpret_cast<const void*>(seq2.ptr + (size_t)(end_step + 1) * nu * 4), (size_t)nr2 * nu * 4, D2H, stream), "seq2 d2h");
                ck(g_cu.cudaStreamSynchronize(stream), "seq2 sync");
                for (int k = 0; k < nu; ++k) {
                    int j_u = unfin_local[k];
                    results[j_u] = std::move(prefix_t[k]);
                    for (int r = 0; r < nr2; ++r) {
                        int32_t v = sv2_h[r * nu + k];
                        if (v == eos_id) break;
                        results[j_u].push_back(v);
                    }
                }
            } else {
                for (int k = 0; k < nu; ++k) results[unfin_local[k]] = std::move(prefix_t[k]);
            }
            ck(g_cu.cudaGraphExecDestroy(ge2), "dest ge2");
            ck(g_cu.cudaGraphDestroy(g2), "dest g2");
        }
        return results;
    }
};

template <typename OnStepFn>
static std::vector<float> gpu_silero_vad_probs(
    uint64_t pcm_gpu_ptr, int64_t n_samples, AsrRunner& runner,
    const std::unordered_map<std::string, uint64_t>& fe_ptrs, OnStepFn&& on_step) {
    int64_t n_frames = (n_samples + 511) / 512;
    if (n_frames <= 0) return {};

    void* st = runner.stream;
    constexpr int core = 2048, ov = 3072, macro_core = 131072, b_ch = 8192;

    int64_t max_valid = std::min<int64_t>(macro_core, n_frames);
    int64_t max_in = (n_frames > macro_core) ? std::max<int64_t>(max_valid, ov + std::min<int64_t>(macro_core, n_frames - macro_core)) : n_frames;
    int cur_bch = (int)std::min<int64_t>(b_ch, max_in);
    size_t xp_sz = al256((size_t)max_in * 512 * 4);
    size_t pr_sz = al256((size_t)max_valid * 4);
    size_t a_sz = al256((size_t)cur_bch * 4 * 400 * 2);
    size_t b_sz = al256((size_t)cur_bch * 4 * 128 * 2);
    runner.work_pool.ensure(xp_sz + pr_sz + a_sz + b_sz);
    uint64_t xp_g = runner.work_pool.ptr;
    uint64_t pr_g = xp_g + xp_sz;
    uint64_t ptr_a = pr_g + pr_sz;
    uint64_t ptr_b = ptr_a + a_sz;

    std::vector<float> probs((size_t)n_frames);

    uint64_t p_win = fe_ptrs.at("vad_stft_win");
    uint64_t p_e0w = fe_ptrs.at("vad_e0_wh"), p_e0b = fe_ptrs.at("vad_e0_b");
    uint64_t p_e1w = fe_ptrs.at("vad_e1_wh"), p_e1b = fe_ptrs.at("vad_e1_b");
    uint64_t p_e2w = fe_ptrs.at("vad_e2_w16"), p_e2b = fe_ptrs.at("vad_e2_b");
    uint64_t p_e3w = fe_ptrs.at("vad_e3_w16"), p_e3b = fe_ptrs.at("vad_e3_b");
    uint64_t p_lhw = fe_ptrs.at("vad_l_ih16"), p_lb = fe_ptrs.at("vad_l_b");
    uint64_t p_lhh = fe_ptrs.at("vad_l_hh"), p_hw = fe_ptrs.at("vad_h_w");
    void* fn_stft = runner.fns.at("vad_stft_mag_im2col0_seq_f16");
    void* fn_e0 = runner.fns.at("vad_enc0_f16_act_im2col1");
    void* fn_lstm = runner.fns.at("vad_lstm_head_w8_contig");

    for (int64_t s_core = 0; s_core < n_frames; s_core += macro_core) {
        int valid_core = (int)std::min<int64_t>(macro_core, n_frames - s_core);
        int skip_head = (int)std::min<int64_t>(ov, s_core);
        int64_t in_start = s_core - skip_head;
        int in_len = skip_head + valid_core;

        for (int loc0 = 0; loc0 < in_len; loc0 += b_ch) {
            int cn = std::min(b_ch, in_len - loc0);
            int f_start = (int)(in_start + loc0);
            void* a_stft[] = {&pcm_gpu_ptr, &p_win, &ptr_a, &f_start, &cn, &n_samples};
            launch(fn_stft, (unsigned)cn, 1, 1, 256, 1, 1, st, a_stft);
            runner.mm_f16_mma(ptr_a, p_e0w, 0, ptr_b, cn * 4, 400, 128, 0, 0, 0);
            void* a_e0[] = {&ptr_b, &p_e0b, &ptr_a};
            launch(fn_e0, (unsigned)cn, 1, 1, 128, 1, 1, st, a_e0);
            runner.mm_f16_mma(ptr_a, p_e1w, p_e1b, ptr_b, cn * 2, 384, 64, 1, 1, 0);
            runner.mm_f16_mma(ptr_b, p_e2w, p_e2b, ptr_a, cn, 128, 64, 1, 1, 0);
            runner.mm_f16_mma(ptr_a, p_e3w, p_e3b, ptr_b, cn, 64, 128, 1, 1, 0);
            uint64_t xp_dst = xp_g + (size_t)loc0 * 512 * 4;
            runner.mm_f16_mma(ptr_b, p_lhw, 0, xp_dst, cn, 128, 512, 0, 0, 1);
            if ((loc0 & 8191) == 0) on_step();
        }

        int nw = (valid_core + core - 1) / core;
        int nb = (nw + 7) / 8;
        int c_core = core, c_ov = ov;
        void* a_ls[] = {&xp_g, &p_lb, &p_lhh, &p_hw, &runner.vad_head_b, &pr_g, &valid_core, &c_core, &c_ov, &skip_head};
        launch(fn_lstm, (unsigned)nb, 1, 1, 256, 1, 1, st, a_ls);
        ck(g_cu.cudaMemcpyAsync(runner.pinned_meta.host, reinterpret_cast<const void*>(pr_g), (size_t)valid_core * 4, D2H, st), "vad d2h");
        ck(g_cu.cudaStreamSynchronize(st), "vad sync");
        std::memcpy(probs.data() + s_core, runner.pinned_meta.host, (size_t)valid_core * 4);
        on_step();
    }
    return probs;
}

// Segmentation rules follow Silero VAD's get_speech_timestamps (MIT). See THIRD_PARTY_NOTICES.md.
static std::vector<std::pair<int64_t, int64_t>> get_speech_timestamps(const std::vector<float>& probs, int64_t total_samples) {
    constexpr int window = 512;
    const int64_t min_speech_samples = SR * 250 / 1000;
    const int64_t speech_pad_samples = SR * 30 / 1000;
    const int64_t max_speech_samples = SR * 20000 / 1000 - window - 2 * speech_pad_samples;
    const int64_t min_silence_samples = SR * 200 / 1000;
    const int64_t min_silence_at_max = SR * 98 / 1000;

    int64_t n = (int64_t)probs.size();
    if (n == 0) return {};

    struct Run { int64_t a, b; uint8_t v; };
    std::vector<Run> runs;
    auto state_of = [](float p) -> uint8_t {
        double d = (double)p;
        return (uint8_t)((d >= 0.35 ? 1 : 0) + (d >= 0.5 ? 1 : 0));
    };
    uint8_t prev_v = state_of(probs[0]);
    int64_t r_start = 0;
    for (int64_t i = 1; i < n; ++i) {
        uint8_t v = state_of(probs[i]);
        if (v != prev_v) {
            runs.push_back({r_start, i, prev_v});
            r_start = i;
            prev_v = v;
        }
    }
    runs.push_back({r_start, n, prev_v});

    struct Seg { int64_t start, end; };
    std::vector<Seg> speeches;
    bool has_cur = false;
    int64_t cur_start = 0, cur_end = 0;
    bool triggered = false;
    int64_t temp_end = 0, prev_end = 0, next_start = 0;

    for (const auto& run : runs) {
        if (!triggered && run.v < 2) continue;
        int64_t i = run.a;
        while (i < run.b) {
            int64_t wi = (int64_t)window * i;
            if (!triggered) {
                if (run.v == 2) {
                    triggered = true;
                    cur_start = wi;
                    has_cur = true;
                    ++i;
                    continue;
                }
                break;
            }
            if (run.v == 2 && temp_end) {
                temp_end = 0;
                if (next_start < prev_end) next_start = wi;
            }
            if (wi - cur_start <= max_speech_samples && run.v > 0) {
                int64_t j = (cur_start + max_speech_samples) / window + 1;
                if (j >= run.b) break;
                if (j > i) { i = j; wi = (int64_t)window * i; }
            }
            if (wi - cur_start > max_speech_samples) {
                if (prev_end) {
                    cur_end = prev_end;
                    speeches.push_back({cur_start, cur_end});
                    has_cur = false;
                    if (next_start < prev_end) {
                        triggered = false;
                    } else {
                        cur_start = next_start;
                        has_cur = true;
                    }
                    prev_end = 0; next_start = 0; temp_end = 0;
                } else {
                    cur_end = wi;
                    speeches.push_back({cur_start, cur_end});
                    has_cur = false;
                    prev_end = 0; next_start = 0; temp_end = 0;
                    triggered = false;
                    ++i;
                    continue;
                }
            }
            if (run.v == 0 && triggered) {
                if (!temp_end) temp_end = wi;
                if (wi - temp_end > min_silence_at_max) prev_end = temp_end;
                if (wi - temp_end < min_silence_samples) { ++i; continue; }
                cur_end = temp_end;
                if (cur_end - cur_start > min_speech_samples) speeches.push_back({cur_start, cur_end});
                has_cur = false;
                prev_end = 0; next_start = 0; temp_end = 0;
                triggered = false;
            }
            ++i;
        }
    }
    if (has_cur && (total_samples - cur_start) > min_speech_samples) {
        speeches.push_back({cur_start, total_samples});
    }
    for (size_t i = 0; i < speeches.size(); ++i) {
        if (i == 0) speeches[i].start = std::max<int64_t>(0, speeches[i].start - speech_pad_samples);
        if (i + 1 != speeches.size()) {
            int64_t silence_dur = speeches[i + 1].start - speeches[i].end;
            if (silence_dur < 2 * speech_pad_samples) {
                speeches[i].end += silence_dur / 2;
                speeches[i + 1].start = std::max<int64_t>(0, speeches[i + 1].start - silence_dur / 2);
            } else {
                speeches[i].end = std::min(total_samples, speeches[i].end + speech_pad_samples);
                speeches[i + 1].start = std::max<int64_t>(0, speeches[i + 1].start - speech_pad_samples);
            }
        } else {
            speeches[i].end = std::min(total_samples, speeches[i].end + speech_pad_samples);
        }
    }
    std::vector<std::pair<int64_t, int64_t>> out;
    out.reserve(speeches.size());
    for (const auto& s : speeches) out.emplace_back(s.start, s.end);
    return out;
}

static std::vector<std::pair<int64_t, int64_t>> make_chunks(int64_t total, const std::vector<std::pair<int64_t, int64_t>>& segs) {
    int64_t max_len = (int64_t)(MAX_CHUNK_S * SR);
    std::vector<int64_t> cuts;
    cuts.reserve(segs.size());
    for (size_t i = 0; i + 1 < segs.size(); ++i) cuts.push_back((segs[i].second + segs[i + 1].first) / 2);
    cuts.push_back(total);

    std::vector<std::pair<int64_t, int64_t>> chunks;
    int64_t begin = 0, last_ok = 0;
    bool has_last_ok = false;
    for (int64_t c : cuts) {
        if (c - begin <= max_len) {
            last_ok = c; has_last_ok = true; continue;
        }
        int64_t end = (has_last_ok && last_ok > begin) ? last_ok : (begin + max_len);
        chunks.emplace_back(begin, end);
        begin = end;
        if (c - end <= max_len) { last_ok = c; has_last_ok = true; }
        else { has_last_ok = false; }
    }
    while (total - begin > max_len) {
        chunks.emplace_back(begin, begin + max_len);
        begin += max_len;
    }
    if (begin < total) chunks.emplace_back(begin, total);
    return chunks;
}

static std::unordered_map<std::string, uint64_t> build_ptrs(const LayoutData& layout, uint64_t base) {
    std::unordered_map<std::string, uint64_t> m;
    m.reserve(layout.offsets.size());
    for (const auto& kv : layout.offsets) {
        m.emplace(kv.first, base + kv.second);
    }
    return m;
}

static void write_outputs(const fs::path& out_path, const std::string& text,
                          double import_s, double load_wav_s, double vad_s,
                          double transcribe_s, size_t n_chunks, double audio_s, double total_s) {
    {
        std::ofstream f(out_path, std::ios::binary);
        f.write(text.data(), (std::streamsize)text.size());
        f.close();
        if (!f) throw std::runtime_error("Cannot write transcript. Check the destination directory.");
    }
    fs::path tpath = out_path;
    tpath += ".timings.json";
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "{\n \"import_s\": %.6f,\n \"load_and_wav_s\": %.6f,\n \"vad_s\": %.6f,\n"
        " \"transcribe_s\": %.6f,\n \"chunks\": %zu,\n \"audio_s\": %.3f,\n \"total_in_process_s\": %.6f\n}",
        import_s, load_wav_s, vad_s, transcribe_s, n_chunks, audio_s, total_s
    );
    std::ofstream ft(tpath, std::ios::binary);
    ft.write(buf, (std::streamsize)std::strlen(buf));
    ft.close();
    if (!ft) throw std::runtime_error("Cannot write timings file.");
}

static int run(const std::vector<std::wstring>& argv) {
    const int argc = (int)argv.size();
    using clk = std::chrono::steady_clock;
    auto T0 = clk::now();
    auto elapsed_s = [&](clk::time_point since) {
        return std::chrono::duration<double>(clk::now() - since).count();
    };

    try {
        bool prof = (std::getenv("ASR_PROFILE") != nullptr);
        // Support both <gguf> <wav> <out> and [nano] <gguf> <wav> <out>
        int off = (argc >= 5 && argv[1] == L"nano") ? 2 : 1;
        if (argc - off < 3) {
            fprintf(stderr, "Usage: asr_runner.exe [nano] <gguf_path> <input_wav> <output_txt>\n");
            return 2;
        }
        fs::path gguf_path = fs::absolute(fs::path(argv[off]));
        fs::path wav_path = fs::absolute(fs::path(argv[off + 1]));
        fs::path out_path = fs::absolute(fs::path(argv[off + 2]));
        if (!fs::is_regular_file(wav_path)) throw std::runtime_error("Input WAV not found.");
        if (!fs::is_regular_file(gguf_path)) throw std::runtime_error("Model not found. Run setup.cmd first.");
        if (!fs::is_directory(out_path.parent_path())) throw std::runtime_error("Output folder not found: " + utf8(out_path.parent_path()));

        std::wstring exe_w(MAX_PATH, L'\0');
        for (;;) {
            DWORD n = GetModuleFileNameW(nullptr, &exe_w[0], (DWORD)exe_w.size());
            if (n == 0) throw std::runtime_error("Cannot locate the program folder.");
            if (n < exe_w.size()) { exe_w.resize(n); break; }
            exe_w.resize(exe_w.size() * 2);
        }
        fs::path sol_dir = fs::path(exe_w).parent_path();
        fs::path engines_dir = sol_dir / "engines";
        const char* vad_env = std::getenv("ASR_VAD_GGUF");
        fs::path vad_gguf = vad_env ? fs::absolute(vad_env) : sol_dir / "models" / "silero-vad-v6.2-F32.gguf";

        if (!fs::is_regular_file(vad_gguf)) throw std::runtime_error("Silero model not found. Run setup.cmd first.");
        JVal meta = ensure_engines(sol_dir, engines_dir, gguf_path, vad_gguf);
        double p_ens = elapsed_s(T0);

        HANDLE wav_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        HANDLE enc_ev_os = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        HANDLE dec_ev_os = CreateEventW(nullptr, TRUE, FALSE, nullptr);

        RawBuf pcm_buf;
        LayoutData enc_layout, dec_layout;
        RawBuf enc_raw, dec_raw;
        std::string io_err;
        std::atomic<bool> io_failed{false};
        double io_wav_dt = 0, io_enc_dt = 0, io_dec_dt = 0;

        g_cu.init(sol_dir);
        std::thread t_io([&]() {
            try {
                auto ti0 = clk::now();
                pcm_buf = read_wav_int16(wav_path);
                io_wav_dt = elapsed_s(ti0);
                SetEvent(wav_ev);
                if (pcm_buf.empty()) return;

                auto ti1 = clk::now();
                enc_layout = parse_layout_fast(engines_dir / "enc_layout.json");
                enc_raw = read_binary_exact(engines_dir / "enc_weights.bin", enc_layout.total_bytes);
                io_enc_dt = elapsed_s(ti1);
                SetEvent(enc_ev_os);

                auto ti2 = clk::now();
                dec_layout = parse_layout_fast(engines_dir / "dec_layout.json");
                dec_raw = read_binary_exact(engines_dir / "dec_weights.bin", dec_layout.total_bytes);
                io_dec_dt = elapsed_s(ti2);
                SetEvent(dec_ev_os);
            } catch (const std::exception& e) {
                io_err = e.what();
                io_failed.store(true);
                SetEvent(wav_ev);
                SetEvent(enc_ev_os);
                SetEvent(dec_ev_os);
            }
        });


        struct JoinWorker { std::thread& worker; ~JoinWorker() { if (worker.joinable()) worker.join(); } } guard{t_io};
        double p_dll = elapsed_s(T0);
        ck(g_cu.cudaSetDevice(0), "cudaSetDevice");
        ck(g_cu.cudaFree(nullptr), "cudaFree(0)");
        double p_cufree = elapsed_s(T0);
        void* stream = nullptr, *copy_stream = nullptr;
        ck(g_cu.cudaStreamCreate(&stream), "cudaStreamCreate");
        ck(g_cu.cudaStreamCreateWithFlags(&copy_stream, 1), "cudaStreamCreateWithFlags");
        void* mod = load_kernel_module(engines_dir);
        double p_mod_cb = elapsed_s(T0);

        LayoutData fe_layout = parse_layout_fast(engines_dir / "fe_layout.json");
        size_t fe_tot = fe_layout.total_bytes;
        RawBuf fe_raw = read_binary_exact(engines_dir / "fe_weights.bin", fe_tot);
        GpuBuf fe_w_gpu(fe_tot);
        ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(fe_w_gpu.ptr), fe_raw.data(), fe_tot, H2D, copy_stream), "fe h2d");
        void* ev_fe = nullptr;
        ck(g_cu.cudaEventCreateWithFlags(&ev_fe, 2), "ev_fe");
        ck(g_cu.cudaEventRecord(ev_fe, copy_stream), "rec_fe");
        auto fe_ptrs = build_ptrs(fe_layout, fe_w_gpu.ptr);

        double import_s = elapsed_s(T0);
        auto s_load = clk::now();

        WaitForSingleObject(wav_ev, INFINITE);
        if (io_failed.load()) { t_io.join(); throw std::runtime_error(io_err); }

        ck(g_cu.cudaStreamWaitEvent(stream, ev_fe, 0), "wait_fe");
        ck(g_cu.cudaEventSynchronize(ev_fe), "sync_fe");
        g_cu.cudaEventDestroy(ev_fe);
        fe_raw.free();

        AsrRunner runner(meta, mod, stream);
        double load_wav_s = elapsed_s(s_load);

        int64_t n_samples = (int64_t)(pcm_buf.size() / 2);
        const int16_t* pcm_i16 = reinterpret_cast<const int16_t*>(pcm_buf.data());
        if (n_samples == 0) {
            t_io.join();
            write_outputs(out_path, "", import_s, load_wav_s, 0.0, 0.0, 0, 0.0, elapsed_s(T0));
            return 0;
        }

        auto s_vad = clk::now();
        GpuBuf pcm_gpu;
        bool resident_gpu = (n_samples <= 180000000);
        if (resident_gpu) {
            pcm_gpu.ensure((size_t)n_samples * 2);
            ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(pcm_gpu.ptr), pcm_i16, (size_t)n_samples * 2, H2D, stream), "pcm h2d");
        }
        if (n_samples > 960000) runner.work_pool.ensure(560ULL * 1024 * 1024);

        GpuBuf enc_w_gpu, dec_w_gpu;
        EncPtrs enc_p{};
        std::unordered_map<std::string, uint64_t> dec_ptrs;
        void* enc_ev = nullptr, *dec_ev = nullptr;
        bool enc_started = false, dec_started = false, dec_waited = false;

        auto maybe_start_enc_h2d = [&]() {
            if (!enc_started && WaitForSingleObject(enc_ev_os, 0) == WAIT_OBJECT_0 && !io_failed.load()) {
                size_t etot = enc_layout.total_bytes;
                enc_w_gpu.ensure(etot);
                ck(g_cu.cudaEventCreateWithFlags(&enc_ev, 2), "ev_enc");
                ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(enc_w_gpu.ptr), enc_raw.data(), etot, H2D, copy_stream), "ew h2d");
                ck(g_cu.cudaEventRecord(enc_ev, copy_stream), "rec_enc");
                enc_p = EncPtrs::from_map(build_ptrs(enc_layout, enc_w_gpu.ptr));
                enc_started = true;
            }
        };
        auto maybe_start_dec_h2d = [&]() {
            if (!dec_started && WaitForSingleObject(dec_ev_os, 0) == WAIT_OBJECT_0 && !io_failed.load()) {
                size_t dtot = dec_layout.total_bytes;
                dec_w_gpu.ensure(dtot);
                ck(g_cu.cudaEventCreateWithFlags(&dec_ev, 2), "ev_dec");
                ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(dec_w_gpu.ptr), dec_raw.data(), dtot, H2D, copy_stream), "dw h2d");
                ck(g_cu.cudaEventRecord(dec_ev, copy_stream), "rec_dec");
                dec_ptrs = build_ptrs(dec_layout, dec_w_gpu.ptr);
                dec_started = true;
            }
        };

        std::vector<float> probs;
        if (resident_gpu) {
            probs = gpu_silero_vad_probs(pcm_gpu.ptr, n_samples, runner, fe_ptrs, [&]() {
                if (n_samples > 960000) maybe_start_enc_h2d();
            });
        } else {
            int64_t total_frames = (n_samples + 511) / 512;
            probs.resize((size_t)total_frames);
            constexpr int64_t step_f = 128 * 1024, ov_f = 3072;
            for (int64_t f0 = 0; f0 < total_frames; f0 += step_f) {
                int64_t f1 = std::min(total_frames, f0 + step_f);
                int64_t warm = std::min(f0, ov_f);
                int64_t s0 = (f0 - warm) * 512, s1 = std::min<int64_t>(n_samples, f1 * 512);
                int64_t sub_n = s1 - s0;
                pcm_gpu.ensure((size_t)sub_n * 2);
                ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(pcm_gpu.ptr), pcm_i16 + s0, (size_t)sub_n * 2, H2D, stream), "vad stream h2d");
                auto p_sub = gpu_silero_vad_probs(pcm_gpu.ptr, sub_n, runner, fe_ptrs, [&]() {
                    if (n_samples > 960000) maybe_start_enc_h2d();
                });
                std::memcpy(probs.data() + f0, p_sub.data() + warm, (size_t)(f1 - f0) * 4);
            }
        }

        auto segs = get_speech_timestamps(probs, n_samples);
        auto chunks = make_chunks(n_samples, segs);
        double vad_s = elapsed_s(s_vad);

        if (resident_gpu) {
            pcm_buf.free();
            pcm_i16 = nullptr;
        }

        auto s_tr = clk::now();
        std::vector<int> order(chunks.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return (chunks[a].second - chunks[a].first) < (chunks[b].second - chunks[b].first);
        });
        std::vector<std::string> texts(chunks.size());

        double enc_wait_s = 0, enc_h2d_wait_s = 0, enc_gpu_s = 0, dec_wait_s = 0, dec_gpu_s = 0;
        if (!chunks.empty()) {
            int max_t_mel = 9, max_t_enc = 2, max_b_enc = 1, max_m_pad = 0, max_m_real = 0, max_b_pre = 1;
            int max_b_dec = 1, max_m_dec_real = 1;
            size_t max_tot_mega = 0;
            for (size_t m_start = 0; m_start < order.size(); m_start += MEGA_BATCH) {
                size_t m_end = std::min(order.size(), m_start + MEGA_BATCH);
                size_t m_cnt = m_end - m_start;
                size_t tot_e = 0;
                std::vector<int> el_m;
                el_m.reserve(m_cnt);
                for (size_t e0 = 0; e0 < m_cnt; e0 += B_ENC) {
                    size_t e1 = std::min(m_cnt, e0 + B_ENC);
                    int b_cnt = (int)(e1 - e0), max_n = 0, m_real = 0;
                    for (size_t k = e0; k < e1; ++k) {
                        int ln = (int)(chunks[order[m_start + k]].second - chunks[order[m_start + k]].first);
                        max_n = std::max(max_n, ln);
                        int flv = ln / 160 + 1;
                        int elv = (((flv + 1) / 2 + 1) / 2 + 1) / 2;
                        m_real += elv;
                        el_m.push_back(elv);
                    }
                    int tm = std::max(max_n / 160 + 1, 9);
                    int te = (((tm + 1) / 2 + 1) / 2 + 1) / 2;
                    max_t_mel = std::max(max_t_mel, tm);
                    max_t_enc = std::max(max_t_enc, te);
                    max_b_enc = std::max(max_b_enc, b_cnt);
                    max_m_pad = std::max(max_m_pad, b_cnt * te);
                    max_m_real = std::max(max_m_real, m_real);
                    max_b_pre = std::max(max_b_pre, std::min(b_cnt, B_PRE));
                    tot_e += (size_t)m_real * 1024;
                }
                max_tot_mega = std::max(max_tot_mega, tot_e);
                for (size_t d0 = 0; d0 < m_cnt; d0 += B_DEC) {
                    size_t d1 = std::min(m_cnt, d0 + B_DEC);
                    int sm = 0;
                    for (size_t k = d0; k < d1; ++k) sm += el_m[k];
                    max_b_dec = std::max(max_b_dec, (int)(d1 - d0));
                    max_m_dec_real = std::max(max_m_dec_real, sm);
                }
            }
            runner.preallocate(max_b_pre, max_t_mel, max_t_enc, max_b_enc, max_m_pad, max_m_real,
                               max_b_dec, max_m_dec_real, max_tot_mega);

            auto tw0 = clk::now();
            WaitForSingleObject(enc_ev_os, INFINITE);
            enc_wait_s = elapsed_s(tw0);
            if (io_failed.load()) { t_io.join(); throw std::runtime_error(io_err); }
            maybe_start_enc_h2d();
            auto tw1 = clk::now();
            ck(g_cu.cudaStreamWaitEvent(stream, enc_ev, 0), "wait_enc");
            enc_h2d_wait_s = elapsed_s(tw1);
            maybe_start_dec_h2d();

            for (size_t m_start = 0; m_start < order.size(); m_start += MEGA_BATCH) {
                auto te0 = clk::now();
                size_t m_end = std::min(order.size(), m_start + MEGA_BATCH);
                size_t m_cnt = m_end - m_start;
                std::vector<size_t> mega_offsets;
                size_t tot_enc_elems = 0;
                for (size_t e0 = 0; e0 < m_cnt; e0 += B_ENC) {
                    size_t e1 = std::min(m_cnt, e0 + B_ENC);
                    size_t m_real = 0;
                    for (size_t k = e0; k < e1; ++k) {
                        int64_t ln = chunks[order[m_start + k]].second - chunks[order[m_start + k]].first;
                        m_real += (size_t)((((ln / 160 + 2) / 2 + 1) / 2 + 1) / 2);
                    }
                    mega_offsets.push_back(tot_enc_elems);
                    tot_enc_elems += m_real * 1024;
                }
                runner.enc_mega.ensure(tot_enc_elems * 2);

                std::vector<std::pair<uint64_t, int32_t>> enc_items;
                enc_items.reserve(m_cnt);
                std::vector<int32_t> cu_np, el;
                std::vector<int16_t> pcm_host_b;
                for (size_t bi = 0, e0 = 0; e0 < m_cnt; ++bi, e0 += B_ENC) {
                    maybe_start_dec_h2d();
                    size_t e1 = std::min(m_cnt, e0 + B_ENC);
                    uint64_t dst_ptr = runner.enc_mega.ptr + mega_offsets[bi] * 2;
                    std::vector<std::pair<int64_t, int64_t>> b_spans;
                    b_spans.reserve(e1 - e0);
                    if (resident_gpu) {
                        for (size_t k = e0; k < e1; ++k) b_spans.push_back(chunks[order[m_start + k]]);
                    } else {
                        size_t tot_s = 0;
                        for (size_t k = e0; k < e1; ++k) {
                            auto sp = chunks[order[m_start + k]];
                            tot_s += (size_t)(sp.second - sp.first);
                        }
                        pcm_host_b.resize(tot_s);
                        size_t off_s = 0;
                        for (size_t k = e0; k < e1; ++k) {
                            auto sp = chunks[order[m_start + k]];
                            size_t ln = (size_t)(sp.second - sp.first);
                            std::memcpy(pcm_host_b.data() + off_s, pcm_i16 + sp.first, ln * 2);
                            b_spans.emplace_back((int64_t)off_s, (int64_t)(off_s + ln));
                            off_s += ln;
                        }
                        pcm_gpu.ensure(tot_s * 2);
                        ck(g_cu.cudaMemcpyAsync(reinterpret_cast<void*>(pcm_gpu.ptr), pcm_host_b.data(), tot_s * 2, H2D, stream), "enc stream h2d");
                        ck(g_cu.cudaStreamSynchronize(stream), "enc stream h2d sync");
                    }
                    runner.encode_batch(pcm_gpu.ptr, b_spans, fe_ptrs, enc_p, dst_ptr, (int)bi, cu_np, el);
                    for (size_t k = 0; k < b_spans.size(); ++k) {
                        enc_items.emplace_back(dst_ptr + (size_t)cu_np[k] * 1024 * 2, el[k]);
                    }
                }

                if (!dec_waited) {
                    auto tdw0 = clk::now();
                    WaitForSingleObject(dec_ev_os, INFINITE);
                    if (io_failed.load()) { t_io.join(); throw std::runtime_error(io_err); }
                    maybe_start_dec_h2d();
                    ck(g_cu.cudaStreamWaitEvent(stream, dec_ev, 0), "wait_dec");
                    ck(g_cu.cudaEventSynchronize(dec_ev), "sync_dec");
                    dec_wait_s += elapsed_s(tdw0);
                    g_cu.cudaEventDestroy(dec_ev); dec_ev = nullptr;
                    dec_raw.free();
                    dec_waited = true;
                    if (enc_ev) {
                        ck(g_cu.cudaEventSynchronize(enc_ev), "sync_enc");
                        g_cu.cudaEventDestroy(enc_ev); enc_ev = nullptr;
                        enc_raw.free();
                    }
                }
                enc_gpu_s += elapsed_s(te0);
                auto td0 = clk::now();

                bool is_last_macro = (m_start + MEGA_BATCH >= order.size());
                auto free_enc_after_sync = [&]() {
                    enc_w_gpu.free();
                    fe_w_gpu.free();
                    pcm_gpu.free();
                    runner.px_gpu.free();
                };
                for (size_t d0 = 0; d0 < m_cnt; d0 += B_DEC) {
                    size_t d1 = std::min(m_cnt, d0 + B_DEC);
                    std::vector<std::pair<uint64_t, int32_t>> sub_items(enc_items.begin() + d0, enc_items.begin() + d1);
                    bool do_free = (is_last_macro && d0 + B_DEC >= m_cnt);
                    auto tok_seqs = runner.decode_batch(sub_items, dec_ptrs, [&]() {
                        if (do_free) free_enc_after_sync();
                    });
                    for (size_t k = 0; k < tok_seqs.size(); ++k) {
                        texts[order[m_start + d0 + k]] = runner.decode_tokens_str(tok_seqs[k]);
                    }
                }
                dec_gpu_s += elapsed_s(td0);
            }
        } else {
            if (enc_ev) { g_cu.cudaEventSynchronize(enc_ev); g_cu.cudaEventDestroy(enc_ev); }
        }

        t_io.join();
        CloseHandle(wav_ev); CloseHandle(enc_ev_os); CloseHandle(dec_ev_os);

        double transcribe_s = elapsed_s(s_tr);
        std::string final_text;
        for (const auto& s : texts) {
            if (!s.empty()) {
                if (!final_text.empty()) final_text.push_back(' ');
                final_text += s;
            }
        }
        write_outputs(out_path, final_text, import_s, load_wav_s, vad_s, transcribe_s,
                      chunks.size(), (double)n_samples / SR, elapsed_s(T0));
        if (prof) {
            fprintf(stderr, "PROF: ens=%.3fms dll=%.3fms cufree=%.3fms mod_cb=%.3fms import=%.3fms | io_wav=%.3fms io_enc=%.3fms io_dec=%.3fms | enc_wait=%.3fms enc_h2d_w=%.3fms enc_s=%.3fms dec_wait=%.3fms dec_s=%.3fms\n",
                    p_ens*1e3, (p_dll-p_ens)*1e3, (p_cufree-p_dll)*1e3, (p_mod_cb-p_cufree)*1e3, import_s*1e3,
                    io_wav_dt*1e3, io_enc_dt*1e3, io_dec_dt*1e3,
                    enc_wait_s*1e3, enc_h2d_wait_s*1e3, enc_gpu_s*1e3, dec_wait_s*1e3, dec_gpu_s*1e3);
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}

int main() {
    // The narrow argv loses characters outside the system code page, so read the UTF-16 command line.
    int argc = 0;
    LPWSTR* wide = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!wide) {
        fprintf(stderr, "ERROR: Cannot read the command line.\n");
        return 1;
    }
    std::vector<std::wstring> argv(wide, wide + argc);
    LocalFree(wide);
    return run(argv);
}
