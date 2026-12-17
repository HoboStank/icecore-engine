// --load-mode none when the RAM seems too small: the model is loaded again with mmap, from a path and from a FILE *
// (also one where the model does not start at 0), and the same model comes out.
//   test-load-ram-check MODEL.gguf     a small one is enough, test-llama-archs -a llama -o DIR makes one
// LLAMA_LOAD_RAM_FREE_MIB pretends that little RAM is free, so nothing is ever filled up.

#include "ggml-backend.h"
#include "llama.h"
#include "llama-cpp.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static std::string g_log;

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value); // an empty value removes it
#else
    if (*value) { setenv(name, value, 1); } else { unsetenv(name); }
#endif
}

static int n_failed = 0;

static void check(const char * what, bool ok) {
    printf("%-64s %s\n", what, ok ? "OK" : "FAIL");
    if (!ok) {
        n_failed++;
        printf("--- log\n%s---\n", g_log.c_str());
    }
}

static llama_model_ptr load(const std::string & path, FILE * file) {
    g_log.clear();
    llama_model_params params = llama_model_default_params();
    params.load_mode    = LLAMA_LOAD_MODE_NONE;
    params.n_gpu_layers = 0;
    params.progress_callback = [](float, void *) { return true; };
    return llama_model_ptr(file ? llama_model_load_from_file_ptr(file, params) : llama_model_load_from_file(path.c_str(), params));
}

static bool logged(const char * text) {
    return g_log.find(text) != std::string::npos;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return EXIT_FAILURE;
    }
    const std::string path = argv[1];

    ggml_backend_load_all();
    llama_backend_init();
    llama_log_set([](ggml_log_level, const char * text, void *) { g_log += text; }, nullptr);

    // the same model behind 8192 other bytes, so that it stays aligned for mmap
    const size_t prefix = 8192;
    const auto embedded = std::filesystem::temp_directory_path() / "test-load-ram-check.bin";
    {
        std::ifstream in(path, std::ios::binary);
        std::ofstream out(embedded, std::ios::binary);
        out << std::string(prefix, '\xAB') << in.rdbuf();
        if (!in || !out) {
            fprintf(stderr, "can not copy '%s'\n", path.c_str());
            return EXIT_FAILURE;
        }
    }

    const char * again = "loaded again with mmap";
    uint64_t n_params = 0;

    set_env("LLAMA_LOAD_RAM_CHECK", "");
    for (const char * free : { "1000000", "1" }) {
        const bool small = std::string(free) == "1";
        set_env("LLAMA_LOAD_RAM_FREE_MIB", free);
        for (int kind = 0; kind < 3; kind++) {
            FILE * file = kind == 0 ? nullptr : fopen(kind == 1 ? path.c_str() : embedded.string().c_str(), "rb");
            if (kind == 2) {
                fseek(file, (long) prefix, SEEK_SET);
            }
            {
                llama_model_ptr model = load(path, file);
                const std::string what = std::string(small ? "too little RAM, " : "enough RAM, ") +
                    (kind == 0 ? "path" : kind == 1 ? "FILE *" : "FILE * with the model at 8192");
                check((what + ": loads").c_str(), model != nullptr);
                check((what + (small ? ": with mmap, and says so" : ": no word about mmap")).c_str(), logged(again) == small);
                if (model) {
                    n_params = n_params ? n_params : llama_model_n_params(model.get());
                    check((what + ": the same model").c_str(), llama_model_n_params(model.get()) == n_params);
                }
            }
            if (file) {
                fclose(file);
            }
        }
    }

    set_env("LLAMA_LOAD_RAM_CHECK", "0");
    check("LLAMA_LOAD_RAM_CHECK=0: loads", load(path, nullptr) != nullptr);
    check("LLAMA_LOAD_RAM_CHECK=0: not checked", !logged(again) && !logged("the tensors kept in RAM need"));

    // the part that can be taken from other programs counts: 1024 MiB is reserved, so 1 + 1 is too little, 1 + 4000 is not
    set_env("LLAMA_LOAD_RAM_CHECK", "");
    set_env("LLAMA_LOAD_RAM_FREE_MIB", "1+1");
    check("1 MiB free and 1 from other programs: loads with mmap", load(path, nullptr) != nullptr && logged(again));
    set_env("LLAMA_LOAD_RAM_FREE_MIB", "1+4000");
    check("1 MiB free and 4000 from other programs: loads as asked", load(path, nullptr) != nullptr && !logged(again));

    std::filesystem::remove(embedded);
    llama_log_set(nullptr, nullptr);
    llama_backend_free();
    printf("%d failed\n", n_failed);
    return n_failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
