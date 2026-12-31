#include <cstdio>
#include <string>

#include "cpuinfer/gguf.hpp"

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <tensor name>\n", argv[0]);
        return 1;
    }

    const cpuinfer::GgufFile file = cpuinfer::GgufFile::Open(argv[1]);

    const std::string arch = file.GetString("general.architecture");

    std::printf("architecture: %s\n", arch.c_str());

    std::printf(
        "layers:    %llu\n",
        static_cast<unsigned long long>(file.GetUnsigned(arch + ".block_count"))
    );

    std::printf(
        "width:     %llu\n",
        static_cast<unsigned long long>(file.GetUnsigned(arch + ".embedding_length"))
    );

    const cpuinfer::GgufTensorInfo tensor = file.RequireTensor(argv[2]);

    std::printf("\n%s\n", argv[2]);

    std::printf("  type:        %s\n", cpuinfer::GgmlTypeName(tensor.type));

    std::printf("  dimensions:  %lld x %lld x %lld x %lld\n",
                static_cast<long long>(tensor.dimensions[0]),
                static_cast<long long>(tensor.dimensions[1]),
                static_cast<long long>(tensor.dimensions[2]),
                static_cast<long long>(tensor.dimensions[3]));

    std::printf("  bytes:      %zu\n",tensor.nbytes);

    if (tensor.type == cpuinfer::GgmlType::F32) {
        const float *values = static_cast<const float *>(tensor.data);

        std::printf("  first four:  %f, %f, %f, %f\n", values[0], values[1], values[2], values[3]);
    };

    return 0;
}