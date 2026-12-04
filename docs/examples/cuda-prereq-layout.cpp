#include <array>
#include <cstddef>
#include <iostream>

void transpose(const float* input, float* output, std::size_t rows,
               std::size_t cols, std::size_t input_stride) {
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            output[col * rows + row] = input[row * input_stride + col];
        }
    }
}

int main() {
    constexpr std::size_t rows = 2;
    constexpr std::size_t cols = 3;
    constexpr std::size_t stride = 5;
    const std::array<float, rows * stride> input{1, 2, 3, -1, -1,
                                                 4, 5, 6, -1, -1};
    std::array<float, rows * cols> output{};
    const std::array<float, rows * cols> expected{1, 4, 2, 5, 3, 6};
    const std::size_t offset = 1 * stride + 2;
    const std::size_t payload_bytes = rows * cols * sizeof(float);
    const std::size_t buffer_bytes = input.size() * sizeof(float);

    transpose(input.data(), output.data(), rows, cols, stride);
    if (offset != 7 || input[offset] != 6.0f || output != expected ||
        buffer_bytes - payload_bytes != 4 * sizeof(float)) {
        std::cerr << "layout check failed\n";
        return 1;
    }
    std::cout << "layout check passed\n";
}
