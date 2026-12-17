#include <optional>
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

void launch(cudaStream_t, const void*, const void*, const void*, const void*,
            const int*, const int*, void*, void*, int, int, int, int, int, int, bool, bool, int);

at::Tensor project(at::Tensor x, at::Tensor high, at::Tensor low, at::Tensor scales,
                   at::Tensor rows, at::Tensor counts, int low_m, int warps, int width, bool tail, bool gated,
                   std::optional<at::Tensor> out) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && scales.dim() == 2);
    const c10::cuda::CUDAGuard guard(x.device());
    for (auto &t : {x, high, low, scales, rows, counts})
        TORCH_CHECK(t.is_contiguous() && t.device() == x.device());
    int m = x.size(0), k = x.size(1), n = scales.size(1);
    if (gated) {
        TORCH_CHECK(!tail && k % 2 == 0);
        k /= 2;
    }
    TORCH_CHECK(m >= 1 && m <= 128 && k > 0 && k <= 8192 && k%128 == 0 &&
                n > 0 && n <= 16384 && n%1024 == 0);
    if (tail) {
        TORCH_CHECK(m == 64 && low_m == 1 && (warps == 4 || warps == 8) &&
                    (width == 1 || width == 2 || (width == 4 && warps == 4)));
    } else {
        TORCH_CHECK((low_m == 2 && width == 4 && warps == 4) ||
                    (low_m == 1 && ((width == 1 && (warps == 2 || warps == 4 || warps == 8)) ||
                                    (width == 2 && (warps == 2 || warps == 4)) ||
                                    (width == 4 && (warps == 2 || warps == 4)))) ||
                    (low_m == 2 && width == 1 && (warps == 4 || warps == 8)));
    }
    if (width == 4)
        TORCH_CHECK(reinterpret_cast<uintptr_t>(scales.data_ptr()) % 16 == 0);
    int padded = ((m+15)/16 + low_m)*16;
    int extras = -1;
    if (high.scalar_type() == at::kInt) {
        TORCH_CHECK(!tail && !gated && width == 4 && high.dim() == 1 &&
                    ((low_m == 1 && warps == 2) || (low_m == 2 && warps == 4)),
                    "Unsupported compact BF16 configuration");
        // One header word, three fixed planes, and at most one optional plane per tile.
        int tiles = k * n / 1024;
        int64_t words = high.numel() - 385 * tiles;
        TORCH_CHECK(words >= 0 && words <= 128 * tiles && words % 128 == 0,
                    "Invalid compact BF16 buffer length");
        extras = words / 128;
    } else {
        TORCH_CHECK(high.scalar_type() == at::kBFloat16 && high.numel() == k*n);
    }
    TORCH_CHECK(low.numel()==k*n/8 && scales.size(0)==k/128);
    TORCH_CHECK(x.scalar_type()==at::kBFloat16 &&
                scales.scalar_type()==at::kBFloat16 && low.scalar_type()==at::kInt);
    TORCH_CHECK(rows.numel() >= padded && counts.numel() >= 2);
    auto packed = at::empty({padded,k}, x.options());
    auto y = out.has_value() ? *out : at::empty({m,n}, x.options());
    if (out.has_value()) {
        TORCH_CHECK(y.device() == x.device() && y.scalar_type() == x.scalar_type() &&
                    y.dim() == 2 && y.size(0) == m && y.size(1) == n && y.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(y.data_ptr()) % 4 == 0);
        for (auto &input : {x, high, low, scales, rows, counts})
            TORCH_CHECK(!y.is_alias_of(input), "Output must use separate storage");
    }
    TORCH_CHECK(reinterpret_cast<uintptr_t>(high.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(low.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(scales.data_ptr()) % 4 == 0 &&
                reinterpret_cast<uintptr_t>(x.data_ptr()) % 4 == 0);
    launch(c10::cuda::getCurrentCUDAStream(), x.data_ptr(), high.data_ptr(), low.data_ptr(),
           scales.data_ptr(), rows.data_ptr<int>(), counts.data_ptr<int>(), packed.data_ptr(),
           y.data_ptr(), m,k,n,low_m,warps,width,tail,gated,extras);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
    namespace py = pybind11;
    mod.def("project", &project, py::arg("x"), py::arg("high"), py::arg("low"),
            py::arg("scales"), py::arg("rows"), py::arg("counts"), py::arg("low_m"),
            py::arg("warps"), py::arg("width"), py::arg("tail"), py::arg("gated") = false,
            py::arg("out") = py::none());
}
