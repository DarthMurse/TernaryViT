from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="bitlinear",
    ext_modules=[
        CUDAExtension(
            "bitlinear_cuda",
            [
                "bit_linear.cpp",
                "bit_linear.cu",
            ],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
