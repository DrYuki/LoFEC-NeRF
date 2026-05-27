import glob
import os
import os.path as osp
from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension


ROOT_DIR = osp.dirname(osp.abspath(__file__))
include_dirs = [osp.join(ROOT_DIR, "include")]
# "helper_math.h" is copied from https://github.com/NVIDIA/cuda-samples/blob/master/Common/helper_math.h

# PyTorch 2.12 emits C++20 compile flags for extensions. Ubuntu 20.04's
# default gcc-9 cannot parse those flags, while gcc-10 is available in the
# RTX 5090 CUDA 12.8 environment and is sufficient for this extension.
if osp.exists("/usr/bin/gcc-10") and "CC" not in os.environ:
    os.environ["CC"] = "/usr/bin/gcc-10"
if osp.exists("/usr/bin/g++-10") and "CXX" not in os.environ:
    os.environ["CXX"] = "/usr/bin/g++-10"
if osp.exists("/usr/bin/g++-10") and "CUDAHOSTCXX" not in os.environ:
    os.environ["CUDAHOSTCXX"] = "/usr/bin/g++-10"

sources = glob.glob('*.cpp')+glob.glob('*.cu')
nvcc_args = ['-O2']
if os.name == "nt":
    nvcc_args.append('-allow-unsupported-compiler')


setup(
    name='vren',
    version='2.0',
    author='kwea123',
    author_email='kwea123@gmail.com',
    description='cuda volume rendering library',
    long_description='cuda volume rendering library',
    ext_modules=[
        CUDAExtension(
            name='vren',
            sources=sources,
            include_dirs=include_dirs,
            extra_compile_args={'cxx': ['-O2'],
                                'nvcc': nvcc_args}
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
