"""Builds the Cython loops in place:  python setup.py build_ext --inplace"""
import sys
import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

windows = sys.platform == 'win32'
kernels = Extension('dressed_balls.kernels', ['dressed_balls/kernels.pyx'],
                    include_dirs=[numpy.get_include()],
                    extra_compile_args=['/O2', '/openmp'] if windows else ['-O3', '-fopenmp'],
                    extra_link_args=[] if windows else ['-fopenmp'])
setup(name='dressed_balls', version='1.0', packages=['dressed_balls'],
      ext_modules=cythonize([kernels]))
