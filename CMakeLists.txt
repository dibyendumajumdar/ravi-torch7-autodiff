CMAKE_MINIMUM_REQUIRED(VERSION 3.12 FATAL_ERROR)
CMAKE_POLICY(VERSION 3.12)

INCLUDE(${CMAKE_INSTALL_PREFIX}/share/cmake/torch/TorchConfig.cmake)

SET(src)
FILE(GLOB luasrc *.lua)
SET(luasrc ${luasrc} test/test.lua)
ADD_TORCH_PACKAGE(autodiff "${src}" "${luasrc}" "Automatic differentiation with a PyTorch-like interface")
