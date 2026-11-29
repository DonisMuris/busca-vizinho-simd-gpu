cmake_minimum_required(VERSION 3.24)

# Sempre Release (multi-config do VS so com Release).
set(CMAKE_CONFIGURATION_TYPES Release CACHE STRING "" FORCE)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(busca_vizinho LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED COMPONENTS CXX)
add_compile_definitions(_CRT_SECURE_NO_WARNINGS)

# Sem fast-math: /fp:precise no cl; nvcc sem --use_fast_math.
add_compile_options(
  $<$<COMPILE_LANGUAGE:CXX>:/W4>
  $<$<COMPILE_LANGUAGE:CXX>:/fp:precise>
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)

add_executable(bench
  src/bench.cpp
  src/dataio.cpp
  src/grid.cpp
  src/kd.cpp
  src/oracle.cpp
  src/scalar.cpp
  src/avx2.cpp
  src/cuda.cu
)
# Escalar sem autovetorizacao: o relatorio do compilador confirma que os lacos de busca nao vetorizam.
set_source_files_properties(src/scalar.cpp PROPERTIES COMPILE_OPTIONS "/Qvec-report:2")
set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
target_link_libraries(bench PRIVATE OpenMP::OpenMP_CXX)

# Testes: cada estrutura em cada rung, validada contra o oraculo no Bunny (precisa de data/bin,
# gerado por tools/convert.py). Rodar com: ctest --test-dir build -C Release
enable_testing()
foreach(estrutura bf grid grid27 kdi kdp)
  foreach(rung scalar avx2 omp cuda)
    add_test(NAME valida_${estrutura}_${rung}
             COMMAND bench --struct ${estrutura} --rung ${rung} --dataset bunny --validate-only
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  endforeach()
endforeach()
