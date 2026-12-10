cmake_minimum_required(VERSION 3.16)
project(llms_from_scratch C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Use a system SDL3 if there is one, otherwise download and build it.
find_package(SDL3 CONFIG QUIET)
if(NOT SDL3_FOUND)
  message(STATUS "SDL3 not found on the system: fetching it (one-time, takes a minute)")
  include(FetchContent)
  set(SDL_SHARED OFF CACHE BOOL "" FORCE)
  set(SDL_STATIC ON CACHE BOOL "" FORCE)
  set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(SDL3
    GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
    GIT_TAG release-3.4.22
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(SDL3)
endif()

# One executable per lesson: lessons/NN_name/main.c -> NN_name
function(add_lesson name)
  add_executable(${name} lessons/${name}/main.c)
  target_include_directories(${name} PRIVATE common)
  target_link_libraries(${name} PRIVATE SDL3::SDL3 m)
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${name} PRIVATE -Wall -Wextra)
  endif()
  if(EMSCRIPTEN)
    # Produces NN_name.html + .js + .wasm, served together.
    set_target_properties(${name} PROPERTIES SUFFIX ".html")
    target_link_options(${name} PRIVATE
      -sALLOW_MEMORY_GROWTH=1
      --shell-file ${CMAKE_SOURCE_DIR}/web/shell.html)
    set_property(TARGET ${name} APPEND PROPERTY LINK_DEPENDS ${CMAKE_SOURCE_DIR}/web/shell.html)
  endif()
endfunction()

add_lesson(00_slopes)
add_lesson(01_neuron)
add_lesson(02_autograd)
add_lesson(03_mlp)
add_lesson(04_tensors)
add_lesson(05_digits)

# Lesson 05 reads the MNIST digits (scripts/get_mnist.sh downloads them).
# In the browser there are no files, so the smaller web copy is packed in.
if(EMSCRIPTEN)
  if(EXISTS ${CMAKE_SOURCE_DIR}/data/mnist-web)
    target_link_options(05_digits PRIVATE --preload-file ${CMAKE_SOURCE_DIR}/data/mnist-web@/data/mnist)
  else()
    message(WARNING "data/mnist-web missing: run scripts/get_mnist.sh, or lesson 05 will have no digits")
  endif()
endif()
