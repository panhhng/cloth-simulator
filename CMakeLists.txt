cmake_minimum_required(VERSION 3.16)
project(OpenGLProject LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Generate the executable in same folder as source files
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# GPU cloth: OpenGL 4.3 compute shaders (Windows / Linux).
# Windows: vcpkg install freeglut glew   (then configure with the vcpkg toolchain file)
# Linux:   sudo apt install freeglut3-dev libglew-dev
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)
find_package(GLUT REQUIRED)

# The old CPU simulator (Cloth, Particle, SpringDamper, ...) and ray tracer
# files are kept in the repo for reference but are not part of this build.
add_executable(OpenGLProject main.cpp GpuCloth.cpp)

target_link_libraries(OpenGLProject PRIVATE GLEW::GLEW GLUT::GLUT OpenGL::GL OpenGL::GLU)

if(NOT MSVC)
  target_compile_options(OpenGLProject PRIVATE $<$<CONFIG:Release>:-O2 -march=native>)
endif()
