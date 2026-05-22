cmake_minimum_required(VERSION 3.15)

# 强制指定 vcpkg 工具链路径
set(CMAKE_TOOLCHAIN_FILE "D:/Coding/vcpkg/scripts/buildsystems/vcpkg.cmake" CACHE STRING "vcpkg toolchain" FORCE)

project(InteractiveParticleCV CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 解决 MSVC 编译器中文乱码和 C2001 报错的工程级规范
if(MSVC)
    add_compile_options(/utf-8)
endif()

# 查找核心依赖包
find_package(OpenCV REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)

# 加载源文件
file(GLOB_RECURSE SOURCES "src/*.cpp")

# 生成可执行文件
add_executable(${PROJECT_NAME} ${SOURCES})

# 链接库
target_link_libraries(${PROJECT_NAME} PRIVATE
    ${OpenCV_LIBS}
    glfw
    glad::glad
    glm::glm
)