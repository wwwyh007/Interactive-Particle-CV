# Interactive AI Particle Engine

基于 C++17 与 OpenGL 构建的高性能 GPU 粒子物理交互系统，实现实时 AI 手部动作捕捉与流体视觉反馈。

## 💡 项目核心技术
* **计算机视觉**: 使用 OpenCV DNN + ONNX Runtime 高效推理 MediaPipe 手部关键点模型。
* **GPU 图形渲染**: 基于 OpenGL 3.3 Core Profile，编写 GLSL 着色器实现 30,000+ 粒子的并行实时渲染。
* **物理动力学**: 在着色器端集成引力场插值、正弦波呼吸效应与 HSV 流体色彩矩阵变换，实现低延迟的互动质感。

## 🛠️ 技术栈
* **构建**: CMake + vcpkg
* **依赖**: OpenCV, OpenGL, GLFW, GLAD, ONNX Runtime
* **标准**: C++ 17

## 🚀 部署指南
1. 安装 vcpkg 并集成：`vcpkg integrate install`
2. 安装依赖：`vcpkg install opencv glfw3 glad glm onnxruntime --triplet x64-windows`
3. 将 MediaPipe 模型 `hand_landmark.onnx` 放入 `assets/` 目录。
4. 使用 VS CMake 模式编译并运行。

## 📁 目录结构
- `src/` : 核心逻辑代码 (CV 追踪、模型推理、GL 渲染循环)
- `assets/` : 模型资源
- `CMakeLists.txt` : 工程构建配置