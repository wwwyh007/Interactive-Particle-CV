# Interactive AI Particle Engine

基于 C++17 与 OpenGL 构建的实时 GPU 粒子交互系统，通过摄像头手势识别驱动 30,000+ 粒子的聚合、扩散、旋转与流体色彩变化。

> 当前分支是 **V2 分析改进版**：在原始版本基础上，重点增强了手部识别稳定性、真实场景容错、捏合/握拳交互手感和粒子过渡观赏性。原始版本保留在 `main` 分支。

[![Interactive AI Particle Engine V2 demo](assets/demo/interactive-particle-cv-v2-cover.jpg)](assets/demo/interactive-particle-cv-v2-demo.mp4)

**Demo video**: [Watch the local MP4 demo](assets/demo/interactive-particle-cv-v2-demo.mp4)  
**YouTube**: Coming soon. Replace this line with your YouTube demo URL after uploading.

## 项目亮点

- **实时手势交互**：使用 OpenCV DNN 读取 ONNX 手部关键点模型，支持拇指/食指捏合与握拳控制。
- **GPU 粒子渲染**：基于 OpenGL 3.3 Core Profile 与 GLSL，在顶点着色器中完成粒子运动与颜色变化。
- **视觉缓动优化**：识别保持灵敏，粒子反馈单独做慢速过渡，捏合时有放大、收缩、聚合的观赏性过程。
- **真实场景容错**：加入 ROI 跟踪、坐标格式兼容、手部丢失恢复、跳变过滤和人脸误识别过滤。
- **工程化改进**：移除本机硬编码路径，补充初始化错误检查、Shader 编译日志和模型路径查找。

## 运行要求

不需要安装浏览器插件或 GitHub 插件，但需要本地 C++ 图形开发环境：

- Windows 10/11
- Visual Studio，需安装 “使用 C++ 的桌面开发” 与 CMake 支持
- vcpkg
- 摄像头
- 支持 OpenGL 3.3 的显卡驱动
- CMake 3.15+

依赖库：

```powershell
vcpkg install opencv glfw3 glad --triplet x64-windows
```

项目直接使用 OpenCV DNN 加载 ONNX 模型，不需要在代码里额外链接 ONNX Runtime。

## 快速开始

1. 克隆或 fork 后下载项目：

   ```powershell
   git clone https://github.com/wwwyh007/Interactive-Particle-CV.git
   cd Interactive-Particle-CV
   ```

2. 安装 vcpkg 依赖：

   ```powershell
   vcpkg install opencv glfw3 glad --triplet x64-windows
   ```

3. 使用 CMake 配置项目，把路径替换成你本机的 vcpkg 路径：

   ```powershell
   cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=D:/Coding/vcpkg/scripts/buildsystems/vcpkg.cmake
   ```

4. 编译：

   ```powershell
   cmake --build build --config Release
   ```

5. 运行：

   ```powershell
   .\build\Release\InteractiveParticleCV.exe
   ```

模型默认从 `assets/hand_landmark.onnx` 读取。也可以通过命令行参数或环境变量 `INTERACTIVE_PARTICLE_MODEL` 指定模型路径：

```powershell
.\build\Release\InteractiveParticleCV.exe D:\models\hand_landmark.onnx
```

## V2 改进说明

- **手势语义**：保留拇指/食指捏合，同时加入握拳识别；张手时释放更及时。
- **视觉观赏性**：识别值与视觉值分离，粒子不会瞬间变大变小，而是有更柔和的放大、收缩、聚合过程。
- **ROI 跟踪**：识别到手后跟随手部区域，丢失后自动进入多区域搜索。
- **坐标兼容**：兼容归一化坐标和 224 像素坐标，降低不同 ONNX 输出格式带来的误判。
- **人脸过滤**：使用 OpenCV Haar Cascade 过滤手部隐藏后误识别到脸部的情况。
- **错误检查**：补充 GLFW、GLAD、Shader 编译/链接、模型路径、摄像头打开失败等运行错误提示。

## 目录结构

```text
.
├── assets/
│   ├── demo/
│   │   ├── interactive-particle-cv-v2-cover.jpg
│   │   ├── interactive-particle-cv-v2-demo.mp4
│   │   └── interactive-particle-cv-v2-social-preview.jpg
│   ├── hand_landmark.onnx
│   └── haarcascade_frontalface_default.xml
├── docs/
│   └── promo/
│       └── youtube-and-github-copy.md
├── src/
│   └── main.cpp
├── CMakeLists.txt
└── README.md
```

## 发布素材

- README 封面图：`assets/demo/interactive-particle-cv-v2-cover.jpg`
- GitHub Social Preview 图：`assets/demo/interactive-particle-cv-v2-social-preview.jpg`
- GitHub / YouTube 文案：`docs/promo/youtube-and-github-copy.md`
- Demo 视频：`assets/demo/interactive-particle-cv-v2-demo.mp4`

## 资源来源

- `assets/haarcascade_frontalface_default.xml` 来自 OpenCV 官方 haarcascades 数据集。
