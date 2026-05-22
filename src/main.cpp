#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>

// --- GPU 顶点着色器：计算物理、颜色变换与收缩 ---
// --- GPU 顶点着色器：高级流体、聚合与分散物理 ---
const char* vertexShaderSource = R"(
    #version 330 core
    layout (location = 0) in vec2 aPos;
    layout (location = 1) in vec3 aColor;
    out vec3 ParticleColor;

    uniform float uTime;
    uniform vec2 uTarget;
    uniform float uGrasp; 
    uniform float uTwist; 

    vec3 hsv2rgb(vec3 c) {
        vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
        vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
        return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
    }

    void main() {
        // 基础极坐标
        vec2 dir = aPos - uTarget;
        float dist = length(dir);
        float angle = atan(dir.y, dir.x);

        // 状态 1：分散时 (星云游离状态)
        // 引入正弦波制造“呼吸感”，让粒子像悬浮在水中的微生物
        float floatOffset = sin(uTime * 1.5 + dist * 15.0) * 0.03;
        float scatteredDist = dist + floatOffset;
        float scatteredAngle = angle + (uTime * 0.3) / (dist + 0.2);

        // 状态 2：聚合时 (高密度能量核)
        // 距离极限压缩，转速飙升
        float aggregatedDist = dist * 0.08; 
        float aggregatedAngle = angle + uTime * 6.0; 

        // 核心流体过渡：使用 smoothstep 让抓取动作的反馈具有阻尼感和粘性
        float fluidGrasp = smoothstep(0.0, 1.0, uGrasp);

        // 根据抓取度，在“分散”与“聚合”两种物理状态间进行非线性插值平滑过渡
        float finalDist = mix(scatteredDist, aggregatedDist, fluidGrasp);
        float finalAngle = mix(scatteredAngle, aggregatedAngle, fluidGrasp);

        // 计算最终坐标
        vec2 finalPos = uTarget + vec2(cos(finalAngle), sin(finalAngle)) * finalDist;
        gl_Position = vec4(finalPos.x, finalPos.y, 0.0, 1.0);
        
        // 视觉张力：散开时粒子变大模糊，聚拢时变小且锐利
        gl_PointSize = mix(3.0, 1.0, fluidGrasp) / (finalDist + 0.1);
        gl_PointSize = clamp(gl_PointSize, 1.0, 6.0);
        
        // 色彩动态：聚合时核心产生极强的高光爆闪（Bloom 效果的前置）
        float hueShift = uTwist / 6.28318; 
        vec3 dynamicColor = hsv2rgb(vec3(aColor.r + hueShift, 0.85, 0.9));
        
        float glow = mix(0.02, 0.4, fluidGrasp) / (finalDist + 0.05); 
        ParticleColor = dynamicColor + vec3(glow); 
    }
)";
// --- GPU 片段着色器 ---
const char* fragmentShaderSource = R"(
    #version 330 core
    out vec4 FragColor;
    in vec3 ParticleColor;
    void main() {
        vec2 coord = gl_PointCoord - vec2(0.5);
        float dist = length(coord);
        if(dist > 0.5) discard; 
        float alpha = smoothstep(0.5, 0.2, dist);
        FragColor = vec4(ParticleColor, alpha);
    }
)";

unsigned int compileShader(unsigned int type, const char* source) {
    unsigned int id = glCreateShader(type);
    glShaderSource(id, 1, &source, NULL);
    glCompileShader(id);
    return id;
}

struct Particle { float x, y, r, g, b; };

int main() {
    glfwInit();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* window = glfwCreateWindow(1280, 720, "AI Particle Engine", NULL, NULL);
    glfwMakeContextCurrent(window);
    gladLoadGLLoader((GLADloadproc)glfwGetProcAddress);

    glEnable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    unsigned int vs = compileShader(GL_VERTEX_SHADER, vertexShaderSource);
    unsigned int fs = compileShader(GL_FRAGMENT_SHADER, fragmentShaderSource);
    unsigned int shaderProgram = glCreateProgram();
    glAttachShader(shaderProgram, vs);
    glAttachShader(shaderProgram, fs);
    glLinkProgram(shaderProgram);

    // 生成 30000 个粒子
    const int PARTICLE_COUNT = 30000;
    std::vector<Particle> particles(PARTICLE_COUNT);
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> distPos(-1.0f, 1.0f);
    std::uniform_real_distribution<float> distColor(0.0f, 1.0f);

    for (int i = 0; i < PARTICLE_COUNT; ++i) {
        particles[i].x = distPos(rng);
        particles[i].y = distPos(rng);
        particles[i].r = distColor(rng); // 初始色调
        particles[i].g = 1.0f;
        particles[i].b = 1.0f;
    }

    unsigned int VAO, VBO;
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    glBindVertexArray(VAO);
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, particles.size() * sizeof(Particle), particles.data(), GL_STATIC_DRAW);

    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(Particle), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Particle), (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);

    // --- 初始化 AI 模型 ---
    cv::dnn::Net net = cv::dnn::readNetFromONNX("D:/Coding/Projects/Interactive-Particle-CV/assets/hand_landmark.onnx");
    if (net.empty()) {
        std::cerr << "[Error] AI 模型加载失败，请检查 assets 目录下是否有 hand_landmark.onnx" << std::endl;
        return -1;
    }
    std::cout << "[System] AI 神经网络模型加载成功。" << std::endl;

    int timeLoc = glGetUniformLocation(shaderProgram, "uTime");
    int targetLoc = glGetUniformLocation(shaderProgram, "uTarget");
    int graspLoc = glGetUniformLocation(shaderProgram, "uGrasp");
    int twistLoc = glGetUniformLocation(shaderProgram, "uTwist");

    cv::VideoCapture cap(0);
    float smoothGrasp = 0.0f;
    float smoothTwist = 0.0f;

    while (!glfwWindowShouldClose(window)) {
        cv::Mat frame;
        cap >> frame;
        float currentGrasp = 0.0f;
        float currentTwist = 0.0f;

        if (!frame.empty()) {
            cv::flip(frame, frame, 1);

            // 定义画面中央的 AI 识别区 (224x224 像素)
            int boxSize = 224;
            cv::Rect roi(frame.cols / 2 - boxSize / 2, frame.rows / 2 - boxSize / 2, boxSize, boxSize);
            cv::rectangle(frame, roi, cv::Scalar(0, 255, 0), 2); // 绘制绿框
            cv::putText(frame, "Put Hand Here", cv::Point(roi.x, roi.y - 10), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);

            // 图像预处理与神经网络推理
            cv::Mat crop = frame(roi);
            cv::Mat blob = cv::dnn::blobFromImage(crop, 1.0 / 255.0, cv::Size(224, 224), cv::Scalar(0, 0, 0), true, false);
            net.setInput(blob);

            std::vector<cv::Mat> outs;
            net.forward(outs, net.getUnconnectedOutLayersNames());

            // 提取关键点张量 (通常为 1x63 的浮点数组)
            cv::Mat ldm;
            for (const auto& out : outs) {
                if (out.total() == 63) ldm = out;
            }

            if (!ldm.empty()) {
                float* data = (float*)ldm.data;
                // 骨骼点索引: 0=手腕, 4=大拇指尖, 8=食指尖, 12=中指尖
                // 坐标需缩放回 224 的像素空间 (取决于模型输出格式，一般模型直接输出坐标或0-1比例)
                float scale = (data[0] < 2.0f) ? 224.0f : 1.0f;

                cv::Point2f wrist(data[0] * scale, data[1] * scale);
                cv::Point2f thumb(data[12], data[13]); // data[4*3], data[4*3+1]
                cv::Point2f index(data[24], data[25]); // data[8*3], data[8*3+1]
                cv::Point2f middle(data[36], data[37]);// data[12*3], data[12*3+1]

                // 计算抓取度 (拇指与食指的距离)
                float dist = cv::norm(thumb - index);
                currentGrasp = 1.0f - std::clamp(dist / 60.0f, 0.0f, 1.0f); // 距离越近，Grasp 越接近 1.0

                // 计算拧转角度 (手腕到中指的二维夹角)
                currentTwist = atan2(middle.y - wrist.y, middle.x - wrist.x);

                // 绘制骨骼调试点
                cv::circle(frame, wrist + (cv::Point2f)roi.tl(), 4, cv::Scalar(0, 0, 255), -1);
                cv::circle(frame, thumb + (cv::Point2f)roi.tl(), 4, cv::Scalar(255, 0, 0), -1);
                cv::circle(frame, index + (cv::Point2f)roi.tl(), 4, cv::Scalar(0, 255, 0), -1);
            }
            cv::imshow("AI Tracking Camera", frame);
        }

        // 数据平滑滤波 (防止画面抖动)
        smoothGrasp = smoothGrasp * 0.8f + currentGrasp * 0.2f;
        smoothTwist = smoothTwist * 0.9f + currentTwist * 0.1f;

        // --- GPU 渲染阶段 ---
        glClearColor(0.02f, 0.02f, 0.05f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(shaderProgram);

        glUniform1f(timeLoc, glfwGetTime());
        glUniform2f(targetLoc, 0.0f, 0.0f); // 漩涡固定在屏幕中央
        glUniform1f(graspLoc, smoothGrasp);
        glUniform1f(twistLoc, smoothTwist);

        glBindVertexArray(VAO);
        glDrawArrays(GL_POINTS, 0, PARTICLE_COUNT);

        glfwSwapBuffers(window);
        glfwPollEvents();

        if (cv::waitKey(1) == 27 || glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
            glfwSetWindowShouldClose(window, true);
        }
    }

    cap.release();
    cv::destroyAllWindows();
    glfwTerminate();
    return 0;
}