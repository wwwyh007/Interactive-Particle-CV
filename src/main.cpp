#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/objdetect.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kInputSize = 224;
constexpr int kParticleCount = 30000;
constexpr int kCameraWidth = 960;
constexpr int kCameraHeight = 540;
constexpr int kPreviewWidth = 640;
constexpr int kPreviewHeight = 360;
constexpr float kPresenceThreshold = 0.35f;
constexpr float kRoiPadding = 1.65f;
constexpr float kPi = 3.14159265358979323846f;

struct Particle {
    float x;
    float y;
    float r;
    float g;
    float b;
};

struct HandObservation {
    bool valid = false;
    float confidence = 0.0f;
    std::vector<cv::Point2f> landmarks;
};

const char* vertexShaderSource = R"(
    #version 330 core
    layout (location = 0) in vec2 aPos;
    layout (location = 1) in vec3 aColor;
    out vec3 ParticleColor;

    uniform float uTime;
    uniform vec2 uTarget;
    uniform float uGrasp;
    uniform float uTwist;
    uniform float uPresence;

    vec3 hsv2rgb(vec3 c) {
        vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
        vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
        return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
    }

    void main() {
        vec2 dir = aPos - uTarget;
        float dist = length(dir);
        float angle = atan(dir.y, dir.x);

        float floatOffset = sin(uTime * 1.5 + dist * 15.0 + aColor.r * 6.28318) * 0.03;
        float idleBreath = 0.92 + sin(uTime * 0.7 + aColor.r * 6.28318) * 0.035;
        float scatteredDist = dist * idleBreath + floatOffset;
        float scatteredAngle = angle + (uTime * 0.3) / (dist + 0.2);

        float aggregatedDist = dist * 0.16;
        float aggregatedAngle = angle + uTime * 4.2;

        float fluidGrasp = smoothstep(0.0, 1.0, uGrasp);
        float transitionZoom = 1.0 + sin(fluidGrasp * 3.14159) * 0.32;
        float calmCohesion = mix(0.82, 1.0, uPresence * fluidGrasp);
        float finalDist = mix(scatteredDist, aggregatedDist, fluidGrasp);
        float finalAngle = mix(scatteredAngle, aggregatedAngle, fluidGrasp);
        finalDist *= calmCohesion * transitionZoom;

        vec2 finalPos = uTarget + vec2(cos(finalAngle), sin(finalAngle)) * finalDist;
        gl_Position = vec4(finalPos.x, finalPos.y, 0.0, 1.0);

        gl_PointSize = mix(2.6, 1.7, fluidGrasp) / (finalDist + 0.18);
        gl_PointSize = clamp(gl_PointSize, 1.1, 4.8);

        float hueShift = uTwist / 6.28318;
        float saturation = mix(0.62, 0.9, max(uPresence, fluidGrasp));
        float value = mix(0.72, 0.95, fluidGrasp);
        vec3 dynamicColor = hsv2rgb(vec3(aColor.r + hueShift, saturation, value));

        float glow = mix(0.03, 0.24, fluidGrasp) / (finalDist + 0.08);
        ParticleColor = dynamicColor + vec3(glow);
    }
)";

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

bool fileExists(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    return file.good();
}

cv::Point toPixel(const cv::Point2f& point) {
    return cv::Point(cvRound(point.x), cvRound(point.y));
}

std::string resolveModelPath(int argc, char** argv) {
    std::vector<std::string> candidates;

    if (argc > 1) {
        candidates.emplace_back(argv[1]);
    }

    if (const char* envPath = std::getenv("INTERACTIVE_PARTICLE_MODEL")) {
        candidates.emplace_back(envPath);
    }

#ifdef PROJECT_ASSET_DIR
    candidates.emplace_back(std::string(PROJECT_ASSET_DIR) + "/hand_landmark.onnx");
#endif

    candidates.emplace_back("assets/hand_landmark.onnx");
    candidates.emplace_back("../assets/hand_landmark.onnx");
    candidates.emplace_back("../../assets/hand_landmark.onnx");

    for (const auto& path : candidates) {
        if (!path.empty() && fileExists(path)) {
            return path;
        }
    }

    return {};
}

void printShaderLog(unsigned int id, bool isProgram) {
    int logLength = 0;
    if (isProgram) {
        glGetProgramiv(id, GL_INFO_LOG_LENGTH, &logLength);
    } else {
        glGetShaderiv(id, GL_INFO_LOG_LENGTH, &logLength);
    }

    if (logLength <= 1) {
        return;
    }

    std::string log(static_cast<size_t>(logLength), '\0');
    if (isProgram) {
        glGetProgramInfoLog(id, logLength, nullptr, log.data());
    } else {
        glGetShaderInfoLog(id, logLength, nullptr, log.data());
    }
    std::cerr << log << std::endl;
}

unsigned int compileShader(unsigned int type, const char* source) {
    unsigned int id = glCreateShader(type);
    glShaderSource(id, 1, &source, nullptr);
    glCompileShader(id);

    int success = 0;
    glGetShaderiv(id, GL_COMPILE_STATUS, &success);
    if (!success) {
        std::cerr << "[Error] Shader 编译失败: "
                  << (type == GL_VERTEX_SHADER ? "vertex" : "fragment") << std::endl;
        printShaderLog(id, false);
        glDeleteShader(id);
        return 0;
    }

    return id;
}

unsigned int createShaderProgram() {
    unsigned int vs = compileShader(GL_VERTEX_SHADER, vertexShaderSource);
    unsigned int fs = compileShader(GL_FRAGMENT_SHADER, fragmentShaderSource);
    if (vs == 0 || fs == 0) {
        glDeleteShader(vs);
        glDeleteShader(fs);
        return 0;
    }

    unsigned int program = glCreateProgram();
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);

    int success = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success) {
        std::cerr << "[Error] Shader 程序链接失败。" << std::endl;
        printShaderLog(program, true);
        glDeleteProgram(program);
        program = 0;
    }

    glDeleteShader(vs);
    glDeleteShader(fs);
    return program;
}

float smoothingAlpha(float responsiveness, float dt) {
    dt = std::clamp(dt, 1.0f / 240.0f, 0.1f);
    return 1.0f - std::exp(-responsiveness * dt);
}

float smoothValue(float current, float target, float responsiveness, float dt) {
    return current + (target - current) * smoothingAlpha(responsiveness, dt);
}

float wrapAngle(float angle) {
    while (angle > kPi) angle -= 2.0f * kPi;
    while (angle < -kPi) angle += 2.0f * kPi;
    return angle;
}

float smoothAngle(float current, float target, float responsiveness, float dt) {
    float delta = wrapAngle(target - current);
    return wrapAngle(current + delta * smoothingAlpha(responsiveness, dt));
}

cv::Point2f smoothPoint(const cv::Point2f& current, const cv::Point2f& target, float responsiveness, float dt) {
    float alpha = smoothingAlpha(responsiveness, dt);
    return current + (target - current) * alpha;
}

cv::Rect makeSquareRoi(const cv::Point2f& center, int side, const cv::Size& bounds) {
    int maxSide = std::max(1, std::min(bounds.width, bounds.height));
    side = std::clamp(side, 1, maxSide);

    int x = static_cast<int>(std::round(center.x - side * 0.5f));
    int y = static_cast<int>(std::round(center.y - side * 0.5f));
    x = std::clamp(x, 0, std::max(0, bounds.width - side));
    y = std::clamp(y, 0, std::max(0, bounds.height - side));

    return cv::Rect(x, y, side, side);
}

cv::Rect searchRoi(const cv::Size& bounds, int searchIndex) {
    static const std::array<cv::Point2f, 5> kAnchors = {{
        {0.5f, 0.58f},
        {0.32f, 0.58f},
        {0.68f, 0.58f},
        {0.5f, 0.72f},
        {0.5f, 0.46f}
    }};

    const cv::Point2f anchor = kAnchors[static_cast<size_t>(searchIndex) % kAnchors.size()];
    cv::Point2f center(bounds.width * anchor.x, bounds.height * anchor.y);
    int side = std::min({bounds.width, bounds.height, kInputSize});
    return makeSquareRoi(center, side, bounds);
}

cv::Rect smoothRoi(const cv::Rect& current, const cv::Rect& target, const cv::Size& frameSize, float dt) {
    if (current.empty()) {
        return target;
    }

    cv::Point2f currentCenter(current.x + current.width * 0.5f, current.y + current.height * 0.5f);
    cv::Point2f targetCenter(target.x + target.width * 0.5f, target.y + target.height * 0.5f);
    cv::Point2f center = smoothPoint(currentCenter, targetCenter, 9.0f, dt);
    float side = smoothValue(static_cast<float>(current.width), static_cast<float>(target.width), 7.0f, dt);

    return makeSquareRoi(center, static_cast<int>(std::round(side)), frameSize);
}

std::vector<cv::Point2f> landmarksToFrameSpace(const std::vector<cv::Point2f>& landmarks, const cv::Rect& roi) {
    std::vector<cv::Point2f> frameLandmarks;
    frameLandmarks.reserve(landmarks.size());

    for (const auto& p : landmarks) {
        frameLandmarks.emplace_back(
            roi.x + (p.x / static_cast<float>(kInputSize)) * roi.width,
            roi.y + (p.y / static_cast<float>(kInputSize)) * roi.height
        );
    }

    return frameLandmarks;
}

float estimateScalarConfidence(const std::vector<cv::Mat>& outs) {
    for (const auto& out : outs) {
        if (out.total() != 1) {
            continue;
        }

        cv::Mat asFloat;
        out.reshape(1, 1).convertTo(asFloat, CV_32F);
        float value = asFloat.ptr<float>()[0];
        if (std::isfinite(value) && value >= 0.0f && value <= 1.0f) {
            return value;
        }
    }

    return 1.0f;
}

bool parseLandmarkTensor(const cv::Mat& tensor, std::vector<cv::Point2f>& landmarks, float& score) {
    if (tensor.total() < 63) {
        return false;
    }

    cv::Mat continuous = tensor.isContinuous() ? tensor : tensor.clone();
    cv::Mat flat;
    continuous.reshape(1, 1).convertTo(flat, CV_32F);
    const float* data = flat.ptr<float>();

    std::vector<cv::Point2f> parsed;
    parsed.reserve(21);

    float maxAbsX = 0.0f;
    float maxAbsY = 0.0f;
    for (int i = 0; i < 21; ++i) {
        float x = data[i * 3];
        float y = data[i * 3 + 1];
        if (!std::isfinite(x) || !std::isfinite(y)) {
            return false;
        }
        maxAbsX = std::max(maxAbsX, std::abs(x));
        maxAbsY = std::max(maxAbsY, std::abs(y));
        parsed.emplace_back(x, y);
    }

    float coordScale = (maxAbsX <= 2.5f && maxAbsY <= 2.5f) ? static_cast<float>(kInputSize) : 1.0f;
    int inBounds = 0;
    for (auto& p : parsed) {
        p *= coordScale;
        if (p.x >= -32.0f && p.x <= kInputSize + 32.0f &&
            p.y >= -32.0f && p.y <= kInputSize + 32.0f) {
            ++inBounds;
        }
    }

    cv::Rect2f bounds = cv::boundingRect(parsed);
    bool enoughPointsInBounds = inBounds >= 15;
    bool enoughSpread = bounds.width >= 8.0f && bounds.height >= 8.0f;
    if (!enoughPointsInBounds || !enoughSpread) {
        return false;
    }

    cv::Point2f center(bounds.x + bounds.width * 0.5f, bounds.y + bounds.height * 0.5f);
    float centerPenalty = std::abs(center.x - kInputSize * 0.5f) + std::abs(center.y - kInputSize * 0.5f);
    score = static_cast<float>(inBounds) +
            std::min(bounds.width, bounds.height) * 0.05f -
            centerPenalty * 0.01f;

    landmarks = std::move(parsed);
    return true;
}

HandObservation inferHand(cv::dnn::Net& net, const cv::Mat& frame, const cv::Rect& roi) {
    HandObservation observation;

    cv::Mat crop = frame(roi);
    cv::Mat input;
    cv::resize(crop, input, cv::Size(kInputSize, kInputSize), 0.0, 0.0, cv::INTER_LINEAR);

    cv::Mat blob = cv::dnn::blobFromImage(
        input,
        1.0 / 255.0,
        cv::Size(kInputSize, kInputSize),
        cv::Scalar(0, 0, 0),
        true,
        false
    );

    net.setInput(blob);

    std::vector<cv::Mat> outs;
    net.forward(outs, net.getUnconnectedOutLayersNames());

    observation.confidence = estimateScalarConfidence(outs);
    if (observation.confidence < kPresenceThreshold) {
        return observation;
    }

    float bestScore = -1000.0f;
    for (const auto& out : outs) {
        std::vector<cv::Point2f> landmarks;
        float score = 0.0f;
        if (parseLandmarkTensor(out, landmarks, score) && score > bestScore) {
            bestScore = score;
            observation.landmarks = std::move(landmarks);
        }
    }

    observation.valid = !observation.landmarks.empty();
    return observation;
}

cv::Rect updateRoiFromLandmarks(const std::vector<cv::Point2f>& landmarks, const cv::Size& frameSize) {
    cv::Rect2f bounds = cv::boundingRect(landmarks);
    cv::Point2f center(bounds.x + bounds.width * 0.5f, bounds.y + bounds.height * 0.5f);

    int frameMinSide = std::min(frameSize.width, frameSize.height);
    float maxComfortSide = std::min(frameMinSide * 0.48f, 420.0f);
    float paddedSide = std::max(bounds.width, bounds.height) * kRoiPadding;
    int side = static_cast<int>(std::round(std::clamp(
        paddedSide,
        static_cast<float>(kInputSize),
        std::max(static_cast<float>(kInputSize), maxComfortSide)
    )));

    return makeSquareRoi(center, side, frameSize);
}

float smoothstep01(float edge0, float edge1, float value) {
    float t = std::clamp((value - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float computeGrasp(const std::vector<cv::Point2f>& landmarks) {
    const cv::Point2f& wrist = landmarks[0];
    const cv::Point2f& thumbTip = landmarks[4];
    const cv::Point2f& indexTip = landmarks[8];
    const cv::Point2f& indexMcp = landmarks[5];
    const cv::Point2f& middleMcp = landmarks[9];
    const cv::Point2f& pinkyMcp = landmarks[17];

    float handScale = std::max(
        {static_cast<float>(cv::norm(indexMcp - wrist)),
         static_cast<float>(cv::norm(middleMcp - wrist)),
         static_cast<float>(cv::norm(pinkyMcp - wrist))}
    );
    handScale = std::max(handScale, 30.0f);

    float pinchDistance = static_cast<float>(cv::norm(thumbTip - indexTip));
    float pinchClose = handScale * 0.18f;
    float pinchOpen = handScale * 0.78f;
    float pinch = 1.0f - smoothstep01(pinchClose, pinchOpen, pinchDistance);

    const std::array<std::pair<int, int>, 4> fingers = {{
        {5, 8},
        {9, 12},
        {13, 16},
        {17, 20}
    }};

    float openness = 0.0f;
    for (const auto& finger : fingers) {
        const cv::Point2f& mcp = landmarks[finger.first];
        const cv::Point2f& tip = landmarks[finger.second];
        float baseDistance = static_cast<float>(cv::norm(mcp - wrist));
        float tipDistance = static_cast<float>(cv::norm(tip - wrist));
        float extension = std::clamp((tipDistance - baseDistance) / (handScale * 0.9f), 0.0f, 1.0f);
        openness += extension;
    }
    openness /= static_cast<float>(fingers.size());

    float fist = 1.0f - smoothstep01(0.28f, 0.72f, openness);
    return std::clamp(std::max(pinch, fist * 0.95f), 0.0f, 1.0f);
}

float computeTwist(const std::vector<cv::Point2f>& landmarks) {
    const cv::Point2f& wrist = landmarks[0];
    const cv::Point2f& middleMcp = landmarks[9];
    return std::atan2(middleMcp.y - wrist.y, middleMcp.x - wrist.x);
}

cv::Point2f computeTargetNdc(const std::vector<cv::Point2f>& landmarks, const cv::Size& frameSize) {
    cv::Rect2f bounds = cv::boundingRect(landmarks);
    cv::Point2f center(bounds.x + bounds.width * 0.5f, bounds.y + bounds.height * 0.5f);
    float x = (center.x / static_cast<float>(frameSize.width)) * 2.0f - 1.0f;
    float y = 1.0f - (center.y / static_cast<float>(frameSize.height)) * 2.0f;
    return cv::Point2f(std::clamp(x, -0.9f, 0.9f), std::clamp(y, -0.9f, 0.9f));
}

cv::Point2f landmarkCenter(const std::vector<cv::Point2f>& landmarks) {
    cv::Rect2f bounds = cv::boundingRect(landmarks);
    return cv::Point2f(bounds.x + bounds.width * 0.5f, bounds.y + bounds.height * 0.5f);
}

cv::Rect2f expandRect(const cv::Rect& rect, float scale, const cv::Size& frameSize) {
    cv::Point2f center(rect.x + rect.width * 0.5f, rect.y + rect.height * 0.5f);
    float width = rect.width * scale;
    float height = rect.height * scale;
    float x = std::clamp(center.x - width * 0.5f, 0.0f, static_cast<float>(frameSize.width));
    float y = std::clamp(center.y - height * 0.5f, 0.0f, static_cast<float>(frameSize.height));
    float right = std::clamp(center.x + width * 0.5f, 0.0f, static_cast<float>(frameSize.width));
    float bottom = std::clamp(center.y + height * 0.5f, 0.0f, static_cast<float>(frameSize.height));
    return cv::Rect2f(x, y, std::max(0.0f, right - x), std::max(0.0f, bottom - y));
}

bool loadFaceCascade(cv::CascadeClassifier& faceCascade) {
    std::vector<std::string> candidates;
    try {
        std::string found = cv::samples::findFile("haarcascade_frontalface_default.xml", false);
        if (!found.empty()) {
            candidates.emplace_back(found);
        }
    } catch (const cv::Exception&) {
    }

#ifdef PROJECT_ASSET_DIR
    candidates.emplace_back(std::string(PROJECT_ASSET_DIR) + "/haarcascade_frontalface_default.xml");
#endif

    candidates.emplace_back("haarcascade_frontalface_default.xml");
    candidates.emplace_back("assets/haarcascade_frontalface_default.xml");

    for (const auto& path : candidates) {
        if (!path.empty() && faceCascade.load(path)) {
            std::cout << "[System] 人脸误识别过滤已启用: " << path << std::endl;
            return true;
        }
    }

    std::cout << "[System] 未找到 OpenCV Haar 人脸模型，跳过人脸过滤。" << std::endl;
    return false;
}

std::vector<cv::Rect> detectFaces(cv::CascadeClassifier& faceCascade, const cv::Mat& frame) {
    std::vector<cv::Rect> faces;
    if (faceCascade.empty()) {
        return faces;
    }

    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::equalizeHist(gray, gray);
    faceCascade.detectMultiScale(gray, faces, 1.12, 4, 0, cv::Size(80, 80));
    return faces;
}

bool overlapsFaceLikeRegion(const std::vector<cv::Point2f>& landmarks, const std::vector<cv::Rect>& faces, const cv::Size& frameSize) {
    if (faces.empty()) {
        return false;
    }

    cv::Rect2f handBounds = cv::boundingRect(landmarks);
    cv::Point2f center = landmarkCenter(landmarks);
    float handArea = std::max(1.0f, handBounds.area());

    for (const auto& face : faces) {
        cv::Rect2f expandedFace = expandRect(face, 1.18f, frameSize);
        cv::Rect2f intersection = handBounds & expandedFace;
        bool centerInsideFace = expandedFace.contains(center);
        bool mostlyOnFace = intersection.area() / handArea > 0.45f;
        if (centerInsideFace && mostlyOnFace) {
            return true;
        }
    }

    return false;
}

void drawHandOverlay(cv::Mat& frame, const cv::Rect& roi, const std::vector<cv::Point2f>& landmarks, float confidence) {
    static constexpr std::array<std::pair<int, int>, 20> kConnections = {{
        {0, 1}, {1, 2}, {2, 3}, {3, 4},
        {0, 5}, {5, 6}, {6, 7}, {7, 8},
        {0, 9}, {9, 10}, {10, 11}, {11, 12},
        {0, 13}, {13, 14}, {14, 15}, {15, 16},
        {0, 17}, {17, 18}, {18, 19}, {19, 20}
    }};

    cv::rectangle(frame, roi, cv::Scalar(0, 220, 80), 2);
    for (const auto& edge : kConnections) {
        cv::line(frame, toPixel(landmarks[edge.first]), toPixel(landmarks[edge.second]),
                 cv::Scalar(0, 180, 255), 2, cv::LINE_AA);
    }
    for (const auto& point : landmarks) {
        cv::circle(frame, toPixel(point), 3, cv::Scalar(255, 80, 40), -1, cv::LINE_AA);
    }

    std::string label = "Tracking  conf=" + std::to_string(static_cast<int>(confidence * 100.0f)) + "%";
    cv::putText(frame, label, cv::Point(roi.x, std::max(20, roi.y - 10)),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 220, 80), 2, cv::LINE_AA);
}

void drawSearchOverlay(cv::Mat& frame, const cv::Rect& roi) {
    cv::rectangle(frame, roi, cv::Scalar(0, 160, 255), 2);
    cv::putText(frame, "Put hand in the box", cv::Point(roi.x, std::max(20, roi.y - 10)),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 160, 255), 2, cv::LINE_AA);
}

} // namespace

int main(int argc, char** argv) {
    if (!glfwInit()) {
        std::cerr << "[Error] GLFW 初始化失败。" << std::endl;
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(1280, 720, "AI Particle Engine", nullptr, nullptr);
    if (!window) {
        std::cerr << "[Error] OpenGL 窗口创建失败。" << std::endl;
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
        std::cerr << "[Error] GLAD 加载 OpenGL 函数失败。" << std::endl;
        glfwDestroyWindow(window);
        glfwTerminate();
        return -1;
    }

    int framebufferWidth = 0;
    int framebufferHeight = 0;
    glfwGetFramebufferSize(window, &framebufferWidth, &framebufferHeight);
    glViewport(0, 0, framebufferWidth, framebufferHeight);
    glfwSetFramebufferSizeCallback(window, [](GLFWwindow*, int width, int height) {
        glViewport(0, 0, width, height);
    });

    glEnable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    unsigned int shaderProgram = createShaderProgram();
    if (shaderProgram == 0) {
        glfwDestroyWindow(window);
        glfwTerminate();
        return -1;
    }

    std::vector<Particle> particles(kParticleCount);
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> distPos(-1.0f, 1.0f);
    std::uniform_real_distribution<float> distColor(0.0f, 1.0f);

    for (auto& particle : particles) {
        particle.x = distPos(rng);
        particle.y = distPos(rng);
        particle.r = distColor(rng);
        particle.g = 1.0f;
        particle.b = 1.0f;
    }

    unsigned int VAO = 0;
    unsigned int VBO = 0;
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    glBindVertexArray(VAO);
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, particles.size() * sizeof(Particle), particles.data(), GL_STATIC_DRAW);

    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(Particle), reinterpret_cast<void*>(0));
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Particle), reinterpret_cast<void*>(2 * sizeof(float)));
    glEnableVertexAttribArray(1);

    std::string modelPath = resolveModelPath(argc, argv);
    if (modelPath.empty()) {
        std::cerr << "[Error] 找不到 hand_landmark.onnx。可把模型放入 assets/，或通过命令行参数/INTERACTIVE_PARTICLE_MODEL 指定路径。" << std::endl;
        return -1;
    }

    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath);
    if (net.empty()) {
        std::cerr << "[Error] AI 模型加载失败: " << modelPath << std::endl;
        return -1;
    }
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    std::cout << "[System] AI 模型加载成功: " << modelPath << std::endl;

    int timeLoc = glGetUniformLocation(shaderProgram, "uTime");
    int targetLoc = glGetUniformLocation(shaderProgram, "uTarget");
    int graspLoc = glGetUniformLocation(shaderProgram, "uGrasp");
    int twistLoc = glGetUniformLocation(shaderProgram, "uTwist");
    int presenceLoc = glGetUniformLocation(shaderProgram, "uPresence");

    cv::VideoCapture cap(0);
    if (cap.isOpened()) {
        cap.set(cv::CAP_PROP_FRAME_WIDTH, kCameraWidth);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, kCameraHeight);
        cap.set(cv::CAP_PROP_FPS, 60);
        cv::namedWindow("AI Tracking Camera", cv::WINDOW_NORMAL);
        cv::resizeWindow("AI Tracking Camera", kPreviewWidth, kPreviewHeight);
    } else {
        std::cerr << "[Warn] 摄像头打开失败，粒子效果会以待机状态运行。" << std::endl;
    }

    cv::CascadeClassifier faceCascade;
    bool faceFilterEnabled = loadFaceCascade(faceCascade);
    std::vector<cv::Rect> faces;
    int frameCounter = 0;

    float smoothGrasp = 0.0f;
    float smoothTwist = 0.0f;
    float smoothPresence = 0.0f;
    cv::Point2f smoothTarget(0.0f, 0.0f);
    std::vector<cv::Point2f> smoothLandmarks;
    cv::Rect trackingRoi;
    int lostFrames = 0;
    int validStreak = 0;
    int searchIndex = 0;
    bool roiReady = false;
    bool trackingLocked = false;

    double lastTime = glfwGetTime();

    while (!glfwWindowShouldClose(window)) {
        double now = glfwGetTime();
        float dt = static_cast<float>(now - lastTime);
        lastTime = now;

        cv::Mat frame;
        bool hasFrame = cap.isOpened() && cap.read(frame) && !frame.empty();

        float currentGrasp = 0.0f;
        cv::Point2f currentTarget(0.0f, 0.0f);
        bool hasHand = false;

        if (hasFrame) {
            cv::flip(frame, frame, 1);
            ++frameCounter;

            if (faceFilterEnabled && (frameCounter % 3 == 1 || faces.empty())) {
                faces = detectFaces(faceCascade, frame);
            }

            if (!roiReady || trackingRoi.empty()) {
                trackingRoi = searchRoi(frame.size(), searchIndex++);
                roiReady = true;
            }

            HandObservation observation = inferHand(net, frame, trackingRoi);
            if (observation.valid) {
                std::vector<cv::Point2f> frameLandmarks = landmarksToFrameSpace(observation.landmarks, trackingRoi);
                bool rejectedByFace = faceFilterEnabled && overlapsFaceLikeRegion(frameLandmarks, faces, frame.size());
                bool rejectedByJump = false;
                if (trackingLocked && !smoothLandmarks.empty()) {
                    float centerJump = static_cast<float>(cv::norm(landmarkCenter(frameLandmarks) - landmarkCenter(smoothLandmarks)));
                    rejectedByJump = centerJump > std::max(120.0f, trackingRoi.width * 0.7f);
                }

                if (rejectedByFace || rejectedByJump) {
                    observation.valid = false;
                } else {
                    ++validStreak;
                    trackingLocked = trackingLocked || validStreak >= 2;
                }

                if (observation.valid && (smoothLandmarks.size() != frameLandmarks.size() || lostFrames > 8)) {
                    smoothLandmarks = frameLandmarks;
                } else if (observation.valid) {
                    for (size_t i = 0; i < smoothLandmarks.size(); ++i) {
                        smoothLandmarks[i] = smoothPoint(smoothLandmarks[i], frameLandmarks[i], 32.0f, dt);
                    }
                }

                if (observation.valid && trackingLocked) {
                    currentGrasp = computeGrasp(frameLandmarks);
                    float currentTwist = computeTwist(smoothLandmarks);
                    smoothTwist = smoothAngle(smoothTwist, currentTwist, 14.0f, dt);
                    currentTarget = computeTargetNdc(frameLandmarks, frame.size());
                    cv::Rect targetRoi = updateRoiFromLandmarks(frameLandmarks, frame.size());
                    trackingRoi = smoothRoi(trackingRoi, targetRoi, frame.size(), dt);
                    lostFrames = 0;
                    hasHand = true;

                    drawHandOverlay(frame, trackingRoi, smoothLandmarks, observation.confidence);
                }
            }

            if (!observation.valid) {
                ++lostFrames;
                validStreak = 0;
                if (lostFrames > 4) {
                    trackingLocked = false;
                }
                if (lostFrames > 18) {
                    trackingRoi = searchRoi(frame.size(), searchIndex++);
                    smoothLandmarks.clear();
                }
                drawSearchOverlay(frame, trackingRoi);
            } else if (!trackingLocked) {
                lostFrames = 0;
                drawSearchOverlay(frame, trackingRoi);
            }

            cv::imshow("AI Tracking Camera", frame);
        } else {
            ++lostFrames;
        }

        float targetGrasp = hasHand ? currentGrasp : 0.0f;
        float graspResponse = targetGrasp < smoothGrasp ? 8.0f : 5.2f;
        smoothGrasp = smoothValue(smoothGrasp, targetGrasp, graspResponse, dt);
        smoothPresence = smoothValue(smoothPresence, hasHand ? 1.0f : 0.0f, hasHand ? 16.0f : 12.0f, dt);

        float targetWeight = hasHand ? (0.35f + currentGrasp * 0.65f) : 0.0f;
        cv::Point2f desiredTarget = currentTarget * targetWeight;
        smoothTarget = smoothPoint(smoothTarget, desiredTarget, hasHand ? 14.0f : 9.0f, dt);

        glClearColor(0.02f, 0.02f, 0.05f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(shaderProgram);

        glUniform1f(timeLoc, static_cast<float>(now));
        glUniform2f(targetLoc, smoothTarget.x, smoothTarget.y);
        glUniform1f(graspLoc, smoothGrasp);
        glUniform1f(twistLoc, smoothTwist);
        glUniform1f(presenceLoc, smoothPresence);

        glBindVertexArray(VAO);
        glDrawArrays(GL_POINTS, 0, kParticleCount);

        glfwSwapBuffers(window);
        glfwPollEvents();

        if (cv::waitKey(1) == 27 || glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
            glfwSetWindowShouldClose(window, true);
        }
    }

    cap.release();
    cv::destroyAllWindows();
    glDeleteBuffers(1, &VBO);
    glDeleteVertexArrays(1, &VAO);
    glDeleteProgram(shaderProgram);
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
