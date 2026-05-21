#include <boost/asio.hpp>
#include <boost/beast.hpp>
#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>
#include <curl/curl.h>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace beast = boost::beast;
namespace http = beast::http;
namespace net = boost::asio;
namespace pt = boost::property_tree;
using tcp = net::ip::tcp;
using Clock = std::chrono::steady_clock;

struct Config {
    std::string rtspUrl = "rtsp://admin:password@192.168.1.64:554/media/video1";
    std::string httpHost = "0.0.0.0";
    int httpPort = 8080;
    std::string webRoot = "web";
    std::string dataDir = "data";
    int cameraReadIntervalMs = 500;
    int cameraFlushFrames = 6;
    std::string yoloModel = "models/yolov8_plate.onnx";
    int yoloInputSize = 640;
    float yoloConfidence = 0.45f;
    float yoloNms = 0.45f;
    int onnxThreads = 2;
    int ocrIntervalMs = 500;
    int ocrMinSleepMs = 150;
    float ocrMinConfidence = 0.70f;
    bool debugLpr = false;
    bool saveDebugCrops = false;
    std::string debugDir = "data/debug";
    std::string paddleOcrUrl = "http://127.0.0.1:8868/ocr";
    int paddleOcrTimeoutMs = 1500;
    int paddleOcrJpegQuality = 90;
    int mjpegQuality = 78;
    int mjpegFps = 4;
    int mjpegMaxWidth = 960;
    int snapshotIntervalMs = 1000;
    int frameWidth = 1920;
    int frameHeight = 1080;
    std::string relayOpenUrl;
    std::string relayBlockUrl;
    int relayTimeoutMs = 1200;
    int relayCooldownMs = 5000;
    bool openUnknown = false;
};

static std::string trim(std::string s) {
    auto notSpace = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), notSpace));
    s.erase(std::find_if(s.rbegin(), s.rend(), notSpace).base(), s.end());
    return s;
}

static bool parseBool(const std::string& value) {
    std::string v = value;
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return std::tolower(c); });
    return v == "1" || v == "true" || v == "yes" || v == "on";
}

static Config loadConfig(const std::string& path) {
    Config cfg;
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Config file not found, using defaults: " << path << "\n";
        return cfg;
    }

    std::string line;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        auto pos = line.find('=');
        if (pos == std::string::npos) {
            continue;
        }
        auto key = trim(line.substr(0, pos));
        auto value = trim(line.substr(pos + 1));
        if (!value.empty() && value.front() == '"' && value.back() == '"') {
            value = value.substr(1, value.size() - 2);
        }

        if (key == "RTSP_URL") cfg.rtspUrl = value;
        else if (key == "HTTP_HOST") cfg.httpHost = value;
        else if (key == "HTTP_PORT") cfg.httpPort = std::stoi(value);
        else if (key == "WEB_ROOT") cfg.webRoot = value;
        else if (key == "DATA_DIR") cfg.dataDir = value;
        else if (key == "CAMERA_READ_INTERVAL_MS") cfg.cameraReadIntervalMs = std::stoi(value);
        else if (key == "CAMERA_FLUSH_FRAMES") cfg.cameraFlushFrames = std::stoi(value);
        else if (key == "YOLOV8_MODEL") cfg.yoloModel = value;
        else if (key == "YOLOV8_INPUT_SIZE") cfg.yoloInputSize = std::stoi(value);
        else if (key == "YOLOV8_CONFIDENCE") cfg.yoloConfidence = std::stof(value);
        else if (key == "YOLOV8_NMS") cfg.yoloNms = std::stof(value);
        else if (key == "ONNX_THREADS") cfg.onnxThreads = std::stoi(value);
        else if (key == "OCR_INTERVAL_MS") cfg.ocrIntervalMs = std::stoi(value);
        else if (key == "OCR_MIN_SLEEP_MS") cfg.ocrMinSleepMs = std::stoi(value);
        else if (key == "OCR_MIN_CONFIDENCE") cfg.ocrMinConfidence = std::stof(value);
        else if (key == "DEBUG_LPR") cfg.debugLpr = parseBool(value);
        else if (key == "SAVE_DEBUG_CROPS") cfg.saveDebugCrops = parseBool(value);
        else if (key == "DEBUG_DIR") cfg.debugDir = value;
        else if (key == "PADDLEOCR_URL") cfg.paddleOcrUrl = value;
        else if (key == "PADDLEOCR_TIMEOUT_MS") cfg.paddleOcrTimeoutMs = std::stoi(value);
        else if (key == "PADDLEOCR_JPEG_QUALITY") cfg.paddleOcrJpegQuality = std::stoi(value);
        else if (key == "MJPEG_QUALITY") cfg.mjpegQuality = std::stoi(value);
        else if (key == "MJPEG_FPS") cfg.mjpegFps = std::stoi(value);
        else if (key == "MJPEG_MAX_WIDTH") cfg.mjpegMaxWidth = std::stoi(value);
        else if (key == "SNAPSHOT_INTERVAL_MS") cfg.snapshotIntervalMs = std::stoi(value);
        else if (key == "FRAME_WIDTH") cfg.frameWidth = std::stoi(value);
        else if (key == "FRAME_HEIGHT") cfg.frameHeight = std::stoi(value);
        else if (key == "RELAY_OPEN_URL") cfg.relayOpenUrl = value;
        else if (key == "RELAY_BLOCK_URL") cfg.relayBlockUrl = value;
        else if (key == "RELAY_TIMEOUT_MS") cfg.relayTimeoutMs = std::stoi(value);
        else if (key == "RELAY_COOLDOWN_MS") cfg.relayCooldownMs = std::stoi(value);
        else if (key == "OPEN_UNKNOWN") cfg.openUnknown = parseBool(value);
    }
    return cfg;
}

static std::string jsonEscape(const std::string& s) {
    std::ostringstream out;
    for (char c : s) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(static_cast<unsigned char>(c));
                } else {
                    out << c;
                }
        }
    }
    return out.str();
}

static size_t appendCurlResponse(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* text = static_cast<std::string*>(userdata);
    text->append(ptr, size * nmemb);
    return size * nmemb;
}

static std::string nowIso() {
    auto now = std::chrono::system_clock::now();
    auto t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    std::ostringstream out;
    out << std::put_time(&tm, "%Y-%m-%dT%H:%M:%S%z");
    return out.str();
}

static std::string normalizePlate(const std::string& raw) {
    std::string out;
    for (unsigned char c : raw) {
        if (std::isalnum(c)) {
            out.push_back(static_cast<char>(std::toupper(c)));
        }
    }
    return out;
}

static std::string urlDecode(std::string_view text) {
    std::string out;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '%' && i + 2 < text.size()) {
            auto hex = std::string(text.substr(i + 1, 2));
            out.push_back(static_cast<char>(std::strtol(hex.c_str(), nullptr, 16)));
            i += 2;
        } else if (text[i] == '+') {
            out.push_back(' ');
        } else {
            out.push_back(text[i]);
        }
    }
    return out;
}

struct Event {
    std::string ts;
    std::string plate;
    int confidence = 0;
    std::string action;
    std::string source;
};

class Storage {
public:
    explicit Storage(std::string dataDir) : dataDir_(std::move(dataDir)) {
        std::filesystem::create_directories(dataDir_);
        loadList("whitelist.txt", whitelist_);
        loadList("blocklist.txt", blocklist_);
        loadRoi();
        loadRecentEvents();
    }

    bool isWhitelisted(const std::string& plate) const {
        std::lock_guard<std::mutex> lock(mu_);
        return whitelist_.count(plate) > 0;
    }

    bool isBlocked(const std::string& plate) const {
        std::lock_guard<std::mutex> lock(mu_);
        return blocklist_.count(plate) > 0;
    }

    void addPlate(const std::string& type, const std::string& plate) {
        auto clean = normalizePlate(plate);
        if (clean.empty()) return;
        std::lock_guard<std::mutex> lock(mu_);
        auto& set = type == "block" ? blocklist_ : whitelist_;
        set.insert(clean);
        saveListLocked(type == "block" ? "blocklist.txt" : "whitelist.txt", set);
    }

    void removePlate(const std::string& type, const std::string& plate) {
        auto clean = normalizePlate(plate);
        std::lock_guard<std::mutex> lock(mu_);
        auto& set = type == "block" ? blocklist_ : whitelist_;
        set.erase(clean);
        saveListLocked(type == "block" ? "blocklist.txt" : "whitelist.txt", set);
    }

    std::vector<cv::Point2f> roi() const {
        std::lock_guard<std::mutex> lock(mu_);
        return roi_;
    }

    void setRoi(std::vector<cv::Point2f> points) {
        for (auto& p : points) {
            p.x = std::clamp(p.x, 0.0f, 1.0f);
            p.y = std::clamp(p.y, 0.0f, 1.0f);
        }
        std::lock_guard<std::mutex> lock(mu_);
        roi_ = std::move(points);
        saveRoiLocked();
    }

    void appendEvent(const Event& ev) {
        std::lock_guard<std::mutex> lock(mu_);
        recent_.push_front(ev);
        while (recent_.size() > 80) recent_.pop_back();
        ++totalEvents_;
        if (ev.action == "open") ++openedEvents_;
        if (ev.action == "block") ++blockedEvents_;
        if (ev.action == "unknown") ++unknownEvents_;

        std::ofstream out(path("events.jsonl"), std::ios::app);
        out << eventJson(ev) << "\n";
    }

    std::string stateJson(bool cameraConnected, int streamWidth, int streamHeight) const {
        std::lock_guard<std::mutex> lock(mu_);
        std::ostringstream out;
        out << "{";
        out << "\"cameraConnected\":" << (cameraConnected ? "true" : "false") << ",";
        out << "\"streamWidth\":" << streamWidth << ",";
        out << "\"streamHeight\":" << streamHeight << ",";
        out << "\"stats\":{\"total\":" << totalEvents_
            << ",\"opened\":" << openedEvents_
            << ",\"blocked\":" << blockedEvents_
            << ",\"unknown\":" << unknownEvents_ << "},";
        out << "\"roi\":" << roiJsonLocked() << ",";
        out << "\"whitelist\":" << setJsonLocked(whitelist_) << ",";
        out << "\"blocklist\":" << setJsonLocked(blocklist_) << ",";
        out << "\"events\":[";
        for (size_t i = 0; i < recent_.size(); ++i) {
            if (i) out << ",";
            out << eventJson(recent_[i]);
        }
        out << "]}";
        return out.str();
    }

private:
    std::filesystem::path path(const std::string& file) const {
        return std::filesystem::path(dataDir_) / file;
    }

    void loadList(const std::string& file, std::unordered_set<std::string>& set) {
        std::ifstream in(path(file));
        std::string line;
        while (std::getline(in, line)) {
            auto plate = normalizePlate(line);
            if (!plate.empty()) set.insert(plate);
        }
    }

    void saveListLocked(const std::string& file, const std::unordered_set<std::string>& set) {
        std::vector<std::string> values(set.begin(), set.end());
        std::sort(values.begin(), values.end());
        std::ofstream out(path(file), std::ios::trunc);
        for (const auto& value : values) out << value << "\n";
    }

    void loadRoi() {
        std::ifstream in(path("roi.json"));
        if (!in) {
            roi_ = {{0.18f, 0.48f}, {0.82f, 0.48f}, {0.82f, 0.72f}, {0.18f, 0.72f}};
            return;
        }
        try {
            pt::ptree root;
            pt::read_json(in, root);
            roi_.clear();
            for (const auto& item : root.get_child("points")) {
                roi_.push_back({item.second.get<float>("x"), item.second.get<float>("y")});
            }
        } catch (...) {
            roi_ = {{0.18f, 0.48f}, {0.82f, 0.48f}, {0.82f, 0.72f}, {0.18f, 0.72f}};
        }
    }

    void saveRoiLocked() {
        std::ofstream out(path("roi.json"), std::ios::trunc);
        out << "{\"points\":" << roiJsonLocked() << "}\n";
    }

    void loadRecentEvents() {
        std::ifstream in(path("events.jsonl"));
        std::string line;
        std::deque<std::string> tail;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            ++totalEvents_;
            try {
                std::istringstream ss(line);
                pt::ptree root;
                pt::read_json(ss, root);
                auto action = root.get<std::string>("action", "");
                if (action == "open") ++openedEvents_;
                if (action == "block") ++blockedEvents_;
                if (action == "unknown") ++unknownEvents_;
            } catch (...) {
            }
            tail.push_back(line);
            while (tail.size() > 80) tail.pop_front();
        }
        for (auto it = tail.rbegin(); it != tail.rend(); ++it) {
            try {
                std::istringstream ss(*it);
                pt::ptree root;
                pt::read_json(ss, root);
                Event ev;
                ev.ts = root.get<std::string>("ts", "");
                ev.plate = root.get<std::string>("plate", "");
                ev.confidence = root.get<int>("confidence", 0);
                ev.action = root.get<std::string>("action", "");
                ev.source = root.get<std::string>("source", "");
                recent_.push_back(ev);
            } catch (...) {
            }
        }
    }

    std::string roiJsonLocked() const {
        std::ostringstream out;
        out << "[";
        for (size_t i = 0; i < roi_.size(); ++i) {
            if (i) out << ",";
            out << "{\"x\":" << roi_[i].x << ",\"y\":" << roi_[i].y << "}";
        }
        out << "]";
        return out.str();
    }

    std::string setJsonLocked(const std::unordered_set<std::string>& set) const {
        std::vector<std::string> values(set.begin(), set.end());
        std::sort(values.begin(), values.end());
        std::ostringstream out;
        out << "[";
        for (size_t i = 0; i < values.size(); ++i) {
            if (i) out << ",";
            out << "\"" << jsonEscape(values[i]) << "\"";
        }
        out << "]";
        return out.str();
    }

    static std::string eventJson(const Event& ev) {
        std::ostringstream out;
        out << "{\"ts\":\"" << jsonEscape(ev.ts)
            << "\",\"plate\":\"" << jsonEscape(ev.plate)
            << "\",\"confidence\":" << ev.confidence
            << ",\"action\":\"" << jsonEscape(ev.action)
            << "\",\"source\":\"" << jsonEscape(ev.source) << "\"}";
        return out.str();
    }

    std::string dataDir_;
    mutable std::mutex mu_;
    std::unordered_set<std::string> whitelist_;
    std::unordered_set<std::string> blocklist_;
    std::vector<cv::Point2f> roi_;
    std::deque<Event> recent_;
    int totalEvents_ = 0;
    int openedEvents_ = 0;
    int blockedEvents_ = 0;
    int unknownEvents_ = 0;
};

class RelayClient {
public:
    explicit RelayClient(Config cfg) : cfg_(std::move(cfg)) {
        curl_global_init(CURL_GLOBAL_DEFAULT);
    }

    ~RelayClient() {
        curl_global_cleanup();
    }

    bool open(const std::string& source) {
        (void)source;
        return trigger(cfg_.relayOpenUrl);
    }

    bool blockSignal() {
        if (cfg_.relayBlockUrl.empty()) return true;
        return trigger(cfg_.relayBlockUrl);
    }

private:
    bool trigger(const std::string& url) {
        if (url.empty()) return false;
        std::lock_guard<std::mutex> lock(mu_);
        auto now = Clock::now();
        if (now - lastTrigger_ < std::chrono::milliseconds(cfg_.relayCooldownMs)) {
            return false;
        }

        CURL* curl = curl_easy_init();
        if (!curl) return false;
        curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, cfg_.relayTimeoutMs);
        curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
        auto code = curl_easy_perform(curl);
        curl_easy_cleanup(curl);
        if (code == CURLE_OK) {
            lastTrigger_ = now;
            return true;
        }
        std::cerr << "Relay HTTP failed: " << curl_easy_strerror(code) << "\n";
        return false;
    }

    Config cfg_;
    std::mutex mu_;
    Clock::time_point lastTrigger_ = Clock::now() - std::chrono::hours(1);
};

class CameraWorker {
public:
    explicit CameraWorker(Config cfg) : cfg_(std::move(cfg)) {}

    void start() {
        running_ = true;
        thread_ = std::thread([this] { run(); });
    }

    void stop() {
        running_ = false;
        if (thread_.joinable()) thread_.join();
    }

    cv::Mat frame() const {
        std::lock_guard<std::mutex> lock(mu_);
        return latest_.clone();
    }

    bool connected() const {
        return connected_;
    }

    int width() const {
        std::lock_guard<std::mutex> lock(mu_);
        return latest_.empty() ? cfg_.frameWidth : latest_.cols;
    }

    int height() const {
        std::lock_guard<std::mutex> lock(mu_);
        return latest_.empty() ? cfg_.frameHeight : latest_.rows;
    }

private:
    void run() {
        cv::VideoCapture cap;
        while (running_) {
            if (!cap.isOpened()) {
                connected_ = false;
                cap.open(cfg_.rtspUrl, cv::CAP_FFMPEG);
                if (!cap.isOpened()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
                    continue;
                }
                cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
                connected_ = true;
            }

            for (int i = 0; i < cfg_.cameraFlushFrames; ++i) {
                if (!cap.grab()) {
                    cap.release();
                    connected_ = false;
                    break;
                }
            }
            if (!connected_) {
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                continue;
            }

            cv::Mat frame;
            if (!cap.read(frame) || frame.empty()) {
                cap.release();
                connected_ = false;
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                continue;
            }

            {
                std::lock_guard<std::mutex> lock(mu_);
                latest_ = std::move(frame);
            }
            if (cfg_.cameraReadIntervalMs > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.cameraReadIntervalMs));
            }
        }
    }

    Config cfg_;
    mutable std::mutex mu_;
    cv::Mat latest_;
    std::atomic<bool> running_{false};
    std::atomic<bool> connected_{false};
    std::thread thread_;
};

struct OcrResult {
    std::string plate;
    float confidence = 0.0f;
};

struct Detection {
    cv::Rect box;
    float confidence = 0.0f;
};

static cv::Mat roiCrop(const cv::Mat& frame, const std::vector<cv::Point2f>& roi) {
    if (roi.size() < 3) return frame;
    std::vector<cv::Point> points;
    points.reserve(roi.size());
    for (const auto& p : roi) {
        points.push_back({int(p.x * frame.cols), int(p.y * frame.rows)});
    }
    auto rect = cv::boundingRect(points) & cv::Rect(0, 0, frame.cols, frame.rows);
    if (rect.empty()) return frame;

    cv::Mat mask = cv::Mat::zeros(frame.size(), CV_8UC1);
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{points}, cv::Scalar(255));
    cv::Mat selected;
    frame.copyTo(selected, mask);
    return selected(rect).clone();
}

class YoloV8PlateDetector {
public:
    explicit YoloV8PlateDetector(const Config& cfg)
        : env_(ORT_LOGGING_LEVEL_WARNING, "pi-lpr-yolov8"),
          inputSize_(cfg.yoloInputSize),
          confidenceThreshold_(cfg.yoloConfidence),
          nmsThreshold_(cfg.yoloNms),
          debug_(cfg.debugLpr) {
        if (!std::filesystem::exists(cfg.yoloModel)) {
            std::cerr << "YOLOv8 model not found: " << cfg.yoloModel << "\n";
            return;
        }
        try {
            sessionOptions_.SetIntraOpNumThreads(std::max(1, cfg.onnxThreads));
            sessionOptions_.SetInterOpNumThreads(1);
            sessionOptions_.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            sessionOptions_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            session_ = std::make_unique<Ort::Session>(env_, cfg.yoloModel.c_str(), sessionOptions_);
            loadIoNames();
            ready_ = session_ && !inputNames_.empty() && !outputNames_.empty();
        } catch (const Ort::Exception& e) {
            std::cerr << "YOLOv8 ONNX Runtime load failed: " << e.what() << "\n";
            ready_ = false;
        }
    }

    bool ready() const {
        return ready_;
    }

    std::optional<Detection> detectBest(const cv::Mat& image) {
        if (!ready_ || image.empty()) return std::nullopt;

        float scale = 1.0f;
        int padX = 0;
        int padY = 0;
        cv::Mat input = letterbox(image, scale, padX, padY);

        cv::Mat rgb;
        cv::cvtColor(input, rgb, cv::COLOR_BGR2RGB);
        rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

        const int area = inputSize_ * inputSize_;
        std::vector<float> inputTensorValues(3 * area);
        std::vector<cv::Mat> channels = {
            cv::Mat(inputSize_, inputSize_, CV_32F, inputTensorValues.data()),
            cv::Mat(inputSize_, inputSize_, CV_32F, inputTensorValues.data() + area),
            cv::Mat(inputSize_, inputSize_, CV_32F, inputTensorValues.data() + area * 2)
        };
        cv::split(rgb, channels);

        std::array<int64_t, 4> inputShape{1, 3, inputSize_, inputSize_};
        auto memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto inputTensor = Ort::Value::CreateTensor<float>(
            memoryInfo,
            inputTensorValues.data(),
            inputTensorValues.size(),
            inputShape.data(),
            inputShape.size());

        std::vector<Ort::Value> outputs;
        try {
            outputs = session_->Run(
                Ort::RunOptions{nullptr},
                inputNamePtrs_.data(),
                &inputTensor,
                1,
                outputNamePtrs_.data(),
                outputNamePtrs_.size());
        } catch (const Ort::Exception& e) {
            std::cerr << "YOLOv8 ONNX Runtime inference failed: " << e.what() << "\n";
            return std::nullopt;
        }
        if (outputs.empty()) return std::nullopt;

        auto info = outputs[0].GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        if (shape.size() != 2 && shape.size() != 3) return std::nullopt;
        const float* data = outputs[0].GetTensorData<float>();

        int proposals = 0;
        int attrs = 0;
        bool transposed = false;
        if (shape.size() == 3) {
            int dim1 = static_cast<int>(shape[1]);
            int dim2 = static_cast<int>(shape[2]);
            transposed = dim1 < dim2;
            proposals = transposed ? dim2 : dim1;
            attrs = transposed ? dim1 : dim2;
        } else {
            proposals = static_cast<int>(shape[0]);
            attrs = static_cast<int>(shape[1]);
        }
        if (proposals <= 0 || attrs < 5) return std::nullopt;
        if (debug_ && !shapeLogged_) {
            std::ostringstream ss;
            ss << "YOLO output shape:";
            for (auto dim : shape) ss << " " << dim;
            ss << ", proposals=" << proposals << ", attrs=" << attrs;
            std::cerr << ss.str() << "\n";
            shapeLogged_ = true;
        }

        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        auto valueAt = [&](int proposal, int attr) {
            if (shape.size() == 3 && transposed) {
                return data[attr * proposals + proposal];
            }
            return data[proposal * attrs + attr];
        };

        for (int i = 0; i < proposals; ++i) {
            float score = valueAt(i, 4);

            if (attrs > 5) {
                score = 0.0f;
                for (int c = 4; c < attrs; ++c) {
                    score = std::max(score, valueAt(i, c));
                }
            }
            if (score < confidenceThreshold_) continue;

            cv::Rect box;
            if (attrs == 6 && valueAt(i, 2) > valueAt(i, 0) && valueAt(i, 3) > valueAt(i, 1)) {
                float x1 = (valueAt(i, 0) - padX) / scale;
                float y1 = (valueAt(i, 1) - padY) / scale;
                float x2 = (valueAt(i, 2) - padX) / scale;
                float y2 = (valueAt(i, 3) - padY) / scale;
                box = cv::Rect{
                    int(std::round(x1)),
                    int(std::round(y1)),
                    int(std::round(x2 - x1)),
                    int(std::round(y2 - y1))
                };
            } else {
                float cx = (valueAt(i, 0) - padX) / scale;
                float cy = (valueAt(i, 1) - padY) / scale;
                float w = valueAt(i, 2) / scale;
                float h = valueAt(i, 3) / scale;
                box = cv::Rect{
                    int(std::round(cx - w / 2.0f)),
                    int(std::round(cy - h / 2.0f)),
                    int(std::round(w)),
                    int(std::round(h))
                };
            }
            box &= cv::Rect(0, 0, image.cols, image.rows);
            if (box.area() < 80) continue;
            boxes.push_back(box);
            scores.push_back(score);
        }
        if (debug_) {
            ++debugFrames_;
            debugBoxes_ += static_cast<int>(boxes.size());
            if (Clock::now() - lastDebugLog_ > std::chrono::seconds(10)) {
                std::cerr << "YOLO diag: frames=" << debugFrames_
                          << ", boxes_before_nms=" << debugBoxes_
                          << ", threshold=" << confidenceThreshold_ << "\n";
                debugFrames_ = 0;
                debugBoxes_ = 0;
                lastDebugLog_ = Clock::now();
            }
        }

        std::vector<int> keep = nms(boxes, scores);
        if (keep.empty()) return std::nullopt;

        int best = keep.front();
        for (int idx : keep) {
            if (scores[idx] > scores[best]) best = idx;
        }
        return Detection{boxes[best], scores[best]};
    }

private:
    void loadIoNames() {
        size_t inputCount = session_->GetInputCount();
        size_t outputCount = session_->GetOutputCount();
        for (size_t i = 0; i < inputCount; ++i) {
            auto name = session_->GetInputNameAllocated(i, allocator_);
            inputNames_.emplace_back(name.get());
        }
        for (size_t i = 0; i < outputCount; ++i) {
            auto name = session_->GetOutputNameAllocated(i, allocator_);
            outputNames_.emplace_back(name.get());
        }
        refreshNamePointers();
    }

    void refreshNamePointers() {
        inputNamePtrs_.clear();
        outputNamePtrs_.clear();
        for (const auto& name : inputNames_) inputNamePtrs_.push_back(name.c_str());
        for (const auto& name : outputNames_) outputNamePtrs_.push_back(name.c_str());
    }

    static float iou(const cv::Rect& a, const cv::Rect& b) {
        int intersection = (a & b).area();
        int unionArea = a.area() + b.area() - intersection;
        if (unionArea <= 0) return 0.0f;
        return static_cast<float>(intersection) / static_cast<float>(unionArea);
    }

    std::vector<int> nms(const std::vector<cv::Rect>& boxes, const std::vector<float>& scores) const {
        std::vector<int> order(boxes.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return scores[a] > scores[b];
        });

        std::vector<int> keep;
        std::vector<bool> suppressed(boxes.size(), false);
        for (int idx : order) {
            if (suppressed[idx]) continue;
            keep.push_back(idx);
            for (int other : order) {
                if (other == idx || suppressed[other]) continue;
                if (iou(boxes[idx], boxes[other]) > nmsThreshold_) {
                    suppressed[other] = true;
                }
            }
        }
        return keep;
    }

    cv::Mat letterbox(const cv::Mat& image, float& scale, int& padX, int& padY) const {
        scale = std::min(float(inputSize_) / float(image.cols), float(inputSize_) / float(image.rows));
        int resizedW = std::max(1, int(std::round(image.cols * scale)));
        int resizedH = std::max(1, int(std::round(image.rows * scale)));
        padX = (inputSize_ - resizedW) / 2;
        padY = (inputSize_ - resizedH) / 2;

        cv::Mat resized;
        cv::resize(image, resized, cv::Size(resizedW, resizedH));
        cv::Mat canvas(inputSize_, inputSize_, image.type(), cv::Scalar(114, 114, 114));
        resized.copyTo(canvas(cv::Rect(padX, padY, resizedW, resizedH)));
        return canvas;
    }

    Ort::Env env_;
    Ort::SessionOptions sessionOptions_;
    Ort::AllocatorWithDefaultOptions allocator_;
    std::unique_ptr<Ort::Session> session_;
    std::vector<std::string> inputNames_;
    std::vector<std::string> outputNames_;
    std::vector<const char*> inputNamePtrs_;
    std::vector<const char*> outputNamePtrs_;
    int inputSize_;
    float confidenceThreshold_;
    float nmsThreshold_;
    bool debug_ = false;
    bool shapeLogged_ = false;
    int debugFrames_ = 0;
    int debugBoxes_ = 0;
    Clock::time_point lastDebugLog_ = Clock::now();
    bool ready_ = false;
};

class PaddleOcrClient {
public:
    explicit PaddleOcrClient(Config cfg) : cfg_(std::move(cfg)) {}

    std::optional<OcrResult> recognize(const cv::Mat& plateImage) {
        if (cfg_.paddleOcrUrl.empty() || plateImage.empty()) return std::nullopt;

        cv::Mat prepared = plateImage;
        if (prepared.cols < 240) {
            double scale = 240.0 / std::max(1, prepared.cols);
            cv::resize(prepared, prepared, cv::Size(), scale, scale, cv::INTER_CUBIC);
        }

        std::vector<unsigned char> jpg;
        std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, cfg_.paddleOcrJpegQuality};
        if (!cv::imencode(".jpg", prepared, jpg, params)) return std::nullopt;

        std::string response;
        CURL* curl = curl_easy_init();
        if (!curl) return std::nullopt;

        struct curl_slist* headers = nullptr;
        headers = curl_slist_append(headers, "Content-Type: image/jpeg");
        curl_easy_setopt(curl, CURLOPT_URL, cfg_.paddleOcrUrl.c_str());
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
        curl_easy_setopt(curl, CURLOPT_POST, 1L);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, reinterpret_cast<const char*>(jpg.data()));
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(jpg.size()));
        curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, cfg_.paddleOcrTimeoutMs);
        curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, appendCurlResponse);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
        CURLcode code = curl_easy_perform(curl);
        curl_slist_free_all(headers);
        curl_easy_cleanup(curl);

        if (code != CURLE_OK) {
            std::cerr << "PaddleOCR HTTP failed: " << curl_easy_strerror(code) << "\n";
            return std::nullopt;
        }
        return parseResponse(response);
    }

private:
    static std::optional<std::string> findText(const pt::ptree& tree) {
        for (const auto& key : {"plate", "text", "rec_text", "label"}) {
            auto value = tree.get_optional<std::string>(key);
            if (value && !value->empty()) return *value;
        }
        for (const auto& child : tree) {
            auto value = findText(child.second);
            if (value) return value;
        }
        return std::nullopt;
    }

    static std::optional<float> findConfidence(const pt::ptree& tree) {
        for (const auto& key : {"confidence", "score", "rec_score", "prob"}) {
            auto value = tree.get_optional<float>(key);
            if (value) return *value > 1.0f ? *value / 100.0f : *value;
        }
        for (const auto& child : tree) {
            auto value = findConfidence(child.second);
            if (value) return value;
        }
        return std::nullopt;
    }

    std::optional<OcrResult> parseResponse(const std::string& response) {
        try {
            std::istringstream ss(response);
            pt::ptree root;
            pt::read_json(ss, root);
            auto text = findText(root);
            if (!text) return std::nullopt;
            OcrResult result;
            result.plate = normalizePlate(*text);
            result.confidence = findConfidence(root).value_or(1.0f);
            if (result.plate.empty()) return std::nullopt;
            return result;
        } catch (const std::exception& e) {
            std::cerr << "PaddleOCR JSON parse failed: " << e.what() << "\n";
            return std::nullopt;
        }
    }

    Config cfg_;
};

static cv::Mat cropWithMargin(const cv::Mat& image, cv::Rect box, float margin) {
    int growX = int(std::round(box.width * margin));
    int growY = int(std::round(box.height * margin));
    box.x -= growX;
    box.y -= growY;
    box.width += growX * 2;
    box.height += growY * 2;
    box &= cv::Rect(0, 0, image.cols, image.rows);
    if (box.empty()) return {};
    return image(box).clone();
}

class LprProcessor {
public:
    LprProcessor(Config cfg, CameraWorker& camera, Storage& storage, RelayClient& relay)
        : cfg_(std::move(cfg)),
          camera_(camera),
          storage_(storage),
          relay_(relay),
          detector_(cfg_),
          ocr_(cfg_) {}

    void start() {
        running_ = true;
        thread_ = std::thread([this] { run(); });
    }

    void stop() {
        running_ = false;
        if (thread_.joinable()) thread_.join();
    }

private:
    void logDiag(std::chrono::milliseconds elapsed) {
        if (!cfg_.debugLpr) return;
        ++diagLoops_;
        diagElapsedMs_ += static_cast<int>(elapsed.count());
        auto now = Clock::now();
        if (now - lastDiagLog_ < std::chrono::seconds(10)) return;

        int avg = diagLoops_ > 0 ? diagElapsedMs_ / diagLoops_ : 0;
        std::cerr << "LPR diag: loops=" << diagLoops_
                  << ", avg_ms=" << avg
                  << ", no_frame=" << diagNoFrame_
                  << ", no_detection=" << diagNoDetection_
                  << ", detections=" << diagDetections_
                  << ", ocr_fail=" << diagOcrFail_
                  << ", low_conf=" << diagLowConf_
                  << ", accepted=" << diagAccepted_ << "\n";
        diagLoops_ = 0;
        diagElapsedMs_ = 0;
        diagNoFrame_ = 0;
        diagNoDetection_ = 0;
        diagDetections_ = 0;
        diagOcrFail_ = 0;
        diagLowConf_ = 0;
        diagAccepted_ = 0;
        lastDiagLog_ = now;
    }

    void run() {
        if (!detector_.ready()) {
            std::cerr << "YOLOv8 detector is not ready. Check YOLOV8_MODEL.\n";
        }

        while (running_) {
            auto start = Clock::now();
            cv::Mat frame = camera_.frame();
            if (!frame.empty() && detector_.ready()) {
                auto result = recognizePlate(frame);
                if (result && result->confidence >= cfg_.ocrMinConfidence && result->plate.size() >= 4) {
                    ++diagAccepted_;
                    handlePlate(*result);
                } else if (result) {
                    ++diagLowConf_;
                }
            } else if (frame.empty()) {
                ++diagNoFrame_;
            }
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start);
            auto wait = std::chrono::milliseconds(cfg_.ocrIntervalMs) - elapsed;
            logDiag(elapsed);
            auto minSleep = std::chrono::milliseconds(std::max(0, cfg_.ocrMinSleepMs));
            auto sleepFor = wait.count() > 0 ? std::max(wait, minSleep) : minSleep;
            if (sleepFor.count() > 0) std::this_thread::sleep_for(sleepFor);
        }
    }

    std::optional<OcrResult> recognizePlate(const cv::Mat& frame) {
        cv::Mat roiImage = roiCrop(frame, storage_.roi());
        if (cfg_.saveDebugCrops && !roiImage.empty()) {
            std::filesystem::create_directories(cfg_.debugDir);
            cv::imwrite((std::filesystem::path(cfg_.debugDir) / "latest_roi.jpg").string(), roiImage);
        }
        auto detection = detector_.detectBest(roiImage);
        if (!detection) {
            ++diagNoDetection_;
            return std::nullopt;
        }
        ++diagDetections_;

        cv::Mat plate = cropWithMargin(roiImage, detection->box, 0.12f);
        if (cfg_.saveDebugCrops && !plate.empty()) {
            std::filesystem::create_directories(cfg_.debugDir);
            cv::imwrite((std::filesystem::path(cfg_.debugDir) / "latest_plate.jpg").string(), plate);
        }
        auto ocrResult = ocr_.recognize(plate);
        if (!ocrResult) {
            ++diagOcrFail_;
            return std::nullopt;
        }
        if (cfg_.debugLpr) {
            std::cerr << "PaddleOCR result: plate=" << ocrResult->plate
                      << ", confidence=" << ocrResult->confidence << "\n";
        }

        return ocrResult;
    }

    void handlePlate(const OcrResult& result) {
        auto now = Clock::now();
        {
            std::lock_guard<std::mutex> lock(lastMu_);
            if (result.plate == lastPlate_ && now - lastSeen_ < std::chrono::seconds(8)) {
                return;
            }
            lastPlate_ = result.plate;
            lastSeen_ = now;
        }

        Event ev;
        ev.ts = nowIso();
        ev.plate = result.plate;
        ev.confidence = int(std::round(result.confidence * 100.0f));
        ev.source = "yolov8+paddleocr";

        if (storage_.isBlocked(result.plate)) {
            ev.action = "block";
            relay_.blockSignal();
        } else if (storage_.isWhitelisted(result.plate) || cfg_.openUnknown) {
            ev.action = "open";
            relay_.open("ocr");
        } else {
            ev.action = "unknown";
        }
        storage_.appendEvent(ev);
    }

    Config cfg_;
    CameraWorker& camera_;
    Storage& storage_;
    RelayClient& relay_;
    YoloV8PlateDetector detector_;
    PaddleOcrClient ocr_;
    std::atomic<bool> running_{false};
    std::thread thread_;
    std::mutex lastMu_;
    std::string lastPlate_;
    Clock::time_point lastSeen_ = Clock::now() - std::chrono::hours(1);
    int diagLoops_ = 0;
    int diagElapsedMs_ = 0;
    int diagNoFrame_ = 0;
    int diagNoDetection_ = 0;
    int diagDetections_ = 0;
    int diagOcrFail_ = 0;
    int diagLowConf_ = 0;
    int diagAccepted_ = 0;
    Clock::time_point lastDiagLog_ = Clock::now();
};

static std::string contentType(const std::filesystem::path& path) {
    auto ext = path.extension().string();
    if (ext == ".html") return "text/html; charset=utf-8";
    if (ext == ".css") return "text/css; charset=utf-8";
    if (ext == ".js") return "application/javascript; charset=utf-8";
    if (ext == ".json") return "application/json; charset=utf-8";
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    return "application/octet-stream";
}

static std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static std::string queryValue(const std::string& query, const std::string& key) {
    size_t pos = 0;
    while (pos < query.size()) {
        auto amp = query.find('&', pos);
        auto part = query.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
        auto eq = part.find('=');
        auto k = urlDecode(eq == std::string::npos ? part : part.substr(0, eq));
        if (k == key) {
            return urlDecode(eq == std::string::npos ? "" : part.substr(eq + 1));
        }
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return "";
}

static std::vector<cv::Point2f> parseRoiBody(const std::string& body) {
    std::vector<cv::Point2f> points;
    std::istringstream ss(body);
    pt::ptree root;
    pt::read_json(ss, root);
    const pt::ptree* array = &root;
    auto child = root.get_child_optional("points");
    if (child) {
        array = &child.get();
    }
    for (const auto& item : *array) {
        points.push_back({item.second.get<float>("x"), item.second.get<float>("y")});
    }
    return points;
}

static std::pair<std::string, std::string> parseListBody(const std::string& body) {
    std::istringstream ss(body);
    pt::ptree root;
    pt::read_json(ss, root);
    return {root.get<std::string>("type", "white"), root.get<std::string>("plate", "")};
}

class WebServer {
public:
    WebServer(Config cfg, CameraWorker& camera, Storage& storage, RelayClient& relay)
        : cfg_(std::move(cfg)), camera_(camera), storage_(storage), relay_(relay) {}

    void run() {
        net::io_context ioc{1};
        tcp::endpoint endpoint{net::ip::make_address(cfg_.httpHost), static_cast<unsigned short>(cfg_.httpPort)};
        tcp::acceptor acceptor{ioc, endpoint};
        std::cout << "UI listening on http://" << cfg_.httpHost << ":" << cfg_.httpPort << "\n";

        for (;;) {
            tcp::socket socket{ioc};
            acceptor.accept(socket);
            std::thread(&WebServer::session, this, std::move(socket)).detach();
        }
    }

private:
    void session(tcp::socket socket) {
        try {
            beast::flat_buffer buffer;
            http::request<http::string_body> req;
            http::read(socket, buffer, req);
            auto target = std::string(req.target());
            if (target.rfind("/stream", 0) == 0) {
                streamMjpeg(socket);
                return;
            }
            auto res = handle(req);
            http::write(socket, res);
            beast::error_code ec;
            socket.shutdown(tcp::socket::shutdown_send, ec);
        } catch (const std::exception& e) {
            std::cerr << "HTTP session error: " << e.what() << "\n";
        }
    }

    http::response<http::string_body> makeText(http::status status, const std::string& body, const std::string& type) {
        http::response<http::string_body> res{status, 11};
        res.set(http::field::server, "pi-lpr");
        res.set(http::field::content_type, type);
        res.set(http::field::cache_control, "no-store");
        res.body() = body;
        res.prepare_payload();
        return res;
    }

    http::response<http::string_body> snapshotResponse() {
        cv::Mat frame = camera_.frame();
        if (frame.empty()) {
            return makeText(http::status::service_unavailable, "No frame", "text/plain; charset=utf-8");
        }
        if (cfg_.mjpegMaxWidth > 0 && frame.cols > cfg_.mjpegMaxWidth) {
            double scale = static_cast<double>(cfg_.mjpegMaxWidth) / static_cast<double>(frame.cols);
            cv::resize(frame, frame, cv::Size(), scale, scale, cv::INTER_AREA);
        }
        std::vector<unsigned char> jpg;
        std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, cfg_.mjpegQuality};
        cv::imencode(".jpg", frame, jpg, params);
        return makeText(http::status::ok, std::string(reinterpret_cast<const char*>(jpg.data()), jpg.size()), "image/jpeg");
    }

    http::response<http::string_body> handle(const http::request<http::string_body>& req) {
        auto target = std::string(req.target());
        auto path = target.substr(0, target.find('?'));
        auto query = target.find('?') == std::string::npos ? "" : target.substr(target.find('?') + 1);

        try {
            if (path == "/api/state" && req.method() == http::verb::get) {
                return makeText(http::status::ok,
                    storage_.stateJson(camera_.connected(), camera_.width(), camera_.height()),
                    "application/json; charset=utf-8");
            }
            if (path == "/api/config" && req.method() == http::verb::get) {
                std::ostringstream out;
                out << "{\"snapshotIntervalMs\":" << cfg_.snapshotIntervalMs << "}";
                return makeText(http::status::ok, out.str(), "application/json; charset=utf-8");
            }
            if (path == "/snapshot.jpg" && req.method() == http::verb::get) {
                return snapshotResponse();
            }
            if (path == "/api/roi" && req.method() == http::verb::post) {
                auto points = parseRoiBody(req.body());
                storage_.setRoi(std::move(points));
                return makeText(http::status::ok, "{\"ok\":true}", "application/json; charset=utf-8");
            }
            if (path == "/api/list" && req.method() == http::verb::post) {
                auto [type, plate] = parseListBody(req.body());
                storage_.addPlate(type, plate);
                return makeText(http::status::ok, "{\"ok\":true}", "application/json; charset=utf-8");
            }
            if (path == "/api/list" && req.method() == http::verb::delete_) {
                storage_.removePlate(queryValue(query, "type"), queryValue(query, "plate"));
                return makeText(http::status::ok, "{\"ok\":true}", "application/json; charset=utf-8");
            }
            if (path == "/api/relay/open" && req.method() == http::verb::post) {
                bool ok = relay_.open("manual");
                return makeText(http::status::ok, std::string("{\"ok\":") + (ok ? "true" : "false") + "}", "application/json; charset=utf-8");
            }
        } catch (const std::exception& e) {
            return makeText(http::status::bad_request, std::string("{\"error\":\"") + jsonEscape(e.what()) + "\"}", "application/json; charset=utf-8");
        }

        return serveStatic(path);
    }

    http::response<http::string_body> serveStatic(std::string path) {
        if (path == "/") path = "/index.html";
        if (path.find("..") != std::string::npos) {
            return makeText(http::status::bad_request, "Bad path", "text/plain; charset=utf-8");
        }
        std::filesystem::path file = std::filesystem::path(cfg_.webRoot) / path.substr(1);
        if (!std::filesystem::exists(file) || std::filesystem::is_directory(file)) {
            return makeText(http::status::not_found, "Not found", "text/plain; charset=utf-8");
        }
        return makeText(http::status::ok, readFile(file), contentType(file));
    }

    void streamMjpeg(tcp::socket& socket) {
        std::string header =
            "HTTP/1.1 200 OK\r\n"
            "Server: pi-lpr\r\n"
            "Cache-Control: no-cache, no-store, must-revalidate\r\n"
            "Pragma: no-cache\r\n"
            "Connection: close\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";
        net::write(socket, net::buffer(header));

        std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, cfg_.mjpegQuality};
        int frameDelayMs = 1000 / std::max(1, cfg_.mjpegFps);
        while (true) {
            cv::Mat frame = camera_.frame();
            if (!frame.empty()) {
                if (cfg_.mjpegMaxWidth > 0 && frame.cols > cfg_.mjpegMaxWidth) {
                    double scale = static_cast<double>(cfg_.mjpegMaxWidth) / static_cast<double>(frame.cols);
                    cv::resize(frame, frame, cv::Size(), scale, scale, cv::INTER_AREA);
                }
                std::vector<unsigned char> jpg;
                cv::imencode(".jpg", frame, jpg, params);
                std::ostringstream part;
                part << "--frame\r\n"
                     << "Content-Type: image/jpeg\r\n"
                     << "Content-Length: " << jpg.size() << "\r\n\r\n";
                net::write(socket, net::buffer(part.str()));
                net::write(socket, net::buffer(jpg));
                net::write(socket, net::buffer(std::string("\r\n")));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(frameDelayMs));
        }
    }

    Config cfg_;
    CameraWorker& camera_;
    Storage& storage_;
    RelayClient& relay_;
};

int main(int argc, char** argv) {
    std::string configPath = argc > 1 ? argv[1] : "config/lpr.env";
#ifndef _WIN32
    setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;500000", 0);
#endif
    Config cfg = loadConfig(configPath);

    Storage storage(cfg.dataDir);
    RelayClient relay(cfg);
    CameraWorker camera(cfg);
    LprProcessor lpr(cfg, camera, storage, relay);

    camera.start();
    lpr.start();

    WebServer server(cfg, camera, storage, relay);
    server.run();

    lpr.stop();
    camera.stop();
    return 0;
}
