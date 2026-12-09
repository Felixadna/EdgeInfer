#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "runtime/runtime_ir.hpp"

#ifdef EDGEINFER_RUNTIME_PROFILE
#include <fstream>
#include "profile_json.hpp"
#endif

namespace {
using Clock = std::chrono::steady_clock;
using kuiper_infer::RuntimeGraph;
using kuiper_infer::sftensor;

constexpr int kImageSize = 224;
constexpr std::size_t kClasses = 1000;

double milliseconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

sftensor prepare_image(const char* path) {
    const cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        throw std::runtime_error("Cannot decode image");
    }

    cv::Mat rgb;
    cv::resize(bgr, rgb, cv::Size(kImageSize, kImageSize));
    cv::cvtColor(rgb, rgb, cv::COLOR_BGR2RGB);

    constexpr std::array<float, 3> mean{0.485F, 0.456F, 0.406F};
    constexpr std::array<float, 3> stddev{0.229F, 0.224F, 0.225F};
    auto tensor = std::make_shared<kuiper_infer::ftensor>(3, kImageSize, kImageSize);
    for (int y = 0; y < rgb.rows; ++y) {
        const auto* row = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < rgb.cols; ++x) {
            for (int c = 0; c < 3; ++c) {
                tensor->at(c, y, x) = (row[x][c] / 255.F - mean[c]) / stddev[c];
            }
        }
    }
    return tensor;
}

std::size_t top_class(const RuntimeGraph& graph) {
    const auto output = graph.get_outputs("pnnx_output_0");
    if (output.size() != 1 || !output.front() || output.front()->size() != kClasses) {
        throw std::runtime_error("Unexpected ResNet18 output size");
    }

    const float* scores = output.front()->raw_ptr();
    if (!std::all_of(scores, scores + kClasses, [](float score) { return std::isfinite(score); })) {
        throw std::runtime_error("ResNet18 output contains a nonfinite score");
    }
    return static_cast<std::size_t>(std::max_element(scores, scores + kClasses) - scores);
}

int parse_count(const char* raw, int minimum) {
    const std::string text(raw);
    std::size_t consumed = 0;
    const int count = std::stoi(text, &consumed);
    if (consumed != text.size() || count < minimum || count > 10000) {
        throw std::invalid_argument("Sample or warmup count is out of range");
    }
    return count;
}
}  // namespace

int main(int argc, char** argv) {
#ifdef EDGEINFER_RUNTIME_PROFILE
    if (argc != 7 && argc != 8) {
        std::cerr << "Usage: edgeinfer_resnet_probe param bin image forward|end_to_end warmups samples [trace.jsonl]\n";
#else
    if (argc != 7) {
        std::cerr << "Usage: edgeinfer_resnet_probe param bin image forward|end_to_end warmups samples\n";
#endif
        return 2;
    }
    try {
#ifdef EDGEINFER_RUNTIME_PROFILE
        const bool profile_enabled = argc == 8;
        std::ofstream trace;
        if (profile_enabled) {
            trace.open(argv[7]);
            if (!trace) {
                throw std::runtime_error("Cannot open the profile trace output");
            }
        }
#endif
        const std::string scope(argv[4]);
        if (scope != "forward" && scope != "end_to_end") {
            throw std::invalid_argument("Invalid timing scope");
        }
        const int warmups = parse_count(argv[5], 0);
        const int samples = parse_count(argv[6], 1);
        const bool full_pipeline = scope == "end_to_end";

        cv::setNumThreads(1);
        const auto load_started = Clock::now();
#ifdef EDGEINFER_RUNTIME_PROFILE
        const char* optimization = std::getenv("EDGEINFER_PROBE_GRAPH_OPT");
        if (optimization && std::string(optimization) != "conv_relu") {
            throw std::invalid_argument("Invalid EDGEINFER_PROBE_GRAPH_OPT");
        }
        RuntimeGraph graph(argv[1], argv[2], optimization ? kuiper_infer::GraphOptimization::ConvRelu
                                                         : kuiper_infer::GraphOptimization::Disabled);
        const char* storage = std::getenv("EDGEINFER_PROBE_OUTPUT_STORAGE");
        if (storage && std::string(storage) == "independent") {
            graph.Build(kuiper_infer::OutputStorageMode::Independent);
        } else if (!storage || std::string(storage) == "reuse") {
            graph.Build();
        } else {
            throw std::invalid_argument("Invalid EDGEINFER_PROBE_OUTPUT_STORAGE");
        }
#else
        RuntimeGraph graph(argv[1], argv[2]);
        graph.Build();
#endif
        const double load_ms = milliseconds(load_started, Clock::now());

        std::vector<sftensor> inputs{prepare_image(argv[3])};
        graph.set_inputs("pnnx_input_0", inputs);
        std::cout << std::setprecision(12);
        std::cout << "scope,sample,load_ms,preprocess_ms,forward_ms,postprocess_ms,total_ms,top1\n";
        for (int iteration = -warmups; iteration < samples; ++iteration) {
            const auto start = Clock::now();
            if (full_pipeline) {
                inputs.front() = prepare_image(argv[3]);
                graph.set_inputs("pnnx_input_0", inputs);
            }
#ifdef EDGEINFER_RUNTIME_PROFILE
            kuiper_infer::ForwardProfile profile;
#endif
            const auto forward_start = Clock::now();
#ifdef EDGEINFER_RUNTIME_PROFILE
            if (profile_enabled) {
                profile = graph.ForwardWithProfile();
            } else
#endif
            {
            graph.Forward(false);
            }
            const auto forward_end = Clock::now();
            const auto category = top_class(graph);
            const auto end = Clock::now();

            if (iteration < 0) {
                continue;
            }
#ifdef EDGEINFER_RUNTIME_PROFILE
            if (profile_enabled) {
                edgeinfer_bench::write_profile(trace, profile);
            }
#endif
            const double forward_ms = milliseconds(forward_start, forward_end);
            std::cout << scope << ',' << iteration << ',' << load_ms << ',';
            if (full_pipeline) {
                std::cout << milliseconds(start, forward_start) << ',' << forward_ms << ','
                          << milliseconds(forward_end, end) << ',' << milliseconds(start, end);
            } else {
                std::cout << ',' << forward_ms << ",," << forward_ms;
            }
            std::cout << ',' << category << '\n';
        }
#ifdef EDGEINFER_RUNTIME_PROFILE
        if (const char* stats_path = std::getenv("EDGEINFER_PROBE_GRAPH_STATS")) {
            const auto& stats = graph.output_storage_stats();
            std::ofstream file(stats_path);
            file << "{\"planned_outputs\":" << stats.planned_outputs
                 << ",\"storage_slots\":" << stats.storage_slots
                 << ",\"reserved_output_bytes\":" << stats.reserved_output_bytes
                 << ",\"peak_live_output_bytes\":" << stats.peak_live_output_bytes << "}\n";
            file.close();
            if (!file) {
                throw std::runtime_error("Cannot write graph storage statistics");
            }
        }
        if (const char* logits_path = std::getenv("EDGEINFER_PROBE_LOGITS")) {
            std::ofstream logits(logits_path);
            const auto output = graph.get_outputs("pnnx_output_0");
            logits << std::setprecision(9);
            for (std::size_t index = 0; index < kClasses; ++index) {
                logits << output.front()->raw_ptr()[index] << '\n';
            }
            logits.close();
            if (!logits) {
                throw std::runtime_error("Cannot write the logits output");
            }
        }
        if (profile_enabled) {
            trace.close();
            if (!trace) {
                throw std::runtime_error("Cannot finish writing the profile trace");
            }
        }
#endif
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
