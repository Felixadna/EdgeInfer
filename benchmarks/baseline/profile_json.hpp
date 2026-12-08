#ifndef EDGEINFER_BENCHMARK_PROFILE_JSON_HPP_
#define EDGEINFER_BENCHMARK_PROFILE_JSON_HPP_

#include <ostream>
#include <string_view>

#include "runtime/forward_profile.hpp"

namespace edgeinfer_bench {

inline void write_json_string(std::ostream& out, std::string_view value) {
    constexpr char hex[] = "0123456789abcdef";
    out << '"';
    for (const unsigned char byte : value) {
        if (byte == '\\' || byte == '"') {
            out << '\\' << static_cast<char>(byte);
        } else if (byte < 32) {
            out << "\\u00" << hex[byte >> 4] << hex[byte & 15];
        } else {
            out << static_cast<char>(byte);
        }
    }
    out << '"';
}

inline void write_shapes(std::ostream& out, const std::vector<std::vector<int32_t>>& shapes) {
    out << '[';
    for (std::size_t operand = 0; operand < shapes.size(); ++operand) {
        if (operand != 0) {
            out << ',';
        }
        const auto& shape = shapes[operand];
        out << '[';
        for (std::size_t dim = 0; dim < shape.size(); ++dim) {
            if (dim != 0) {
                out << ',';
            }
            out << shape[dim];
        }
        out << ']';
    }
    out << ']';
}

inline void write_profile(std::ostream& out, const kuiper_infer::ForwardProfile& profile) {
    out << "{\"graph_ns\":" << profile.graph_ns << ",\"layers\":[";
    for (std::size_t index = 0; index < profile.layers.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        const auto& layer = profile.layers[index];
        out << "{\"name\":";
        write_json_string(out, layer.name);
        out << ",\"type\":";
        write_json_string(out, layer.type);
        out << ",\"input_shapes\":";
        write_shapes(out, layer.input_shapes);
        out << ",\"output_shapes\":";
        write_shapes(out, layer.output_shapes);
        out << ",\"elapsed_ns\":" << layer.elapsed_ns << '}';
    }
    out << "]}\n";
}

}  // namespace edgeinfer_bench

#endif  // EDGEINFER_BENCHMARK_PROFILE_JSON_HPP_
