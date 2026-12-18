#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "bsnn_model_load.h"

namespace {

constexpr int kImgSize = 1024;
constexpr int kEmbedDim = 256;
constexpr int kEmbedH = 64;
constexpr int kEmbedW = 64;
constexpr int kNumPoints = 2;
constexpr int kNumMasks = 4;
constexpr int kMaskH = 256;
constexpr int kMaskW = 256;
constexpr float kPi = 3.14159265358979323846f;

class MonotonicTimer {
public:
    MonotonicTimer() { reset(); }
    void reset() { start_ = std::chrono::steady_clock::now(); }
    double elapsed_ms() const {
        auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }
private:
    std::chrono::steady_clock::time_point start_;
};

struct Stats {
    double mean = 0.0;
    double median = 0.0;
    double min_v = 0.0;
    double max_v = 0.0;
};

Stats compute_stats(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.min_v = v.front();
    s.max_v = v.back();
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    size_t mid = v.size() / 2;
    s.median = (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
    return s;
}

float get_tensor_scale(const bsnn_tensor_attr& attr) {
    if (attr.quant && attr.quant->channel_count > 0) {
        return attr.quant->quant_infos[0].scale;
    }
    return 1.0f;
}

inline int8_t quant_i8(float v) {
    int q = static_cast<int>(std::floor(v + 0.5f));
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    return static_cast<int8_t>(q);
}

inline int16_t quant_i16(float v) {
    int q = static_cast<int>(std::floor(v + 0.5f));
    if (q < -32768) q = -32768;
    if (q > 32767) q = 32767;
    return static_cast<int16_t>(q);
}

struct PromptWeights {
    float pe_matrix[2 * 128];         // (2, 128)
    float point_embeddings[4 * 256];  // (4, 256)
    float not_a_point_embed[256];     // (256,)
};

bool load_prompt_weights(const std::string& path, PromptWeights& pw) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Failed to open prompt weights: " << path << std::endl;
        return false;
    }
    f.read(reinterpret_cast<char*>(pw.pe_matrix), sizeof(pw.pe_matrix));
    f.read(reinterpret_cast<char*>(pw.point_embeddings), sizeof(pw.point_embeddings));
    f.read(reinterpret_cast<char*>(pw.not_a_point_embed), sizeof(pw.not_a_point_embed));
    return f.good();
}

void get_preprocess_shape(int old_h, int old_w, int& new_h, int& new_w) {
    float scale = static_cast<float>(kImgSize) / static_cast<float>(std::max(old_h, old_w));
    new_h = static_cast<int>(old_h * scale + 0.5f);
    new_w = static_cast<int>(old_w * scale + 0.5f);
}

// Fill WHD UINT8 BGR planar buffer [3, 1024, 1024] with bottom/right pad BGR=(104, 116, 124)
void preprocess_to_whd_bgr_planar(const cv::Mat& bgr, uint8_t* dst, int& input_h, int& input_w) {
    get_preprocess_shape(bgr.rows, bgr.cols, input_h, input_w);
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(input_w, input_h), 0, 0, cv::INTER_LINEAR);

    const size_t plane_sz = static_cast<size_t>(kImgSize) * kImgSize;
    uint8_t* plane_b = dst;
    uint8_t* plane_g = dst + plane_sz;
    uint8_t* plane_r = dst + 2 * plane_sz;

    std::memset(plane_b, 104, plane_sz);
    std::memset(plane_g, 116, plane_sz);
    std::memset(plane_r, 124, plane_sz);

    for (int y = 0; y < input_h; ++y) {
        const uint8_t* row = resized.ptr<uint8_t>(y);
        uint8_t* db = plane_b + static_cast<size_t>(y) * kImgSize;
        uint8_t* dg = plane_g + static_cast<size_t>(y) * kImgSize;
        uint8_t* dr = plane_r + static_cast<size_t>(y) * kImgSize;
        for (int x = 0; x < input_w; ++x) {
            db[x] = row[3 * x + 0];
            dg[x] = row[3 * x + 1];
            dr[x] = row[3 * x + 2];
        }
    }
}

// Requantize DWH [D, W, H] -> DWH [D, W, H] (for part1 -> part2)
void bridge_dwh_to_dwh(const void* src_ptr, const bsnn_tensor_attr& src_attr,
                       void* dst_ptr, const bsnn_tensor_attr& dst_attr) {
    const float src_scale = get_tensor_scale(src_attr);
    const float dst_scale = get_tensor_scale(dst_attr);
    const float ratio = src_scale / dst_scale;
    const uint32_t d_sz = src_attr.dims[0];
    const uint32_t w_sz = src_attr.dims[1];
    const uint32_t h_sz = src_attr.dims[2];
    const uint32_t src_dp = src_attr.pitches[0];
    const uint32_t dst_dp = dst_attr.pitches[0];
    const uint32_t hw = h_sz * w_sz;

    if (src_attr.dtype == BSNN_TENSOR_INT16 && dst_attr.dtype == BSNN_TENSOR_INT8) {
        const auto* src = static_cast<const int16_t*>(src_ptr);
        auto* dst = static_cast<int8_t*>(dst_ptr);
        if (src_dp == dst_dp && src_dp == d_sz) {
            const size_t n = static_cast<size_t>(hw) * d_sz;
            for (size_t i = 0; i < n; ++i) {
                dst[i] = quant_i8(static_cast<float>(src[i]) * ratio);
            }
        } else {
            for (uint32_t i = 0; i < hw; ++i) {
                const int16_t* sp = src + static_cast<size_t>(i) * src_dp;
                int8_t* dp = dst + static_cast<size_t>(i) * dst_dp;
                for (uint32_t c = 0; c < d_sz; ++c) {
                    dp[c] = quant_i8(static_cast<float>(sp[c]) * ratio);
                }
            }
        }
    } else if (src_attr.dtype == BSNN_TENSOR_INT16 && dst_attr.dtype == BSNN_TENSOR_INT16) {
        const auto* src = static_cast<const int16_t*>(src_ptr);
        auto* dst = static_cast<int16_t*>(dst_ptr);
        const size_t n = static_cast<size_t>(hw) * d_sz;
        if (std::abs(ratio - 1.0f) < 1e-6f && src_dp == dst_dp) {
            std::memcpy(dst, src, n * sizeof(int16_t));
        } else {
            for (size_t i = 0; i < n; ++i) {
                dst[i] = quant_i16(static_cast<float>(src[i]) * ratio);
            }
        }
    } else {
        const auto* src = static_cast<const int8_t*>(src_ptr);
        auto* dst = static_cast<int8_t*>(dst_ptr);
        const size_t n = static_cast<size_t>(hw) * d_sz;
        for (size_t i = 0; i < n; ++i) {
            dst[i] = quant_i8(static_cast<float>(src[i]) * ratio);
        }
    }
}

// Convert part2 output (DWH [C=256, W=64, H=64]) -> decoder input (WHD [W=64, H=64, C=256])
void bridge_embed_to_decoder(const void* src_ptr, const bsnn_tensor_attr& src_attr,
                             void* dst_ptr, const bsnn_tensor_attr& dst_attr) {
    const float ratio = get_tensor_scale(src_attr) / get_tensor_scale(dst_attr);
    const uint32_t c_sz = kEmbedDim;
    const uint32_t w_sz = kEmbedW;
    const uint32_t h_sz = kEmbedH;
    const uint32_t src_dp = src_attr.pitches[0];
    const auto* src16 = static_cast<const int16_t*>(src_ptr);

    if (dst_attr.dorder == BSNN_TENSOR_NCHW) {
        // WHD: dims=[W, H, C, 1], pitches=[W_p, H_p, C_p, 1]
        const uint32_t dst_wp = dst_attr.pitches[0];
        const uint32_t dst_hp = dst_attr.pitches[1];
        auto* dst8 = static_cast<int8_t*>(dst_ptr);
        for (uint32_t y = 0; y < h_sz; ++y) {
            for (uint32_t x = 0; x < w_sz; ++x) {
                const int16_t* sp = src16 + (static_cast<size_t>(y) * w_sz + x) * src_dp;
                for (uint32_t c = 0; c < c_sz; ++c) {
                    const size_t idx = (static_cast<size_t>(c) * dst_hp + y) * dst_wp + x;
                    dst8[idx] = quant_i8(static_cast<float>(sp[c]) * ratio);
                }
            }
        }
    } else {
        bridge_dwh_to_dwh(src_ptr, src_attr, dst_ptr, dst_attr);
    }
}

// Compute sparse_prompt_embeddings [C=256, H=1, W=2] and write into decoder buffer
void encode_prompt_to_decoder(const PromptWeights& pw,
                              const float coords_1024[kNumPoints][2],
                              const int labels[kNumPoints],
                              void* dst_ptr,
                              const bsnn_tensor_attr& dst_attr) {
    float emb[kNumPoints][kEmbedDim];
    for (int p = 0; p < kNumPoints; ++p) {
        if (labels[p] == -1) {
            std::memcpy(emb[p], pw.not_a_point_embed, sizeof(float) * kEmbedDim);
        } else {
            float nx = 2.0f * ((coords_1024[p][0] + 0.5f) / static_cast<float>(kImgSize)) - 1.0f;
            float ny = 2.0f * ((coords_1024[p][1] + 0.5f) / static_cast<float>(kImgSize)) - 1.0f;
            for (int j = 0; j < 128; ++j) {
                float v = 2.0f * kPi * (nx * pw.pe_matrix[0 * 128 + j] + ny * pw.pe_matrix[1 * 128 + j]);
                emb[p][j] = std::sin(v);
                emb[p][128 + j] = std::cos(v);
            }
            if (labels[p] >= 0 && labels[p] < 4) {
                const float* pe = pw.point_embeddings + labels[p] * kEmbedDim;
                for (int c = 0; c < kEmbedDim; ++c) {
                    emb[p][c] += pe[c];
                }
            }
        }
    }

    const float inv_scale = 1.0f / get_tensor_scale(dst_attr);
    std::memset(dst_ptr, 0, dst_attr.size);

    if (dst_attr.dorder == BSNN_TENSOR_NCHW) {
        // WHD: dims=[W=2, H=1, C=256, 1], pitches=[W_p=16, H_p=1, C_p=256, 1]
        const uint32_t wp = dst_attr.pitches[0];
        if (dst_attr.dtype == BSNN_TENSOR_INT16) {
            auto* dst = static_cast<int16_t*>(dst_ptr);
            for (int c = 0; c < kEmbedDim; ++c) {
                for (int p = 0; p < kNumPoints; ++p) {
                    dst[static_cast<size_t>(c) * wp + p] = quant_i16(emb[p][c] * inv_scale);
                }
            }
        } else {
            auto* dst = static_cast<int8_t*>(dst_ptr);
            for (int c = 0; c < kEmbedDim; ++c) {
                for (int p = 0; p < kNumPoints; ++p) {
                    dst[static_cast<size_t>(c) * wp + p] = quant_i8(emb[p][c] * inv_scale);
                }
            }
        }
    } else {
        // DWH: dims=[C=256, W=2, H=1, 1], pitches=[C_p=256, ...]
        const uint32_t dp = dst_attr.pitches[0];
        if (dst_attr.dtype == BSNN_TENSOR_INT16) {
            auto* dst = static_cast<int16_t*>(dst_ptr);
            for (int p = 0; p < kNumPoints; ++p) {
                for (int c = 0; c < kEmbedDim; ++c) {
                    dst[static_cast<size_t>(p) * dp + c] = quant_i16(emb[p][c] * inv_scale);
                }
            }
        } else {
            auto* dst = static_cast<int8_t*>(dst_ptr);
            for (int p = 0; p < kNumPoints; ++p) {
                for (int c = 0; c < kEmbedDim; ++c) {
                    dst[static_cast<size_t>(p) * dp + c] = quant_i8(emb[p][c] * inv_scale);
                }
            }
        }
    }
}

void decode_and_postprocess_mask(const void* mask_ptr,
                                 const bsnn_tensor_attr& mask_attr,
                                 int input_h,
                                 int input_w,
                                 int orig_h,
                                 int orig_w,
                                 bool use_mask0,
                                 cv::Mat& out_binary_mask,
                                 int& best_idx,
                                 float& best_score) {
    const float scale = get_tensor_scale(mask_attr);
    const uint32_t dp = mask_attr.pitches[0];
    const auto* src16 = static_cast<const int16_t*>(mask_ptr);

    float scores[kNumMasks] = {0.0f};
    std::vector<cv::Mat> lr_masks(kNumMasks);
    for (int m = 0; m < kNumMasks; ++m) {
        lr_masks[m] = cv::Mat(kMaskH, kMaskW, CV_32FC1);
    }

    int inter[kNumMasks] = {0};
    int uni[kNumMasks] = {0};
    for (int y = 0; y < kMaskH; ++y) {
        for (int x = 0; x < kMaskW; ++x) {
            const int16_t* sp = src16 + (static_cast<size_t>(y) * kMaskW + x) * dp;
            for (int m = 0; m < kNumMasks; ++m) {
                float val = static_cast<float>(sp[m]) * scale;
                lr_masks[m].at<float>(y, x) = val;
                if (val > 1.0f) inter[m]++;
                if (val > -1.0f) uni[m]++;
            }
        }
    }

    best_idx = 0;
    best_score = -1.0f;
    for (int m = 0; m < kNumMasks; ++m) {
        scores[m] = (uni[m] > 0) ? (static_cast<float>(inter[m]) / static_cast<float>(uni[m])) : -1.0f;
        if (!use_mask0 && scores[m] > best_score) {
            best_score = scores[m];
            best_idx = m;
        }
    }
    if (use_mask0) {
        best_idx = 0;
        best_score = scores[0];
    }

    cv::Mat up1024;
    cv::resize(lr_masks[best_idx], up1024, cv::Size(kImgSize, kImgSize), 0, 0, cv::INTER_LINEAR);
    cv::Mat cropped = up1024(cv::Rect(0, 0, input_w, input_h));
    cv::Mat up_orig;
    cv::resize(cropped, up_orig, cv::Size(orig_w, orig_h), 0, 0, cv::INTER_LINEAR);
    out_binary_mask = (up_orig > 0.0f);
}

bool parse_csv_floats(const std::string& s, std::vector<float>& out) {
    out.clear();
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        out.push_back(std::stof(tok));
    }
    return !out.empty();
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " --enc1 <part1_dir> --enc2 <part2_dir> --dec <dec_dir> --pw <prompt_weights.bin> -i <image>\n"
              << "Options:\n"
              << "  --enc1 <path>         Encoder Part1 BSNN model dir or .meta\n"
              << "  --enc2 <path>         Encoder Part2 BSNN model dir or .meta\n"
              << "  --dec <path>          Decoder BSNN model dir or .meta\n"
              << "  --pw <path>           Prompt encoder binary weights (6144 bytes)\n"
              << "  -i, --input <img>     Input BGR image path\n"
              << "  -o, --output <img>    Output visualization image path\n"
              << "  --box x1,y1,x2,y2     Box prompt in original image pixel coords\n"
              << "  --point x,y           Single positive point prompt in original image coords\n"
              << "  --use-mask0           Use mask[0] instead of stability-score selection\n"
              << "  -w, --warmup <int>    Warmup iterations (default: 5)\n"
              << "  -n, --runs <int>      Timed iterations (default: 20)\n"
              << "  -q, --quiet           Suppress model init logs\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string enc1_path, enc2_path, dec_path, pw_path;
    std::string in_path, out_path;
    std::string box_str, point_str;
    bool use_mask0 = false;
    int warmup = 5;
    int runs = 20;
    bool quiet = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << std::endl;
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--enc1") enc1_path = need(a);
        else if (a == "--enc2") enc2_path = need(a);
        else if (a == "--dec") dec_path = need(a);
        else if (a == "--pw") pw_path = need(a);
        else if (a == "-i" || a == "--input") in_path = need(a);
        else if (a == "-o" || a == "--output") out_path = need(a);
        else if (a == "--box") box_str = need(a);
        else if (a == "--point") point_str = need(a);
        else if (a == "--use-mask0") use_mask0 = true;
        else if (a == "-w" || a == "--warmup") warmup = std::atoi(need(a).c_str());
        else if (a == "-n" || a == "--runs") runs = std::atoi(need(a).c_str());
        else if (a == "-q" || a == "--quiet") quiet = true;
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown option: " << a << std::endl;
            print_usage(argv[0]);
            return 1;
        }
    }

    if (enc1_path.empty() || enc2_path.empty() || dec_path.empty() || pw_path.empty() || in_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    PromptWeights pw{};
    if (!load_prompt_weights(pw_path, pw)) return 1;

    cv::Mat img = cv::imread(in_path, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Failed to read image: " << in_path << std::endl;
        return 1;
    }

    BsnnModel enc1(enc1_path, quiet);
    BsnnModel enc2(enc2_path, quiet);
    BsnnModel dec(dec_path, quiet);
    if (!enc1.IsReady() || !enc2.IsReady() || !dec.IsReady()) return 1;

    int dec_emb_idx = dec.FindInputByName("image_embeddings");
    int dec_sp_idx = dec.FindInputByName("sparse_prompt_embeddings");
    int dec_mask_idx = dec.FindOutputByName("masks");
    if (dec_emb_idx < 0) dec_emb_idx = 0;
    if (dec_sp_idx < 0) dec_sp_idx = 1;
    if (dec_mask_idx < 0) dec_mask_idx = 0;

    int input_h = 0, input_w = 0;
    get_preprocess_shape(img.rows, img.cols, input_h, input_w);
    const float sx = static_cast<float>(input_w) / static_cast<float>(img.cols);
    const float sy = static_cast<float>(input_h) / static_cast<float>(img.rows);

    float coords_1024[kNumPoints][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    int labels[kNumPoints] = {1, -1};
    bool is_box = false;
    cv::Rect prompt_box;
    cv::Point prompt_pt;

    if (!box_str.empty()) {
        std::vector<float> vals;
        if (!parse_csv_floats(box_str, vals) || vals.size() != 4) {
            std::cerr << "Invalid --box format (expected x1,y1,x2,y2)" << std::endl;
            return 1;
        }
        is_box = true;
        coords_1024[0][0] = vals[0] * sx;
        coords_1024[0][1] = vals[1] * sy;
        coords_1024[1][0] = vals[2] * sx;
        coords_1024[1][1] = vals[3] * sy;
        labels[0] = 2;
        labels[1] = 3;
        prompt_box = cv::Rect(cv::Point(static_cast<int>(vals[0]), static_cast<int>(vals[1])),
                              cv::Point(static_cast<int>(vals[2]), static_cast<int>(vals[3])));
    } else if (!point_str.empty()) {
        std::vector<float> vals;
        if (!parse_csv_floats(point_str, vals) || vals.size() != 2) {
            std::cerr << "Invalid --point format (expected x,y)" << std::endl;
            return 1;
        }
        coords_1024[0][0] = vals[0] * sx;
        coords_1024[0][1] = vals[1] * sy;
        labels[0] = 1;
        labels[1] = -1;
        prompt_pt = cv::Point(static_cast<int>(vals[0]), static_cast<int>(vals[1]));
    } else {
        // Default center box prompt covering middle 50% of image
        is_box = true;
        float x1 = img.cols * 0.25f, y1 = img.rows * 0.25f;
        float x2 = img.cols * 0.75f, y2 = img.rows * 0.75f;
        coords_1024[0][0] = x1 * sx;
        coords_1024[0][1] = y1 * sy;
        coords_1024[1][0] = x2 * sx;
        coords_1024[1][1] = y2 * sy;
        labels[0] = 2;
        labels[1] = 3;
        prompt_box = cv::Rect(cv::Point(static_cast<int>(x1), static_cast<int>(y1)),
                              cv::Point(static_cast<int>(x2), static_cast<int>(y2)));
    }

    std::vector<double> t_prep, t_enc1, t_b12, t_enc2, t_b2d, t_prompt, t_dec, t_post, t_npu, t_e2e;
    cv::Mat mask_bin;
    int best_idx = 0;
    float best_score = 0.0f;

    const int total_iters = warmup + runs;
    for (int it = 0; it < total_iters; ++it) {
        MonotonicTimer e2e_timer;
        MonotonicTimer tm;

        preprocess_to_whd_bgr_planar(img, static_cast<uint8_t*>(enc1.InputData(0)), input_h, input_w);
        double d_prep = tm.elapsed_ms();

        tm.reset();
        if (!enc1.RunPrepared()) return 1;
        double d_enc1 = tm.elapsed_ms();

        tm.reset();
        bridge_dwh_to_dwh(enc1.OutputData(0), enc1.OutputAttrs()[0],
                          enc2.InputData(0), enc2.InputAttrs()[0]);
        double d_b12 = tm.elapsed_ms();

        tm.reset();
        if (!enc2.RunPrepared()) return 1;
        double d_enc2 = tm.elapsed_ms();

        tm.reset();
        bridge_embed_to_decoder(enc2.OutputData(0), enc2.OutputAttrs()[0],
                                dec.InputData(dec_emb_idx), dec.InputAttrs()[dec_emb_idx]);
        double d_b2d = tm.elapsed_ms();

        tm.reset();
        encode_prompt_to_decoder(pw, coords_1024, labels,
                                 dec.InputData(dec_sp_idx), dec.InputAttrs()[dec_sp_idx]);
        double d_prompt = tm.elapsed_ms();

        tm.reset();
        if (!dec.RunPrepared()) return 1;
        double d_dec = tm.elapsed_ms();

        tm.reset();
        decode_and_postprocess_mask(dec.OutputData(dec_mask_idx), dec.OutputAttrs()[dec_mask_idx],
                                    input_h, input_w, img.rows, img.cols, use_mask0,
                                    mask_bin, best_idx, best_score);
        double d_post = tm.elapsed_ms();
        double d_e2e = e2e_timer.elapsed_ms();

        if (it >= warmup) {
            t_prep.push_back(d_prep);
            t_enc1.push_back(d_enc1);
            t_b12.push_back(d_b12);
            t_enc2.push_back(d_enc2);
            t_b2d.push_back(d_b2d);
            t_prompt.push_back(d_prompt);
            t_dec.push_back(d_dec);
            t_post.push_back(d_post);
            t_npu.push_back(d_enc1 + d_enc2 + d_dec);
            t_e2e.push_back(d_e2e);
        }
    }

    auto sprep = compute_stats(t_prep);
    auto senc1 = compute_stats(t_enc1);
    auto sb12 = compute_stats(t_b12);
    auto senc2 = compute_stats(t_enc2);
    auto sb2d = compute_stats(t_b2d);
    auto sprompt = compute_stats(t_prompt);
    auto sdec = compute_stats(t_dec);
    auto spost = compute_stats(t_post);
    auto snpu = compute_stats(t_npu);
    auto se2e = compute_stats(t_e2e);

    int mask_pixels = cv::countNonZero(mask_bin);
    std::printf(
        "EdgeSAM C1200 Benchmark (warmup=%d, runs=%d, image=%dx%d)\n"
        "  Selected mask[%d]: stability=%.4f, foreground=%d px (%.2f%%)\n"
        "  Median timings (ms):\n"
        "    Prep=%.2f | Enc1_NPU=%.2f | Bridge12=%.2f | Enc2_NPU=%.2f | Bridge2Dec=%.2f | Prompt=%.3f | Dec_NPU=%.2f | Post=%.2f\n"
        "    Total NPU = %.2f ms (%.2f FPS)\n"
        "    End-to-End = %.2f ms (%.2f FPS)\n",
        warmup, runs, img.cols, img.rows,
        best_idx, best_score, mask_pixels, 100.0 * mask_pixels / (img.cols * img.rows),
        sprep.median, senc1.median, sb12.median, senc2.median, sb2d.median, sprompt.median, sdec.median, spost.median,
        snpu.median, snpu.median > 0 ? 1000.0 / snpu.median : 0.0,
        se2e.median, se2e.median > 0 ? 1000.0 / se2e.median : 0.0);

    if (!out_path.empty()) {
        cv::Mat vis = img.clone();
        cv::Mat color_mask(img.size(), CV_8UC3, cv::Scalar(255, 144, 30));
        cv::Mat blended;
        cv::addWeighted(vis, 0.55, color_mask, 0.45, 0.0, blended);
        blended.copyTo(vis, mask_bin);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask_bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        cv::drawContours(vis, contours, -1, cv::Scalar(0, 255, 255), 2);
        if (is_box) {
            cv::rectangle(vis, prompt_box, cv::Scalar(0, 255, 0), 3);
        } else {
            cv::circle(vis, prompt_pt, 8, cv::Scalar(0, 255, 0), -1);
            cv::circle(vis, prompt_pt, 8, cv::Scalar(255, 255, 255), 2);
        }
        cv::imwrite(out_path, vis);
        std::cout << "Saved visualization to " << out_path << std::endl;
    }

    return 0;
}
