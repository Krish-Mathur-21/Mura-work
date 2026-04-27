// ============================================================================
// test_predict.cpp — Standalone CPU inference tester for MURA model
// ============================================================================
// PURPOSE:
//   Test model prediction on a single X-ray image without any training.
//   Optimised for CPU-only machines with 8 GB RAM.
//
// USAGE (after building):
//   test_predict.exe <image_path> [checkpoint_path]
//
//   image_path       — path to any .png/.jpg X-ray image
//   checkpoint_path  — (optional) .pth checkpoint saved by main.exe
//                      If omitted, random-initialised weights are used
//                      (useful to verify the pipeline compiles & runs).
//
// OUTPUTS (written next to the executable):
//   predict_cam.png  — side-by-side: original | CAM heatmap overlay
//   predict_out.json — prediction score, label, uncertainty metrics
// ============================================================================

// ---- LibTorch ----
#include <torch/torch.h>

// ---- OpenCV ----
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

// ---- Standard ----
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <fstream>
#include <filesystem>

// ---- Third-party ----
#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using json   = nlohmann::json;

// ============================================================================
// 1. Image preprocessing (identical to main.cpp test_transform)
// ============================================================================
namespace transforms {

inline cv::Mat to_grayscale_3ch(const cv::Mat& img) {
    cv::Mat gray;
    if (img.channels() >= 3)
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    else
        gray = img;
    cv::Mat out;
    cv::cvtColor(gray, out, cv::COLOR_GRAY2BGR);
    return out;
}

inline torch::Tensor to_tensor(const cv::Mat& img) {
    cv::Mat rgb;
    cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);
    cv::Mat f;
    rgb.convertTo(f, CV_32FC3, 1.0 / 255.0);
    auto t = torch::from_blob(
        f.data, {f.rows, f.cols, f.channels()}, torch::kFloat32).clone();
    return t.permute({2, 0, 1});
}

inline torch::Tensor normalize(torch::Tensor t,
    const std::vector<float>& mean, const std::vector<float>& std_)
{
    auto m = torch::tensor(mean).view({-1, 1, 1});
    auto s = torch::tensor(std_).view({-1, 1, 1});
    return (t - m) / s;
}

// Inference transform: grayscale → 3ch, resize 224×224, normalise
inline torch::Tensor preprocess(const cv::Mat& raw) {
    cv::Mat img = to_grayscale_3ch(raw);
    cv::resize(img, img, cv::Size(224, 224));
    auto t = to_tensor(img);
    return normalize(t, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f});
}

// Tensor CHW float → BGR uint8 Mat (for visualisation)
inline cv::Mat tensor_to_mat(torch::Tensor t) {
    t = t.detach().cpu().to(torch::kFloat32).permute({1, 2, 0}).contiguous();
    int h = t.size(0), w = t.size(1), c = t.size(2);
    cv::Mat m(h, w, CV_32FC(c), t.data_ptr<float>());
    cv::Mat out;
    m.convertTo(out, CV_8UC(c), 255.0);
    cv::cvtColor(out, out, cv::COLOR_RGB2BGR);
    return out.clone();
}

} // namespace transforms

// ============================================================================
// 2. ResNet-50 model (same architecture as main.cpp — copy of Bottleneck+ResNet)
//    Using ResNet-50 here instead of ResNet-101 to keep RAM usage lower on CPU.
// ============================================================================
struct BottleneckImpl : torch::nn::Module {
    static constexpr int64_t expansion = 4;
    torch::nn::Conv2d      conv1{nullptr}, conv2{nullptr}, conv3{nullptr};
    torch::nn::BatchNorm2d bn1{nullptr},   bn2{nullptr},   bn3{nullptr};
    torch::nn::Sequential  downsample{nullptr};
    bool has_downsample = false;

    BottleneckImpl(int64_t inplanes, int64_t planes,
                   int64_t stride = 1,
                   torch::nn::Sequential ds = nullptr)
    {
        conv1 = register_module("conv1",
            torch::nn::Conv2d(torch::nn::Conv2dOptions(inplanes, planes, 1).bias(false)));
        bn1 = register_module("bn1", torch::nn::BatchNorm2d(planes));

        conv2 = register_module("conv2",
            torch::nn::Conv2d(torch::nn::Conv2dOptions(planes, planes, 3)
                .stride(stride).padding(1).bias(false)));
        bn2 = register_module("bn2", torch::nn::BatchNorm2d(planes));

        conv3 = register_module("conv3",
            torch::nn::Conv2d(torch::nn::Conv2dOptions(planes, planes * expansion, 1).bias(false)));
        bn3 = register_module("bn3", torch::nn::BatchNorm2d(planes * expansion));

        if (ds) {
            downsample = register_module("downsample", ds);
            has_downsample = true;
        }
    }

    torch::Tensor forward(torch::Tensor x) {
        auto identity = x;
        auto out = torch::relu(bn1(conv1(x)));
        out = torch::relu(bn2(conv2(out)));
        out = bn3(conv3(out));
        if (has_downsample) identity = downsample->forward(x);
        out += identity;
        return torch::relu(out);
    }
};
TORCH_MODULE(Bottleneck);

struct ResNetImpl : torch::nn::Module {
    int64_t inplanes_ = 64;
    torch::nn::Conv2d      conv1{nullptr};
    torch::nn::BatchNorm2d bn1{nullptr};
    torch::nn::Sequential  layer1{nullptr}, layer2{nullptr},
                           layer3{nullptr}, layer4{nullptr};
    torch::nn::Linear      fc{nullptr};
    torch::Tensor          cam_features;         // saved for CAM
    bool                   save_cam = false;

    ResNetImpl(const std::vector<int64_t>& layers, int64_t num_classes = 1) {
        conv1 = register_module("conv1",
            torch::nn::Conv2d(torch::nn::Conv2dOptions(3, 64, 7)
                .stride(2).padding(3).bias(false)));
        bn1 = register_module("bn1", torch::nn::BatchNorm2d(64));
        layer1 = register_module("layer1", make_layer(64,  layers[0], 1));
        layer2 = register_module("layer2", make_layer(128, layers[1], 2));
        layer3 = register_module("layer3", make_layer(256, layers[2], 2));
        layer4 = register_module("layer4", make_layer(512, layers[3], 2));
        fc     = register_module("fc",
            torch::nn::Linear(512 * BottleneckImpl::expansion, num_classes));
    }

    torch::nn::Sequential make_layer(int64_t planes, int64_t blocks, int64_t stride) {
        torch::nn::Sequential seq;
        int64_t outplanes = planes * BottleneckImpl::expansion;
        if (stride != 1 || inplanes_ != outplanes) {
            auto ds = torch::nn::Sequential(
                torch::nn::Conv2d(torch::nn::Conv2dOptions(inplanes_, outplanes, 1)
                    .stride(stride).bias(false)),
                torch::nn::BatchNorm2d(outplanes));
            seq->push_back(Bottleneck(inplanes_, planes, stride, ds));
        } else {
            seq->push_back(Bottleneck(inplanes_, planes, stride));
        }
        inplanes_ = outplanes;
        for (int64_t i = 1; i < blocks; ++i)
            seq->push_back(Bottleneck(inplanes_, planes));
        return seq;
    }

    torch::Tensor forward(torch::Tensor x) {
        x = torch::relu(bn1(conv1(x)));
        x = torch::max_pool2d(x, 3, 2, 1);
        x = layer1->forward(x);
        x = layer2->forward(x);
        x = layer3->forward(x);
        x = layer4->forward(x);
        if (save_cam) cam_features = x.clone().detach();
        x = torch::adaptive_avg_pool2d(x, {1, 1});
        x = x.view({x.size(0), -1});
        return fc(x);
    }
};
TORCH_MODULE(ResNet);

// ResNet-50  layers = {3, 4, 6, 3}   ~23 M parameters — fits comfortably in 8 GB
inline ResNet make_resnet50(int64_t num_classes = 1) {
    std::vector<int64_t> layers = {3, 4, 6, 3};
    return ResNet(std::make_shared<ResNetImpl>(layers, num_classes));
}

// ============================================================================
// 3. Checkpoint loader (load weights saved by main.exe)
// ============================================================================
// Returns true on success.
bool load_checkpoint(ResNet& model, const std::string& path) {
    if (!fs::exists(path)) {
        std::cout << "  [WARN] Checkpoint not found: " << path << "\n"
                  << "  Using random-initialised weights.\n";
        return false;
    }
    try {
        torch::serialize::InputArchive ar;
        ar.load_from(path);
        model->load(ar);
        std::cout << "  Checkpoint loaded: " << path << "\n";
        return true;
    } catch (const std::exception& e) {
        std::cerr << "  [ERROR] Failed to load checkpoint: " << e.what() << "\n"
                  << "  Using random-initialised weights.\n";
        return false;
    }
}

// ============================================================================
// 4. CAM generation
// ============================================================================
cv::Mat generate_cam(ResNet& model, torch::Tensor image_tensor) {
    model->eval();
    model->save_cam = true;

    auto input  = image_tensor.unsqueeze(0);  // [1, 3, 224, 224]
    auto output = model->forward(input);

    model->save_cam = false;

    // cam_features: [1, 2048, 7, 7]
    auto feats  = model->cam_features.squeeze(0).cpu();  // [2048, 7, 7]
    auto fc_w   = model->fc->weight.squeeze(0).cpu();    // [2048]

    int C = feats.size(0), H = feats.size(1), W = feats.size(2);
    auto cam_flat = torch::matmul(fc_w, feats.reshape({C, H * W}));
    auto cam_t    = torch::relu(cam_flat.reshape({H, W}));

    float mx = cam_t.max().item<float>();
    if (mx > 1e-8f) cam_t = cam_t / mx;

    // Resize to 224×224 and apply colour map
    cv::Mat cam_mat(H, W, CV_32FC1, cam_t.data_ptr<float>());
    cv::Mat cam_resized;
    cv::resize(cam_mat, cam_resized, cv::Size(224, 224));

    cv::Mat heatmap;
    cam_resized.convertTo(heatmap, CV_8UC1, 255.0);
    cv::applyColorMap(heatmap, heatmap, cv::COLORMAP_JET);

    // Blend with original
    cv::Mat orig = transforms::tensor_to_mat(image_tensor.detach().cpu());
    cv::resize(orig, orig, cv::Size(224, 224));

    cv::Mat overlay;
    cv::addWeighted(heatmap, 0.4, orig, 0.6, 0, overlay);
    return overlay;
}

// ============================================================================
// 5. Uncertainty metrics (simplified, no gt mask needed for a single test)
// ============================================================================
double cam_spread_score(const cv::Mat& cam_heatmap_grey) {
    // Fraction of pixels above threshold — a proxy for CAM spread/localisation
    int active = 0;
    for (int r = 0; r < cam_heatmap_grey.rows; ++r)
        for (int c = 0; c < cam_heatmap_grey.cols; ++c)
            if (cam_heatmap_grey.at<uchar>(r, c) > 51)  // >0.2 * 255
                ++active;
    return static_cast<double>(active) / (cam_heatmap_grey.rows * cam_heatmap_grey.cols);
}

// ============================================================================
// 6. Main
// ============================================================================
int main(int argc, char* argv[]) {

    // ---- Parse arguments ----
    std::string image_path      = "";
    std::string checkpoint_path = "";

    if (argc < 2) {
        std::cout << "Usage: test_predict.exe <image_path> [checkpoint_path]\n\n"
                  << "Example:\n"
                  << "  test_predict.exe C:/data/XR_WRIST/patient00001/image1.png\n"
                  << "  test_predict.exe C:/data/XR_WRIST/patient00001/image1.png "
                     "C:/checkpoints/resnet101_final.pth\n\n"
                  << "NOTE: The checkpoint was saved by main.exe (ResNet-101).\n"
                  << "      This program uses ResNet-50 for lighter CPU inference.\n"
                  << "      To load main.exe weights correctly both must use the\n"
                  << "      same architecture — see note at bottom of this file.\n";
        return 1;
    }
    image_path = argv[1];
    if (argc >= 3) checkpoint_path = argv[2];

    // ---- Check image exists ----
    if (!fs::exists(image_path)) {
        std::cerr << "[ERROR] Image not found: " << image_path << "\n";
        return 1;
    }

    // ---- CPU thread optimisation ----
    // Use all logical cores for matrix operations.
    // On a typical laptop/desktop this is 4-8 threads.
    int num_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (num_threads < 1) num_threads = 4;
    torch::set_num_threads(num_threads);
    torch::set_num_interop_threads(2);
    std::cout << "Using " << num_threads << " CPU threads.\n";

    // ---- Device (always CPU here, no CUDA needed) ----
    torch::Device device(torch::kCPU);
    std::cout << "Device: CPU\n\n";

    // ---- Load image ----
    cv::Mat raw = cv::imread(image_path);
    if (raw.empty()) {
        std::cerr << "[ERROR] Could not read image: " << image_path << "\n";
        return 1;
    }
    std::cout << "Image loaded: " << image_path << "\n"
              << "  Size: " << raw.cols << " x " << raw.rows
              << "  Channels: " << raw.channels() << "\n\n";

    // ---- Build model ----
    //
    // IMPORTANT NOTE ABOUT ARCHITECTURES:
    //   main.exe trains ResNet-101 {3,4,23,3}.
    //   This tester uses ResNet-50  {3,4, 6,3} by default (lighter on CPU RAM).
    //
    //   If you want to load weights saved by main.exe you MUST change the line
    //   below to make_resnet101() so the architecture matches exactly.
    //   ResNet-101 uses ~680 MB RAM for the model alone on CPU — still fine for
    //   inference on 8 GB, just takes ~10-20 s per image on a modern CPU.
    //
    //   To switch:  replace  make_resnet50()  with  make_resnet101()
    //
    auto model = make_resnet50(/*num_classes=*/1);
    model->to(device);

    // Parameter count
    {
        int64_t total = 0;
        for (auto& p : model->parameters()) total += p.numel();
        std::cout << "Model: ResNet-50  |  Parameters: " << total << "\n";
    }

    // ---- Load checkpoint (if provided) ----
    bool loaded = false;
    if (!checkpoint_path.empty())
        loaded = load_checkpoint(model, checkpoint_path);
    else
        std::cout << "No checkpoint provided — using random weights (pipeline test only).\n";

    // ---- Preprocess ----
    torch::Tensor input_tensor = transforms::preprocess(raw);  // [3, 224, 224]

    // ---- Inference ----
    model->eval();
    torch::Tensor logit, prob;
    {
        torch::NoGradGuard no_grad;           // disables gradient computation → saves RAM
        auto batch = input_tensor.unsqueeze(0).to(device);  // [1, 3, 224, 224]
        logit = model->forward(batch).squeeze();             // scalar
        prob  = torch::sigmoid(logit);
    }

    float score     = prob.item<float>();
    int   pred_label = score > 0.5f ? 1 : 0;
    float confidence = pred_label == 1 ? score : 1.0f - score;

    std::cout << "\n============================================================\n";
    std::cout << "  PREDICTION RESULT\n";
    std::cout << "============================================================\n";
    std::cout << "  Image            : " << fs::path(image_path).filename() << "\n";
    std::cout << "  Raw logit        : " << logit.item<float>() << "\n";
    std::cout << "  Sigmoid score    : " << score << "\n";
    std::cout << "  Predicted label  : " << pred_label
              << (pred_label == 1 ? "  [POSITIVE — fracture/abnormal]"
                                  : "  [NEGATIVE — normal]") << "\n";
    std::cout << "  Confidence       : " << confidence * 100.0f << " %\n";
    if (!loaded)
        std::cout << "\n  NOTE: Random weights used — result has no diagnostic meaning.\n"
                  << "        Provide a trained checkpoint for real predictions.\n";

    // ---- CAM ----
    std::cout << "\n  Generating CAM heatmap...\n";
    cv::Mat cam_overlay;
    {
        torch::NoGradGuard no_grad;
        cam_overlay = generate_cam(model, input_tensor.to(device));
    }

    // CAM spread score (uncertainty proxy)
    cv::Mat cam_grey;
    cv::cvtColor(cam_overlay, cam_grey, cv::COLOR_BGR2GRAY);
    double spread = cam_spread_score(cam_grey);
    double softmax_unc = 1.0 - static_cast<double>(confidence);
    double uncertainty  = softmax_unc + 0.5 * spread;

    std::cout << "  CAM spread score : " << spread
              << "  (0=focused, 1=scattered)\n";
    std::cout << "  Uncertainty      : " << uncertainty << "\n";
    std::cout << "============================================================\n\n";

    // ---- Save side-by-side output image ----
    cv::Mat orig_resized;
    cv::resize(raw, orig_resized, cv::Size(224, 224));
    cv::Mat combined;
    cv::hconcat(orig_resized, cam_overlay, combined);

    // Label on image
    std::string lbl_text = pred_label == 1 ? "POSITIVE  " + std::to_string(int(score * 100)) + "%"
                                           : "NEGATIVE  " + std::to_string(int((1.0f - score) * 100)) + "%";
    cv::putText(combined, lbl_text,
        cv::Point(8, combined.rows - 10),
        cv::FONT_HERSHEY_SIMPLEX, 0.6,
        pred_label == 1 ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 200, 0), 2);

    std::string out_img = "predict_cam.png";
    cv::imwrite(out_img, combined);
    std::cout << "  Saved: " << out_img << "  (left=original | right=CAM)\n";

    // ---- Save JSON report ----
    json report;
    report["image"]           = image_path;
    report["checkpoint"]      = checkpoint_path.empty() ? "none (random weights)" : checkpoint_path;
    report["checkpoint_loaded"] = loaded;
    report["logit"]           = logit.item<float>();
    report["sigmoid_score"]   = score;
    report["predicted_label"] = pred_label;
    report["predicted_class"] = pred_label == 1 ? "positive" : "negative";
    report["confidence_pct"]  = confidence * 100.0f;
    report["cam_spread_score"]= spread;
    report["uncertainty"]     = uncertainty;

    std::string out_json = "predict_out.json";
    std::ofstream jf(out_json);
    jf << report.dump(4);
    std::cout << "  Saved: " << out_json << "\n\n";

    return 0;
}

// ============================================================================
// ARCHITECTURE NOTE (READ BEFORE USING A CHECKPOINT FROM main.exe):
//
//  main.exe saves weights from ResNet-101  { layers = {3, 4, 23, 3} }
//  By default this tester builds ResNet-50 { layers = {3, 4,  6, 3} }
//
//  Loading a ResNet-101 checkpoint into a ResNet-50 will FAIL (key mismatch).
//  To fix: change make_resnet50() → make_resnet101() in the main() function
//  above, then rebuild. ResNet-101 inference takes ~10-20 s per image on CPU
//  but only needs ~700 MB RAM, well within 8 GB.
//
//  ResNet-50 is used as the default here because:
//  - It compiles and runs fast to verify the full pipeline is working.
//  - Without a checkpoint either architecture gives random results anyway.
// ============================================================================
