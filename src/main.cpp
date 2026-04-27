// ============================================================================
// MURA X-Ray Classification Pipeline — LibTorch + OpenCV (C++17)
// Faithful translation of preprocess3.ipynb
// ============================================================================
//
// HOW TO USE PRETRAINED WEIGHTS (optional):
//   In Python, run once:
//     import torch, torchvision
//     m = torchvision.models.resnet101(weights="DEFAULT")
//     m.fc = torch.nn.Linear(m.fc.in_features, 1)
//     scripted = torch.jit.script(m)
//     scripted.save("resnet101_scripted.pt")
//   Then set cfg.use_torchscript = true and cfg.torchscript_path below.
//   Otherwise the model trains from scratch with Kaiming init.
// ============================================================================

// ---- LibTorch ----
#include <torch/torch.h>
#include <torch/script.h>

// ---- OpenCV ----
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

// ---- Standard ----
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <filesystem>
#include <random>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <cassert>

// ---- Third-party ----
#include <nlohmann/json.hpp>
#include <matplot/matplot.h>

namespace fs = std::filesystem;
using json = nlohmann::json;

// ============================================================================
// CONFIGURATION — edit these to match your environment
// ============================================================================
struct Config {
    // Dataset paths (MURA-v1.1 directory layout)
    std::string train_dir = "C:/Users/krish/Desktop/mura_p/MURA-v1.1/train";
    std::string valid_dir = "C:/Users/krish/Desktop/mura_p/MURA-v1.1/valid";

    // Output paths
    std::string checkpoint_dir   = "C:/Users/krish/Desktop/checkpoints(resnet101)";
    std::string results_dir      = "C:/Users/krish/Desktop/results(resnet101)";
    std::string cam_output_dir   = "C:/Users/krish/Desktop/CAM_results";
    std::string final_output_dir = "C:/Users/krish/Desktop/Final_Results3";

    // Training hyper-parameters
    int    num_epochs    = 30;
    int    train_batch   = 64;
    int    test_batch    = 32;
    double learning_rate = 0.001;

    // Pretrained / TorchScript (set to true + path if you exported from Python)
    bool        use_torchscript  = false;
    std::string torchscript_path = "resnet101_scripted.pt";

    // Resume from checkpoint (empty = start fresh)
    std::string resume_checkpoint = "";

    // Uncertainty thresholds
    double css_thresh       = 0.3;
    double entropy_thresh   = 2.5;
    double sharpness_thresh = 3.0;
    double iou_thresh       = 0.3;

    // CAM limit (-1 for all images)
    int cam_limit = 200;

    // Phase 2 — Uncertainty-weighted retraining
    int    retrain_epochs       = 5;
    double retrain_lr           = 0.0001;
    double uncertainty_flag_th  = 0.6;   // flag sample as uncertain if unc > this
    double unc_loss_weight      = 0.5;   // weight multiplier for uncertainty in loss
    int    cam_compare_samples  = 5;     // number of images for before/after CAM comparison
};

// ============================================================================
// SECTION 1 — Image transforms (replaces torchvision.transforms)
// ============================================================================
namespace transforms {

// transforms.Grayscale(num_output_channels=3)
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

// transforms.Resize((h, w))
inline cv::Mat resize(const cv::Mat& img, int h, int w) {
    cv::Mat out;
    cv::resize(img, out, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    return out;
}

// transforms.RandomHorizontalFlip(p)
inline cv::Mat random_hflip(const cv::Mat& img, float p = 0.5f) {
    static thread_local std::mt19937 gen{std::random_device{}()};
    static thread_local std::uniform_real_distribution<float> dist(0.f, 1.f);
    if (dist(gen) < p) {
        cv::Mat out;
        cv::flip(img, out, 1);
        return out;
    }
    return img.clone();
}

// PIL ImageEnhance.Contrast(img).enhance(factor)
inline cv::Mat enhance_contrast(const cv::Mat& img, float factor) {
    cv::Mat out;
    cv::Scalar m = cv::mean(img);
    double delta = (1.0 - factor) * ((m[0] + m[1] + m[2]) / 3.0);
    img.convertTo(out, -1, factor, delta);
    return out;
}

// transforms.ToTensor() — HWC BGR uint8 → CHW RGB float32 [0,1]
inline torch::Tensor to_tensor(const cv::Mat& img) {
    cv::Mat rgb;
    cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);
    cv::Mat f;
    rgb.convertTo(f, CV_32FC3, 1.0 / 255.0);
    auto t = torch::from_blob(
        f.data, {f.rows, f.cols, f.channels()}, torch::kFloat32).clone();
    return t.permute({2, 0, 1}); // HWC → CHW
}

// transforms.Normalize(mean, std)
inline torch::Tensor normalize(torch::Tensor t,
    const std::vector<float>& mean, const std::vector<float>& std_)
{
    auto m = torch::tensor(mean).view({-1, 1, 1});
    auto s = torch::tensor(std_).view({-1, 1, 1});
    return (t - m) / s;
}

// Composed training transform (transform1 in notebook)
inline torch::Tensor train_transform(const cv::Mat& img) {
    auto x = to_grayscale_3ch(img);
    x = resize(x, 224, 224);
    x = random_hflip(x, 0.5f);
    auto t = to_tensor(x);
    return normalize(t, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f});
}

// Composed test transform (transform2 in notebook)
inline torch::Tensor test_transform(const cv::Mat& img) {
    auto x = to_grayscale_3ch(img);
    x = resize(x, 224, 224);
    auto t = to_tensor(x);
    return normalize(t, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f});
}

// Tensor CHW RGB float → cv::Mat HWC BGR uint8 (for display / saving)
inline cv::Mat tensor_to_mat(torch::Tensor t) {
    t = t.detach().cpu().to(torch::kFloat32);
    t = t.permute({1, 2, 0}).contiguous(); // CHW → HWC
    int h = t.size(0), w = t.size(1), c = t.size(2);
    cv::Mat m(h, w, CV_32FC(c), t.data_ptr<float>());
    cv::Mat out;
    m.convertTo(out, CV_8UC(c), 255.0);
    cv::cvtColor(out, out, cv::COLOR_RGB2BGR);
    return out.clone();
}

} // namespace transforms

// ============================================================================
// SECTION 2 — Custom Dataset (replaces CustomImageDataset in notebook)
// ============================================================================
struct MURADataset : torch::data::datasets::Dataset<MURADataset> {
    std::vector<std::string> paths;
    std::vector<int64_t>     labels;  // 1 = positive (fracture), 0 = negative
    std::vector<std::string> classes; // body-part folder name (XR_ELBOW, …)
    bool is_train;

    explicit MURADataset(const std::string& root, bool train = true)
        : is_train(train)
    {
        for (auto& entry : fs::recursive_directory_iterator(root)) {
            if (!entry.is_regular_file()) continue;
            auto ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext != ".png") continue;

            std::string p = entry.path().string();
            std::replace(p.begin(), p.end(), '\\', '/');
            paths.push_back(p);

            // get_label = lambda path: 1 if "positive" in path else 0
            labels.push_back(p.find("positive") != std::string::npos ? 1 : 0);

            // Class name = first directory below root (e.g. XR_ELBOW)
            auto rel = fs::relative(entry.path(), root);
            classes.push_back(rel.begin()->string());
        }
        std::cout << "[Dataset] " << (train ? "Train" : "Valid")
                  << " — " << paths.size() << " images loaded.\n";
    }

    torch::data::Example<> get(size_t idx) override {
        cv::Mat img = cv::imread(paths[idx], cv::IMREAD_GRAYSCALE);
        if (img.empty()) {
            std::cerr << "WARNING: could not read " << paths[idx] << "\n";
            img = cv::Mat::zeros(224, 224, CV_8UC1);
        }
        torch::Tensor data = is_train
            ? transforms::train_transform(img)
            : transforms::test_transform(img);
        torch::Tensor label = torch::tensor(static_cast<float>(labels[idx]));
        return {data, label};
    }

    torch::optional<size_t> size() const override {
        return paths.size();
    }
};

// ============================================================================
// SECTION 3 — ResNet-101 Model (native C++, same architecture as PyTorch)
// ============================================================================

// ---- Bottleneck block (expansion = 4) ----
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
            torch::nn::Conv2d(
                torch::nn::Conv2dOptions(inplanes, planes, 1).bias(false)));
        bn1 = register_module("bn1", torch::nn::BatchNorm2d(planes));

        conv2 = register_module("conv2",
            torch::nn::Conv2d(
                torch::nn::Conv2dOptions(planes, planes, 3)
                    .stride(stride).padding(1).bias(false)));
        bn2 = register_module("bn2", torch::nn::BatchNorm2d(planes));

        conv3 = register_module("conv3",
            torch::nn::Conv2d(
                torch::nn::Conv2dOptions(planes, planes * expansion, 1).bias(false)));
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

// ---- Full ResNet ----
struct ResNetImpl : torch::nn::Module {
    int64_t inplanes_ = 64;

    torch::nn::Conv2d      conv1{nullptr};
    torch::nn::BatchNorm2d bn1{nullptr};
    torch::nn::Sequential  layer1{nullptr}, layer2{nullptr},
                           layer3{nullptr}, layer4{nullptr};
    torch::nn::Linear      fc{nullptr};

    // Feature map saved for CAM generation
    torch::Tensor cam_features;
    bool save_cam = false;

    // layers: number of Bottleneck blocks per stage
    //   ResNet-50:  {3,  4,  6, 3}
    //   ResNet-101: {3,  4, 23, 3}
    ResNetImpl(const std::vector<int64_t>& layers, int64_t num_classes = 1) {
        conv1 = register_module("conv1",
            torch::nn::Conv2d(
                torch::nn::Conv2dOptions(3, 64, 7)
                    .stride(2).padding(3).bias(false)));
        bn1 = register_module("bn1", torch::nn::BatchNorm2d(64));

        layer1 = register_module("layer1", make_layer(64,  layers[0], 1));
        layer2 = register_module("layer2", make_layer(128, layers[1], 2));
        layer3 = register_module("layer3", make_layer(256, layers[2], 2));
        layer4 = register_module("layer4", make_layer(512, layers[3], 2));

        fc = register_module("fc",
            torch::nn::Linear(512 * BottleneckImpl::expansion, num_classes));

        // Kaiming initialisation (same default as PyTorch ResNet)
        for (auto& m : modules(/*include_self=*/false)) {
            if (auto* c = m->as<torch::nn::Conv2dImpl>()) {
                torch::nn::init::kaiming_normal_(
                    c->weight, 0.0, torch::kFanOut, torch::kReLU);
            } else if (auto* b = m->as<torch::nn::BatchNorm2dImpl>()) {
                torch::nn::init::constant_(b->weight, 1.0);
                torch::nn::init::constant_(b->bias, 0.0);
            }
        }
    }

    torch::nn::Sequential make_layer(int64_t planes, int64_t blocks, int64_t stride) {
        torch::nn::Sequential seq;
        int64_t outplanes = planes * BottleneckImpl::expansion;

        // First block — may need spatial / channel downsampling
        if (stride != 1 || inplanes_ != outplanes) {
            auto ds = torch::nn::Sequential(
                torch::nn::Conv2d(
                    torch::nn::Conv2dOptions(inplanes_, outplanes, 1)
                        .stride(stride).bias(false)),
                torch::nn::BatchNorm2d(outplanes));
            seq->push_back(Bottleneck(inplanes_, planes, stride, ds));
        } else {
            seq->push_back(Bottleneck(inplanes_, planes, stride));
        }
        inplanes_ = outplanes;

        // Remaining blocks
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

        // Optionally save feature maps for CAM
        if (save_cam)
            cam_features = x.clone().detach();

        x = torch::adaptive_avg_pool2d(x, {1, 1});
        x = x.view({x.size(0), -1});
        x = fc(x);
        return x;
    }
};
TORCH_MODULE(ResNet);

// Factory helpers (mirror torchvision.models)
// inline ResNet make_resnet101(int64_t num_classes = 1) {
//     return ResNet({3, 4, 23, 3}, num_classes);
// }
// inline ResNet make_resnet50(int64_t num_classes = 1) {
//     return ResNet({3, 4, 6, 3}, num_classes);
// }
// ✅ FIXED — explicitly construct the vector first
inline ResNet make_resnet101(int64_t num_classes = 1) {
    std::vector<int64_t> layers = {3, 4, 23, 3};
    return ResNet(std::make_shared<ResNetImpl>(layers, num_classes));
}
inline ResNet make_resnet50(int64_t num_classes = 1) {
    std::vector<int64_t> layers = {3, 4, 6, 3};
    return ResNet(std::make_shared<ResNetImpl>(layers, num_classes));
}

// ============================================================================
// SECTION 4 — Checkpoint save / load
// ============================================================================
void save_checkpoint(int epoch, ResNet& model, torch::optim::Adam& optimizer,
                     const std::string& filename)
{
    torch::serialize::OutputArchive archive;
    archive.write("epoch", torch::tensor(epoch));
    model->save(archive);
    archive.save_to(filename);
    std::cout << "  Checkpoint saved: " << filename << "\n";
}

int load_checkpoint(ResNet& model, torch::optim::Adam& /*optimizer*/,
                    const std::string& filename)
{
    if (!fs::exists(filename)) {
        std::cout << "  No checkpoint at " << filename << " — starting fresh.\n";
        return 0;
    }
    torch::serialize::InputArchive archive;
    archive.load_from(filename);
    model->load(archive);

    torch::Tensor epoch_t;
    archive.read("epoch", epoch_t);
    int start_epoch = epoch_t.item<int>();
    std::cout << "  Resumed from epoch " << start_epoch << "\n";
    return start_epoch;
}

// ============================================================================
// SECTION 5 — Metrics (precision, recall, F1 — per-class binary)
// ============================================================================
namespace metrics {

struct BinaryMetrics {
    double accuracy = 0;
    std::vector<double> precision{0, 0}; // [class0, class1]
    std::vector<double> recall{0, 0};
    std::vector<double> f1{0, 0};
};

BinaryMetrics compute(const std::vector<int>& labels,
                      const std::vector<int>& preds)
{
    BinaryMetrics m;
    int n = static_cast<int>(labels.size());
    if (n == 0) return m;

    int tp[2] = {}, fp[2] = {}, fn[2] = {};
    int correct = 0;
    for (int i = 0; i < n; ++i) {
        int y = labels[i], p = preds[i];
        if (y == p) ++correct;
        for (int c = 0; c < 2; ++c) {
            if (p == c && y == c) ++tp[c];
            if (p == c && y != c) ++fp[c];
            if (p != c && y == c) ++fn[c];
        }
    }
    m.accuracy = 100.0 * correct / n;
    for (int c = 0; c < 2; ++c) {
        m.precision[c] = (tp[c] + fp[c]) > 0
            ? double(tp[c]) / (tp[c] + fp[c]) : 0.0;
        m.recall[c] = (tp[c] + fn[c]) > 0
            ? double(tp[c]) / (tp[c] + fn[c]) : 0.0;
        double pr = m.precision[c] + m.recall[c];
        m.f1[c] = pr > 0 ? 2.0 * m.precision[c] * m.recall[c] / pr : 0.0;
    }
    return m;
}

} // namespace metrics

// ============================================================================
// SECTION 6 — CAM generation (Class Activation Map for ResNet's layer4)
// ============================================================================
namespace cam {

// Generate a CAM heatmap overlay for a single image.
// Returns the superimposed image (BGR, uint8, 224x224).
cv::Mat generate(ResNet& model, torch::Tensor image, torch::Device device) {
    model->eval();
    model->save_cam = true;

    auto input  = image.unsqueeze(0).to(device);
    auto output = model->forward(input);

    model->save_cam = false;

    // cam_features shape: [1, 2048, H', W']  (H'=W'=7 for 224x224 input)
    auto feats = model->cam_features.squeeze(0).cpu();  // [2048, 7, 7]
    auto fc_w  = model->fc->weight.squeeze(0).cpu();    // [2048]

    int C = feats.size(0), H = feats.size(1), W = feats.size(2);
    auto feats_flat = feats.reshape({C, H * W});         // [C, H*W]
    auto cam_flat   = torch::matmul(fc_w, feats_flat);   // [H*W]
    auto cam_t      = cam_flat.reshape({H, W});

    // ReLU + normalise to [0, 1]
    cam_t = torch::relu(cam_t);
    float mn = cam_t.min().item<float>();
    float mx = cam_t.max().item<float>();
    if (mx - mn > 1e-8f)
        cam_t = (cam_t - mn) / (mx - mn);

    // Convert to cv::Mat and resize to 224x224
    cv::Mat cam_mat(H, W, CV_32FC1, cam_t.data_ptr<float>());
    cv::Mat cam_resized;
    cv::resize(cam_mat, cam_resized, cv::Size(224, 224));

    // Apply colour map
    cv::Mat heatmap;
    cam_resized.convertTo(heatmap, CV_8UC1, 255.0);
    cv::applyColorMap(heatmap, heatmap, cv::COLORMAP_JET);

    // Original image to BGR uint8
    cv::Mat orig = transforms::tensor_to_mat(image.detach().cpu());
    cv::resize(orig, orig, cv::Size(224, 224));

    // Superimpose
    cv::Mat overlay;
    cv::addWeighted(heatmap, 0.4, orig, 0.6, 0, overlay);
    return overlay;
}

// Save combined (original | CAM) side-by-side
void save_combined(ResNet& model, torch::Tensor image,
                   const std::string& filename,
                   const std::string& save_dir,
                   torch::Device device)
{
    cv::Mat cam_img = generate(model, image, device);
    cv::Mat orig = transforms::tensor_to_mat(image.detach().cpu());
    cv::resize(orig, orig, cv::Size(224, 224));

    cv::Mat combined;
    cv::hconcat(orig, cam_img, combined);

    std::string path = save_dir + "/combined_" + filename + ".png";
    cv::imwrite(path, combined);
}

} // namespace cam

// ============================================================================
// SECTION 7 — Uncertainty analysis (CSS, entropy, sharpness, IoU)
// ============================================================================
namespace uncertainty {

double compute_css(const cv::Mat& cam_f) {
    double total = cam_f.rows * cam_f.cols;
    int active = 0;
    for (int r = 0; r < cam_f.rows; ++r)
        for (int c = 0; c < cam_f.cols; ++c)
            if (cam_f.at<float>(r, c) > 0.2f) ++active;
    return active / total;
}

double compute_entropy(const cv::Mat& cam_f) {
    double s = cv::sum(cam_f)[0];
    if (s < 1e-12) return 0.0;
    double entropy = 0.0;
    for (int r = 0; r < cam_f.rows; ++r)
        for (int c = 0; c < cam_f.cols; ++c) {
            double p = std::max(double(cam_f.at<float>(r, c)) / s, 1e-12);
            entropy -= p * std::log(p);
        }
    return entropy;
}

double compute_sharpness(const cv::Mat& cam_f) {
    double mn = cv::mean(cam_f)[0];
    if (mn < 1e-12) return 0.0;
    double mx;
    cv::minMaxLoc(cam_f, nullptr, &mx);
    return mx / mn;
}

double compute_iou(const cv::Mat& cam_f, const cv::Mat& gt) {
    int inter = 0, uni = 0;
    for (int r = 0; r < cam_f.rows; ++r)
        for (int c = 0; c < cam_f.cols; ++c) {
            bool cam_on = cam_f.at<float>(r, c) > 0.5f;
            bool gt_on  = gt.at<float>(r, c) > 0.5f;
            if (cam_on && gt_on)  ++inter;
            if (cam_on || gt_on)  ++uni;
        }
    return uni > 0 ? double(inter) / (uni + 1e-8) : 0.0;
}

struct Result {
    std::string classification;
    double css, entropy, sharpness, iou;
};

Result classify(const cv::Mat& cam_f, double pred,
                const cv::Mat& gt,
                double css_th, double ent_th, double sharp_th, double iou_th)
{
    double css  = compute_css(cam_f);
    double ent  = compute_entropy(cam_f);
    double shrp = compute_sharpness(cam_f);
    double iou  = (pred > 0.5) ? compute_iou(cam_f, gt) : 0.0;

    std::string cls;
    if (css > css_th || ent > ent_th || shrp < sharp_th) {
        if (pred < 0.5)
            cls = "Normal Image, but CAM is misfired";
        else if (iou < iou_th)
            cls = "Fracture Image, but CAM is mislocalized";
        else
            cls = "Correctly localized fracture (but uncertain)";
    } else if (pred > 0.5 && iou >= iou_th &&
               css < css_th && ent < ent_th && shrp > sharp_th) {
        cls = "Confidently Correct Prediction";
    } else {
        cls = "Confident Prediction";
    }
    return {cls, css, ent, shrp, iou};
}

} // namespace uncertainty

// ============================================================================
// SECTION 8 — Plotting (matplot++)
// ============================================================================
namespace plotting {

void learning_curve(const std::vector<double>& train_loss,
                    const std::vector<double>& test_loss,
                    const std::vector<double>& train_acc,
                    const std::vector<double>& test_acc,
                    const std::string& save_path = "learning_curve.png")
{
    using namespace matplot;
    auto f = figure(true);
    f->size(1200, 500);

    subplot(1, 2, 0);
    plot(train_acc)->display_name("Train Accuracy");
    hold(on);
    plot(test_acc)->display_name("Validation Accuracy");
    hold(off);
    title("Training and Validation Accuracy");
    xlabel("Epochs");
    ylabel("Accuracy (%)");
    ::matplot::legend();

    subplot(1, 2, 1);
    plot(train_loss)->display_name("Train Loss");
    hold(on);
    plot(test_loss)->display_name("Validation Loss");
    hold(off);
    title("Training and Validation Loss");
    xlabel("Epochs");
    ylabel("Loss");
    ::matplot::legend();

    save(save_path);
    std::cout << "  Learning-curve plot saved: " << save_path << "\n";
}

void roc_curve_plot(const std::vector<double>& fpr,
                    const std::vector<double>& tpr,
                    double auc_val,
                    const std::string& save_path = "roc_curve.png")
{
    using namespace matplot;
    auto f = figure(true);
    std::ostringstream lbl;
    lbl << "ROC (AUC = " << std::fixed << std::setprecision(2) << auc_val << ")";
    plot(fpr, tpr)->display_name(lbl.str());
    hold(on);
    plot({0.0, 1.0}, {0.0, 1.0}, "--")->display_name("Random");
    hold(off);
    xlim({0.0, 1.0});
    ylim({0.0, 1.05});
    xlabel("False Positive Rate");
    ylabel("True Positive Rate");
    title("Receiver Operating Characteristic");
    ::matplot::legend()->location(matplot::legend::general_alignment::bottomright);
    save(save_path);
    std::cout << "  ROC plot saved: " << save_path << "\n";
}

} // namespace plotting

// ============================================================================
// SECTION 9 — I/O helpers (CSV + JSON)
// ============================================================================
namespace io {

void save_csv(const std::string& path,
              const std::vector<std::string>& header,
              const std::vector<std::vector<std::string>>& rows)
{
    std::ofstream f(path);
    for (size_t i = 0; i < header.size(); ++i)
        f << header[i] << (i + 1 < header.size() ? "," : "\n");
    for (auto& row : rows)
        for (size_t i = 0; i < row.size(); ++i)
            f << row[i] << (i + 1 < row.size() ? "," : "\n");
}

void save_metrics_json(const std::string& path,
                       const json& train_m, const json& test_m)
{
    json j;
    j["training"] = train_m;
    j["testing"]  = test_m;
    std::ofstream f(path);
    f << j.dump(4);
}

} // namespace io

// ============================================================================
// SECTION 10 — ROC / AUC computation (moved before phase2 so it can be used)
// ============================================================================
namespace roc_helpers {

struct ROCData {
    std::vector<double> fpr, tpr;
    double auc = 0.0;
};

ROCData compute(const std::vector<int>& labels,
                const std::vector<float>& scores)
{
    int n = static_cast<int>(labels.size());
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(),
        [&](int a, int b) { return scores[a] > scores[b]; });

    int P = 0, N = 0;
    for (int y : labels) { if (y == 1) ++P; else ++N; }

    ROCData r;
    r.fpr.push_back(0.0);
    r.tpr.push_back(0.0);
    int tp = 0, fp = 0;
    for (int i = 0; i < n; ++i) {
        if (labels[idx[i]] == 1) ++tp; else ++fp;
        r.tpr.push_back(P > 0 ? double(tp) / P : 0);
        r.fpr.push_back(N > 0 ? double(fp) / N : 0);
    }
    for (size_t i = 1; i < r.fpr.size(); ++i)
        r.auc += 0.5 * (r.fpr[i] - r.fpr[i - 1]) * (r.tpr[i] + r.tpr[i - 1]);
    return r;
}

} // namespace roc_helpers

// ============================================================================
// SECTION 9b — Phase-2 helpers (uncertainty-weighted loss + evaluation)
// ============================================================================
namespace phase2 {

// Uncertainty-weighted BCE loss:
//   L = BCEWithLogitsLoss(output, target) + weight * uncertainty_score
torch::Tensor uncertainty_weighted_loss(
    torch::Tensor output, torch::Tensor target, double uncertainty_score,
    double weight = 0.5)
{
    auto bce = torch::nn::functional::binary_cross_entropy_with_logits(
        output, target);
    return bce + weight * uncertainty_score;
}

// Generate the raw normalised CAM tensor [H, W] for a single image in a batch
// using the already-saved cam_features from the model's last forward pass.
torch::Tensor cam_tensor_for_image(ResNet& model, int batch_idx) {
    auto feat_i  = model->cam_features[batch_idx].cpu();
    auto fc_w    = model->fc->weight.squeeze(0).cpu();
    int C = feat_i.size(0), H = feat_i.size(1), W = feat_i.size(2);
    auto cam_flat = torch::matmul(fc_w, feat_i.reshape({C, H * W}));
    auto cam_t    = torch::relu(cam_flat.reshape({H, W}));
    float mx = cam_t.max().item<float>();
    if (mx > 1e-8f) cam_t = cam_t / mx;
    return cam_t;
}

// Compute uncertainty = (1 - confidence) + 0.5 * cam_spread
double compute_uncertainty(double confidence, torch::Tensor cam_t) {
    double softmax_unc = 1.0 - confidence;
    int H = cam_t.size(0), W = cam_t.size(1);
    float cam_spread = (cam_t > 0.5f).sum().item<float>() / (H * W);
    return softmax_unc + 0.5 * cam_spread;
}

struct EvalMetrics {
    double accuracy = 0;
    double f1_macro = 0;
    double auc      = 0;
};

// Evaluate model on a data loader and return accuracy, macro-F1, AUC.
// Templated to accept any DataLoader type returned by make_data_loader.
template <typename DataLoaderT>
EvalMetrics evaluate_model(
    ResNet& model,
    DataLoaderT& loader,
    torch::Device device,
    const std::string& phase_name)
{
    model->eval();
    std::vector<int>   all_labels, all_preds;
    std::vector<float> all_scores;

    torch::NoGradGuard no_grad;
    for (auto& batch : loader) {
        auto images  = batch.data.to(device);
        auto labels  = batch.target.to(device).unsqueeze(1);
        auto outputs = model->forward(images);
        auto probs   = torch::sigmoid(outputs);
        auto predicted = (probs > 0.5).to(torch::kFloat32);

        auto lbl = labels.detach().cpu().to(torch::kInt32).flatten();
        auto prd = predicted.detach().cpu().to(torch::kInt32).flatten();
        auto scr = probs.detach().cpu().flatten();
        for (int i = 0; i < lbl.size(0); ++i) {
            all_labels.push_back(lbl[i].item<int>());
            all_preds.push_back(prd[i].item<int>());
            all_scores.push_back(scr[i].item<float>());
        }
    }

    auto m = metrics::compute(all_labels, all_preds);
    double f1_macro = (m.f1[0] + m.f1[1]) / 2.0;
    auto roc = roc_helpers::compute(all_labels, all_scores);

    std::cout << "  [" << phase_name << "] Accuracy: " << std::fixed
              << std::setprecision(4) << m.accuracy << "%"
              << "  F1-macro: " << f1_macro
              << "  AUC: " << roc.auc << "\n";

    return {m.accuracy, f1_macro, roc.auc};
}

} // namespace phase2

// ============================================================================
// MAIN
// ============================================================================
int main() {

    // ---- Configuration ----
    std::cout << "Program started!\n" << std::flush;  // add this
    Config cfg;

    // Create output directories
    fs::create_directories(cfg.checkpoint_dir);
    fs::create_directories(cfg.results_dir);
    fs::create_directories(cfg.cam_output_dir);
    fs::create_directories(cfg.final_output_dir);

    // ---- Device ----
    torch::Device device(torch::kCPU);
    if (torch::cuda::is_available()) {
        device = torch::Device(torch::kCUDA);
        std::cout << "CUDA is available. Using GPU.\n";
        std::cout << "Number of GPUs: " << torch::cuda::device_count() << "\n";
    } else {
        std::cout << "CUDA is not available. Using CPU.\n";
    }

    // ================================================================
    // PREPROCESSING — sample images + augmented grid (notebook cells 3-5)
    // ================================================================
    {
        std::cout << "\n=== Preprocessing: loading sample images ===\n";
        constexpr int num_preview = 16;
        std::vector<cv::Mat> preview_imgs;
        std::vector<std::string> preview_titles;

        for (auto& cls : fs::directory_iterator(cfg.train_dir)) {
            if (!cls.is_directory()) continue;
            std::string cls_name = cls.path().filename().string();
            for (auto& pat : fs::directory_iterator(cls)) {
                if (!pat.is_directory()) continue;
                std::string pat_name = pat.path().filename().string();
                for (auto& study : fs::directory_iterator(pat)) {
                    if (!study.is_directory()) continue;
                    for (auto& img_e : fs::directory_iterator(study)) {
                        if (img_e.path().extension() != ".png") continue;
                        cv::Mat img = cv::imread(img_e.path().string());
                        if (img.empty()) continue;
                        // ImageEnhance.Contrast(image).enhance(1.5)
                        cv::Mat contrast = transforms::enhance_contrast(img, 1.5f);
                        preview_imgs.push_back(contrast);
                        preview_titles.push_back(cls_name + " - " + pat_name);
                        if ((int)preview_imgs.size() >= num_preview) break;
                    }
                    if ((int)preview_imgs.size() >= num_preview) break;
                }
                if ((int)preview_imgs.size() >= num_preview) break;
            }
            if ((int)preview_imgs.size() >= num_preview) break;
        }

        // Save raw preview grid (like matplotlib 4x4 grid)
        if (!preview_imgs.empty()) {
            constexpr int rows = 4, cols = 4, cell = 224;
            cv::Mat grid(rows * cell, cols * cell, CV_8UC3, cv::Scalar(255, 255, 255));
            for (int i = 0; i < std::min((int)preview_imgs.size(), rows * cols); ++i) {
                cv::Mat resized;
                cv::resize(preview_imgs[i], resized, cv::Size(cell, cell));
                if (resized.channels() == 1)
                    cv::cvtColor(resized, resized, cv::COLOR_GRAY2BGR);
                int r = i / cols, c = i % cols;
                resized.copyTo(grid(cv::Rect(c * cell, r * cell, cell, cell)));
                cv::putText(grid, preview_titles[i],
                    cv::Point(c * cell + 5, r * cell + 20),
                    cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(0, 255, 0), 1);
            }
            cv::imwrite("preview_grid.png", grid);
            std::cout << "  Preview grid saved: preview_grid.png\n";
        }

        // Save augmented grid (transform1 applied)
        if (!preview_imgs.empty()) {
            constexpr int rows = 4, cols = 4, cell = 224;
            cv::Mat grid(rows * cell, cols * cell, CV_8UC3, cv::Scalar(255, 255, 255));
            for (int i = 0; i < std::min((int)preview_imgs.size(), rows * cols); ++i) {
                auto tensor = transforms::train_transform(preview_imgs[i]);
                tensor = tensor * 0.5 + 0.5;  // un-normalise for display
                cv::Mat aug = transforms::tensor_to_mat(tensor);
                cv::resize(aug, aug, cv::Size(cell, cell));
                int r = i / cols, c = i % cols;
                aug.copyTo(grid(cv::Rect(c * cell, r * cell, cell, cell)));
            }
            cv::imwrite("augmented_grid.png", grid);
            std::cout << "  Augmented grid saved: augmented_grid.png\n";
        }
    }

    // ================================================================
    // DATALOADERS (notebook cells 6-8)
    // ================================================================
    std::cout << "\n=== Creating Datasets & DataLoaders ===\n";

    auto train_dataset = MURADataset(cfg.train_dir, true)
        .map(torch::data::transforms::Stack<>());
    auto test_dataset = MURADataset(cfg.valid_dir, false)
        .map(torch::data::transforms::Stack<>());

    auto train_loader = torch::data::make_data_loader(
        std::move(train_dataset),
        torch::data::DataLoaderOptions()
            .batch_size(cfg.train_batch)
            .workers(4)
            .enforce_ordering(false));

    auto test_loader = torch::data::make_data_loader(
        std::move(test_dataset),
        torch::data::DataLoaderOptions()
            .batch_size(cfg.test_batch)
            .workers(4)
            .enforce_ordering(false));

    // ================================================================
    // MODEL DEFINITION (notebook cells 10-11)
    // ================================================================
    std::cout << "\n=== Initialising ResNet-101 ===\n";
    auto model = make_resnet101(/*num_classes=*/1);
    model->to(device);

    // nn.BCEWithLogitsLoss()
    auto criterion = torch::nn::BCEWithLogitsLoss();

    // torch.optim.Adam(model.parameters(), lr=0.001)
    torch::optim::Adam optimizer(
        model->parameters(),
        torch::optim::AdamOptions(cfg.learning_rate));

    // Resume from checkpoint if available
    int start_epoch = 0;
    if (!cfg.resume_checkpoint.empty())
        start_epoch = load_checkpoint(model, optimizer, cfg.resume_checkpoint);

    // Print parameter count
    {
        int64_t total = 0;
        for (auto& p : model->parameters()) total += p.numel();
        std::cout << "  Total parameters: " << total << "\n";
    }

    // ================================================================
    // TRAINING + TESTING LOOP (notebook cells 14-18)
    // ================================================================
    std::cout << "\n=== Training ===\n";

    std::vector<double> all_train_losses, all_test_losses;
    std::vector<double> all_train_accs,   all_test_accs;

    json train_metrics_json = json::array();
    json test_metrics_json  = json::array();

    std::vector<std::vector<std::string>> train_csv_rows, test_csv_rows;

    // Kept for ROC at end
    std::vector<int>   last_valid_labels;
    std::vector<float> last_valid_scores;

    for (int epoch = start_epoch; epoch < cfg.num_epochs; ++epoch) {

        // ---- Training ----
        model->train();
        double running_loss = 0.0;
        int correct = 0, total = 0, batch_idx = 0;
        std::vector<int> ep_train_labels, ep_train_preds;

        for (auto& batch : *train_loader) {
            auto inputs = batch.data.to(device);
            auto labels = batch.target.to(device).unsqueeze(1); // [B,1]

            optimizer.zero_grad();
            auto outputs = model->forward(inputs);
            auto loss = criterion(outputs, labels);
            loss.backward();
            optimizer.step();

            running_loss += loss.item<double>();
            auto predicted = (torch::sigmoid(outputs) > 0.5).to(torch::kFloat32);
            correct += (predicted == labels).sum().item<int>();
            total   += labels.size(0);

            auto lbl = labels.detach().cpu().to(torch::kInt32).flatten();
            auto prd = predicted.detach().cpu().to(torch::kInt32).flatten();
            for (int i = 0; i < lbl.size(0); ++i) {
                ep_train_labels.push_back(lbl[i].item<int>());
                ep_train_preds.push_back(prd[i].item<int>());
            }

            if (batch_idx % 50 == 0)
                std::cout << "  Epoch " << epoch + 1 << "/" << cfg.num_epochs
                          << "  Batch " << batch_idx
                          << "  Loss " << loss.item<double>() << "        \r"
                          << std::flush;
            ++batch_idx;
        }

        double avg_train_loss = batch_idx > 0 ? running_loss / batch_idx : 0;
        double train_acc = total > 0 ? 100.0 * correct / total : 0;
        all_train_losses.push_back(avg_train_loss);
        all_train_accs.push_back(train_acc);

        auto tm = metrics::compute(ep_train_labels, ep_train_preds);
        train_csv_rows.push_back({
            std::to_string(epoch), std::to_string(train_acc),
            std::to_string(avg_train_loss)});
        train_metrics_json.push_back({
            {"epoch", epoch},
            {"precision", tm.precision},
            {"recall",    tm.recall},
            {"f1-score",  tm.f1}});

        std::cout << "\n  Epoch " << epoch + 1 << "/" << cfg.num_epochs
                  << " | Train Loss: " << std::fixed << std::setprecision(4)
                  << avg_train_loss << ", Train Acc: " << std::setprecision(2)
                  << train_acc << "%\n";

        // Save checkpoint after every epoch
        std::string ckpt = cfg.checkpoint_dir + "/resnet101_epoch"
                         + std::to_string(epoch + 1) + ".pth";
        save_checkpoint(epoch + 1, model, optimizer, ckpt);

        // ---- Testing ----
        model->eval();
        double test_loss_sum = 0.0;
        int test_correct = 0, test_total = 0, test_batches = 0;
        std::vector<int> ep_valid_labels, ep_valid_preds;
        std::vector<float> ep_valid_scores;

        {
            torch::NoGradGuard no_grad;
            for (auto& batch : *test_loader) {
                auto images = batch.data.to(device);
                auto labels = batch.target.to(device).unsqueeze(1);

                auto outputs = model->forward(images);
                auto loss = criterion(outputs, labels);
                test_loss_sum += loss.item<double>();

                auto probs     = torch::sigmoid(outputs);
                auto predicted = (probs > 0.5).to(torch::kFloat32);
                test_correct += (predicted == labels).sum().item<int>();
                test_total   += labels.size(0);

                auto lbl = labels.detach().cpu().to(torch::kInt32).flatten();
                auto prd = predicted.detach().cpu().to(torch::kInt32).flatten();
                auto scr = probs.detach().cpu().flatten();
                for (int i = 0; i < lbl.size(0); ++i) {
                    ep_valid_labels.push_back(lbl[i].item<int>());
                    ep_valid_preds.push_back(prd[i].item<int>());
                    ep_valid_scores.push_back(scr[i].item<float>());
                }
                ++test_batches;
            }
        }

        double avg_test_loss = test_batches > 0 ? test_loss_sum / test_batches : 0;
        auto vm = metrics::compute(ep_valid_labels, ep_valid_preds);
        double test_acc = vm.accuracy;
        all_test_losses.push_back(avg_test_loss);
        all_test_accs.push_back(test_acc);

        test_csv_rows.push_back({
            std::to_string(epoch), std::to_string(test_acc),
            std::to_string(avg_test_loss)});
        test_metrics_json.push_back({
            {"epoch", epoch},
            {"precision", vm.precision},
            {"recall",    vm.recall},
            {"f1-score",  vm.f1}});

        std::cout << "  Epoch " << epoch + 1 << "/" << cfg.num_epochs
                  << " | Test Loss: " << std::setprecision(4) << avg_test_loss
                  << ", Test Acc: " << std::setprecision(2) << test_acc << "%\n";

        // Save results every epoch (CSV + JSON)
        io::save_csv(cfg.results_dir + "/training_results.csv",
            {"Epoch", "Accuracy", "Loss"}, train_csv_rows);
        io::save_csv(cfg.results_dir + "/testing_results.csv",
            {"Epoch", "Accuracy", "Loss"}, test_csv_rows);
        io::save_metrics_json(
            cfg.results_dir + "/classification_metrics(resnet101).json",
            train_metrics_json, test_metrics_json);
        std::cout << "  Results saved.\n\n";

        last_valid_labels = ep_valid_labels;
        last_valid_scores = ep_valid_scores;
    }

    // ================================================================
    // SAVE FINAL MODEL
    // ================================================================
    {
        std::string fp = cfg.checkpoint_dir + "/resnet101_final.pth";
        save_checkpoint(cfg.num_epochs, model, optimizer, fp);
        std::cout << "Final model saved: " << fp << "\n";
    }

    // ================================================================
    // PLOT LEARNING CURVES (notebook cells 18-20)
    // ================================================================
    std::cout << "\n=== Plotting Learning Curves ===\n";
    plotting::learning_curve(
        all_train_losses, all_test_losses,
        all_train_accs,   all_test_accs,
        cfg.results_dir + "/learning_curve.png");

    // ================================================================
    // PLOT ROC-AUC (notebook cell 20)
    // ================================================================
    if (!last_valid_labels.empty()) {
        std::cout << "\n=== Plotting ROC-AUC ===\n";
        auto roc = roc_helpers::compute(last_valid_labels, last_valid_scores);
        plotting::roc_curve_plot(
            roc.fpr, roc.tpr, roc.auc,
            cfg.results_dir + "/roc_curve.png");
    }

    // ================================================================
    // CAM GENERATION (notebook cells 22-25)
    // ================================================================
    std::cout << "\n=== Generating CAM Images ===\n";
    {
        MURADataset test_ds_raw(cfg.valid_dir, false);
        int cam_count = 0;

        for (size_t i = 0; i < test_ds_raw.size().value(); ++i) {
            auto example = test_ds_raw.get(i);
            cam::save_combined(model, example.data,
                "img" + std::to_string(cam_count),
                cfg.cam_output_dir, device);
            ++cam_count;
            if (cfg.cam_limit > 0 && cam_count >= cfg.cam_limit) break;
            if (cam_count % 50 == 0)
                std::cout << "  CAM images: " << cam_count << "\r" << std::flush;
        }
        std::cout << "\n  " << cam_count << " CAM images saved in "
                  << cfg.cam_output_dir << "\n";
    }

    // ================================================================
    // UNCERTAINTY ANALYSIS (notebook cells 26-32)
    // ================================================================
    std::cout << "\n=== Uncertainty Analysis ===\n";
    {
        std::vector<std::string> image_names;
        std::vector<uncertainty::Result> results;

        for (auto& entry : fs::directory_iterator(cfg.cam_output_dir)) {
            if (!entry.is_regular_file()) continue;
            auto ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext != ".png" && ext != ".jpg") continue;

            cv::Mat img = cv::imread(entry.path().string(), cv::IMREAD_GRAYSCALE);
            if (img.empty()) continue;

            cv::Mat cam_f;
            img.convertTo(cam_f, CV_32FC1, 1.0 / 255.0);

            // Simulated ground-truth mask (same placeholder as notebook)
            cv::Mat gt = cv::Mat::zeros(cam_f.size(), CV_32FC1);
            int x0 = 100, y0 = 100;
            int w = std::min(50, gt.cols - x0);
            int h = std::min(50, gt.rows - y0);
            if (w > 0 && h > 0)
                gt(cv::Rect(x0, y0, w, h)) = 1.0f;

            double model_pred = 0.8; // placeholder

            auto r = uncertainty::classify(cam_f, model_pred, gt,
                cfg.css_thresh, cfg.entropy_thresh,
                cfg.sharpness_thresh, cfg.iou_thresh);
            image_names.push_back(entry.path().filename().string());
            results.push_back(r);
        }

        // Save to CSV (replaces .xlsx output)
        std::vector<std::vector<std::string>> rows;
        for (size_t i = 0; i < results.size(); ++i)
            rows.push_back({
                image_names[i], results[i].classification,
                std::to_string(results[i].css),
                std::to_string(results[i].entropy),
                std::to_string(results[i].sharpness),
                std::to_string(results[i].iou)});
        io::save_csv("uncertainty_results.csv",
            {"Image Name","Classification","CSS","Entropy","Sharpness","IoU"}, rows);
        std::cout << "  Uncertainty results saved: uncertainty_results.csv ("
                  << results.size() << " images)\n";
    }

    // ================================================================
    // FINAL COMBINED RESULTS WITH SCORES (notebook cell 32)
    // ================================================================
    std::cout << "\n=== Generating Final Combined Result Images ===\n";
    {
        int count = 0;
        for (auto& entry : fs::directory_iterator(cfg.cam_output_dir)) {
            if (!entry.is_regular_file()) continue;
            auto ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext != ".png" && ext != ".jpg") continue;

            cv::Mat combined = cv::imread(entry.path().string());
            if (combined.empty()) continue;

            cv::Mat gray;
            cv::cvtColor(combined, gray, cv::COLOR_BGR2GRAY);
            cv::Mat cam_f;
            gray.convertTo(cam_f, CV_32FC1, 1.0 / 255.0);

            cv::Mat gt = cv::Mat::ones(cam_f.size(), CV_32FC1);
            auto r = uncertainty::classify(cam_f, 0.8, gt,
                cfg.css_thresh, cfg.entropy_thresh,
                cfg.sharpness_thresh, cfg.iou_thresh);

            // Score panel (white background with text)
            int h = combined.rows;
            cv::Mat panel(h, 224, CV_8UC3, cv::Scalar(255, 255, 255));
            auto font = cv::FONT_HERSHEY_SIMPLEX;

            std::ostringstream ss;
            ss << std::fixed << std::setprecision(2);
            cv::putText(panel, "Class: " + r.classification,
                {5, 30}, font, 0.35, {0, 0, 0}, 1);
            ss.str(""); ss << "CSS: " << r.css;
            cv::putText(panel, ss.str(), {5, 60}, font, 0.5, {0, 0, 0}, 1);
            ss.str(""); ss << "Entropy: " << r.entropy;
            cv::putText(panel, ss.str(), {5, 90}, font, 0.5, {0, 0, 0}, 1);
            ss.str(""); ss << "Sharpness: " << r.sharpness;
            cv::putText(panel, ss.str(), {5, 120}, font, 0.5, {0, 0, 0}, 1);
            ss.str(""); ss << "IoU: " << r.iou;
            cv::putText(panel, ss.str(), {5, 150}, font, 0.5, {0, 0, 0}, 1);

            cv::Mat final_img;
            cv::hconcat(combined, panel, final_img);

            std::string out = cfg.final_output_dir + "/final_"
                + entry.path().filename().string();
            cv::imwrite(out, final_img);
            ++count;
        }
        std::cout << "  " << count << " final images saved in "
                  << cfg.final_output_dir << "\n";
    }

    // ================================================================
    // PHASE 2 — Uncertainty-weighted evaluation (notebook cells 37-41)
    // ================================================================
    std::cout << "\n=== Phase 2: Uncertainty-Weighted Evaluation ===\n";

    // ---- Step 1: Compute uncertainty scores for every test image ----
    std::cout << "\n--- Step 1: Computing Uncertainty Scores ---\n";
    struct UncertSample {
        torch::Tensor image;      // CHW tensor
        float         label;      // ground-truth
        double        confidence; // sigmoid output
        double        cam_spread; // fraction of CAM > 0.5
        double        uncertainty;
    };
    std::vector<UncertSample> all_unc_samples;
    int uncertain_count = 0;

    {
        model->eval();
        model->save_cam = true;

        auto unc_ds = MURADataset(cfg.valid_dir, false)
            .map(torch::data::transforms::Stack<>());
        auto unc_loader = torch::data::make_data_loader(
            std::move(unc_ds),
            torch::data::DataLoaderOptions()
                .batch_size(cfg.test_batch).workers(2));

        torch::NoGradGuard no_grad;
        for (auto& batch : *unc_loader) {
            auto images  = batch.data.to(device);
            auto labels  = batch.target.to(device);
            auto outputs = model->forward(images);
            auto probs   = torch::sigmoid(outputs).squeeze();

            for (int i = 0; i < images.size(0); ++i) {
                double conf = probs[i].item<double>();
                auto cam_t  = phase2::cam_tensor_for_image(model, i);
                double unc   = phase2::compute_uncertainty(conf, cam_t);
                int H = cam_t.size(0), W = cam_t.size(1);
                float spread = (cam_t > 0.5f).sum().item<float>() / (H * W);

                int pred  = conf > 0.5 ? 1 : 0;
                int label = static_cast<int>(labels[i].item<float>());

                all_unc_samples.push_back({
                    images[i].cpu().clone(), labels[i].item<float>(),
                    conf, spread, unc});

                if (pred != label || unc > cfg.uncertainty_flag_th)
                    ++uncertain_count;
            }
        }
        model->save_cam = false;
    }

    // Print sample uncertainty scores
    for (int i = 0; i < std::min(5, (int)all_unc_samples.size()); ++i)
        std::cout << "  Sample " << i
                  << " | Confidence: " << std::fixed << std::setprecision(4)
                  << all_unc_samples[i].confidence
                  << " | CAM Spread: " << all_unc_samples[i].cam_spread
                  << " | Uncertainty: " << all_unc_samples[i].uncertainty << "\n";
    std::cout << "  Uncertain samples: " << uncertain_count
              << " / " << all_unc_samples.size() << "\n";

    // Save per-image uncertainty scores to CSV
    {
        std::vector<std::vector<std::string>> unc_rows;
        for (size_t i = 0; i < all_unc_samples.size(); ++i) {
            auto& s = all_unc_samples[i];
            int pred = s.confidence > 0.5 ? 1 : 0;
            std::string correct = (pred == static_cast<int>(s.label)) ? "yes" : "no";
            unc_rows.push_back({
                std::to_string(i),
                std::to_string(s.confidence),
                std::to_string(s.cam_spread),
                std::to_string(s.uncertainty),
                std::to_string(pred),
                std::to_string(static_cast<int>(s.label)),
                correct});
        }
        io::save_csv(cfg.results_dir + "/phase2_uncertainty_scores.csv",
            {"Index","Confidence","CAM_Spread","Uncertainty",
             "Predicted","Label","Correct"}, unc_rows);
        std::cout << "  Saved: phase2_uncertainty_scores.csv\n";
    }

    // ---- Step 2: Evaluate model BEFORE retraining ----
    std::cout << "\n--- Step 2: Evaluate Before Retraining ---\n";
    phase2::EvalMetrics before_metrics;
    {
        auto eval_ds = MURADataset(cfg.valid_dir, false)
            .map(torch::data::transforms::Stack<>());
        auto eval_loader = torch::data::make_data_loader(
            std::move(eval_ds),
            torch::data::DataLoaderOptions()
                .batch_size(cfg.test_batch).workers(2));
        before_metrics = phase2::evaluate_model(
            model, *eval_loader, device, "Before Retraining");
    }

    // Save pre-retraining model for CAM comparison later
    {
        std::string pre_path = cfg.checkpoint_dir + "/resnet101_pre_retrain.pth";
        save_checkpoint(cfg.num_epochs, model, optimizer, pre_path);
    }

    // Collect a few sample images for before/after CAM comparison
    std::vector<torch::Tensor> cam_compare_images;
    std::vector<int>           cam_compare_labels;
    {
        MURADataset cmp_ds(cfg.valid_dir, false);
        for (int i = 0; i < std::min(cfg.cam_compare_samples,
                                     (int)cmp_ds.size().value()); ++i) {
            auto ex = cmp_ds.get(i);
            cam_compare_images.push_back(ex.data);
            cam_compare_labels.push_back(static_cast<int>(ex.target.item<float>()));
        }
    }

    // Generate "before" CAM images
    std::vector<cv::Mat> before_cams;
    for (auto& img_t : cam_compare_images)
        before_cams.push_back(cam::generate(model, img_t, device));

    // ---- Step 3: Retrain with uncertainty-weighted loss ----
    std::cout << "\n--- Step 3: Uncertainty-Weighted Retraining ("
              << cfg.retrain_epochs << " epochs) ---\n";
    {
        // Build a new optimizer with lower LR for fine-tuning
        torch::optim::Adam retrain_opt(
            model->parameters(),
            torch::optim::AdamOptions(cfg.retrain_lr));

        // Precompute per-sample uncertainty lookup (indexed same order as dataset)
        // We use a map: flat index -> uncertainty score
        std::unordered_map<size_t, double> unc_map;
        for (size_t i = 0; i < all_unc_samples.size(); ++i)
            unc_map[i] = all_unc_samples[i].uncertainty;

        for (int epoch = 0; epoch < cfg.retrain_epochs; ++epoch) {
            model->train();
            model->save_cam = true;

            auto retrain_ds = MURADataset(cfg.valid_dir, false)
                .map(torch::data::transforms::Stack<>());
            auto retrain_loader = torch::data::make_data_loader(
                std::move(retrain_ds),
                torch::data::DataLoaderOptions()
                    .batch_size(cfg.test_batch).workers(2));

            double running_loss = 0.0;
            int correct = 0, total = 0, batch_idx = 0;
            size_t global_idx = 0;

            for (auto& batch : *retrain_loader) {
                auto images = batch.data.to(device);
                auto labels = batch.target.to(device).unsqueeze(1);

                retrain_opt.zero_grad();
                auto outputs = model->forward(images);

                // Compute per-batch average uncertainty
                double batch_unc = 0.0;
                for (int i = 0; i < images.size(0); ++i) {
                    auto it = unc_map.find(global_idx + i);
                    batch_unc += (it != unc_map.end()) ? it->second : 0.0;
                }
                batch_unc /= images.size(0);
                global_idx += images.size(0);

                auto loss = phase2::uncertainty_weighted_loss(
                    outputs, labels, batch_unc, cfg.unc_loss_weight);
                loss.backward();
                retrain_opt.step();

                running_loss += loss.item<double>();
                auto predicted = (torch::sigmoid(outputs) > 0.5).to(torch::kFloat32);
                correct += (predicted == labels).sum().item<int>();
                total   += labels.size(0);
                ++batch_idx;
            }
            model->save_cam = false;

            double avg_loss = batch_idx > 0 ? running_loss / batch_idx : 0;
            double acc = total > 0 ? 100.0 * correct / total : 0;
            std::cout << "  Retrain Epoch " << epoch + 1 << "/" << cfg.retrain_epochs
                      << " | Loss: " << std::fixed << std::setprecision(4) << avg_loss
                      << ", Acc: " << std::setprecision(2) << acc << "%\n";
        }

        // Save retrained model
        std::string retrained_path = cfg.checkpoint_dir + "/resnet101_retrained.pth";
        save_checkpoint(cfg.num_epochs + cfg.retrain_epochs,
                        model, retrain_opt, retrained_path);
        std::cout << "  Retrained model saved: " << retrained_path << "\n";
    }

    // ---- Step 4: Evaluate model AFTER retraining ----
    std::cout << "\n--- Step 4: Evaluate After Retraining ---\n";
    phase2::EvalMetrics after_metrics;
    {
        auto eval_ds2 = MURADataset(cfg.valid_dir, false)
            .map(torch::data::transforms::Stack<>());
        auto eval_loader2 = torch::data::make_data_loader(
            std::move(eval_ds2),
            torch::data::DataLoaderOptions()
                .batch_size(cfg.test_batch).workers(2));
        after_metrics = phase2::evaluate_model(
            model, *eval_loader2, device, "After Retraining");
    }

    // Performance comparison
    std::cout << "\n--- Performance Comparison ---\n";
    std::cout << "  Accuracy:  " << std::fixed << std::setprecision(4)
              << before_metrics.accuracy << "% -> " << after_metrics.accuracy << "%\n";
    std::cout << "  F1-macro:  " << before_metrics.f1_macro
              << " -> " << after_metrics.f1_macro << "\n";
    std::cout << "  ROC-AUC:   " << before_metrics.auc
              << " -> " << after_metrics.auc << "\n";

    // Save comparison to JSON
    {
        json cmp;
        cmp["before"] = {{"accuracy", before_metrics.accuracy},
                         {"f1_macro", before_metrics.f1_macro},
                         {"auc",      before_metrics.auc}};
        cmp["after"]  = {{"accuracy", after_metrics.accuracy},
                         {"f1_macro", after_metrics.f1_macro},
                         {"auc",      after_metrics.auc}};
        std::ofstream f(cfg.results_dir + "/phase2_comparison.json");
        f << cmp.dump(4);
        std::cout << "  Saved: phase2_comparison.json\n";
    }

    // ---- Step 5: CAM comparison — Before vs After Retraining ----
    std::cout << "\n--- Step 5: CAM Comparison (Before vs After) ---\n";
    {
        // Generate "after" CAM images
        std::vector<cv::Mat> after_cams;
        for (auto& img_t : cam_compare_images)
            after_cams.push_back(cam::generate(model, img_t, device));

        // Create side-by-side comparison: Original | Before CAM | After CAM
        for (int i = 0; i < (int)cam_compare_images.size(); ++i) {
            cv::Mat orig = transforms::tensor_to_mat(
                cam_compare_images[i].detach().cpu());
            cv::resize(orig, orig, cv::Size(224, 224));

            cv::Mat row;
            cv::hconcat(orig, before_cams[i], row);
            cv::hconcat(row, after_cams[i], row);

            // Add labels on top
            cv::putText(row, "Original",
                {10, 20}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {0, 255, 0}, 1);
            cv::putText(row, "Before Retrain",
                {234, 20}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {0, 255, 0}, 1);
            cv::putText(row, "After Retrain",
                {458, 20}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {0, 255, 0}, 1);

            std::string label_str = cam_compare_labels[i] == 1
                ? "Fracture" : "Normal";
            cv::putText(row, "GT: " + label_str,
                {10, row.rows - 10}, cv::FONT_HERSHEY_SIMPLEX, 0.4, {255, 255, 0}, 1);

            std::string out = cfg.final_output_dir + "/cam_compare_"
                + std::to_string(i) + ".png";
            cv::imwrite(out, row);
        }
        std::cout << "  " << cam_compare_images.size()
                  << " CAM comparison images saved in "
                  << cfg.final_output_dir << "\n";
    }

    // ---- Step 6: Recompute uncertainty after retraining ----
    std::cout << "\n--- Step 6: Post-Retraining Uncertainty Scores ---\n";
    {
        model->eval();
        model->save_cam = true;

        auto post_ds = MURADataset(cfg.valid_dir, false)
            .map(torch::data::transforms::Stack<>());
        auto post_loader = torch::data::make_data_loader(
            std::move(post_ds),
            torch::data::DataLoaderOptions()
                .batch_size(cfg.test_batch).workers(2));

        std::vector<double> post_unc;
        int post_uncertain = 0;

        torch::NoGradGuard no_grad;
        for (auto& batch : *post_loader) {
            auto images  = batch.data.to(device);
            auto labels  = batch.target.to(device);
            auto outputs = model->forward(images);
            auto probs   = torch::sigmoid(outputs).squeeze();

            for (int i = 0; i < images.size(0); ++i) {
                double conf = probs[i].item<double>();
                auto cam_t  = phase2::cam_tensor_for_image(model, i);
                double unc   = phase2::compute_uncertainty(conf, cam_t);

                post_unc.push_back(unc);
                int pred  = conf > 0.5 ? 1 : 0;
                int label = static_cast<int>(labels[i].item<float>());
                if (pred != label || unc > cfg.uncertainty_flag_th)
                    ++post_uncertain;
            }
        }
        model->save_cam = false;

        // Compare before/after uncertainty distributions
        double avg_before = 0, avg_after = 0;
        for (auto& u : all_unc_samples) avg_before += u.uncertainty;
        for (auto& u : post_unc)        avg_after  += u;
        if (!all_unc_samples.empty())
            avg_before /= all_unc_samples.size();
        if (!post_unc.empty())
            avg_after /= post_unc.size();

        std::cout << "  Before retraining — avg uncertainty: "
                  << std::fixed << std::setprecision(4) << avg_before
                  << ", uncertain: " << uncertain_count
                  << "/" << all_unc_samples.size() << "\n";
        std::cout << "  After  retraining — avg uncertainty: "
                  << avg_after << ", uncertain: " << post_uncertain
                  << "/" << post_unc.size() << "\n";

        // Save post-retraining uncertainty CSV
        std::vector<std::vector<std::string>> post_rows;
        for (size_t i = 0; i < post_unc.size(); ++i) {
            double before_u = (i < all_unc_samples.size())
                ? all_unc_samples[i].uncertainty : 0.0;
            post_rows.push_back({
                std::to_string(i),
                std::to_string(before_u),
                std::to_string(post_unc[i]),
                std::to_string(before_u - post_unc[i])});
        }
        io::save_csv(cfg.results_dir + "/phase2_uncertainty_comparison.csv",
            {"Index","Unc_Before","Unc_After","Improvement"}, post_rows);
        std::cout << "  Saved: phase2_uncertainty_comparison.csv\n";
    }

    std::cout << "\n=== Phase 2 Complete ===\n";
    std::cout << "\n=== Pipeline Complete ===\n";
    return 0;
}
