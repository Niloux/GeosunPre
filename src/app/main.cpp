#include "app/pipeline.h"
#include "core/build_info.h"
#include "export/bundle_export.h"
#include "io/las.h"
#include "gpu/device.h"
#include "gpu/inference.h"
#include "frontend/frontend.h"
#include <iostream>

namespace geosun {
namespace {
struct Command {
  const char* name;
  const char* usage;
  void (*execute)(const Arguments&);
};

void RunCommand(const Arguments& args) {
#ifndef GEOSUN_DELIVERY_MODE
  Log("GeosunPre: " + BuildInfo().dump());
#endif
  Run(args);
}

void Help(const Arguments&);

const Command Commands[] = {
#ifdef GEOSUN_DELIVERY_MODE
    {"run", "", RunCommand},
    {"check-models", "",
     [](const Arguments& args) {
       args.Validate({"--models", "--image", "--gpu"});
       SelectCudaDeviceFromArgs(args, 0);
       const auto report = CheckModels(
           args.Get("--models").empty() ? DefaultModels() : args.Path("--models"),
           args.Path("--image"));
       std::cout << Json{{"passed", report.value("passed", false)}}.dump() << '\n';
     }},
    {"help", "", Help},
    {"--help", nullptr, Help},
#else
    {"run",
     "(--project FILE.pro | --camera-calib JSON) --images DIR [--images DIR ...] "
     "--camera-pos FILE --pos FILE --pos-enh FILE --las FILE --output OUT\n"
     "      [--work WORK] [--debug] [--models MODELS] [--config JSON] [--gpu INDEX] "
     "[--progress-file JSONL] [--no-las-supervision]\n"
     "  geosunpre run --work WORK [--stage "
     "prepare|masks|features|matches|sfm|align|shutter|cleanup|export]",
     RunCommand},
    {"prepare",
     "(--project FILE.pro | --camera-calib JSON) --images DIR [--images DIR ...] "
     "--camera-pos FILE --pos FILE --pos-enh FILE --las FILE --output OUT [--work WORK] [--debug]",
     RunCommand},
    {"export",
     "--work WORK --output OUT [--gpu INDEX] [--no-ply] [--ply-voxel METRES] "
     "[--no-las-supervision] [--debug]",
     Export},
    {"check", "--output DIR [--project FILE.pro]",
     [](const Arguments& args) {
       args.Validate({"--output", "--project"});
       std::cout << CheckBundle(args.Path("--output"), args.Get("--project")).dump(2) << '\n';
     }},
    {"info", "[--gpu INDEX]",
     [](const Arguments& args) {
       args.Validate({"--gpu"});
       SelectCudaDeviceFromArgs(args, 0);
       auto info = BuildInfo();
       info["runtime"] = "C++17/CUDA/TensorRT 10.13";
       info["gpu"] = GpuInfo();
       info["default_models"] = DefaultModels().u8string();
       std::cout << info.dump(2) << '\n';
     }},
    {"check-models", "--image FILE [--models MODELS] [--gpu INDEX]",
     [](const Arguments& args) {
       args.Validate({"--models", "--image", "--gpu"});
       SelectCudaDeviceFromArgs(args, 0);
       std::cout << CheckModels(
                        args.Get("--models").empty() ? DefaultModels() : args.Path("--models"),
                        args.Path("--image"))
                        .dump(2)
                 << '\n';
     }},
    {"las-ply", "--las FILE --output FILE [--voxel METRES]",
     [](const Arguments& args) {
       args.Validate({"--las", "--output", "--voxel"});
       std::cout << ExportLasPly(args.Path("--las"), ReadLasHeader(args.Path("--las")),
                                 args.Path("--output"), args.Number("--voxel", .05))
                        .dump(2)
                 << '\n';
     }},
    {"help", "", Help},
    {"--help", nullptr, Help},
#endif
};

void Help(const Arguments&) {
#ifdef GEOSUN_DELIVERY_MODE
  std::cout << "Geosun 3DGS Runtime\n";
#else
  std::cout << "GeosunPre " << BuildVersion << " - native dual-fisheye/LAS reconstruction\n";
  for (const auto& command : Commands) {
    if (command.usage)
      std::cout << "  geosunpre " << command.name << (*command.usage ? " " : "") << command.usage
                << '\n';
  }
  std::cout << "  Use --debug to keep the work directory for stage resume or export.\n"
               "  Photo directories with pose-bound JPEGs at the top are read flat, else recursively.\n"
               "  Delivery options: [--supervision-models MODELS] [--supervision-max-size PIXELS]\n"
               "    [--supervision-boundary PIXELS] [--supervision-mask-dir DIR]\n"
               "    [--supervision-cache-mb MIB] [--no-las-supervision] [--no-static-masks]\n"
               "    [--no-crop-valid-domain] [--no-ply] [--ply-voxel METRES] [--ply-max-points N]\n"
               "  See README.md and docs/output.md for defaults and delivery details.\n";
#endif
}
}  // namespace

int Main(const std::vector<std::string>& argv) {
  try {
    const Arguments args(argv);
    for (const auto& command : Commands) {
      if (args.command == command.name) {
        command.execute(args);
        return 0;
      }
    }
#ifdef GEOSUN_DELIVERY_MODE
    Help(args);
    return 1;
#else
    throw std::runtime_error("Unknown command: " + args.command);
#endif
  } catch (const std::exception& error) {
#ifdef GEOSUN_DELIVERY_MODE
    std::cerr << "Preprocess error: " << error.what() << '\n';
#else
    std::cerr << "geosunpre: " << error.what() << '\n';
#endif
    return 1;
  }
}
}  // namespace geosun
#ifdef _WIN32
int wmain(int argc, wchar_t** argv) { return geosun::Main(geosun::Utf8Arguments(argc, argv)); }
#else
int main(int argc, char** argv) { return geosun::Main(geosun::Utf8Arguments(argc, argv)); }
#endif
