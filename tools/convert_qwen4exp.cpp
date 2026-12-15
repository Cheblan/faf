#include "formats/convert_qwen4exp.hpp"
#include "tools/convert_common.hpp"

int main(int argc, char **argv) {
    return strix::tools::run_convert_main("convert_qwen4exp", argc, argv, [](strix::ConvertOptions &o) {
        if (o.vision) {
            const std::string path = o.src_dir + "/config.json";
            strix::tools::populate_vision_config(strix::tools::read_config_json(path), path, o);
        }
        strix::convert_qwen4exp(o);
    });
}
