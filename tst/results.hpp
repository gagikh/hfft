/**
 * @file results.hpp
 * @brief Benchmark results as CSV files: '# key: value' lines, then a CSV table
 *
 * Keys written for every file: kind, title, device, compute_capability, sms, l2_bytes,
 * cuda_runtime, cuda_driver, run (start time of the run, the same in every file of one run),
 * plus the benchmark's own parameters (extra_keys).
 */

#pragma once

#include <map>
#include <string>
#include <vector>

namespace HFFT {

/// Folder of the result files (--results=<dir>), relative to the working directory
extern std::string results_dir;

/// Name of the GPU, written into every file (set by main from report_device_capabilities())
extern std::string device_name;

/**
 * @brief Writes <results_dir>/<name>.csv
 * @param columns  header of the table
 * @param rows     one vector of cells per line (already formatted)
 * @param extra_keys benchmark parameters, written as '# key: value'
 * @return the path written
 */
std::string write_table(const std::string &name,
                        const std::string &title,
                        const std::vector<std::string> &columns,
                        const std::vector<std::vector<std::string>> &rows,
                        const std::map<std::string, std::string> &extra_keys);

} // namespace HFFT
