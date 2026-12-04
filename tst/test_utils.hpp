/**
 * @file test_utils.hpp
 * @brief Helpers shared by the tests and benchmarks: command-line options, timing
 *        statistics, cuFFT error checks
 *
 *     HFFT::options_t options("what the program does");
 *     options.add("iterations", "timed iterations", 20);
 *     options.parse(app);                 // handles --help, exits on unknown options
 *     const auto n = options.get_int("iterations");
 */

#pragma once

#include <common.hpp>

#include <QCommandLineParser>
#include <QCoreApplication>

#include <cufft.h>
#include <cuda_runtime_api.h>

#include <functional>
#include <string>
#include <vector>

/// Throws (HFFT::error_t) when the cuFFT call @p expr does not return CUFFT_SUCCESS
#define CUFFT_CHECK(expr) HFFT::cufft_check((expr), #expr, __FILE__, __LINE__, __func__)

namespace HFFT {

/// Implementation of CUFFT_CHECK
void cufft_check(cufftResult err, const char *expr, const char *file, int line, const char *func);

/// Statistics of repeated timings (milliseconds)
struct stat_t
{
    double min = 0;
    double median = 0;
    double avg = 0;
    double std = 0;
    int count = 0;
    double mhz_cool = 0; ///< time_calls with a cool-down: the SM clock after it, before the warm-up
    double mhz_hot = 0;  ///< ... and right after the timed calls
};

/// min, median, average and standard deviation of @p values
stat_t statistics(std::vector<double> values);

/**
 * @brief Times @p call, which enqueues work on @p stream: with @p cool_down_ms > 0 first an idle
 *        pause (the GPU cools down and its clock recovers: every series starts from the same state)
 *        and a measurement of the SM clock; then @p warm_ups untimed calls, untimed calls for at
 *        least @p warm_up_ms (clocks and power settle under load), @p iterations timed calls, each
 *        between two events, and with the cool-down the SM clock again
 */
stat_t time_calls(const std::function<void()> &call, cudaStream_t stream, int warm_ups, int warm_up_ms, int iterations,
                  int cool_down_ms = 0);

/**
 * @brief Kernels one call of @p call launches: the call is captured into a CUDA graph on @p stream
 *        (not executed) and its kernel nodes are counted
 * @return the number of kernels, or -1 if the call cannot be captured
 */
int kernels_per_call(const std::function<void()> &call, cudaStream_t stream);

/**
 * @class options_t
 * @brief Command-line options with defaults and help texts (QCommandLineParser)
 */
class options_t
{
public:
    explicit options_t(const char *description);

    options_t &add(const char *name, const char *description, int default_value);
    options_t &add(const char *name, const char *description, const std::string &default_value);

    /// Parses the application's arguments; prints the help and exits for --help or errors
    void parse(const QCoreApplication &app);

    int get_int(const char *name) const;
    long long get_long(const char *name) const;
    std::string get_string(const char *name) const;
    /// A comma separated list of integers ("256,1024"); empty: an empty list
    std::vector<long long> get_list(const char *name) const;

private:
    QCommandLineParser m_parser;
    std::vector<QCommandLineOption> m_options;
    const QCommandLineOption &find(const char *name) const;
};

} // namespace HFFT
