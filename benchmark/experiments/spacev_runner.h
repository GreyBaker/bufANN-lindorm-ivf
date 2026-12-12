#pragma once
// Shared measurement protocol, not an index implementation. All engine errors
// escape the worker, join every thread, and invalidate the native trial.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace spacev {
using Clock = std::chrono::steady_clock;
inline void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
inline double elapsed(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}
struct Args {
    std::map<std::string, std::string> values;
    Args(int argc, char** argv) {
        check(argc % 2 == 1, "Expected --key value pairs");
        const std::set<std::string> allowed{"--mode","--index","--source","--query","--end-query",
            "--schedule","--barriers","--milestone-queries","--base-count","--effort","--output","--query-threads",
            "--mutation-threads","--insert-threads","--delete-threads",
            "--append-threads","--reassign-threads","--budget-gb","--buffer-frames",
            "--update-rate","--progress-s","--posting-pages"};
        for (int i = 1; i < argc; i += 2)
            check(allowed.count(argv[i]) &&
                  values.emplace(argv[i], argv[i + 1]).second, "Duplicate/invalid argument");
        if (values.count("--effort"))
            check(number("effort", 0) > 0 && number("effort", 0) <= UINT32_MAX, "Invalid search effort");
    }
    std::string get(const std::string& key, const std::string& fallback = "") const {
        auto i = values.find("--" + key);
        return i == values.end() ? fallback : i->second;
    }
    std::string need(const std::string& key) const {
        auto v = get(key); check(!v.empty(), "Missing --" + key); return v;
    }
    uint64_t number(const std::string& key, uint64_t fallback) const {
        auto v = get(key, std::to_string(fallback));
        size_t used = 0;
        check(!v.empty() && v.front() != '-', "Negative/empty --" + key);
        auto n = std::stoull(v, &used);
        check(used == v.size(), "Invalid integer --" + key);
        return n;
    }
};
template<class T> inline void read(std::istream& in, T* p, size_t count) {
    check(count <= size_t(std::numeric_limits<std::streamsize>::max()) / sizeof(T), "Read overflow");
    in.read(reinterpret_cast<char*>(p), std::streamsize(count * sizeof(T)));
    check(bool(in), "Truncated input");
}
struct Shape { uint32_t rows, dim; };
static_assert(sizeof(Shape) == 8);
inline Shape shape(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    Shape s{}; read(in, &s, 1);
    check(s.rows > 0 && s.dim > 0 && s.dim <= 65536 &&
          std::filesystem::file_size(path) == 8 + uint64_t(s.rows) * s.dim, "Invalid int8 matrix: " + path);
    return s;
}
struct Matrix {
    Shape s;
    std::vector<int8_t> values;
    explicit Matrix(const std::string& path) : s(shape(path)) {
        check(s.rows <= 100000, "Query cohort exceeds the bounded experiment size");
        values.resize(uint64_t(s.rows) * s.dim);
        std::ifstream in(path, std::ios::binary); in.seekg(8); read(in, values.data(), values.size());
    }
    const int8_t* row(uint32_t i) const { return values.data() + uint64_t(i) * s.dim; }
};
inline std::vector<uint32_t> ids(const std::string& path, uint32_t capacity) {
    std::ifstream in(path, std::ios::binary);
    uint32_t n = 0; read(in, &n, 1);
    check(n > 0 && n <= capacity && std::filesystem::file_size(path) == 4 + uint64_t(n) * 4,
          "Invalid counted IDs: " + path);
    std::vector<uint32_t> result(n); read(in, result.data(), n);
    auto sorted = result; std::sort(sorted.begin(), sorted.end());
    check(sorted.back() < capacity &&
          std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(), "Duplicate/out-of-range IDs");
    return result;
}
struct Hit { uint32_t id; float distance; };
static_assert(sizeof(Hit) == 8);

// Per-epoch samples are small compared with the index. Keep them directly:
// exact percentiles and raw samples, without a sampling/provenance subsystem.
struct Latencies {
    uint64_t count = 0;
    double sum = 0;
    std::vector<double> samples;
    explicit Latencies(uint64_t = 0) {}
    void add(double us) {
        ++count; sum += us;
        samples.push_back(us);
    }
};
inline void latency_record(std::ostream& out, const std::filesystem::path& folder,
                           const std::string& stem, const std::vector<Latencies>& workers) {
    std::vector<double> sample;
    uint64_t count = 0; double sum = 0;
    for (const auto& worker : workers) {
        count += worker.count; sum += worker.sum;
        sample.insert(sample.end(), worker.samples.begin(), worker.samples.end());
    }
    std::ofstream raw(folder / (stem + ".latency.bin"), std::ios::binary);
    raw.write(reinterpret_cast<const char*>(sample.data()), std::streamsize(sample.size() * sizeof(double)));
    raw.close(); check(bool(raw), "Latency sample write failed");
    std::sort(sample.begin(), sample.end());
    auto percentile = [&](double p) {
        return count ? sample[size_t(p * double(count - 1))] : 0.0;
    };
    if (!count) {
        out << ",\"latency_mean_us\":null,\"p50_us\":null,\"p90_us\":null,\"p95_us\":null"
            << ",\"p99_us\":null,\"p999_us\":null,\"latency_sample_count\":0"
            << ",\"latency_policy\":\"no_query_completions\",\"latencies\":\"" << stem << ".latency.bin\"";
        return;
    }
    out << ",\"latency_mean_us\":" << sum / count
        << ",\"p50_us\":" << percentile(.5) << ",\"p90_us\":" << percentile(.9)
        << ",\"p95_us\":" << percentile(.95) << ",\"p99_us\":" << percentile(.99)
        << ",\"p999_us\":" << percentile(.999)
        << ",\"latency_sample_count\":" << sample.size()
        << ",\"latency_policy\":\"exact\",\"latencies\":\"" << stem << ".latency.bin\"";
}
class Gate {
    std::mutex mutex;
    std::condition_variable changed;
    bool released = false;
public:
    void wait() { std::unique_lock lock(mutex); changed.wait(lock, [&] { return released; }); }
    void release() { { std::lock_guard lock(mutex); released = true; } changed.notify_all(); }
};
inline void cold_gate() {
    std::cout << "SPACEV_READY" << std::endl;
    std::string command;
    check(bool(std::getline(std::cin, command)) && command == "START",
          "Cold-cache parent did not authorize START");
}
inline std::string stem(const std::string& cohort, size_t epoch) {
    std::ostringstream out; out << cohort << "-" << std::setw(3) << std::setfill('0') << epoch;
    return out.str();
}
template<class Engine>
void batch(Engine& engine, const Matrix& queries, size_t threads, size_t epoch,
           const std::string& cohort, const std::filesystem::path& output, std::ofstream& events) {
    std::vector<Hit> hits(uint64_t(queries.s.rows) * 10,
                          {UINT32_MAX, std::numeric_limits<float>::infinity()});
    std::vector<double> exact_latency(queries.s.rows);
    std::vector<Latencies> stats;
    for (size_t w = 0; w < threads; ++w) stats.emplace_back(w);
    Gate gate; std::atomic<uint32_t> cursor{0};
    std::atomic<bool> failed{false}; std::exception_ptr error; std::mutex errors;
    std::vector<std::thread> pool;
    auto worker = [&](size_t w) {
        gate.wait();
        try {
            engine.thread_enter();
            while (!failed) {
                auto q = cursor.fetch_add(1); if (q >= queries.s.rows) break;
                auto begin = Clock::now();
                auto result = engine.query(queries.row(q));
                double us = elapsed(begin) * 1e6;
                check(result.size() <= 10, "Too many ANN neighbors");
                exact_latency[q] = us;
                // batch rows are bounded by the declared held-out query count.
                stats[w].add(us);
                std::copy(result.begin(), result.end(), hits.begin() + uint64_t(q) * 10);
            }
            engine.thread_exit();
        } catch (...) { std::lock_guard lock(errors); if (!error) error = std::current_exception(); failed = true; }
    };
    try { for (size_t w = 0; w < threads; ++w) pool.emplace_back(worker, w); }
    catch (...) { failed = true; gate.release(); for (auto& t : pool) t.join(); throw; }
    auto begin = Clock::now(); gate.release();
    for (auto& t : pool) t.join();
    double seconds = elapsed(begin);
    if (error) std::rethrow_exception(error);
    check(seconds > 0, "Invalid query batch timing");
    auto name = stem(cohort, epoch);
    std::ofstream neighbors(output / (name + ".neighbors.bin"), std::ios::binary);
    uint32_t header[]{queries.s.rows, 10};
    neighbors.write(reinterpret_cast<const char*>(header), sizeof(header));
    neighbors.write(reinterpret_cast<const char*>(hits.data()), std::streamsize(hits.size() * sizeof(Hit)));
    neighbors.close(); check(bool(neighbors), "Neighbor export failed");
    // Export exact latency in query-row order in addition to worker samples.
    std::ofstream exact(output / (name + ".query-latency.bin"), std::ios::binary);
    exact.write(reinterpret_cast<const char*>(exact_latency.data()), std::streamsize(exact_latency.size() * 8));
    exact.close(); check(bool(exact), "Query latency export failed");
    events << "{\"kind\":\"query\",\"epoch\":" << epoch << ",\"cohort\":\"" << cohort
           << "\",\"query_count\":" << queries.s.rows << ",\"query_wall_s\":" << seconds
           << ",\"query_qps\":" << queries.s.rows / seconds
           << ",\"neighbors\":\"" << name << ".neighbors.bin\""
           << ",\"query_latencies\":\"" << name << ".query-latency.bin\""
           << ",\"cache_policy\":\"" << (cohort == "static" ? "cold" : "resident") << "\"";
    latency_record(events, output, name, stats); events << "}\n"; events.flush();
    check(bool(events), "Query record write failed");
}

// Engine supplies query(), insert(source_id, coordinates), erase(source_id),
// settle()->{maintenance_seconds,writeback_seconds}, live_count()
// and thread_enter/exit(). Translation into source IDs occurs only after joins;
// concurrent neighbors are intentionally discarded, never scored.
template<class Engine>
void run(Engine& engine, const Args& args,
         void (Engine::*maintenance_progress)(std::ostream&) = nullptr) {
    auto mode = args.need("mode");
    check(mode == "static" || mode == "replay", "Unknown trial mode");
    auto output = std::filesystem::path(args.need("output"));
    check(!std::filesystem::exists(output) && std::filesystem::create_directory(output),
          "Native output exists or cannot be created");
    std::ofstream events(output / "events.jsonl");
    events << std::setprecision(17);
    Matrix queries(args.need("query"));
    const auto source = shape(args.need("source"));
    check(queries.s.dim == source.dim && queries.s.dim == engine.dim(), "Engine/query/source dimension mismatch");
    size_t query_threads = args.number("query-threads", 2);
    auto legacy_threads = args.number("mutation-threads", 2);
    bool explicit_updates = !args.get("insert-threads").empty() || !args.get("delete-threads").empty();
    check(explicit_updates ? (!args.get("insert-threads").empty() &&
                              !args.get("delete-threads").empty() && args.get("mutation-threads").empty())
                           : (legacy_threads >= 2 && legacy_threads <= 128 && legacy_threads % 2 == 0),
          "Specify both insert/delete counts, or an even legacy mutation count");
    size_t insert_threads = args.number("insert-threads", legacy_threads / 2);
    size_t delete_threads = args.number("delete-threads", legacy_threads / 2);
    check(query_threads > 0 && query_threads <= 128 && insert_threads > 0 &&
          insert_threads <= 128 && delete_threads > 0 && delete_threads <= 128 &&
          insert_threads + delete_threads <= 128, "Invalid worker allocation");
    size_t mutation_threads = insert_threads + delete_threads;
    auto base_value = args.number("base-count", 100000000);
    check(base_value > 0 && base_value < source.rows, "Invalid base population");
    uint32_t base = uint32_t(base_value);
    check(base > 0 && base < source.rows && engine.live_count() == base, "Initial population mismatch");
    // Replacements per second, applied to inserts and deletes alike; 0 = unthrottled.
    const double update_rate = std::stod(args.get("update-rate", "0"));
    check(std::isfinite(update_rate) && update_rate >= 0, "Invalid --update-rate");
    const auto progress_s = args.number("progress-s", 60);  // 0 disables progress lines
    check(progress_s <= 3600, "Invalid --progress-s");
    if (mode == "static") {
        cold_gate(); batch(engine, queries, query_threads, 0, "static", output, events);
    } else {
        Matrix end(args.need("end-query"));
        check(end.s.dim == source.dim, "End query dimension mismatch");
        std::set<size_t> barriers;
        std::istringstream list(args.get("barriers", "0,1,5,10,25,50,75,100"));
        std::string token;
        while (std::getline(list, token, ',')) barriers.insert(std::stoull(token));
        std::vector<std::pair<std::string, std::string>> schedule;
        std::ifstream schedule_file(args.need("schedule"));
        std::string line;
        while (std::getline(schedule_file, line)) {
            std::istringstream row(line); std::string insert, erase, extra;
            check(bool(row >> std::quoted(insert) >> std::quoted(erase)) && !(row >> extra),
                  "Invalid schedule row");
            schedule.emplace_back(insert, erase);
            check(schedule.size() <= 4096, "Too many epochs");
        }
        check(schedule_file.eof() && !schedule.empty(), "Empty/unreadable schedule");
        std::map<size_t, Matrix> milestone_queries;
        auto milestone_schedule = args.get("milestone-queries");
        if (!milestone_schedule.empty()) {
            std::ifstream file(milestone_schedule);
            while (std::getline(file, line)) {
                std::istringstream row(line);
                size_t epoch;
                std::string path, extra;
                check(bool(row >> epoch >> std::quoted(path)) && epoch > 0 && !(row >> extra),
                      "Invalid milestone query schedule row");
                if (epoch > schedule.size()) continue;  // Shortened trajectory.
                auto [entry, inserted] = milestone_queries.try_emplace(epoch, path);
                check(inserted && entry->second.s.dim == source.dim, "Duplicate or invalid milestone query cohort");
            }
            check(file.eof() && !milestone_queries.empty(), "Empty/unreadable milestone query schedule");
        }
        std::vector<bool> live(source.rows, false), inserted(source.rows, false);
        for (uint32_t id = 0; id < base; ++id) live[id] = inserted[id] = true;
        for (size_t epoch = 1; epoch <= schedule.size(); ++epoch) {
            auto inserts = ids(schedule[epoch - 1].first, source.rows);
            auto deletes = ids(schedule[epoch - 1].second, source.rows);
            check(inserts.size() == deletes.size(), "Replacement counts differ");
            for (auto id : deletes) check(live[id], "Delete ID is not currently live");
            for (auto id : inserts) check(!inserted[id], "Reused/future insert ID");
            std::vector<int8_t> coordinates(uint64_t(inserts.size()) * source.dim);
            std::ifstream input(args.need("source"), std::ios::binary);
            for (size_t i = 0; i < inserts.size(); ++i) {
                input.seekg(8 + uint64_t(inserts[i]) * source.dim);
                read(input, coordinates.data() + uint64_t(i) * source.dim, source.dim);
            }
            if (epoch == 1) {
                cold_gate();
                if (barriers.count(0))
                    batch(engine, queries, query_threads, 0, "replay", output, events);
            }
            Gate gate;
            std::atomic<size_t> next_insert{0}, next_delete{0};
            // Replay complete fixed query batches as in SearchSequential.
            // When updates finish, complete the already-admitted batch rather
            // than changing the query mix by stopping at an arbitrary row.
            std::mutex admission;
            uint64_t next_query = 0, query_end = UINT64_MAX;
            std::atomic<size_t> mutation_workers{mutation_threads};
            std::atomic<bool> stop{false};
            std::exception_ptr error; std::mutex errors;
            std::vector<std::thread> workers;
            std::vector<Latencies> stats;
            for (size_t w = 0; w < query_threads; ++w) stats.emplace_back(epoch * 257 + w);
            Clock::time_point mutation_end, begin;
            // Progress phase: 0 updating, 1 finishing the admitted query batch, 2 settling.
            std::atomic<int> phase{0};
            std::atomic<int64_t> max_lag_us{0};
            std::atomic<size_t> done_insert{0}, done_delete{0};
            std::atomic<double> foreground_s{0};
            auto fail = [&] {
                std::lock_guard lock(errors); if (!error) error = std::current_exception(); stop = true;
            };
            auto mutate = [&](bool inserting) {
                gate.wait();
                try {
                    engine.thread_enter();
                    auto& cursor = inserting ? next_insert : next_delete;
                    while (!stop) {
                        auto i = cursor.fetch_add(1); if (i >= inserts.size()) break;
                        if (update_rate > 0) {
                            // Operation i of each kind is due at begin + i / rate.
                            auto due = begin + std::chrono::duration_cast<Clock::duration>(
                                std::chrono::duration<double>(double(i + 1) / update_rate));
                            auto now = Clock::now();
                            if (now < due) std::this_thread::sleep_until(due);
                            else {
                                auto lag = int64_t(std::chrono::duration<double, std::micro>(now - due).count());
                                auto seen = max_lag_us.load();
                                while (lag > seen && !max_lag_us.compare_exchange_weak(seen, lag)) {}
                            }
                        }
                        if (inserting) engine.insert(inserts[i], coordinates.data() + uint64_t(i) * source.dim);
                        else engine.erase(deletes[i]);
                        (inserting ? done_insert : done_delete).fetch_add(1);
                    }
                    engine.thread_exit();
                } catch (...) { fail(); }
                if (mutation_workers.fetch_sub(1) == 1) {
                    std::lock_guard lock(admission);
                    mutation_end = Clock::now();
                    foreground_s = std::chrono::duration<double>(mutation_end - begin).count();
                    phase = 1;
                    query_end = ((next_query + queries.s.rows - 1) / queries.s.rows) * queries.s.rows;
                }
            };
            auto search = [&](size_t w) {
                gate.wait();
                try {
                    engine.thread_enter();
                    while (!stop) {
                        uint64_t i;
                        {
                            std::lock_guard lock(admission);
                            if (next_query >= query_end) break;
                            i = next_query++;
                        }
                        auto begin = Clock::now();
                        engine.query(queries.row(uint32_t(i % queries.s.rows)));
                        stats[w].add(elapsed(begin) * 1e6);
                    }
                    engine.thread_exit();
                } catch (...) { fail(); }
            };
            try {
                for (size_t w = 0; w < insert_threads; ++w) workers.emplace_back(mutate, true);
                for (size_t w = 0; w < delete_threads; ++w) workers.emplace_back(mutate, false);
                for (size_t w = 0; w < query_threads; ++w) workers.emplace_back(search, w);
            } catch (...) { stop = true; gate.release(); for (auto& t : workers) t.join(); throw; }
            begin = Clock::now(); gate.release();
            std::atomic<bool> reporting{true};
            auto progress = [&](const char* label) {
                static const char* names[] = {"updating", "query-drain", "settling"};
                auto t = elapsed(begin);
                auto done_i = done_insert.load(), done_d = done_delete.load();
                // Completed operations; the rate covers only the update window.
                auto window = phase.load() == 0 ? t : foreground_s.load();
                std::ostringstream line;
                line << std::fixed << std::setprecision(1) << "SPACEV_PROGRESS epoch=" << epoch << "/"
                     << schedule.size() << " phase=" << (label ? label : names[phase.load()])
                     << " elapsed_s=" << t << " inserts=" << done_i << " deletes=" << done_d
                     << " of=" << inserts.size() << " rate=" << done_i / std::max(window, 1e-9);
                if (update_rate > 0)
                    line << " target_rate=" << update_rate << " max_lag_s=" << max_lag_us.load() / 1e6;
                if (maintenance_progress) (engine.*maintenance_progress)(line);
                std::cout << line.str() << std::endl;
            };
            std::thread reporter;
            try {
                if (progress_s > 0) reporter = std::thread([&] {
                    for (uint64_t tick = 1;; ++tick) {
                        auto due = begin + std::chrono::seconds(progress_s * tick);
                        while (reporting && Clock::now() < due)
                            std::this_thread::sleep_for(std::chrono::milliseconds(200));
                        if (!reporting) break;
                        progress(nullptr);
                    }
                });
            } catch (...) { stop = true; for (auto& t : workers) t.join(); throw; }
            struct ReporterGuard {
                std::atomic<bool>& flag; std::thread& thread;
                ~ReporterGuard() { flag = false; if (thread.joinable()) thread.join(); }
            } reporter_guard{reporting, reporter};
            for (auto& t : workers) t.join();
            auto wall = elapsed(begin);
            if (error) std::rethrow_exception(error);
            double foreground = std::chrono::duration<double>(mutation_end - begin).count();
            check(foreground > 0 && wall >= foreground, "Invalid mutation/query window");
            phase = 2;
            auto settled = engine.settle();
            reporting = false; if (reporter.joinable()) reporter.join();
            if (progress_s > 0) progress("settled");
            for (auto id : deletes) live[id] = false;
            for (auto id : inserts) live[id] = inserted[id] = true;
            check(engine.live_count() == base, "Settled live count differs");
            uint64_t count = 0; for (auto& worker : stats) count += worker.count;
            check(count % queries.s.rows == 0, "Incomplete admitted query batch");
            events << "{\"kind\":\"mixed\",\"epoch\":" << epoch
                   << ",\"query_threads\":" << query_threads
                   << ",\"insert_threads\":" << insert_threads << ",\"delete_threads\":" << delete_threads
                   << ",\"insert_count\":" << inserts.size() << ",\"delete_count\":" << deletes.size()
                   << ",\"live_count\":" << base << ",\"query_count\":" << count
                   << ",\"query_admission_s\":" << foreground << ",\"query_wall_s\":" << wall
                   << ",\"query_batches\":" << count / queries.s.rows
                   << ",\"query_drain_s\":" << wall - foreground
                   << ",\"query_qps\":" << count / wall << ",\"mutation_foreground_s\":" << foreground
                   << ",\"maintenance_drain_s\":" << settled.first << ",\"writeback_s\":" << settled.second
                   << ",\"foreground_replacement_qps\":" << inserts.size() / foreground
                   << ",\"settled_replacement_qps\":" << inserts.size() / (wall + settled.first + settled.second)
                   << ",\"cache_policy\":\"cold_start_natural_trajectory\""
                   << ",\"update_rate_target\":" << update_rate
                   << ",\"pacing_max_lag_s\":" << max_lag_us.load() / 1e6;
            latency_record(events, output, stem("mixed", epoch), stats);
            events << "}\n"; events.flush(); check(bool(events), "Round record write failed");
            engine.report();
            auto milestone = milestone_queries.find(epoch);
            if (milestone != milestone_queries.end())
                batch(engine, milestone->second, query_threads, epoch, "milestone", output, events);
            if (barriers.count(epoch))
                batch(engine, queries, query_threads, epoch, "replay", output, events);
        }
        batch(engine, end, query_threads, schedule.size(), "end", output, events);
    }
    events.close(); check(bool(events), "Event close failed");
    std::ofstream complete(output / "complete.json");
    complete << "{\"version\":1,\"mode\":\"" << mode << "\"}\n";
    complete.close(); check(bool(complete), "Completion publication failed");
}
} // namespace spacev
