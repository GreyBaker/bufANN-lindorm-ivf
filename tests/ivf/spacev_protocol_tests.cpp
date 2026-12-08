#include "../../benchmark/experiments/spacev_runner.h"
#include <array>
#include <tuple>

namespace {
struct MockEngine {
    std::array<std::atomic<bool>, 8> live;
    std::atomic<bool> awaiting_query{false};
    std::array<int8_t, 16> rows{-5,-2, -2,-1, 1,2, 3,4, -4,-3, 2,3, 4,5, 6,7};
    MockEngine() { for (size_t i = 0; i < live.size(); ++i) live[i] = i < 4; }
    uint32_t dim() const { return 2; }
    uint32_t live_count() const {
        uint32_t count = 0; for (auto& v : live) count += v.load(); return count;
    }
    void thread_enter() {}
    void thread_exit() {}
    void insert(uint32_t id, const int8_t* row) {
        spacev::check(row[0] == rows[id * 2] && row[1] == rows[id * 2 + 1], "Wrong signed staged row");
        spacev::check(!live[id].exchange(true), "Mock duplicate insert");
        // Guarantee mixed-query overlap even on a fast/tiny fixture.
        awaiting_query = true;
        while (awaiting_query) std::this_thread::yield();
    }
    void erase(uint32_t id) { spacev::check(live[id].exchange(false), "Mock missing erase"); }
    std::pair<double,double> settle() { return {0,0}; }
    void report() {}
    std::vector<spacev::Hit> query(const int8_t* q) {
        awaiting_query = false;
        // A search slower than the paper's removed 10 ms budget must complete
        // normally, retaining both its results and its actual elapsed latency.
        std::this_thread::sleep_for(std::chrono::milliseconds(12));
        std::vector<spacev::Hit> result;
        for (uint32_t i = 0; i < 8; ++i) if (live[i]) {
            int a = int(rows[i * 2]) - q[0], b = int(rows[i * 2 + 1]) - q[1];
            result.push_back({i, float(a*a+b*b)});
        }
        std::sort(result.begin(), result.end(), [](auto a, auto b) {
            return std::tie(a.distance,a.id) < std::tie(b.distance,b.id);
        });
        return result;
    }
};
void matrix(const std::filesystem::path& path, const std::vector<int8_t>& values) {
    std::ofstream out(path, std::ios::binary);
    uint32_t h[]{uint32_t(values.size()/2),2};
    out.write(reinterpret_cast<char*>(h),8);
    out.write(reinterpret_cast<const char*>(values.data()), values.size());
}
void counted(const std::filesystem::path& path, uint32_t id) {
    std::ofstream out(path, std::ios::binary);
    uint32_t row[]{1,id}; out.write(reinterpret_cast<char*>(row),8);
}
std::string text(const std::filesystem::path& path) {
    std::ifstream in(path); return {std::istreambuf_iterator<char>(in), {}};
}
spacev::Args args(const std::filesystem::path& root, const std::string& output) {
    std::vector<std::string> words{"test", "--mode", "replay", "--source", (root/"source").string(),
        "--query", (root/"queries").string(), "--end-query", (root/"queries").string(),
        "--schedule", (root/"schedule").string(), "--base-count", "4", "--output", (root/output).string(),
        "--query-threads", "2", "--mutation-threads", "2", "--barriers", "0,1,2"};
    std::vector<char*> pointers; for (auto& w : words) pointers.push_back(w.data());
    return spacev::Args(int(pointers.size()), pointers.data());
}
}
int main(int argc, char** argv) {
    try {
        spacev::check(argc == 2, "Provide an owned fixture parent");
        const auto root = std::filesystem::path(argv[1]) /
            ("case-" + std::to_string(spacev::Clock::now().time_since_epoch().count()));
        spacev::check(std::filesystem::create_directories(root), "Fixture already exists");
        MockEngine engine;
        matrix(root/"source", std::vector<int8_t>(engine.rows.begin(),engine.rows.end()));
        matrix(root/"queries", {-3,-2, 2,3});
        counted(root/"i1",4); counted(root/"d1",1);
        counted(root/"i2",5); counted(root/"d2",4); // delete a previous insertion
        {
            std::ofstream out(root/"schedule");
            out << std::quoted((root/"i1").string()) << " " << std::quoted((root/"d1").string()) << "\n"
                << std::quoted((root/"i2").string()) << " " << std::quoted((root/"d2").string()) << "\n";
        }
        std::istringstream start("START\n");
        auto old = std::cin.rdbuf(start.rdbuf());
        try { spacev::run(engine, args(root,"native")); }
        catch (...) { std::cin.rdbuf(old); throw; }
        std::cin.rdbuf(old);
        spacev::check(engine.live_count() == 4 && !engine.live[4] && engine.live[5], "Wrong final live set");
        auto events = text(root/"native/events.jsonl");
        spacev::check(events.find("\"epoch\":2") != std::string::npos &&
                      events.find("\"cohort\":\"end\"") != std::string::npos &&
                      std::filesystem::exists(root/"native/complete.json"), "Missing protocol evidence");
        spacev::check(std::filesystem::file_size(root/"native/replay-002.neighbors.bin") == 8+2*10*8,
                      "Wrong neighbor framing");
        for (size_t epoch = 1; epoch <= 2; ++epoch) {
            auto path = root/"native"/(spacev::stem("mixed", epoch) + ".latency.bin");
            auto bytes = std::filesystem::file_size(path);
            spacev::check(bytes > 0 && bytes % (2 * sizeof(double)) == 0,
                          "Mixed queries did not finish complete cohorts");
            std::ifstream raw(path, std::ios::binary);
            std::vector<double> latencies(bytes / sizeof(double));
            spacev::read(raw, latencies.data(), latencies.size());
            for (auto us : latencies)
                spacev::check(us >= 10000, "Slow-query latency was clipped or omitted");
        }
        spacev::check(events.find("\"query_batches\":") != std::string::npos &&
                      events.find("\"query_drain_s\":") != std::string::npos, "Missing batch-drain metrics");
        bool refused = false;
        try { spacev::run(engine, args(root,"native")); } catch (const std::exception&) { refused = true; }
        spacev::check(refused, "Overwrote completed evidence");
        counted(root/"d1",7); // invalid: future ID
        MockEngine invalid;
        refused = false;
        try { spacev::run(invalid, args(root,"invalid")); } catch (const std::exception&) { refused = true; }
        spacev::check(refused && !std::filesystem::exists(root/"invalid/complete.json"), "Accepted future delete");
        std::cout << "SpaceV shared protocol fixtures passed\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << "\n"; return 1; }
}
