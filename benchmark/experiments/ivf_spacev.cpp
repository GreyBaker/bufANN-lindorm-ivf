#include "spacev_runner.h"
#include "bufann/ivf_index.h"
#include "ann_exception.h"

namespace ivf = diskann::ivf;
class IVFEngine {
    std::unique_ptr<ivf::NativeIndex<int8_t>> immutable;
    std::unique_ptr<ivf::MutableIndex<int8_t>> mutable_index;
    ivf::SearchConfig config;
    ivf::QueryLimits limits;
    uint64_t budget;
public:
    explicit IVFEngine(const spacev::Args& args) {
        const auto gb = std::stod(args.get("budget-gb", "90"));
        spacev::check(std::isfinite(gb) && gb > 0 && gb < 65536, "Invalid memory budget");
        budget = uint64_t(gb * (1ull << 30));
        auto frames = args.number("buffer-frames", 262144);
        spacev::check(frames >= 2 && frames <= UINT32_MAX, "Invalid buffer frames");
        config.nprobe = uint32_t(args.number("effort", 96));
        config.recall_at = 10; config.rerank_factor = 3; config.query_threads = 1;
        limits.routing.mode = ivf::RouterMode::PCARefined;
        limits.routing.breadth = 128; limits.routing.rerank_factor = 3;
        if (args.need("mode") == "static") {
            immutable = ivf::NativeIndex<int8_t>::open(args.need("index"), {uint32_t(frames), budget});
            limits.workspace_bytes = immutable->estimated_query_bytes(config);
        } else {
            // Parent owns an exclusive task directory; never reopen a mutable
            // session after an interrupted trial.
            auto heap = std::filesystem::path(args.need("output")).parent_path() / "private.heap";
            mutable_index = ivf::MutableIndex<int8_t>::fork(args.need("index"), heap.string(),
                                                           {uint32_t(frames), budget});
            limits.workspace_bytes = mutable_index->estimated_query_bytes(config);
        }
        spacev::check(config.nprobe > 0 &&
                      config.nprobe <= (immutable ? immutable->manifest() : mutable_index->origin_manifest()).training.nlist,
                      "nprobe exceeds prepared nlist");
    }
    uint32_t dim() const {
        return (immutable ? immutable->manifest() : mutable_index->origin_manifest()).training.dim;
    }
    uint32_t live_count() const {
        return immutable ? immutable->manifest().training.base_count : mutable_index->size();
    }
    void thread_enter() {}
    void thread_exit() {}
    std::vector<spacev::Hit> query(const int8_t* row) {
        auto result = immutable ? immutable->query({row, dim()}, config, limits)
                                : mutable_index->query({row, dim()}, config, limits);
        std::vector<spacev::Hit> hits; hits.reserve(result.hits.size());
        for (auto hit : result.hits) hits.push_back({hit.id, float(hit.squared_distance)});
        return hits;
    }
    void insert(uint32_t id, const int8_t* row) {
        mutable_index->insert(id, {row, dim()}, {mutable_index->estimated_mutation_bytes(), false});
    }
    void erase(uint32_t id) { spacev::check(mutable_index->erase(id), "IVF missing deletion"); }
    std::pair<double, double> settle() {
        auto begin = spacev::Clock::now();
        mutable_index->writeback(mutable_index->estimated_writeback_bytes());
        spacev::check(!mutable_index->failed() && mutable_index->dirty_pages() == 0, "IVF writeback failed");
        return {0, spacev::elapsed(begin)};
    }
    void report() {
        if (mutable_index) std::cout << "IVF_RETAINED_RECORDS " << mutable_index->retained_heap_records()
                                    << " HEAP_BYTES " << mutable_index->retained_heap_bytes() << std::endl;
    }
};
int main(int argc, char** argv) {
    try {
        spacev::Args args(argc, argv);
        IVFEngine engine(args); spacev::run(engine, args);
        return 0;
    } catch (const diskann::ANNException& error) {
        std::cerr << "SPACEV_ERROR: " << error.message() << std::endl; return 1;
    } catch (const std::exception& error) {
        std::cerr << "SPACEV_ERROR: " << error.what() << std::endl; return 1;
    }
}
