#include "spacev_runner.h"
#include "inc/Core/VectorIndex.h"
#include "inc/Core/SPANN/Index.h"
#include "inc/Helper/SimpleIniReader.h"

using namespace SPTAG;
class SPFreshEngine {
    std::shared_ptr<VectorIndex> holder;
    SPANN::Index<int8_t>* index = nullptr;
    std::vector<uint32_t> forward;
    std::unique_ptr<std::atomic<uint32_t>[]> reverse;
    uint32_t capacity, dimension;
    int effort;
    std::atomic<bool> settled{true};
    static void success(ErrorCode code) {
        spacev::check(code == ErrorCode::Success, "SPFresh native operation failed: " + std::to_string(int(code)));
    }
public:
    explicit SPFreshEngine(const spacev::Args& args) {
        auto source = spacev::shape(args.need("source"));
        capacity = source.rows; dimension = source.dim;
        effort = int(args.number("effort", 64));
        auto folder = std::filesystem::path(args.need("index"));
        const auto marker = folder / ".spacev-trial";
        spacev::check(!std::filesystem::is_symlink(folder) &&
                      !std::filesystem::is_symlink(marker) &&
                      std::filesystem::is_regular_file(marker), "SPFresh requires an owned trial copy");
        std::ifstream ownership(marker);
        std::string owner;
        spacev::check(bool(std::getline(ownership, owner)) &&
                      std::filesystem::weakly_canonical(owner) ==
                      std::filesystem::weakly_canonical(std::filesystem::path(args.need("output")).parent_path()),
                      "SPFresh trial-copy ownership mismatch");
        spacev::check(!std::filesystem::is_symlink(folder / "indexloader.ini"), "SPFresh loader must be a real file");
        // Every trial owns a real writable copy. Configuration is set BEFORE
        // loading so pools, adaptive mode and posting limits agree.
        Helper::IniReader reader;
        success(reader.LoadIniFile((folder / "indexloader.ini").string()));
        auto set = [&](const char* key, const std::string& value) {
            reader.SetParameter("BuildSSDIndex", key, value);
        };
        set("UseKV", "true");
        set("Update", args.need("mode") == "static" ? "false" : "true");
        set("UseDirectIO", "false");  // buffered I/O: the OS page cache serves RocksDB reads
        set("InPlace", "false"); set("DisableReassign", "false");
        auto append_threads = args.number("append-threads", 1);
        auto reassign_threads = args.number("reassign-threads", 1);
        spacev::check(append_threads > 0 && append_threads <= 128 &&
                      reassign_threads > 0 && reassign_threads <= 128, "Invalid SPFresh background workers");
        set("AppendThreadNum", std::to_string(append_threads));
        set("ReassignThreadNum", std::to_string(reassign_threads)); set("ReassignK", "16");
        set("SearchInternalResultNum", args.need("effort"));
        // Must equal the build's PostingPageLimit (the harness passes the build's value),
        // so search reads whole postings and splits trigger at the built size limit.
        auto posting_pages = args.number("posting-pages", 4);
        spacev::check(posting_pages >= 1 && posting_pages <= 64, "Invalid --posting-pages");
        set("SearchPostingPageLimit", std::to_string(posting_pages));
        set("PostingPageLimit", std::to_string(posting_pages));
        set("MaxCheck", "16324"); set("ResultNum", "10");
        set("KVPath", (folder / "KVDatabase").string());
        set("SsdInfoFile", (folder / "SsdInfoFile").string());
        reader.SetParameter("Base", "IndexDirectory", folder.string());
        reader.SetParameter("Base", "DeletedIDs", (folder / "DeletedIDs.bin").string());
        std::ofstream ini(folder / "indexloader.ini", std::ios::trunc);
        for (const char* section : {"Index", "Base", "SelectHead", "BuildHead", "BuildSSDIndex"}) {
            ini << "[" << section << "]\n";
            for (const auto& [key, value] : reader.GetParameters(section)) ini << key << "=" << value << "\n";
        }
        ini.close(); spacev::check(bool(ini), "Cannot write trial-owned SPFresh configuration");
        success(VectorIndex::LoadIndex(folder.string(), holder));
        index = dynamic_cast<SPANN::Index<int8_t>*>(holder.get());
        spacev::check(index && index->GetFeatureDim() == dimension &&
                      index->GetDistCalcMethod() == DistCalcMethod::L2, "Wrong SPFresh index type/dimension/metric");
        forward.resize(capacity, UINT32_MAX);
        reverse = std::make_unique<std::atomic<uint32_t>[]>(capacity);
        auto base_value = args.number("base-count", 100000000);
        spacev::check(base_value > 0 && base_value < capacity, "Invalid SPFresh base/capacity");
        uint32_t base = uint32_t(base_value);
        spacev::check(index->GetNumSamples() == base, "Wrong SPFresh initial population");
        for (uint32_t i = 0; i < capacity; ++i) reverse[i].store(i < base ? i : UINT32_MAX);
        std::iota(forward.begin(), forward.begin() + base, uint32_t(0));
    }
    uint32_t dim() const { return dimension; }
    uint32_t live_count() const { return uint32_t(index->GetNumSamples()); }
    void thread_enter() { spacev::check(index->Initialize(), "SPFresh worker initialization failed"); }
    void thread_exit() { spacev::check(index->ExitBlockController(), "SPFresh worker shutdown failed"); }
    std::vector<spacev::Hit> query(const int8_t* row) {
        // Match the artifact's SearchSequential path: head search followed by
        // disk search, with a real SearchStats object (the generic SearchIndex
        // route passes nullptr to this dynamic backend).
        COMMON::QueryResultSet<int8_t> result(row, effort);
        SPANN::SearchStats stats{};
        auto begin = spacev::Clock::now();
        success(index->GetMemoryIndex()->SearchIndex(result));
        stats.m_totalLatency = spacev::elapsed(begin) * 1000;
        success(index->SearchDiskIndex(result, &stats));
        std::vector<spacev::Hit> hits;
        for (int i = 0; i < std::min(10, effort); ++i) {
            auto hit = result.GetResult(i);
            if (hit->VID == -1) continue;
            spacev::check(hit->VID >= 0 && uint32_t(hit->VID) < capacity, "SPFresh result ID exceeds provisioned capacity");
            auto id = reverse[hit->VID].load();
            if (id == UINT32_MAX) {
                // AddIndex reserves its internal ID before publishing the
                // source-ID mapping. Concurrent results are not scored.
                spacev::check(!settled.load(), "Unmapped settled SPFresh result");
                continue;
            }
            hits.push_back({id, hit->Dist});
        }
        return hits;
    }
    void insert(uint32_t id, const int8_t* row) {
        settled = false;
        SizeType internal = -1;
        success(index->AddIndexSPFresh(row, 1, dimension, &internal));
        spacev::check(internal >= 0 && uint32_t(internal) < capacity, "SPFresh insertion capacity exceeded");
        forward[id] = uint32_t(internal);
        reverse[internal].store(id);
    }
    void erase(uint32_t id) {
        settled = false;
        spacev::check(forward[id] != UINT32_MAX, "SPFresh deletion has no source-ID mapping");
        success(index->DeleteIndex(SizeType(forward[id])));
    }
    std::pair<double, double> settle() {
        auto begin = spacev::Clock::now();
        while (!index->AllFinished()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        settled = true;
        return {spacev::elapsed(begin), 0};
    }
    void maintenance_progress(std::ostream& line) {
        const auto progress = index->GetMaintenanceProgress();
        line << " split_pending=" << progress.splitPending
             << " reassign_pending=" << progress.reassignPending
             << " split_completed=" << progress.splitCompleted
             << " reassign_completed=" << progress.reassignCompleted;
    }
    void report() { index->GetIndexStat(0, false, false); index->GetDBStat(); }
};
int main(int argc, char** argv) {
    try {
        spacev::Args args(argc, argv);
        SPFreshEngine engine(args);
        spacev::run(engine, args, &SPFreshEngine::maintenance_progress);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "SPACEV_ERROR: " << error.what() << std::endl; return 1;
    }
}
