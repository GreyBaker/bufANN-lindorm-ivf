#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <span>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace ivf_cli {
  inline constexpr uint32_t max_warmup_queries = 100000;
  inline void               validate_warmup_count(uint32_t count) {
    if (count > max_warmup_queries)
      throw std::invalid_argument("Warmup queries must be in [0, 100000]");
  }
  // Exact coordinate overlap is rejected even when files have different names.
  // File provenance/distribution and exclusion from training remain caller-owned.
  template<class T>
  void validate_heldout_queries(std::span<const T> warmup,
                               std::span<const T> measured, uint32_t dim) {
    if (!dim || warmup.empty() || measured.empty() ||
        warmup.size() % dim || measured.size() % dim)
      throw std::invalid_argument("Invalid held-out warmup shape");
    for (const auto value : warmup)
      if (!std::isfinite(double(value)))
        throw std::invalid_argument("Nonfinite held-out warmup coordinate");
    std::vector<std::span<const T>> rows;
    rows.reserve(measured.size() / dim);
    for (size_t offset = 0; offset < measured.size(); offset += dim)
      rows.push_back(measured.subspan(offset, dim));
    const auto less = [](auto a, auto b) {
      return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end());
    };
    std::sort(rows.begin(), rows.end(), less);
    for (size_t offset = 0; offset < warmup.size(); offset += dim)
      if (std::binary_search(rows.begin(), rows.end(),
                            warmup.subspan(offset, dim), less))
        throw std::invalid_argument(
            "Held-out warmup overlaps measured query coordinates");
  }

  // Separate worker launch, but the caller retains the SAME index/buffer pool.
  // Warmup results and query diagnostics are deliberately discarded.
  template<class T, class Query>
  uint32_t run_heldout_warmup(std::span<const T> coordinates, uint32_t dim,
                             uint32_t count, uint32_t threads, Query query) {
    validate_warmup_count(count);
    if (!count || !threads || !dim || coordinates.size() != uint64_t(count) * dim)
      throw std::invalid_argument("Invalid held-out warmup execution shape");
    const auto workers = std::min(count, threads);
    std::atomic<uint32_t> next{0};
    std::atomic_bool failed{false};
    std::vector<std::exception_ptr> failures(workers);
    {
      std::vector<std::jthread> pool;
      pool.reserve(workers);
      for (uint32_t worker = 0; worker < workers; ++worker)
        pool.emplace_back([&, worker] {
          try {
            while (!failed.load(std::memory_order_relaxed)) {
              const auto row = next.fetch_add(1, std::memory_order_relaxed);
              if (row >= count)
                break;
              query(coordinates.subspan(size_t(row) * dim, dim));
            }
          } catch (...) {
            failures[worker] = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
          }
        });
    }
    for (const auto& failure : failures)
      if (failure)
        std::rethrow_exception(failure);
    return count;
  }
  // Inputs depend ONLY on the frozen base-trained full-coordinate centroids,
  // dtype and requested count. No final query/truth/result feeds this policy.
  // The caller admits one reusable row and existing query scratch first.
  template<class T, class Query, class Progress>
  uint32_t run_centroid_warmup(std::span<const float> centroids, uint32_t dim,
                               uint32_t count, Query query, Progress progress) {
    validate_warmup_count(count);
    if (!count)
      return 0;
    if (!dim || centroids.empty() || centroids.size() % dim ||
        centroids.size() / dim > INT32_MAX)
      throw std::invalid_argument("Invalid warmup centroid shape");
    const auto     nlist = centroids.size() / dim;
    std::vector<T> row(dim);
    uint32_t       completed = 0;
    for (uint32_t i = 0; i < count; ++i) {
      const auto selected = uint64_t(i) * nlist / count;
      for (uint32_t d = 0; d < dim; ++d) {
        const auto value = centroids[size_t(selected) * dim + d];
        if (!std::isfinite(value))
          throw std::invalid_argument("Nonfinite warmup centroid");
        if constexpr (std::is_integral_v<T>)
          row[d] = T(std::clamp(std::round(double(value)),
                                double(std::numeric_limits<T>::lowest()),
                                double(std::numeric_limits<T>::max())));
        else
          row[d] = T(value);
      }
      query(std::span<const T>(row));
      progress(++completed);
    }
    return completed;
  }
}  // namespace ivf_cli
