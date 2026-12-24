#pragma once
// Small persistent worker pool used by CPU preprocessing. Zero external
// dependencies (std::thread only). Safe for concurrent callers: every
// parallel_for call owns its pending counter on the caller's stack and waits
// until all of its jobs finished. Calls made from a pool worker fall back to
// inline execution to avoid deadlock.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace dexter {
namespace detail {

struct ParJob {
  void (*fn)(void*, int, int) = nullptr;
  void* ctx = nullptr;
  int begin = 0;
  int end = 0;
  std::atomic<int>* pending = nullptr;
};

class WorkPool {
 public:
  static WorkPool& instance() {
    static WorkPool pool;
    return pool;
  }

  bool on_worker() const { return worker_flag_; }

  int worker_count() const { return static_cast<int>(workers_.size()); }

  void init(int n_workers) {
    std::call_once(init_once_, [&]() {
      if (n_workers < 0) n_workers = 0;
      workers_.reserve(static_cast<size_t>(n_workers));
      for (int i = 0; i < n_workers; ++i) {
        workers_.emplace_back([this]() { worker_loop(); });
      }
    });
  }

  // Enqueue one job; returns false if the ring is full (caller executes it).
  bool push(const ParJob& job) {
    std::lock_guard<std::mutex> lk(mu_);
    if (count_ >= kCapacity) return false;
    ring_[tail_] = job;
    tail_ = (tail_ + 1) & (kCapacity - 1);
    count_.store(count_ + 1, std::memory_order_release);
    return true;
  }

  void notify(int n_jobs) {
    // Wake at most one sleeper per queued job; if sleepers still spin they
    // will pick the job up without any syscall.
    int sleepers = sleepers_.load(std::memory_order_acquire);
    if (sleepers <= 0) return;
    int n = n_jobs < sleepers ? n_jobs : sleepers;
    if (n >= sleepers) {
      cv_.notify_all();
    } else {
      for (int i = 0; i < n; ++i) cv_.notify_one();
    }
  }

  static void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
  }

 private:
  static constexpr int kCapacity = 256;

  WorkPool() = default;
  ~WorkPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  void worker_loop() {
    worker_flag_ = true;
    for (;;) {
      ParJob job;
      bool got = false;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (count_ > 0) {
          job = ring_[head_];
          head_ = (head_ + 1) & (kCapacity - 1);
          count_.store(count_ - 1, std::memory_order_release);
          got = true;
        }
      }
      if (got) {
        job.fn(job.ctx, job.begin, job.end);
        job.pending->fetch_sub(1, std::memory_order_release);
        continue;
      }
      // Short spin keeps back-to-back calls low-latency; idle workers sleep.
      bool ready = false;
      for (int s = 0; s < 4000; ++s) {
        if (count_.load(std::memory_order_acquire) > 0) {
          ready = true;
          break;
        }
        cpu_relax();
      }
      if (ready) continue;
      std::unique_lock<std::mutex> lk(mu_);
      sleepers_.fetch_add(1, std::memory_order_acq_rel);
      cv_.wait(lk, [&]() { return count_ > 0 || stop_; });
      sleepers_.fetch_sub(1, std::memory_order_acq_rel);
      if (stop_ && count_ == 0) return;
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  ParJob ring_[kCapacity];
  int head_ = 0;
  int tail_ = 0;
  std::atomic<int> count_{0};
  std::atomic<int> sleepers_{0};
  bool stop_ = false;
  std::once_flag init_once_;
  std::vector<std::thread> workers_;
  static inline thread_local bool worker_flag_ = false;
};

template <typename Fn>
struct ParCtx {
  Fn* fn;
};

template <typename Fn>
void par_trampoline(void* ctx, int begin, int end) {
  ParCtx<Fn>* c = static_cast<ParCtx<Fn>*>(ctx);
  for (int i = begin; i < end; ++i) (*c->fn)(i);
}

// Runs fn(i) for i in [0,total) across at most `threads` threads (including
// the caller). Requires `total >= 0`.
template <typename Fn>
void parallel_for_range(int total, int threads, Fn&& fn) {
  if (total <= 0) return;
  int hw = static_cast<int>(std::thread::hardware_concurrency());
  if (hw < 1) hw = 1;
  int pool_threads = std::min(hw, 16);
  int want = threads <= 0 ? pool_threads : std::min(threads, pool_threads);
  want = std::min(want, total);
  if (want <= 1) {
    for (int i = 0; i < total; ++i) fn(i);
    return;
  }
  WorkPool& pool = WorkPool::instance();
  pool.init(pool_threads - 1);
  if (pool.on_worker()) {
    for (int i = 0; i < total; ++i) fn(i);
    return;
  }
  if (static_cast<int>(pool.worker_count()) == 0) {
    for (int i = 0; i < total; ++i) fn(i);
    return;
  }
  using FnT = typename std::remove_reference<Fn>::type;
  FnT f = std::forward<Fn>(fn);
  ParCtx<FnT> ctx{&f};
  std::atomic<int> pending{0};
  for (int t = 1; t < want; ++t) {
    int begin = static_cast<int>((static_cast<int64_t>(total) * t) / want);
    int end = static_cast<int>((static_cast<int64_t>(total) * (t + 1)) / want);
    if (begin >= end) continue;
    pending.fetch_add(1, std::memory_order_relaxed);
    ParJob job;
    job.fn = &par_trampoline<FnT>;
    job.ctx = &ctx;
    job.begin = begin;
    job.end = end;
    job.pending = &pending;
    if (!pool.push(job)) {
      // Ring full (only under heavy concurrent callers): run inline.
      pending.fetch_sub(1, std::memory_order_relaxed);
      for (int i = begin; i < end; ++i) f(i);
    }
  }
  pool.notify(want - 1);
  int end0 = static_cast<int>(static_cast<int64_t>(total) / want);
  for (int i = 0; i < end0; ++i) f(i);
  while (pending.load(std::memory_order_acquire) > 0) {
    WorkPool::cpu_relax();
  }
}

}  // namespace detail

template <typename Fn>
inline void parallel_for(int total, int threads, Fn&& fn) {
  detail::parallel_for_range(total, threads, std::forward<Fn>(fn));
}

}  // namespace dexter
