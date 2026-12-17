// ZipPipe-SHM v2: Persistent-Thread Full-Duplex Multi-Chunk Pinned-SHM DMA Ring for P2P=False Dual-GPU.
// Eliminates per-layer std::thread spawn/join overhead via 2 persistent worker threads synchronized by atomics.
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace {

constexpr int MAX_CHUNKS = 16;

struct alignas(64) ShmHeader {
  std::atomic<uint64_t> chunk_epoch[2][MAX_CHUNKS];
  std::atomic<uint64_t> recv_done[2];
};

static inline void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
  }
}

class ZipPipeShmRing {
 public:
  ZipPipeShmRing(const std::string& shm_name, int rank, size_t slot_bytes, int num_chunks)
      : shm_name_(shm_name),
        rank_(rank),
        peer_(1 - rank),
        slot_bytes_(slot_bytes),
        num_chunks_(std::min(std::max(num_chunks, 1), MAX_CHUNKS)) {
    if (rank != 0 && rank != 1) {
      throw std::runtime_error("ZipPipeShmRing supports world_size=2 (rank 0 or 1)");
    }
    check_cuda(cudaGetDevice(&device_), "cudaGetDevice");
    size_t hdr_bytes = 4096;
    slot_bytes_ = ((slot_bytes_ + 4095) / 4096) * 4096;
    total_bytes_ = hdr_bytes + 2 * slot_bytes_;

    int fd = shm_open(shm_name_.c_str(), O_CREAT | O_RDWR, 0666);
    if (fd < 0) throw std::runtime_error("shm_open failed for " + shm_name_);
    if (ftruncate(fd, static_cast<off_t>(total_bytes_)) != 0) {
      close(fd);
      throw std::runtime_error("ftruncate failed for " + shm_name_);
    }
    void* base = mmap(nullptr, total_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) throw std::runtime_error("mmap failed for " + shm_name_);
    base_ = base;
    hdr_ = reinterpret_cast<ShmHeader*>(base_);
    slots_[0] = reinterpret_cast<uint8_t*>(base_) + hdr_bytes;
    slots_[1] = slots_[0] + slot_bytes_;

    if (rank_ == 0) std::memset(base_, 0, hdr_bytes);
    uint8_t* my_slot = slots_[rank_];
    for (size_t off = 0; off < slot_bytes_; off += 4096) my_slot[off] = 0;

    check_cuda(cudaHostRegister(slots_[0], 2 * slot_bytes_, cudaHostRegisterDefault), "cudaHostRegister(slots)");
    check_cuda(cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking), "create d2h_stream");
    check_cuda(cudaStreamCreateWithFlags(&h2d_stream_, cudaStreamNonBlocking), "create h2d_stream");
    check_cuda(cudaEventCreateWithFlags(&ready_ev_, cudaEventDisableTiming), "create ready_ev");
    check_cuda(cudaEventCreateWithFlags(&done_ev_, cudaEventDisableTiming), "create done_ev");
    for (int c = 0; c < MAX_CHUNKS; ++c) {
      check_cuda(cudaEventCreateWithFlags(&d2h_ev_[c], cudaEventDisableTiming), "create d2h_ev");
    }

    // Launch 2 persistent background DMA worker threads once!
    d2h_worker_ = std::thread([this]() {
      cudaSetDevice(device_);
      uint64_t seen = 0;
      while (true) {
        while (true) {
          uint64_t g = start_gen_.load(std::memory_order_acquire);
          if (g > seen) { seen = g; break; }
          if (stop_.load(std::memory_order_relaxed)) return;
          std::this_thread::yield();
        }
        const uint64_t ep = job_ep_;
        const int k = job_k_;
        const uint8_t* sp = job_send_;
        uint8_t* my_shm = slots_[rank_];
        if (ep > 1) {
          while (hdr_->recv_done[peer_].load(std::memory_order_acquire) < ep - 1) {
            if (stop_.load(std::memory_order_relaxed)) return;
            std::this_thread::yield();
          }
        }
        for (int c = 0; c < k; ++c) {
          size_t sz = job_offs_[c + 1] - job_offs_[c];
          if (sz > 0) {
            cudaMemcpyAsync(my_shm + job_offs_[c], sp + job_offs_[c], sz, cudaMemcpyDeviceToHost, d2h_stream_);
          }
          cudaEventRecord(d2h_ev_[c], d2h_stream_);
        }
        for (int c = 0; c < k; ++c) {
          cudaEventSynchronize(d2h_ev_[c]);
          hdr_->chunk_epoch[rank_][c].store(ep, std::memory_order_release);
        }
        d2h_done_gen_.store(seen, std::memory_order_release);
      }
    });

    h2d_worker_ = std::thread([this]() {
      cudaSetDevice(device_);
      uint64_t seen = 0;
      while (true) {
        while (true) {
          uint64_t g = start_gen_.load(std::memory_order_acquire);
          if (g > seen) { seen = g; break; }
          if (stop_.load(std::memory_order_relaxed)) return;
          std::this_thread::yield();
        }
        const uint64_t ep = job_ep_;
        const int k = job_k_;
        uint8_t* rp = job_recv_;
        const uint8_t* peer_shm = slots_[peer_];
        for (int c = 0; c < k; ++c) {
          while (hdr_->chunk_epoch[peer_][c].load(std::memory_order_acquire) < ep) {
            if (stop_.load(std::memory_order_relaxed)) return;
            std::this_thread::yield();
          }
          size_t sz = job_offs_[c + 1] - job_offs_[c];
          if (sz > 0) {
            cudaMemcpyAsync(rp + job_offs_[c], peer_shm + job_offs_[c], sz, cudaMemcpyHostToDevice, h2d_stream_);
          }
        }
        cudaEventRecord(done_ev_, h2d_stream_);
        cudaEventSynchronize(done_ev_);
        hdr_->recv_done[rank_].store(ep, std::memory_order_release);
        h2d_done_gen_.store(seen, std::memory_order_release);
      }
    });
  }

  ~ZipPipeShmRing() {
    wait_workers();
    stop_.store(true, std::memory_order_release);
    if (d2h_worker_.joinable()) d2h_worker_.join();
    if (h2d_worker_.joinable()) h2d_worker_.join();
    cudaSetDevice(device_);
    for (int c = 0; c < MAX_CHUNKS; ++c) {
      if (d2h_ev_[c]) cudaEventDestroy(d2h_ev_[c]);
    }
    if (done_ev_) cudaEventDestroy(done_ev_);
    if (ready_ev_) cudaEventDestroy(ready_ev_);
    if (h2d_stream_) cudaStreamDestroy(h2d_stream_);
    if (d2h_stream_) cudaStreamDestroy(d2h_stream_);
    if (slots_[0]) cudaHostUnregister(slots_[0]);
    if (base_) munmap(base_, total_bytes_);
    if (rank_ == 0) shm_unlink(shm_name_.c_str());
  }

  void start_exchange(torch::Tensor send_t, torch::Tensor recv_t) {
    wait_workers();
    TORCH_CHECK(send_t.is_cuda() && recv_t.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(send_t.is_contiguous() && recv_t.is_contiguous(), "tensors must be contiguous");
    size_t nbytes = static_cast<size_t>(send_t.numel()) * send_t.element_size();
    TORCH_CHECK(nbytes == static_cast<size_t>(recv_t.numel()) * recv_t.element_size(), "size mismatch");
    TORCH_CHECK(nbytes <= slot_bytes_, "payload exceeds ZipPipeShmRing slot_bytes");

    cudaStream_t comp_stream = at::cuda::getCurrentCUDAStream(device_).stream();
    check_cuda(cudaEventRecord(ready_ev_, comp_stream), "record ready_ev");
    check_cuda(cudaStreamWaitEvent(d2h_stream_, ready_ev_, 0), "d2h wait ready_ev");

    epoch_ += 1;
    job_ep_ = epoch_;
    job_k_ = (nbytes < 1024 * 1024) ? 1 : num_chunks_;
    job_send_ = reinterpret_cast<const uint8_t*>(send_t.data_ptr());
    job_recv_ = reinterpret_cast<uint8_t*>(recv_t.data_ptr());
    size_t base_chunk = ((nbytes / job_k_) + 255) & ~size_t(255);
    for (int c = 0; c < job_k_; ++c) job_offs_[c] = std::min(static_cast<size_t>(c) * base_chunk, nbytes);
    job_offs_[job_k_] = nbytes;

    in_flight_ = true;
    start_gen_.store(epoch_, std::memory_order_release);
  }

  void wait_exchange() {
    wait_workers();
    cudaStream_t comp_stream = at::cuda::getCurrentCUDAStream(device_).stream();
    check_cuda(cudaStreamWaitEvent(comp_stream, done_ev_, 0), "comp wait done_ev");
  }

 private:
  void wait_workers() {
    if (!in_flight_) return;
    while (d2h_done_gen_.load(std::memory_order_acquire) < epoch_ ||
           h2d_done_gen_.load(std::memory_order_acquire) < epoch_) {
      std::this_thread::yield();
    }
    in_flight_ = false;
  }

  std::string shm_name_;
  int rank_, peer_, device_ = 0;
  size_t slot_bytes_, total_bytes_ = 0;
  int num_chunks_;
  uint64_t epoch_ = 0;
  bool in_flight_ = false;

  void* base_ = nullptr;
  ShmHeader* hdr_ = nullptr;
  uint8_t* slots_[2] = {nullptr, nullptr};

  cudaStream_t d2h_stream_ = nullptr, h2d_stream_ = nullptr;
  cudaEvent_t ready_ev_ = nullptr, done_ev_ = nullptr;
  cudaEvent_t d2h_ev_[MAX_CHUNKS] = {nullptr};

  // Persistent worker job mailbox
  uint64_t job_ep_ = 0;
  int job_k_ = 1;
  const uint8_t* job_send_ = nullptr;
  uint8_t* job_recv_ = nullptr;
  size_t job_offs_[MAX_CHUNKS + 1] = {0};

  std::atomic<uint64_t> start_gen_{0};
  std::atomic<uint64_t> d2h_done_gen_{0};
  std::atomic<uint64_t> h2d_done_gen_{0};
  std::atomic<bool> stop_{false};
  std::thread d2h_worker_, h2d_worker_;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<ZipPipeShmRing>(m, "ZipPipeShmRing")
      .def(py::init<const std::string&, int, size_t, int>())
      .def("start_exchange", &ZipPipeShmRing::start_exchange, py::call_guard<py::gil_scoped_release>())
      .def("wait_exchange", &ZipPipeShmRing::wait_exchange, py::call_guard<py::gil_scoped_release>());
}
