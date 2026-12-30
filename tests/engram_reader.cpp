// SPDX-License-Identifier: Apache-2.0
// Drive the C ABI with four CPU ranks, without including the reader implementation.
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <vector>

using U = uint64_t;
using Ids = std::vector<U>;
using Row = std::array<uint8_t, 144>;
extern "C" {
using Open = void*(U, U, U, U, U, const int*, const U*, const U*, U, U, char*, U);
Open v41lk23_engram_open;
Open v41lk23_engram_open_ssd;
void v41lk23_engram_error(void*, char*, U);
void v41lk23_engram_counts(void*, U*);
void v41lk23_engram_close(void*);
}

constexpr U maximum = 4092 * 24, bank = 131072;       // rows of a table that an SSD reader keeps
constexpr U whole = 144 * 1400, rows = whole + 2;     // more than that, in whole rounds; the last two are for the error tests
static_assert(whole > bank + bank / 2);
static Row tables[2][rows], output[2][maximum];
alignas(64) static U control[2][8 + 4 * (maximum + 8)];

static std::atomic<bool> interrupt_probe{false}, interrupt_read{false};
static std::atomic<int> timed_reads{-1};
static thread_local bool expired = false;
constexpr U timeout_seconds = 10;

// Advance only the reading thread's clock, not the test watchdog's.
extern "C" int clock_gettime(clockid_t id, timespec* ts) noexcept {
  const int rc = syscall(SYS_clock_gettime, id, ts);
  if (!rc && id == CLOCK_MONOTONIC && expired) ts->tv_sec += timeout_seconds;
  return rc;
}

// Give each batch both hits and misses, independent of page residency. Only
// the NOWAIT decision is simulated; both paths copy bytes from the real file.
extern "C" ssize_t __wrap_preadv2(int fd, const iovec* parts, int n, off_t pos, int flags) {
  if (interrupt_probe.exchange(false)) {
    errno = EINTR;
    return -1;
  }
  if ((flags & RWF_NOWAIT) && (pos / sizeof(Row)) % 2) {
    errno = EAGAIN;
    return -1;
  }
  return preadv(fd, parts, n, pos);
}

// Reserve the last row of table 1 for a short read followed by EOF. Leave
// the read-only source and its metadata untouched, even in the error test.
extern "C" ssize_t __real_pread(int, void*, size_t, off_t);
extern "C" ssize_t __wrap_pread(int fd, void* buf, size_t len, off_t pos) {
  if (timed_reads >= 0) {
    ++timed_reads;
    expired = true;
  }
  if (interrupt_read.exchange(false)) {
    errno = EINTR;
    return -1;
  }
  constexpr off_t end = sizeof(tables) - 1;
  if (pos >= end) return 0;
  return __real_pread(fd, buf, std::min<size_t>(len, end - pos), pos);
}

static void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

static int make_tables() {
  for (U c : {0, 1})
    for (U id = 0; id < rows; ++id)
      for (U j = 0; j < sizeof(Row); ++j)
        tables[c][id][j] = 89 * c + 7 * j + (id >> (8 * (j % 3)));
  char path[] = "tables-XXXXXX";
  int writer = mkstemp(path);
  require(writer >= 0 && write(writer, tables, sizeof(tables)) == sizeof(tables), "write tables");
  require(!fchmod(writer, 0400) && !close(writer), "seal tables");
  int fd = open(path, O_RDONLY);
  require(fd >= 0 && !unlink(path), "open tables");
  return fd;
}

static U load(U* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static void store(U* p, U v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

struct Reader {
  void* handle;
  U seq[2]{};

  Reader(Open open, int fd) {
    int fds[] = {fd, fd};
    U offsets[] = {0, sizeof(tables[0])}, sizes[] = {rows, rows};
    char error[256]{};
    handle = open(U(output), sizeof(output), U(control), maximum, sizeof(Row),
                  fds, offsets, sizes, timeout_seconds * 1000000000ULL, 8, error, sizeof(error));
    require(handle, error);
  }
  ~Reader() { v41lk23_engram_close(handle); }

  U* rank(U c, U r) { return control[c] + 8 + r * (maximum + 8); }

  void submit(U c, const Ids& ids) {
    ++seq[c];
    std::fill_n(output[c], ids.size() + 1, Row{});
    for (U r : {2, 0, 3, 1}) {
      auto* p = rank(c, r);
      p[2] = ids.size();
      std::copy(ids.begin(), ids.end(), p + 8);
      store(p, seq[c]);
    }
  }

  void check(U c, const Ids& ids, const char* failure = nullptr) {
    auto* h = control[c];
    using Clock = std::chrono::steady_clock;
    auto deadline = Clock::now() + std::chrono::seconds(15);
    while (load(h) != seq[c] && !load(h + 1)) {
      require(Clock::now() < deadline, "reader did not respond");
      usleep(50);
    }
    if (load(h + 1)) {
      require(load(h) == seq[c] - 1, "ready sequence changed on error");
      char error[256]{};
      v41lk23_engram_error(handle, error, sizeof(error));
      require(failure && std::strstr(error, failure), error);
      return;
    }
    require(!failure, "published failed request");
    U distinct = std::set<U>(ids.begin(), ids.end()).size();
    require(h[2] == distinct && h[3] == distinct * sizeof(Row) && h[5] == ids.size(), "row counts");
    for (U i = 0; i < ids.size(); ++i)
      require(output[c][i] == tables[c][ids[i]], "wrong row bytes or order");
    require(output[c][ids.size()] == Row{}, "wrote past requested rows");
    for (U r = 0; r < 4; ++r) store(rank(c, r) + 1, seq[c]);
  }

  void both(const Ids& ids) {
    for (U c : {0, 1}) submit(c, ids);
    for (U c : {1, 0}) check(c, ids);
  }
};

static Ids batch(U count) {
  Ids ids(count);
  for (U i = 0; i < count; ++i) ids[i] = (37 * i + 28) % 4096;
  return ids;
}

static void exercise(Open open, int fd) {
  {
    Reader reader(open, fd);
    auto ids = batch(144);
    reader.submit(0, ids);
    reader.check(0, ids);
    // Same IDs, different tables and independent sequence numbers.
    reader.both(ids);
    // 72 odd IDs per batch miss NOWAIT. Only SSD reuses channel 0's rows.
    U counts[3];
    v41lk23_engram_counts(reader.handle, counts);
    U reads = open == v41lk23_engram_open ? 3 : 2;
    require(counts[2] == reads * 72, "unexpected decode row reuse");

    std::reverse(ids.begin(), ids.end());
    for (U i = 0; i < ids.size(); i += 3) ids[i] = 3001 + i;
    ids.back() = ids.front();
    reader.both(ids);
    reader.both(ids);  // exact replay after clearing the output
    reader.both(Ids(144, 4095));  // one distinct miss
    for (U n : {143, 145, 1024, 1025}) reader.both(batch(n));

    v41lk23_engram_counts(reader.handle, counts);
    require(counts[0] + counts[1] == reader.seq[0] + reader.seq[1] &&
            counts[1] == 2, "short and pooled counts");

    ids.back() = rows;
    reader.submit(0, ids);
    reader.check(0, ids, "outside table");
  }
  Reader reader(open, fd);
  reader.submit(1, {0});
  reader.check(1, {0});
  auto ids = batch(144);
  ids.back() = rows - 1;
  reader.submit(1, ids);
  reader.check(1, ids, "short read");
}

// Every row twice, the second time in another order. By then a third of them has been thrown out again, and all of those still have their
// filter bit: a bank that trusts the bit, or a place that keeps an old number, hands out another row's bytes.
static void more_rows_than_a_bank_holds(int fd) {
  Reader reader(v41lk23_engram_open_ssd, fd);
  for (U step : {1, 7919})  // a prime: every row once
    for (U first = 0; first < whole; first += 144) {
      Ids ids(144);
      for (U i = 0; i < ids.size(); ++i) ids[i] = (first + i) * step % whole;
      reader.both(ids);
    }
}

static void timeout_on_first_read(int fd, const Ids& ids, bool interrupt = false) {
  Reader reader(v41lk23_engram_open_ssd, fd);
  timed_reads = 0;
  interrupt_read = interrupt;
  reader.submit(1, ids);
  reader.check(1, ids, "timed out");
  require(timed_reads.exchange(-1) == 1, "expected exactly one pread on timeout");
}

static void immutable_source(int fd) {
  Reader reader(v41lk23_engram_open_ssd, fd);
  const auto ids = batch(144);
  interrupt_probe = true;
  interrupt_read = true;
  reader.both(ids);
  require(!interrupt_probe && !interrupt_read, "did not exercise interrupted reads");
  require(!fchmod(fd, 0600), "change permissions");
  reader.submit(0, ids);  // even a full set of cache hits must check the source
  reader.check(0, ids, "source changed");
}

int main() try {
  int fd = make_tables();
  exercise(v41lk23_engram_open, fd);
  exercise(v41lk23_engram_open_ssd, fd);
  more_rows_than_a_bank_holds(fd);
  Ids two(144, 1);
  two.back() = 3;
  timeout_on_first_read(fd, two);
  timeout_on_first_read(fd, Ids(144, 1), true);  // EINTR
  timeout_on_first_read(fd, Ids(144, rows - 1));  // partial row
  immutable_source(fd);
  close(fd);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
