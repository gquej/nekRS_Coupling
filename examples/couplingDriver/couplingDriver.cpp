// Test driver of the nek coupling library (src/lib/nekrsCoupling.hpp): plays the host code.
// It includes nothing of nek but the public header, initialises MPI itself (MPI_THREAD_MULTIPLE, as
// MURPHY), runs nek on a subset of the world ranks, and drives windows with
//   --mode frozen : u = --uinf, omega = 0 at the boundary points in every window;
//   --mode replay : the host data recorded by a reference run (COUPLING_DEBUG_DUMP_DIR of the cpl
//                   path: nek_recv.<window>.<substep>.<rank>.bin), and the needed points and nek
//                   velocities of murphy_velnek.<window>.<rank>.bin for comparison.
// Run from the nek case folder. Build: build.sh next to this file.
//
// Options (all --key value):
//   --setup <case>           (required)        --mode frozen|replay      (frozen)
//   --windows N (5)          --dtw <dt_w> (1e-4)        --first-window k (1)
//   --nek-np M (all ranks)   --nek-stride S (1): nek on world ranks 0, S, 2S, ... (M of them)
//   --uinf ux,uy,uz (0.2,0,0)
//   --ref <dir>  --ref-nek-ranks R (8)  --ref-murphy-ranks Q (4)  --zper zmin,zmax (0,1)
//   --dirichlet-windows n (0): the first n windows of the run use the classic Dirichlet condition
//   --check-boundary 0|1 (0): the needed points are the boundary points themselves; after each window
//                   nek's velocity there is compared with the host's U^{n+1} (classic Dirichlet: equal
//                   on the face nodes up to the uniform net-flux shift along the normal)
//   --checkpoint-at k (0 = never; after window k)
//   --restart-file F --restart-time t --restart-offset o   (restart through parOverrides)
//   --load-un 0|1 (1 on a restart)             --backend B ("")
//   --par section.key=value  (any number: more parOverrides)
//   --last-flag 0|1 (1): pass last = true to the run's final window (0: as a host stopped on wall time)
#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "nekrsCoupling.hpp"

namespace
{
using key_t3 = std::array<long long, 3>;
const double quantum = 1e-8;
double zper[2] = {0, 1};

key_t3 keyOf(const double *x)
{
  double z = x[2];
  if (std::fabs(z - zper[1]) < 1e-8) z = zper[0]; // the periodic snap of the boundary points
  return {std::llround(x[0] / quantum), std::llround(x[1] / quantum), std::llround(z / quantum)};
}

// records of `width` doubles (x, y, z, values...) from <dir>/<stem>.<r>.bin, r = 0..nfiles-1
// (files r with r % stride == offset only, if stride > 0), keyed by position
struct table_t {
  std::map<key_t3, size_t> index;
  std::vector<double> rec;
  int width = 0;
  size_t n() const { return width ? rec.size() / width : 0; }
  const double *find(const double *x) const
  {
    const key_t3 k = keyOf(x);
    for (long long a = 0; a < 27; a++) { // the cell itself first, then its neighbours
      const long long d[3] = {(a % 3 == 0) ? 0 : ((a % 3 == 1) ? 1 : -1), ((a / 3) % 3 == 0) ? 0 : (((a / 3) % 3 == 1) ? 1 : -1),
                              (a / 9 == 0) ? 0 : ((a / 9 == 1) ? 1 : -1)};
      const auto it = index.find({k[0] + d[0], k[1] + d[1], k[2] + d[2]});
      if (it != index.end()) return &rec[it->second * width];
    }
    return nullptr;
  }
};

bool readTable(const std::string &dir, const std::string &stem, int nfiles, int width, table_t &t, int stride = 0, int offset = 0)
{
  t.index.clear();
  t.rec.clear();
  t.width = width;
  bool any = false;
  for (int r = 0; r < nfiles; r++) {
    if (stride > 0 && (r % stride) != offset) continue;
    const std::string f = dir + "/" + stem + "." + std::to_string(r) + ".bin";
    FILE *in = fopen(f.c_str(), "rb");
    if (!in) continue;
    any = true;
    std::vector<double> rec(width);
    while (fread(rec.data(), sizeof(double), width, in) == (size_t)width) {
      const key_t3 k = keyOf(rec.data());
      if (t.index.count(k)) continue; // the same point recorded by two ranks
      t.index[k] = t.rec.size() / width;
      t.rec.insert(t.rec.end(), rec.begin(), rec.end());
    }
    fclose(in);
  }
  return any;
}

int lastSubstep(const std::string &dir, int window, int nfiles)
{
  int sub = 0;
  for (;;) {
    bool any = false;
    for (int r = 0; r < nfiles && !any; r++) {
      const std::string f = dir + "/nek_recv." + std::to_string(window) + "." + std::to_string(sub + 1) + "." + std::to_string(r) + ".bin";
      FILE *in = fopen(f.c_str(), "rb");
      if (in) {
        any = true;
        fclose(in);
      }
    }
    if (!any) return sub;
    sub++;
  }
}

std::string opt(int argc, char **argv, const char *name, const char *def)
{
  for (int i = 1; i + 1 < argc; i++)
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  return def;
}

void die(MPI_Comm comm, const std::string &msg)
{
  fprintf(stderr, "couplingDriver: %s\n", msg.c_str());
  fflush(stderr);
  MPI_Abort(comm, 1);
}
} // namespace

int main(int argc, char **argv)
{
  int provided;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
  MPI_Comm world = MPI_COMM_WORLD;
  int wrank, wsize;
  MPI_Comm_rank(world, &wrank);
  MPI_Comm_size(world, &wsize);

  const std::string setupFile = opt(argc, argv, "--setup", "");
  const std::string mode = opt(argc, argv, "--mode", "frozen");
  const int nWindows = std::atoi(opt(argc, argv, "--windows", "5").c_str());
  const int firstWindow = std::atoi(opt(argc, argv, "--first-window", "1").c_str());
  const double dtw = std::atof(opt(argc, argv, "--dtw", "1e-4").c_str());
  const int nekStride = std::atoi(opt(argc, argv, "--nek-stride", "1").c_str());
  const int nekNp = std::atoi(opt(argc, argv, "--nek-np", std::to_string((wsize + nekStride - 1) / nekStride).c_str()).c_str());
  const std::string ref = opt(argc, argv, "--ref", "");
  const int refNek = std::atoi(opt(argc, argv, "--ref-nek-ranks", "8").c_str());
  const int refMur = std::atoi(opt(argc, argv, "--ref-murphy-ranks", "4").c_str());
  const int dirWindows = std::atoi(opt(argc, argv, "--dirichlet-windows", "0").c_str());
  const bool checkBoundary = std::atoi(opt(argc, argv, "--check-boundary", "0").c_str()) != 0;
  const int chkAt = std::atoi(opt(argc, argv, "--checkpoint-at", "0").c_str());
  const std::string restartFile = opt(argc, argv, "--restart-file", "");
  const std::string restartTime = opt(argc, argv, "--restart-time", "0");
  const std::string restartOffset = opt(argc, argv, "--restart-offset", "0");
  const bool wantLoadUn = std::atoi(opt(argc, argv, "--load-un", "1").c_str()) != 0;
  const std::string backend = opt(argc, argv, "--backend", "");
  const bool lastFlag = std::atoi(opt(argc, argv, "--last-flag", "1").c_str()) != 0;
  double uinf[3] = {0.2, 0, 0};
  std::sscanf(opt(argc, argv, "--uinf", "0.2,0,0").c_str(), "%lf,%lf,%lf", &uinf[0], &uinf[1], &uinf[2]);
  std::sscanf(opt(argc, argv, "--zper", "0,1").c_str(), "%lf,%lf", &zper[0], &zper[1]);
  const bool replay = (mode == "replay");
  const bool restart = !restartFile.empty();
  if (setupFile.empty()) die(world, "--setup <case> is required");
  if (replay && ref.empty()) die(world, "--mode replay needs --ref <dump dir>");

  // nek on a subset of the world ranks
  const bool isNek = (wrank % nekStride == 0) && (wrank / nekStride < nekNp);
  MPI_Comm nekComm;
  MPI_Comm_split(world, isNek ? 0 : MPI_UNDEFINED, wrank, &nekComm);
  if (wrank == 0)
    printf("DRIVER: world %d ranks, nek on %d (stride %d), mode %s, %d windows of %g from window %d%s\n", wsize, nekNp,
           nekStride, mode.c_str(), nWindows, dtw, firstWindow, restart ? ", RESTART" : "");

  if (isNek) {
    namespace cpl = nekrs::coupling;
    int rank, size;
    MPI_Comm_rank(nekComm, &rank);
    MPI_Comm_size(nekComm, &size);

    cpl::ParOverrides ov;
    if (restart) {
      ov.push_back({"general.startFrom", restartFile + "+U+P"}); // +U+P: the mesh comes from the case (indexElements)
      ov.push_back({"casedata.restart", "1"});
      ov.push_back({"casedata.startTime", restartTime});
      ov.push_back({"casedata.writeStepOffset", restartOffset});
    }
    for (int i = 1; i + 1 < argc; i++) { // --par section.key=value (any number)
      if (std::strcmp(argv[i], "--par") != 0) continue;
      const std::string kv = argv[i + 1];
      const size_t eq = kv.find('=');
      if (eq == std::string::npos) die(world, "--par needs section.key=value");
      ov.push_back({kv.substr(0, eq), kv.substr(eq + 1)});
    }
    cpl::setup(nekComm, setupFile, backend, "", ov);

    // ---- geometry ----
    const size_t np = cpl::numBoundaryPoints();
    const double *pts = cpl::boundaryPoints();
    const size_t nw = cpl::numWallPoints();
    std::vector<double> boxes;
    cpl::elementBoxes(boxes);
    {
      long loc[3] = {(long)np, (long)nw, (long)(boxes.size() / 6)}, glob[3];
      MPI_Allreduce(loc, glob, 3, MPI_LONG, MPI_SUM, nekComm);
      double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
      for (size_t e = 0; e < boxes.size() / 6; e++)
        for (int d = 0; d < 3; d++) {
          lo[d] = std::min(lo[d], boxes[6 * e + 2 * d]);
          hi[d] = std::max(hi[d], boxes[6 * e + 2 * d + 1]);
        }
      MPI_Allreduce(MPI_IN_PLACE, lo, 3, MPI_DOUBLE, MPI_MIN, nekComm);
      MPI_Allreduce(MPI_IN_PLACE, hi, 3, MPI_DOUBLE, MPI_MAX, nekComm);
      if (rank == 0)
        printf("DRIVER: boundary points %ld, wall points %ld, element boxes %ld spanning x[%g,%g] y[%g,%g] z[%g,%g]\n", glob[0],
               glob[1], glob[2], lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]);
    }

    // ---- needed points (replay: the points MURPHY asked for in the reference) ----
    std::vector<double> need; // xyz of my share
    if (checkBoundary) {
      need.assign(pts, pts + 3 * np);
      cpl::setNeeded(np, need.data());
    } else if (replay) {
      // the reference's MURPHY-rank files are dealt to the nek ranks (file q -> nek rank q % size)
      table_t mine;
      const int it0 = restart ? firstWindow - 1 : firstWindow;
      if (!readTable(ref, "murphy_velnek." + std::to_string(std::max(it0, 1)), refMur, 6, mine, size, rank) && rank < refMur % size)
        die(world, "no murphy_velnek file in " + ref);
      for (size_t i = 0; i < mine.n(); i++) need.insert(need.end(), &mine.rec[6 * i], &mine.rec[6 * i] + 3);
      const size_t nn = need.size() / 3;

      // candidates = the needed points + as many shifted far outside nek's mesh
      std::vector<double> cand(need);
      for (size_t i = 0; i < nn; i++) {
        cand.push_back(need[3 * i + 0] + 100.0);
        cand.push_back(need[3 * i + 1]);
        cand.push_back(need[3 * i + 2]);
      }
      std::vector<unsigned char> found(2 * nn);
      cpl::findCandidates(2 * nn, cand.data(), found.data());
      long loc[3] = {(long)nn, 0, 0}, glob[3];
      for (size_t i = 0; i < nn; i++) {
        loc[1] += found[i];
        loc[2] += found[nn + i];
      }
      MPI_Allreduce(loc, glob, 3, MPI_LONG, MPI_SUM, nekComm);
      if (rank == 0)
        printf("DRIVER: findCandidates: %ld reference needed points, %ld found; %ld of the %ld shifted points found\n", glob[0],
               glob[1], glob[2], glob[0]);
      if (glob[1] != glob[0] || glob[2] != 0) die(world, "findCandidates does not reproduce the reference coverage");
      cpl::setNeeded(nn, need.data());
    }
    std::vector<double> uNeed(need.size());

    // ---- host data ----
    std::vector<double> U(6 * np, 0.0);
    const auto frozenData = [&]() {
      for (size_t i = 0; i < np; i++)
        for (int d = 0; d < 6; d++) U[6 * i + d] = (d < 3) ? uinf[d] : 0.0;
    };
    // U <- a * rec(window, substep) + b * U; returns the number of my points not in the reference
    const auto recorded = [&](int window, int substep, double a, double b) {
      table_t t;
      readTable(ref, "nek_recv." + std::to_string(window) + "." + std::to_string(substep), refNek, 9, t);
      long miss = 0;
      for (size_t i = 0; i < np; i++) {
        const double *r = t.find(&pts[3 * i]);
        if (!r) {
          miss++;
          continue;
        }
        for (int d = 0; d < 6; d++) U[6 * i + d] = a * r[3 + d] + b * U[6 * i + d];
      }
      MPI_Allreduce(MPI_IN_PLACE, &miss, 1, MPI_LONG, MPI_SUM, nekComm);
      if (miss) die(world, "boundary points missing in the reference dump of window " + std::to_string(window));
    };

    // U^n of the first window
    if (!replay) {
      frozenData();
    } else if (firstWindow == 1) {
      // MURPHY's t0 state is not dumped: with 2 sub-steps in window 1 it is 2 d(1,1) - d(1,2)
      if (lastSubstep(ref, 1, refNek) != 2) die(world, "the reference window 1 must have 2 sub-steps to rebuild U^0");
      recorded(1, 2, 1.0, 0.0);
      recorded(1, 1, 2.0, -1.0);
    } else {
      recorded(firstWindow - 1, lastSubstep(ref, firstWindow - 1, refNek), 1.0, 0.0);
    }
    if (restart && wantLoadUn) {
      // U^n comes from the checkpoint only (zeros are given first): the nek_recv debug dump of the
      // first sub-step then shows whether it is what the interrupted run held
      std::vector<double> zero(U.size(), 0.0);
      cpl::setInitialData({zero.data(), zero.size()});
      const bool ok = cpl::loadUn();
      if (rank == 0) printf("DRIVER: loadUn() = %d\n", (int)ok);
      if (!ok) die(world, "loadUn failed");
    } else {
      cpl::setInitialData({U.data(), U.size()});
    }

    // ---- windows ----
    double t = cpl::time();
    if (rank == 0) printf("DRIVER: nek time at start %.15g\n", t);
    for (int w = firstWindow; w < firstWindow + nWindows; w++) {
      if (replay)
        recorded(w, lastSubstep(ref, w, refNek), 1.0, 0.0);
      else
        frozenData();
      cpl::setClassicDirichlet(w - firstWindow < dirWindows); // pre-simulation windows, then the mixed condition
      cpl::setWindowData({U.data(), U.size()});
      cpl::runWindow(t, dtw, lastFlag && w == firstWindow + nWindows - 1, {uNeed.data(), uNeed.size()});
      t += dtw;

      double F[3], Fp[3], Fv[3];
      const bool haveF = cpl::forces(F, Fp, Fv);
      if (rank == 0 && haveF)
        printf("DRIVER: window %d tStep %d t %.15g forces %.16e %.16e %.16e\n", w, cpl::tStep(), cpl::time(), F[0], F[1], F[2]);

      if (checkBoundary) {
        // d = |u_nek - u_host| per boundary point, all ranks' values on rank 0. The face nodes of a
        // classic-Dirichlet window all have d = |net flux / area| (one value); the second-layer nodes,
        // and every node of a mixed window, do not.
        std::vector<double> d(np);
        for (size_t i = 0; i < np; i++) {
          double s2 = 0;
          for (int k = 0; k < 3; k++) s2 += (uNeed[3 * i + k] - U[6 * i + k]) * (uNeed[3 * i + k] - U[6 * i + k]);
          d[i] = std::sqrt(s2);
        }
        std::vector<int> cnt(size), dsp(size, 0);
        int nloc = (int)np;
        MPI_Gather(&nloc, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, nekComm);
        for (int r = 1; r < size; r++) dsp[r] = dsp[r - 1] + cnt[r - 1];
        std::vector<double> all(rank == 0 ? dsp[size - 1] + cnt[size - 1] : 0);
        MPI_Gatherv(d.data(), nloc, MPI_DOUBLE, all.data(), cnt.data(), dsp.data(), MPI_DOUBLE, 0, nekComm);
        if (rank == 0) {
          std::sort(all.begin(), all.end());
          // the largest group of values equal within 1e-10
          size_t best = 0, bestBeg = 0, beg = 0;
          for (size_t i = 0; i < all.size(); i++) {
            while (all[i] - all[beg] > 1e-10) beg++;
            if (i - beg + 1 > best) {
              best = i - beg + 1;
              bestBeg = beg;
            }
          }
          const double c = all[bestBeg + best / 2]; // the group's median: |net flux / area| in a Dirichlet window
          size_t n9 = 0, n8 = 0;
          for (const double v : all) {
            n9 += std::fabs(v - c) < 1e-9;
            n8 += std::fabs(v - c) < 1e-8;
          }
          printf("DRIVER: window %d boundary check: %zu points; largest group with equal |u_nek - u_host| (1e-10): %zu "
                 "points at %.6e .. %.6e (within 1e-9: %zu, 1e-8: %zu); min %.3e median %.3e max %.3e\n", w, all.size(),
                 best, all[bestBeg], all[bestBeg + best - 1], n9, n8, all.front(), all[all.size() / 2], all.back());
        }
      } else if (replay) {
        // nek's velocity at the needed points against what the reference MURPHY received
        table_t vr;
        const bool have = readTable(ref, "murphy_velnek." + std::to_string(w), refMur, 6, vr);
        double loc[2] = {0, 0}, glob[2];
        long miss = 0;
        for (size_t i = 0; have && i < need.size() / 3; i++) {
          const double *r = vr.find(&need[3 * i]);
          if (!r) {
            miss++;
            continue;
          }
          for (int d = 0; d < 3; d++) {
            loc[0] = std::max(loc[0], std::fabs(uNeed[3 * i + d] - r[3 + d]));
            loc[1] = std::max(loc[1], std::fabs(r[3 + d]));
          }
        }
        MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_MAX, nekComm);
        MPI_Allreduce(MPI_IN_PLACE, &miss, 1, MPI_LONG, MPI_SUM, nekComm);
        if (rank == 0) {
          if (have)
            printf("DRIVER: window %d nek->host velocity vs reference: max |du| = %.3e (max |u| = %.3e), unmatched %ld\n", w,
                   glob[0], glob[1], miss);
          else
            printf("DRIVER: window %d: no reference velocity\n", w);
        }
      }

      if (chkAt == w) {
        const cpl::CheckpointInfo c = cpl::checkpoint();
        if (rank == 0)
          printf("DRIVER: checkpoint file %s time %.17g writeStepOffset %d\n", c.file.c_str(), c.time, c.writeStepOffset);
      }
      fflush(stdout);
    }

    cpl::finalize();
  }

  // the ranks without nek wait here: a nek error must abort them too
  MPI_Barrier(world);
  if (wrank == 0) printf("DRIVER: done\n");
  MPI_Finalize();
  return 0;
}
