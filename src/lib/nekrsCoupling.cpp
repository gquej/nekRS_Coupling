// nekRS as a coupling library (API: nekrsCoupling.hpp). Sources of the pieces:
// - coupling point building, device arrays: couplingSetup() of 49aa3d95 (src/lib/nekrs.cpp);
// - findpts on candidate / needed points, the isFound rule, the U^n -> U^{n+1} blend, the velocity
//   evaluation: the cplState_t adapter of 49aa3d95 (blend and reorder now OKL kernels, couplingBlend.okl and
//   couplingReorder.okl, so that U^n, U^{n+1} and a device buffer of the host never pass through the host);
// - the sub-step: the body of the coupled time loop of 49aa3d95's src/main.cpp.
// No transport in here: the host code owns the exchange.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>

#include "nrs.hpp"
#include "pointInterpolation.hpp"
#include "platform.hpp"
#include "nekrs.hpp"
#include "nekrsCoupling.hpp"

namespace
{

struct state_t {
  MPI_Comm ownComm = MPI_COMM_NULL; // the duplicate made by setup()
  bool ready = false;

  std::vector<double> points, wall; // boundary points and wall points, 3 each
  occa::memory o_Un, o_Unp1;        // the host's (u, omega) at t_n and t_{n+1}, 6 per boundary point, on the device
  bool haveUn = false, haveUnp1 = false;
  occa::kernel blendKernel, reorderKernel; // couplingBlend.okl, couplingReorder.okl

  // the open window
  double tn = 0, dtw = 0, elapsed = 0;
  bool inWindow = false, closed = false, last = false;
  int window = 0; // windows closed by this process
  int nSub = 0;   // sub-steps done in the open window

  // the time loop
  int tStep = 0;
  double time = 0;
  int writeStepOffset = 0;
  bool restart = false;
  double elapsedTime = 0, elapsedStepSum = 0;
  double tSolveStepMin = std::numeric_limits<double>::max();
  double tSolveStepMax = std::numeric_limits<double>::min();
  int stepsRun = 0;  // sub-steps run by this process
  int statStep = -1; // step of the last run-time statistics print

  // point location
  pointInterpolation_t *finder = nullptr; // candidates (and element boxes); freed by setNeeded
  std::vector<dfloat> cx, cy, cz;         // candidate points (the finder keeps pointers to them)
  std::vector<dfloat> xs, ys, zs;         // needed points (nrs->interpolator keeps pointers to them)
  size_t nNeeded = 0;
};

state_t s;
nrs_t *nrs = nullptr;

const double tol_floor_dt = 0.1;     // the fitted dt may exceed nek's dt by 10 %
const double final_step_tol = 1.e-10; // a sub-step closes the window when dt = what is left, to this

void requireReady(const char *who)
{
  nrsCheck(!s.ready, MPI_COMM_SELF, EXIT_FAILURE, "%s called before nekrs::coupling::setup/init\n", who);
}

// the host's buffer -> dst (n doubles): a host buffer is uploaded, a device one (a pointer of the device nek runs
// on) is wrapped and copied device to device. Done when this returns: the host may reuse its buffer.
void copyIn(occa::memory &dst, const nekrs::coupling::CBuf &b)
{
  if (b.size == 0) return;
  if (b.loc == nekrs::coupling::Location::Host) {
    dst.copyFrom(b.ptr, b.size * sizeof(double));
  }
  else {
    occa::memory o_b = platform->device.occaDevice().wrapMemory<double>(b.ptr, b.size);
    dst.copyFrom(o_b, b.size * sizeof(double));
    o_b.free(); // the wrapper only: the memory is the host's
  }
  platform->device.finish();
}

// a host copy of a device array of n doubles (rare: checkpoint, debug dump)
std::vector<double> readBack(const occa::memory &o, const size_t n)
{
  std::vector<double> h(n);
  if (n > 0) o.copyTo(h.data(), n * sizeof(double));
  return h;
}

// the found rule of the coupling: not CODE_NOT_FOUND, and a CODE_BORDER hit only if it lies on the
// mesh boundary itself (dist2 <= 10 * newton_tol)
bool isFound(pointInterpolation_t *interp, const size_t k)
{
  const double border_dist2_tol = 10 * 5e-13;
  const auto &code = interp->data().code;
  const auto &dist2 = interp->data().dist2;
  if (code[k] == findpts::CODE_NOT_FOUND) return false;
  if (code[k] == findpts::CODE_BORDER && dist2[k] > border_dist2_tol) return false;
  return true;
}

// coupling points and the device arrays of the mixed BC (from couplingSetup() of 49aa3d95)
void buildPoints(const bool *periodic_dir, const double *periodic_bounds)
{
  mesh_t *mesh = nrs->meshV;
  const int p_Nfaces = mesh->Nfaces;
  const int p_Nfp = mesh->Nfp;
  const int p_Np = mesh->Np;
  const int p_Nq = mesh->Nq;
  const int N_elements = mesh->Nelements;
  const double *nek_x = mesh->x;
  const double *nek_y = mesh->y;
  const double *nek_z = mesh->z;

  int boundary_points_counter = 0;
  int interior_boundary_points_counter = 0;

  // mapping from volume nodes to the boundary-point buffer (-1: not a coupling node)
  nrs->coupling_vmap = (dlong *)calloc(mesh->Nelements * mesh->Np, sizeof(dlong));
  for (int i = 0; i < mesh->Nelements * mesh->Np; i++) nrs->coupling_vmap[i] = -1;

  // first loop: count the nodes of the mixed-BC faces (with duplicates) and of the walls
  for (dlong e = 0; e < N_elements; e++) {
    for (int f = 0; f < p_Nfaces; f++) {
      const dlong bcType = nrs->EToB[f + p_Nfaces * e];
      if (bcType == 3) {
        boundary_points_counter += p_Nfp * 2; // factor 2: the second GLL layer, where omega is imposed
      }
      else if (bcType == 1) {
        interior_boundary_points_counter += p_Nfp;
      }
    }
  }
  std::vector<double> vertices_temp(3 * (size_t)boundary_points_counter);
  std::vector<int> mapping(boundary_points_counter);
  std::vector<int> counter_to_idM(boundary_points_counter);
  std::vector<double> interior_vertices_temp(3 * (size_t)interior_boundary_points_counter);

  const auto snap = [&](const dlong id, double *x) {
    x[0] = (periodic_dir[0] && std::abs(nek_x[id] - periodic_bounds[1]) < 1e-8) ? periodic_bounds[0] : nek_x[id];
    x[1] = (periodic_dir[1] && std::abs(nek_y[id] - periodic_bounds[3]) < 1e-8) ? periodic_bounds[2] : nek_y[id];
    x[2] = (periodic_dir[2] && std::abs(nek_z[id] - periodic_bounds[5]) < 1e-8) ? periodic_bounds[4] : nek_z[id];
  };

  int total_count = 0;
  int interior_total_count = 0;
  for (dlong e = 0; e < N_elements; e++) {
    for (int f = 0; f < p_Nfaces; f++) {
      const dlong bcType = nrs->EToB[f + p_Nfaces * e];
      if (bcType == 3) {
        for (int m = 0; m < p_Nfp; ++m) {
          const int n = m + f * p_Nfp;
          const int sk = e * p_Nfp * p_Nfaces + n;
          const dlong idM = mesh->vmapM[sk];

          snap(idM, &vertices_temp[3 * total_count]);
          counter_to_idM[total_count] = idM;
          total_count++;

          // the second layer of points
          const dlong idM_el = idM - e * p_Np; // k * p_Nq * p_Nq + j * p_Nq + i
          const dlong remainder = idM_el % (p_Nq * p_Nq);
          const int idz = idM_el / (p_Nq * p_Nq);
          const int idy = remainder / p_Nq;
          const int idx = remainder % p_Nq;
          dlong idM_local = idM;
          if (f == 4) idM_local = e * p_Np + idz * p_Nq * p_Nq + idy * p_Nq + idx + 1;
          if (f == 2) idM_local = e * p_Np + idz * p_Nq * p_Nq + idy * p_Nq + idx - 1;
          if (f == 1) idM_local = e * p_Np + idz * p_Nq * p_Nq + (idy + 1) * p_Nq + idx;
          if (f == 3) idM_local = e * p_Np + idz * p_Nq * p_Nq + (idy - 1) * p_Nq + idx;
          if (f == 0) idM_local = e * p_Np + (idz + 1) * p_Nq * p_Nq + idy * p_Nq + idx;
          if (f == 5) idM_local = e * p_Np + (idz - 1) * p_Nq * p_Nq + idy * p_Nq + idx;

          snap(idM_local, &vertices_temp[3 * total_count]);
          counter_to_idM[total_count] = idM_local;
          total_count++;
        }
      }
      else if (bcType == 1) {
        for (int m = 0; m < p_Nfp; ++m) {
          const int n = m + f * p_Nfp;
          const int sk = e * p_Nfp * p_Nfaces + n;
          const dlong idM = mesh->vmapM[sk];
          snap(idM, &interior_vertices_temp[3 * interior_total_count]);
          interior_total_count++;
        }
      }
    }
  }

  // drop the boundary nodes duplicated on this rank (and only this rank)
  int unique_count = 0;
  const double tol = 1.e-10;
  for (int i = 0; i < boundary_points_counter; i++) {
    const dlong idM = counter_to_idM[i];
    int is_unique = 1;
    for (int j = 0; j < unique_count; j++) {
      const double diff1 = fabs(vertices_temp[3 * i + 0] - vertices_temp[3 * j + 0]);
      const double diff2 = fabs(vertices_temp[3 * i + 1] - vertices_temp[3 * j + 1]);
      const double diff3 = fabs(vertices_temp[3 * i + 2] - vertices_temp[3 * j + 2]);
      if ((diff1 < tol) && (diff2 < tol) && (diff3 < tol) && (is_unique == 1)) {
        is_unique = 0;
        mapping[i] = j;
        nrs->coupling_vmap[idM] = j;
      }
    }
    if (is_unique == 1) {
      vertices_temp[3 * unique_count + 0] = vertices_temp[3 * i + 0];
      vertices_temp[3 * unique_count + 1] = vertices_temp[3 * i + 1];
      vertices_temp[3 * unique_count + 2] = vertices_temp[3 * i + 2];
      mapping[i] = unique_count;
      nrs->coupling_vmap[idM] = unique_count;
      unique_count++;
    }
  }

  s.points.assign(vertices_temp.begin(), vertices_temp.begin() + 3 * (size_t)unique_count);
  s.wall.assign(interior_vertices_temp.begin(), interior_vertices_temp.begin() + 3 * (size_t)interior_total_count);

  // zero at the start (malloc with a host source); at least one entry, as o_fields1D
  const size_t nalloc = std::max(unique_count, 1);
  {
    const std::vector<double> zeros(6 * nalloc, 0.0);
    nrs->o_coupling_data1 = platform->device.malloc(sizeof(double) * nalloc * 3, zeros.data());
    nrs->o_coupling_data2 = platform->device.malloc(sizeof(double) * nalloc * 3, zeros.data());
    s.o_Un = platform->device.malloc(sizeof(double) * nalloc * 6, zeros.data());
    s.o_Unp1 = platform->device.malloc(sizeof(double) * nalloc * 6, zeros.data());
  }
  nrs->o_coupling_mapping = platform->device.malloc(sizeof(int) * boundary_points_counter, mapping.data());
  nrs->o_coupling_vmap = platform->device.malloc(mesh->Nelements * mesh->Np * sizeof(dlong), nrs->coupling_vmap);

  const int NfpTotal = mesh->Nelements * mesh->Nfaces * mesh->Nfp;
  const int Nblock = (NfpTotal + BLOCKSIZE - 1) / BLOCKSIZE;
  nrs->coupling_flux = (dfloat *)calloc(NfpTotal, sizeof(dfloat));
  nrs->coupling_area = (dfloat *)calloc(NfpTotal, sizeof(dfloat));
  nrs->coupling_tmp1 = (dfloat *)calloc(Nblock, sizeof(dfloat));
  nrs->coupling_tmp2 = (dfloat *)calloc(Nblock, sizeof(dfloat));
  nrs->o_coupling_flux = platform->device.malloc(NfpTotal * sizeof(dfloat), nrs->coupling_flux);
  nrs->o_coupling_area = platform->device.malloc(NfpTotal * sizeof(dfloat), nrs->coupling_area);
  nrs->o_coupling_tmp1 = platform->device.malloc(Nblock * sizeof(dfloat), nrs->coupling_tmp1);
  nrs->o_coupling_tmp2 = platform->device.malloc(Nblock * sizeof(dfloat), nrs->coupling_tmp2);

  nrs->interpolator = nullptr;
  nrs->o_fields1D = platform->device.malloc(3 * sizeof(dfloat));
}

// boundary data of the sub-step about to run: d = U^n + tau (U^{n+1} - U^n), or U^{n+1} itself when
// the sub-step closes the window. One kernel on the device (couplingBlend.okl), nothing on the host.
void blend(const double tau, const bool closes)
{
  const dlong np = (dlong)(s.points.size() / 3);
  if (np > 0)
    s.blendKernel(np, (dfloat)tau, closes ? 1 : 0, s.o_Un, s.o_Unp1, nrs->o_coupling_data1, nrs->o_coupling_data2);
}

// Opt-in debug dump, for comparing two runs: with the environment variable COUPLING_DEBUG_DUMP_DIR
// set, writes <dir>/nek_recv.<window>.<substep>.<rank>.bin, raw doubles (x, y, z, u[3], omega[3]) per
// boundary point: the host data the step about to run will use. Windows above
// COUPLING_DEBUG_DUMP_WINDOWS (default 3) are skipped.
void debugDump(int window, int substep)
{
  const char *dir = std::getenv("COUPLING_DEBUG_DUMP_DIR");
  if (dir == nullptr || dir[0] == '\0') return;
  const char *nmax = std::getenv("COUPLING_DEBUG_DUMP_WINDOWS");
  if (window > ((nmax != nullptr) ? std::atoi(nmax) : 3)) return;
  mesh_t *mesh = nrs->meshV;
  const size_t n = s.points.size() / 3;
  const std::vector<double> data1 = readBack(nrs->o_coupling_data1, 3 * n);
  const std::vector<double> data2 = readBack(nrs->o_coupling_data2, 3 * n);
  const std::string fname = std::string(dir) + "/nek_recv." + std::to_string(window) + "." + std::to_string(substep) + "." +
                            std::to_string(platform->comm.mpiRank) + ".bin";
  FILE *out = fopen(fname.c_str(), "wb");
  if (out == nullptr) return;
  std::vector<char> seen(n, 0);
  for (dlong id = 0; id < mesh->Nelements * mesh->Np; id++) {
    const dlong j = nrs->coupling_vmap[id];
    if (j < 0 || seen[j]) continue;
    seen[j] = 1;
    const double rec[9] = {mesh->x[id], mesh->y[id], mesh->z[id], data1[3 * j], data1[3 * j + 1], data1[3 * j + 2],
                           data2[3 * j], data2[3 * j + 1], data2[3 * j + 2]};
    fwrite(rec, sizeof(double), 9, out);
  }
  fclose(out);
}

void makeFinder()
{
  if (s.finder == nullptr) s.finder = new pointInterpolation_t(nrs);
}

// the file holding U^n next to a nek restart file ("+U+P"-like options of startFrom dropped)
std::string unFileName(const std::string &restartFile)
{
  return restartFile.substr(0, restartFile.find('+')) + ".un";
}

const int64_t unMagic = 0x4e454b554e303031; // "NEKUN001"

} // namespace

namespace nekrs
{
namespace coupling
{

void setup(MPI_Comm comm_in,
           const std::string &setupFile,
           const std::string &backend,
           const std::string &deviceID,
           const ParOverrides &parOverrides)
{
  MPI_Comm_dup(comm_in, &s.ownComm);
  MPI_Barrier(s.ownComm);
  const double t0 = MPI_Wtime();
  int size;
  MPI_Comm_size(s.ownComm, &size);

  // one communicator as global and local one: single session, findpts on it (commg != comm would
  // switch nek to multi-session mode)
  nekrs::setup(s.ownComm, s.ownComm, 0 /* buildOnly */, size, 0 /* ciMode */, setupFile, backend, deviceID,
               1 /* nSessions */, 0 /* sessionID */, 0 /* debug */, parOverrides);

  MPI_Barrier(s.ownComm);
  double elapsed = MPI_Wtime() - t0;
  MPI_Allreduce(MPI_IN_PLACE, &elapsed, 1, MPI_DOUBLE, MPI_MAX, s.ownComm);
  nekrs::updateTimer("setup", elapsed);
  s.elapsedTime = elapsed;
  if (platform->comm.mpiRank == 0) std::cout << "initialization took " << elapsed << " s" << std::endl;

  init();
}

void init()
{
  nrs = (nrs_t *)nekrs::nrsPtr();
  nrsCheck(nrs == nullptr, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "nekrs::setup must run before nekrs::coupling::init");
  nrsCheck(s.ready, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "nekrs::coupling::init called twice");
  MPI_Comm comm = platform->comm.mpiComm;
  const int rank = platform->comm.mpiRank;

  // [CASEDATA]. inipp's extract() leaves its destination untouched when the key is absent: every
  // variable has an explicit default.
  bool periodic_dir[3] = {false, false, false};
  double periodic_bounds[6] = {0., 0., 0., 0., 0., 0.};
  bool staggered = false;
  bool restart = false;
  bool pre_simulation = false;
  platform->par->extract("casedata", "periodicX", periodic_dir[0]);
  platform->par->extract("casedata", "periodicY", periodic_dir[1]);
  platform->par->extract("casedata", "periodicZ", periodic_dir[2]);
  platform->par->extract("casedata", "periodicXmin", periodic_bounds[0]);
  platform->par->extract("casedata", "periodicXmax", periodic_bounds[1]);
  platform->par->extract("casedata", "periodicYmin", periodic_bounds[2]);
  platform->par->extract("casedata", "periodicYmax", periodic_bounds[3]);
  platform->par->extract("casedata", "periodicZmin", periodic_bounds[4]);
  platform->par->extract("casedata", "periodicZmax", periodic_bounds[5]);
  platform->par->extract("casedata", "staggered", staggered);
  platform->par->extract("casedata", "restart", restart);
  platform->par->extract("casedata", "pre_simulation", pre_simulation);
  nrsCheck(staggered, comm, EXIT_FAILURE, "%s\n", "[CASEDATA] staggered is not supported");
  if (pre_simulation && rank == 0)
    printf("coupling: [CASEDATA] pre_simulation is ignored (the host calls nekrs::coupling::setClassicDirichlet)\n");

  // start time: nek's (the restart file's on a restart). [CASEDATA] startTime of a restart, if
  // given, must agree with the file to 1e-8 relative and is then taken (full precision).
  s.restart = restart;
  s.time = nekrs::startTime();
  s.writeStepOffset = 0;
  if (restart) {
    double tPar = s.time;
    if (platform->par->extract("casedata", "startTime", tPar)) {
      nrsCheck(std::fabs(tPar - s.time) > 1.e-8 * std::max(1.0, std::fabs(tPar)), comm, EXIT_FAILURE,
               "restart: [CASEDATA] startTime = %.15g but the restart file is at t = %.15g\n", tPar, s.time);
      s.time = tPar;
    }
    platform->par->extract("casedata", "writeStepOffset", s.writeStepOffset);
  }

  nrs->coupling_classic_dirichlet = false;
  // built by --build-only with the other nrs kernels (registerNrsKernels.cpp)
  s.blendKernel = platform->kernels.get("nrs-couplingBlend");
  s.reorderKernel = platform->kernels.get("nrs-couplingReorder");
  buildPoints(periodic_dir, periodic_bounds);

  {
    long loc[2] = {(long)(s.points.size() / 3), (long)(s.wall.size() / 3)}, glob[2];
    MPI_Allreduce(loc, glob, 2, MPI_LONG, MPI_SUM, comm);
    if (rank == 0) {
      printf("coupling: boundary points = %ld (per-rank unique), wall points = %ld, t0 = %.12g%s\n", glob[0], glob[1],
             s.time, restart ? " (restart)" : "");
      fflush(stdout);
    }
  }

  // body force dump (forces.dat) and CFL / mesh Reynolds dump (dia<case>0.f*), see nekrs.cpp
  nekrs::forcesSetup(s.time, restart);
  nekrs::diagnosticsSetup();

  nekrs::lastStep(0); // the host ends the run; nek's endTime / numSteps do not
  nekrs::udfExecuteStep(s.time, s.tStep, /* outputStep */ 0);
  nekrs::resetTimer("udfExecuteStep");
  fflush(stdout);

  s.ready = true;
}

void finalize()
{
  requireReady("finalize");
  // run-time statistics at the end of the run, as bin/nekrs prints them at its last step; not again if
  // this step already printed them (last window), not if no step ran. Collective on nek's communicator.
  if (nekrs::runTimeStatFreq() && s.stepsRun > 0 && s.statStep != s.tStep) {
    nekrs::printRuntimeStatistics(s.tStep);
    fflush(stdout);
  }
  free(nrs->coupling_vmap);
  nrs->o_coupling_data1.free();
  nrs->o_coupling_data2.free();
  s.o_Un.free();
  s.o_Unp1.free();
  nrs->o_coupling_mapping.free();
  nrs->o_coupling_vmap.free();
  delete s.finder;
  s.finder = nullptr;
  delete nrs->interpolator;
  nrs->interpolator = nullptr;
  nrs->o_fields1D.free();
  free(nrs->coupling_flux);
  free(nrs->coupling_area);
  free(nrs->coupling_tmp1);
  free(nrs->coupling_tmp2);
  nrs->o_coupling_flux.free();
  nrs->o_coupling_area.free();
  nrs->o_coupling_tmp1.free();
  nrs->o_coupling_tmp2.free();
  nekrs::forcesFinalize();
  s.ready = false;

  nekrs::finalize();
  if (s.ownComm != MPI_COMM_NULL) {
    MPI_Barrier(s.ownComm);
    // nek's platform keeps using the communicator until the process ends: it is not freed
    s.ownComm = MPI_COMM_NULL;
  }
}

std::size_t numBoundaryPoints() { return s.points.size() / 3; }
const double *boundaryPoints() { return s.points.data(); }
std::size_t numWallPoints() { return s.wall.size() / 3; }
const double *wallPoints() { return s.wall.data(); }

void elementBoxes(std::vector<double> &boxes)
{
  requireReady("elementBoxes");
  makeFinder();
  std::vector<dfloat> bmin, bmax;
  s.finder->ptr()->elementBoxes(bmin, bmax);
  const size_t nel = bmin.size() / 3;
  boxes.resize(6 * nel);
  for (size_t e = 0; e < nel; e++) {
    for (int d = 0; d < 3; d++) {
      boxes[6 * e + 2 * d + 0] = bmin[3 * e + d];
      boxes[6 * e + 2 * d + 1] = bmax[3 * e + d];
    }
  }
}

void findCandidates(std::size_t n, const double *xyz, unsigned char *found)
{
  requireReady("findCandidates");
  makeFinder();
  s.cx.resize(n);
  s.cy.resize(n);
  s.cz.resize(n);
  for (size_t i = 0; i < n; i++) {
    s.cx[i] = xyz[3 * i + 0];
    s.cy[i] = xyz[3 * i + 1];
    s.cz[i] = xyz[3 * i + 2];
  }
  s.finder->setPoints((int)n, s.cx.data(), s.cy.data(), s.cz.data());
  s.finder->find(pointInterpolation_t::VerbosityLevel::None);
  for (size_t i = 0; i < n; i++) found[i] = isFound(s.finder, i) ? 1 : 0;
}

void setNeeded(std::size_t n, const double *xyz)
{
  requireReady("setNeeded");
  // the candidate finder is not needed any more (its buffers follow the largest query)
  delete s.finder;
  s.finder = nullptr;
  delete nrs->interpolator;

  s.nNeeded = n;
  s.xs.resize(n);
  s.ys.resize(n);
  s.zs.resize(n);
  for (size_t i = 0; i < n; i++) {
    s.xs[i] = xyz[3 * i + 0];
    s.ys[i] = xyz[3 * i + 1];
    s.zs[i] = xyz[3 * i + 2];
  }
  nrs->interpolator = new pointInterpolation_t(nrs);
  nrs->interpolator->setPoints((int)n, s.xs.data(), s.ys.data(), s.zs.data());
  nrs->interpolator->find(pointInterpolation_t::VerbosityLevel::None);
  long loc[2] = {(long)n, 0}, glob[2];
  for (size_t i = 0; i < n; i++) loc[1] += !isFound(nrs->interpolator, i);
  nrs->o_fields1D.free();
  nrs->o_fields1D = platform->device.malloc(3 * std::max(n, (size_t)1) * sizeof(dfloat));

  MPI_Allreduce(loc, glob, 2, MPI_LONG, MPI_SUM, platform->comm.mpiComm);
  if (platform->comm.mpiRank == 0) {
    printf("coupling: needed points = %ld, not found = %ld\n", glob[0], glob[1]);
    fflush(stdout);
  }
  nrsCheck(glob[1] > 0, platform->comm.mpiComm, EXIT_FAILURE, "%s\n",
           "a needed point is not found by findpts (needs must lie inside the coverage)");
}

std::size_t numNeeded() { return s.nNeeded; }

void evalNeeded(Buf u)
{
  requireReady("evalNeeded");
  if (nrs->interpolator == nullptr) { // no needed set (nothing asked)
    nrsCheck(u.size != 0, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "evalNeeded: no needed points were set");
    return;
  }
  const dlong n = (dlong)s.nNeeded;
  nrsCheck(u.size != 3 * s.nNeeded, MPI_COMM_SELF, EXIT_FAILURE, "evalNeeded: buffer of %zu doubles for %zu points\n",
           u.size, s.nNeeded);
  nrs->interpolator->eval(3, nrs->fieldOffset, nrs->o_U, n, nrs->o_fields1D);
  if (n > 0 && u.loc == Location::Device) {
    // reordered on the device straight into the host's buffer, done when this returns
    occa::memory o_u = platform->device.occaDevice().wrapMemory<double>(u.ptr, u.size);
    s.reorderKernel(n, nrs->o_fields1D, o_u);
    platform->device.finish();
    o_u.free(); // the wrapper only
  }
  else if (n > 0) {
    std::vector<dfloat> U_eval(3 * (size_t)n);
    nrs->o_fields1D.copyTo(U_eval.data(), 3 * (size_t)n * sizeof(dfloat));
    for (dlong i = 0; i < n; i++) {
      u.ptr[3 * i + 0] = U_eval[i + 0 * n];
      u.ptr[3 * i + 1] = U_eval[i + 1 * n];
      u.ptr[3 * i + 2] = U_eval[i + 2 * n];
    }
  }
}

void setInitialData(CBuf U0)
{
  requireReady("setInitialData");
  const size_t nd = 6 * (s.points.size() / 3);
  nrsCheck(U0.size != nd, MPI_COMM_SELF, EXIT_FAILURE, "setInitialData: %zu doubles given, %zu expected\n", U0.size, nd);
  nrsCheck(s.inWindow, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "setInitialData inside a window");
  copyIn(s.o_Un, U0);
  if (nd > 0) s.o_Unp1.copyFrom(s.o_Un, nd * sizeof(double));
  s.haveUn = true;
  blend(1.0, true); // the device holds U^0 until the first sub-step
}

void setWindowData(CBuf Unp1)
{
  requireReady("setWindowData");
  const size_t nd = 6 * (s.points.size() / 3);
  nrsCheck(Unp1.size != nd, MPI_COMM_SELF, EXIT_FAILURE, "setWindowData: %zu doubles given, %zu expected\n", Unp1.size, nd);
  nrsCheck(s.inWindow && s.nSub > 0, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "setWindowData after the first sub-step of a window");
  copyIn(s.o_Unp1, Unp1);
  s.haveUnp1 = true;
}

bool loadUn()
{
  requireReady("loadUn");
  MPI_Comm comm = platform->comm.mpiComm;
  const int rank = platform->comm.mpiRank;
  std::string startFrom;
  platform->options.getArgs("RESTART FILE NAME", startFrom);
  const std::string fname = unFileName(startFrom);
  const size_t np = s.points.size() / 3;

  // my slice: the ranks' records follow each other in rank order, as checkpoint() wrote them
  long long nloc = (long long)np, offset = 0, nglob = 0;
  MPI_Exscan(&nloc, &offset, 1, MPI_LONG_LONG_INT, MPI_SUM, comm);
  if (rank == 0) offset = 0;
  MPI_Allreduce(&nloc, &nglob, 1, MPI_LONG_LONG_INT, MPI_SUM, comm);

  int ok = (!startFrom.empty());
  MPI_File fh;
  if (ok) ok = (MPI_File_open(comm, fname.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh) == MPI_SUCCESS);
  if (!ok) {
    if (rank == 0) {
      printf("coupling: U^n not loaded: no file %s\n", fname.c_str());
      fflush(stdout);
    }
    return false;
  }
  int64_t head[2] = {0, 0};
  double tFile = 0;
  if (rank == 0) {
    MPI_File_read_at(fh, 0, head, 2, MPI_INT64_T, MPI_STATUS_IGNORE);
    MPI_File_read_at(fh, 16, &tFile, 1, MPI_DOUBLE, MPI_STATUS_IGNORE);
  }
  MPI_Bcast(head, 2, MPI_INT64_T, 0, comm);
  MPI_Bcast(&tFile, 1, MPI_DOUBLE, 0, comm);
  // the cause of a refusal, for the log: 1 not a U^n file, 2 point count, 3 time, 4 point coordinates
  int cause = 0;
  if (head[0] != unMagic) cause = 1;
  else if (head[1] != (int64_t)nglob) cause = 2;
  else if (!(std::fabs(tFile - s.time) <= 1.e-8 * std::max(1.0, std::fabs(s.time)))) cause = 3;
  std::vector<double> rec(9 * np);
  long long nBad = 0;
  if (!cause) {
    MPI_File_read_at_all(fh, 24 + 9 * sizeof(double) * offset, rec.data(), (int)(9 * np), MPI_DOUBLE, MPI_STATUS_IGNORE);
    for (size_t i = 0; i < np; i++) {
      bool same = true;
      for (int d = 0; d < 3; d++) same = same && (std::fabs(rec[9 * i + d] - s.points[3 * i + d]) < 1.e-10);
      nBad += !same;
    }
    MPI_Allreduce(MPI_IN_PLACE, &nBad, 1, MPI_LONG_LONG_INT, MPI_SUM, comm);
    if (nBad) cause = 4;
  }
  MPI_File_close(&fh);
  if (cause) {
    if (rank == 0) {
      printf("coupling: U^n not loaded from %s: ", fname.c_str());
      if (cause == 1) printf("not a U^n file (bad header)\n");
      if (cause == 2) printf("point count, file %lld vs this run %lld\n", (long long)head[1], nglob);
      if (cause == 3) printf("time, file %.15g vs this run %.15g\n", tFile, s.time);
      if (cause == 4)
        printf("point coordinates, %lld of %lld points differ (written with another rank layout or partition)\n", nBad,
               nglob);
      fflush(stdout);
    }
    return false;
  }
  std::vector<double> Un(6 * np);
  for (size_t i = 0; i < np; i++)
    for (int d = 0; d < 6; d++) Un[6 * i + d] = rec[9 * i + 3 + d];
  copyIn(s.o_Un, nekrs::coupling::CBuf{Un.data(), Un.size(), Location::Host});
  if (np > 0) s.o_Unp1.copyFrom(s.o_Un, 6 * np * sizeof(double));
  s.haveUn = true;
  blend(1.0, true);
  if (rank == 0) printf("coupling: U^n at %lld boundary points loaded from %s (t = %.12g)\n", nglob, fname.c_str(), tFile);
  return true;
}

void setClassicDirichlet(bool on)
{
  requireReady("setClassicDirichlet");
  nrsCheck(s.inWindow, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "setClassicDirichlet inside a window");
  if (on != nrs->coupling_classic_dirichlet && platform->comm.mpiRank == 0) {
    printf("coupling: boundary mode of the coupled faces = %s, from window %d (t = %.12g, tStep = %d)\n",
           on ? "classic Dirichlet (host velocity)" : "mixed condition", s.window + 1, s.time, s.tStep);
    fflush(stdout);
  }
  // read by the mixed-BC kernel and the corner rule (navierStokes/applyDirichlet.cpp)
  nrs->coupling_classic_dirichlet = on;
}

void beginWindow(double tn, double dtw, bool last)
{
  requireReady("beginWindow");
  nrsCheck(s.inWindow, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "beginWindow: the previous window is still open");
  nrsCheck(!s.haveUn, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "beginWindow: no U^n (setInitialData or loadUn first)");
  nrsCheck(!(dtw > 0), MPI_COMM_SELF, EXIT_FAILURE, "beginWindow: window size %g\n", dtw);
  // the two clocks never drift: nek's is checked against the host's, then reset to it
  nrsCheck(std::fabs(s.time - tn) > 1.e-6 * dtw, platform->comm.mpiComm, EXIT_FAILURE,
           "beginWindow: nek is at t = %.15g, the window starts at t = %.15g (dt_w = %g)\n", s.time, tn, dtw);
  s.time = tn;
  s.tn = tn;
  s.dtw = dtw;
  s.last = last;
  s.elapsed = 0.0;
  s.nSub = 0;
  s.closed = false;
  s.inWindow = true;
}

bool substep()
{
  nrsCheck(!s.inWindow || s.closed, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "substep: no open window");
  nrsCheck(!s.haveUnp1, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "substep: no window data (setWindowData first)");
  MPI_Comm comm = platform->comm.mpiComm;
  const int rank = platform->comm.mpiRank;

  MPI_Barrier(comm);
  const double timeStartStep = MPI_Wtime();

  ++s.tStep;
  const int tStep = s.tStep;
  double &time = s.time;
  nekrs::lastStep(0);

  double dt = nekrs::dt(tStep);

  int outputStep = nekrs::outputStep(time + dt, tStep);
  if (nekrs::writeInterval() <= 0) outputStep = 0;
  nekrs::outputStep(outputStep);
  if (outputStep) nekrs::outfld(time, tStep, s.writeStepOffset, s.restart);

  if (tStep <= 1000) nekrs::verboseInfo(true);

  // nek's dt fitted to what is left of the window. The reference of the fit must not be the previous
  // step's fitted dt when the dt is constant (see couplingReferenceDt).
  const double left = s.dtw - s.elapsed;
  dt = nekrs::coupling_dt(left, nekrs::couplingReferenceDt(dt), tol_floor_dt);
  // goes with the regular dump above: same fields, but the dt this step will actually take
  if (outputStep) nekrs::diagnosticsDump(time, tStep, dt, s.writeStepOffset, s.restart);

  nekrs::initStep(time, dt, tStep);

  // the host's velocity and vorticity at the end of this sub-step
  const bool windowEnd = std::fabs(dt - left) < final_step_tol;
  blend((s.elapsed + dt) / s.dtw, windowEnd);
  debugDump(s.window + 1, ++s.nSub);

  int corrector = 1;
  bool converged = false;
  do {
    converged = nekrs::runStep(corrector++);
  } while (!converged);

  // corrected mixed-BC closure: recompute the mixed-BC boundary values from the solved velocity
  nekrs::couplingCorrection(time + dt);

  time = nekrs::finishStep();

  nekrs::forcesCompute(time, tStep, windowEnd);

  if (nekrs::printInfoFreq()) {
    if (tStep % nekrs::printInfoFreq() == 0) nekrs::printInfo(time, tStep, false, true);
  }

  MPI_Barrier(comm);
  const double elapsedStep = MPI_Wtime() - timeStartStep;
  s.tSolveStepMin = std::min(elapsedStep, s.tSolveStepMin);
  s.tSolveStepMax = std::max(elapsedStep, s.tSolveStepMax);
  nekrs::updateTimer("minSolveStep", s.tSolveStepMin);
  nekrs::updateTimer("maxSolveStep", s.tSolveStepMax);

  s.elapsedStepSum += elapsedStep;
  s.elapsedTime += elapsedStep;
  nekrs::updateTimer("elapsedStep", elapsedStep);
  nekrs::updateTimer("elapsedStepSum", s.elapsedStepSum);
  nekrs::updateTimer("elapsed", s.elapsedTime);

  if (nekrs::printInfoFreq()) {
    if (tStep % nekrs::printInfoFreq() == 0) nekrs::printInfo(time, tStep, true, false);
  }

  if (nekrs::runTimeStatFreq()) {
    if (tStep % nekrs::runTimeStatFreq() == 0 || (s.last && windowEnd)) {
      nekrs::printRuntimeStatistics(tStep);
      s.statStep = tStep;
    }
  }
  ++s.stepsRun;

  if (tStep % 100 == 0) fflush(stdout);

  s.elapsed += dt;
  s.closed = windowEnd;
  return windowEnd;
}

void endWindow(Buf u)
{
  nrsCheck(!s.inWindow || !s.closed, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "endWindow: the window is not complete");
  if (platform->comm.mpiRank == 0)
    printf("coupling: window %d closed at t = %.12g (%d sub-steps)%s%s\n", s.window + 1, s.time, s.nSub,
           nrs->coupling_classic_dirichlet ? " [classic Dirichlet]" : "", s.last ? " (last)" : "");
  evalNeeded(u);
  std::swap(s.o_Un, s.o_Unp1); // U^n of the next window (the handles only)
  s.haveUnp1 = false;
  s.inWindow = false;
  s.closed = false;
  ++s.window;
}

void runWindow(double tn, double dtw, bool last, Buf u)
{
  beginWindow(tn, dtw, last);
  while (!substep()) {
  }
  endWindow(u);
}

double time() { return s.time; }
int tStep() { return s.tStep; }

bool forces(double F[3], double Fp[3], double Fv[3])
{
  requireReady("forces");
  return nekrs::forcesGet(s.time, s.tStep, F, Fp, Fv);
}

CheckpointInfo checkpoint()
{
  requireReady("checkpoint");
  nrsCheck(s.inWindow, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "checkpoint inside a window");
  nrsCheck(!s.haveUn, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "checkpoint: no U^n yet");
  MPI_Comm comm = platform->comm.mpiComm;
  const int rank = platform->comm.mpiRank;

  nekrs::outfld(s.time, s.tStep, "restart", s.writeStepOffset, s.restart);
  CheckpointInfo info;
  nekrs::lastCheckpoint(info.file, info.writeStepOffset);
  info.time = s.time;

  // U^n at the boundary points, (x, y, z, u[3], omega[3]) per point, the ranks' records in rank order
  const size_t np = s.points.size() / 3;
  long long nloc = (long long)np, offset = 0, nglob = 0;
  MPI_Exscan(&nloc, &offset, 1, MPI_LONG_LONG_INT, MPI_SUM, comm);
  if (rank == 0) offset = 0;
  MPI_Allreduce(&nloc, &nglob, 1, MPI_LONG_LONG_INT, MPI_SUM, comm);
  const std::vector<double> Un = readBack(s.o_Un, 6 * np);
  std::vector<double> rec(9 * np);
  for (size_t i = 0; i < np; i++) {
    for (int d = 0; d < 3; d++) rec[9 * i + d] = s.points[3 * i + d];
    for (int d = 0; d < 6; d++) rec[9 * i + 3 + d] = Un[6 * i + d];
  }
  const std::string fname = unFileName(info.file);
  if (rank == 0) std::filesystem::remove(fname);
  MPI_Barrier(comm);
  MPI_File fh;
  const int err = MPI_File_open(comm, fname.c_str(), MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
  nrsCheck(err != MPI_SUCCESS, comm, EXIT_FAILURE, "checkpoint: cannot open %s\n", fname.c_str());
  if (rank == 0) {
    const int64_t head[2] = {unMagic, (int64_t)nglob};
    MPI_File_write_at(fh, 0, head, 2, MPI_INT64_T, MPI_STATUS_IGNORE);
    MPI_File_write_at(fh, 16, &info.time, 1, MPI_DOUBLE, MPI_STATUS_IGNORE);
  }
  MPI_File_write_at_all(fh, 24 + 9 * sizeof(double) * offset, rec.data(), (int)(9 * np), MPI_DOUBLE, MPI_STATUS_IGNORE);
  MPI_File_close(&fh);
  if (rank == 0) {
    printf("coupling: checkpoint %s + %s (U^n at %lld boundary points), t = %.12g, tStep = %d\n", info.file.c_str(),
           fname.c_str(), nglob, info.time, s.tStep);
    fflush(stdout);
  }
  return info;
}

} // namespace coupling
} // namespace nekrs
