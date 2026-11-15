#include <stdlib.h>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <functional>
#include "nrs.hpp"
#include "pointInterpolation.hpp"
#include <cmath>
#include "setup.hpp"
#include "nekInterfaceAdapter.hpp"
#include "printHeader.hpp"
#include "udf.hpp"
#include "bcMap.hpp"
#include "parReader.hpp"
#include "re2Reader.hpp"
#include "configReader.hpp"
#include "re2Reader.hpp"
#include "timeStepper.hpp"
#include "platform.hpp"
#include "linAlg.hpp"
#include "cfl.hpp"
#include "AMGX.hpp"
#include "hypreWrapper.hpp"
#include "hypreWrapperDevice.hpp"
#include "postProcessing.hpp"

// defined in navierStokes/applyDirichlet.cpp (global namespace); used by nekrs::couplingCorrection
void applyDirichletVelocity(nrs_t *nrs, double time, occa::memory &o_U, occa::memory &o_Ue, occa::memory &o_P);

namespace fs = std::filesystem;

// extern variable from nrssys.hpp
platform_t *platform;

static nrs_t *nrs;
static setupAide options;

static int rank, size;
static MPI_Comm commg, comm;

static dfloat lastOutputTime = 0;
static int firstOutfld = 1;
static int enforceLastStep = 0;
static int enforceOutputStep = 0;
static bool initialized = false;
static int nekDumpCount = 0; // classic dumps written by this process
static int nekChkCount = 0;  // restart checkpoints written by this process
static bool firstFldDump = true; // first classic dump of this process
static bool firstChkDump = true; // first restart checkpoint of this process
static int nekDiaCount = 0;      // diagnostics dumps written by this process
static bool firstDiaDump = true; // first diagnostics dump of this process
static std::string couplingDir; // Coupling_dir, taken from the preciceConfig path

#ifdef NEKRS_COUPLING_CPL
// ---------------------------------------------------------------------------------------------
// cpl backend: the in-house coupling library (precice_rewrite/cpl, L1 contract) replaces preCICE.
// Compile-time switch: cmake -DNEKRS_COUPLING_CPL=ON -DCPL_DIR=<precice_rewrite/cpl>.
// nrs->coupling (the preCICE wrapper) stays nullptr; everything the adapter needs lives here, so
// nrs_t is unchanged. Touch points: precice_rewrite/A5_audit.md, N1-N11.
#include "cpl/nek.hpp"
namespace {
struct cplState_t {
  std::unique_ptr<cpl::Nek> nek;
  std::vector<double> points, wall;   // boundary points (face + 2nd GLL layer, per-rank dedup) and wall points, 3 each
  std::vector<int> mapping;           // face node -> boundary point (host copy of o_coupling_mapping)
  std::vector<double> data1, data2;   // host copies of o_coupling_data1/2 (u, omega), 3 per boundary point
  std::vector<size_t> recvIndex;      // receive slot j holds boundary point recvIndex[j]
  std::vector<double> Un, Unp1;       // MURPHY's (u, omega) at t_n and t_{n+1}, 6 per slot, receive order
  std::vector<double> send;           // nek u at the needed MURPHY points, 3 per slot, send order
  std::vector<dfloat> xs, ys, zs;     // the needed points, send order (the interpolator keeps pointers to them)
  size_t nSend = 0;
  cpl::Window w;                      // the open window
  double elapsed = 0.0;               // time done inside the open window
  bool inWindow = false;
  bool done = false;                  // the last window is closed
  double t0 = 0.0;                    // start time of this run
  bool restart = false;
};
cplState_t *cplState = nullptr;
double cplStartTime = 0.0;
bool cplRestart = false;
} // namespace
#endif

namespace nekrs {

void reset()
{
  lastOutputTime = 0;
  firstOutfld = 1;
  enforceLastStep = 0;
  enforceOutputStep = 0;
  nekDumpCount = 0;
  nekChkCount = 0;
  firstFldDump = true;
  firstChkDump = true;
  nekDiaCount = 0;
  firstDiaDump = true;
}

double startTime(void)
{
  double val = 0;
  platform->options.getArgs("START TIME", val);
  return val;
}



void setup(MPI_Comm commg_in,
           MPI_Comm comm_in,
           int buildOnly,
           int commSizeTarget,
           int ciMode,
           std::string _setupFile,
           std::string _backend,
           std::string _deviceID,
           int nSessions,
           int sessionID,
           int debug)
{
  nrsCheck(initialized, comm_in, EXIT_FAILURE, "%s\n", "Calling setup twice is erroneous!");

  commg = commg_in;
  comm = comm_in;

  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  if (rank == 0) {
    printHeader();
    std::cout << "MPI tasks: " << size << std::endl << std::endl;
  }

  configRead(comm);

  if(nSessions > 1) {
    options.setArgs("NEKNEK NUMBER OF SESSIONS", std::to_string(nSessions));
    options.setArgs("NEKNEK SESSION ID", std::to_string(sessionID));
  }

  options.setArgs("BUILD ONLY", "FALSE");
  if (buildOnly) {
    options.setArgs("BUILD ONLY", "TRUE");
    options.setArgs("NP TARGET", std::to_string(commSizeTarget));
    if (rank == 0) {
      std::cout << "jit-compiling for >=" << commSizeTarget << " MPI tasks ...\n" << std::endl;
    }
    fflush(stdout);
  }

  auto par = new inipp::Ini();
  if (rank == 0)
    std::cout << "reading par file ...\n";
  parRead(par, _setupFile + ".par", comm, options);

  // precedence: cmd arg, par, env-var
  if (options.getArgs("THREAD MODEL").length() == 0)
    options.setArgs("THREAD MODEL", getenv("NEKRS_OCCA_MODE_DEFAULT"));
  if (!_backend.empty())
    options.setArgs("THREAD MODEL", _backend);
  if (!_deviceID.empty())
    options.setArgs("DEVICE NUMBER", _deviceID);

  // setup platform (requires THREAD MODEL)
  platform_t *_platform = platform_t::getInstance(options, commg, comm);
  platform = _platform;
  platform->par = par;

  if (debug)
    platform->options.setArgs("VERBOSE", "TRUE");

  int buildRank = rank;
  if (platform->cacheLocal)
    MPI_Comm_rank(platform->comm.mpiCommLocal, &buildRank);

  if (rank == 0) {
    std::cout << "using NEKRS_HOME: " << getenv("NEKRS_HOME") << std::endl;
    std::cout << "using NEKRS_CACHE_DIR: " << getenv("NEKRS_CACHE_DIR") << std::endl;
    std::cout << "using OCCA_CACHE_DIR: " << occa::env::OCCA_CACHE_DIR << std::endl << std::endl;
  }

  options.setArgs("CI-MODE", std::to_string(ciMode));
  if (rank == 0 && ciMode)
    std::cout << "enabling continous integration mode " << ciMode << "\n";

  {
    int nelgt, nelgv;
    re2::nelg(options.getArgs("MESH FILE"), nelgt, nelgv, comm);
    nrsCheck(size > nelgv, platform->comm.mpiComm, EXIT_FAILURE, "%s\n", "MPI tasks > number of elements!");
  }

  bcMap::setup();

  nek::bootstrap();

  // jit compile udf
  std::string udfFile;
  options.getArgs("UDF FILE", udfFile);
  if (!udfFile.empty()) {
    udfBuild(udfFile, options);
    udfLoad();
  }

  // here we might access some nek variables
  if (udf.setup0)
    udf.setup0(comm, options);

  if (rank == 0) {
    if (!buildOnly && options.compareArgs("STDOUT PAR", "TRUE"))
      parEcho();
    if (!buildOnly && options.compareArgs("STDOUT UDF", "TRUE"))
      udfEcho();
  }

  compileKernels();

  oogs::overlap(options.compareArgs("ENABLE GS COMM OVERLAP", "FALSE") ? 0 : 1);

  if (buildOnly) {
    MPI_Barrier(platform->comm.mpiComm);
    if (buildRank == 0) {
      std::string cache_dir;
      cache_dir.assign(getenv("NEKRS_CACHE_DIR"));
      std::string file = cache_dir + "/build-only.timestamp";
      remove(file.c_str());
      std::ofstream ofs;
      ofs.open(file, std::ofstream::out);
      ofs.close();
      if (rank == 0)
        std::cout << "\nBuild successful." << std::endl;
    }
    return;
  }

  platform->linAlg = linAlg_t::getInstance();

  nrs = new nrs_t();

  {
    int result = 0;
    MPI_Comm_compare(commg, comm, &result);

    nrs->multiSession = (result == MPI_UNEQUAL);
  }

  nrsSetup(comm, options, nrs);
  if (neknekCoupled()) {
    new neknek_t(nrs, nSessions, sessionID);
  }

  const double setupTime = platform->timer.query("setup", "DEVICE:MAX");
  if (rank == 0) {
    std::cout << "\nsettings:\n" << std::endl << options << std::endl;
    std::cout << "occa memory usage: " << platform->device.occaDevice().memoryAllocated() / 1e9 << " GB"
              << std::endl;
  }
  fflush(stdout);

  platform->flopCounter->clear();

#if 1
  if (platform->cacheBcast) {
    MPI_Barrier(platform->comm.mpiComm);

    int rankLocal;
    MPI_Comm_rank(platform->comm.mpiCommLocal, &rankLocal);
    if (rankLocal == 0) {
      for (auto &entry : std::filesystem::directory_iterator(platform->tmpDir))
        fs::remove_all(entry.path());
    }
  }
#endif

  initialized = true;
}
void couplingSetup(std::string_view config_file,std::string_view solver_name,
  std::string_view mesh_name, std::string_view interior_mesh_name, std::string_view direct_mesh_name,
  std::string_view data_name, std::string_view data2_name,
  std::string_view direct_data_name, std::string_view direct_data_name_cum,
  double tol_bb, bool *periodic_dir, double * periodic_bounds,
  int M_VPM, bool staggered, bool pre_simulation, int pre_sim_expected_last_step) {
  mesh_t *mesh = nrs->meshV;
  int p_Nfaces = mesh->Nfaces;
  int p_Nfp = mesh->Nfp;
  int p_Np = mesh->Np;
  int p_Nq = mesh->Nq;
  int N_elements = mesh->Nelements;
  nrs->coupling_pre_simulation = pre_simulation;
  nrs->coupling_pre_sim_expected_last_step = pre_sim_expected_last_step;
  double * nek_x = mesh->x;
  double * nek_y = mesh->y;
  double * nek_z = mesh->z;
  dfloat bbx1 = 1e30, bbx2 = -1e30;
  dfloat bby1 = 1e30, bby2 = -1e30;
  dfloat bbz1 = 1e30, bbz2 = -1e30;
  for (dlong e = 0; e < N_elements; e ++) {
    for (int k = 0; k < p_Nq; ++k) {
      for (int j = 0; j < p_Nq; ++j) {
        for (int i = 0; i < p_Nq; ++i) {
          const dlong id = e * p_Np + k * p_Nq * p_Nq + j * p_Nq + i;
          if (nek_x[id] < bbx1) bbx1 = nek_x[id];
          if (nek_x[id] > bbx2) bbx2 = nek_x[id];
          if (nek_y[id] < bby1) bby1 = nek_y[id];
          if (nek_y[id] > bby2) bby2 = nek_y[id];
          if (nek_z[id] < bbz1) bbz1 = nek_z[id];
          if (nek_z[id] > bbz2) bbz2 = nek_z[id];
        }
      }
    }
  }

  nrs->coupling_bbox = new double[6];
  nrs->coupling_bbox[0] = bbx1 - tol_bb;
  nrs->coupling_bbox[1] = bbx2 + tol_bb;
  nrs->coupling_bbox[2] = bby1 - tol_bb;
  nrs->coupling_bbox[3] = bby2 + tol_bb;
  nrs->coupling_bbox[4] = bbz1 - tol_bb;
  nrs->coupling_bbox[5] = bbz2 + tol_bb;

#ifdef NEKRS_COUPLING_CPL
  nrs->coupling = nullptr; // preCICE wrapper unused
  nrsCheck(staggered, platform->comm.mpiComm, EXIT_FAILURE, "%s\n",
           "[CASEDATA] staggered is not supported by the cpl coupling backend (NEKRS_COUPLING_CPL); use the preCICE build");
  cplState = new cplState_t();
  cplState->t0 = cplStartTime;
  cplState->restart = cplRestart;
#else
  nrs->coupling = new Coupling(solver_name, config_file);
  Coupling * coupling = nrs->coupling;
#endif

  int boundary_points_counter = 0;
  int interior_boundary_points_counter = 0;

  nrs->coupling_vmap = (dlong *) calloc(mesh->Nelements * mesh->Np, sizeof(dlong)); //mapping from volumic indices to precice buffer (i.e., a lot of these are empty since a lot of nodes are not at a boundary)
  for (int i = 0; i < mesh->Nelements * mesh->Np; i++)
  {
    nrs->coupling_vmap[i] = -1; //default: no mapping
  }
  
  //first loop to count the total number of vertices on the outer nek boundary (this includes doubles)
  for (dlong e = 0; e < N_elements; e++) {
    for (int f = 0; f < p_Nfaces; f++) {
      const dlong bcType = nrs->EToB[f + p_Nfaces * e];
      if (bcType == 3) {
        boundary_points_counter += p_Nfp * 2; //factor 2 is to count also the interior layer of points when imposing omega on the second spectral point
      } else if (bcType == 1) {
        interior_boundary_points_counter += p_Nfp;
      }
    }
  }
  double vertices_temp [3* boundary_points_counter]; //temp array to store all the outer vertices
#ifdef NEKRS_COUPLING_CPL
  cplState->mapping.resize(boundary_points_counter);
  std::vector<int> * mapping = &cplState->mapping;
#else
  coupling->Resize_mapping(boundary_points_counter); //total number of nek outer vertices (as seen by nek)
  std::vector<int> * mapping = coupling->mapping(); //mapping from the nek mesh to the precice buffe
#endif
  int counter_to_idM[boundary_points_counter];

  double interior_vertices_temp [3* interior_boundary_points_counter]; //temp array to store all the inner vertices
  int interior_counter_to_idM[interior_boundary_points_counter];
  //filling vertices_temp with all the outer vertices (including the doubles!!)

  int total_count = 0;
  int interior_total_count = 0;

  for (dlong e = 0; e < N_elements; e++) {
    for (int f = 0; f < p_Nfaces; f++) {
      const dlong bcType = nrs->EToB[f + p_Nfaces * e];
      if (bcType == 3) {
        for (int m = 0; m < p_Nfp; ++m) {
          const int n = m + f * p_Nfp;
          const int sk = e * p_Nfp * p_Nfaces + n;
          const dlong idM = ((mesh->vmapM))[sk];

          if (periodic_dir[0] && abs(nek_x[idM] - periodic_bounds[1]) < 1e-8) {           //periodicity in x hardcoded here
            vertices_temp[3 * total_count + 0] = periodic_bounds[0];
          } else {
            vertices_temp[3 * total_count + 0] = nek_x[idM];
          }

          if (periodic_dir[1] && abs(nek_y[idM] - periodic_bounds[3]) < 1e-8) {           //periodicity in y hardcoded here
            vertices_temp[3 * total_count + 1] = periodic_bounds[2];
          } else {
            vertices_temp[3 * total_count + 1] = nek_y[idM];
          }

          if (periodic_dir[2] && abs(nek_z[idM] - periodic_bounds[5]) < 1e-8) {           //periodicity in z hardcoded here
            vertices_temp[3 * total_count + 2] = periodic_bounds[4];
          } else {
            vertices_temp[3 * total_count + 2] = nek_z[idM];
          }

          counter_to_idM[total_count] = idM;
          total_count ++;


          //sending the second layer of points also 
          const dlong idM_el = idM - e * p_Np ;               // equivalent to k * p_Nq * p_Nq + j * p_Nq + i
          const dlong remainder = idM_el % (p_Nq * p_Nq);            
          const int idz = idM_el/(p_Nq * p_Nq);             //volumic z (k) index within this element 
          const int idy = remainder / p_Nq;                 //volumic y (j) index within this element 
          const int idx = remainder % p_Nq;
          dlong idM_local;
          if (f == 4) idM_local = e * p_Np + idz * p_Nq * p_Nq + idy * p_Nq + idx + 1; 
          if (f == 2) idM_local = e * p_Np + idz * p_Nq * p_Nq + idy * p_Nq + idx - 1; 
          if (f == 1) idM_local = e * p_Np + idz * p_Nq * p_Nq + (idy + 1) * p_Nq + idx; 
          if (f == 3) idM_local = e * p_Np + idz * p_Nq * p_Nq + (idy - 1) * p_Nq + idx; 
          if (f == 0) idM_local = e * p_Np + (idz + 1) * p_Nq * p_Nq + idy * p_Nq + idx; 
          if (f == 5) idM_local = e * p_Np + (idz - 1) * p_Nq * p_Nq + idy * p_Nq + idx; 

          if (periodic_dir[0] && abs(nek_x[idM_local] - periodic_bounds[1]) < 1e-8) {           //periodicity in x hardcoded here
            vertices_temp[3 * total_count + 0] = periodic_bounds[0];
          } else {
            vertices_temp[3 * total_count + 0] = nek_x[idM_local];
          }

          if (periodic_dir[1] && abs(nek_y[idM_local] - periodic_bounds[3]) < 1e-8) {           //periodicity in y hardcoded here
            vertices_temp[3 * total_count + 1] = periodic_bounds[2];
          } else {
            vertices_temp[3 * total_count + 1] = nek_y[idM_local];
          }

          if (periodic_dir[2] && abs(nek_z[idM_local] - periodic_bounds[5]) < 1e-8) {           //periodicity in z hardcoded here
            vertices_temp[3 * total_count + 2] = periodic_bounds[4];
          } else {
            vertices_temp[3 * total_count + 2] = nek_z[idM_local];
          }
          counter_to_idM[total_count] = idM_local;
          total_count ++;
        }
      } else if (bcType == 1) {
        for (int m = 0; m < p_Nfp; ++m) {
          const int n = m + f * p_Nfp;
          const int sk = e * p_Nfp * p_Nfaces + n;
          const dlong idM = ((mesh->vmapM))[sk];

          if (periodic_dir[0] && abs(nek_x[idM] - periodic_bounds[1]) < 1e-8) {           //periodicity in x hardcoded here
            interior_vertices_temp[3 * interior_total_count + 0] = periodic_bounds[0];
          } else {
            interior_vertices_temp[3 * interior_total_count + 0] = nek_x[idM];
          }

          if (periodic_dir[1] && abs(nek_y[idM] - periodic_bounds[3]) < 1e-8) {           //periodicity in y hardcoded here
            interior_vertices_temp[3 * interior_total_count + 1] = periodic_bounds[2];
          } else {
            interior_vertices_temp[3 * interior_total_count + 1] = nek_y[idM];
          }

          if (periodic_dir[2] && abs(nek_z[idM] - periodic_bounds[5]) < 1e-8) {           //periodicity in z hardcoded here
            interior_vertices_temp[3 * interior_total_count + 2] = periodic_bounds[4];
          } else {
            interior_vertices_temp[3 * interior_total_count + 2] = nek_z[idM];
          }
          interior_counter_to_idM[interior_total_count] = idM;
          interior_total_count ++;
        }
      }
    }
  }

  //filtering all the outer nek vertices that are duplicated across this rank (and only this rank)
  int unique_count = 0;
  double diff1, diff2, diff3;
  double tol = 1.e-10;
  for (int i = 0; i < boundary_points_counter; i++)
  {
    const dlong idM = counter_to_idM[i];
    int is_unique = 1;
    for (int j = 0; j < unique_count; j++)
    {
      diff1 = fabs(vertices_temp[3 * i + 0] - vertices_temp[3 * j + 0]);
      diff2 = fabs(vertices_temp[3 * i + 1] - vertices_temp[3 * j + 1]);
      diff3 = fabs(vertices_temp[3 * i + 2] - vertices_temp[3 * j + 2]);
      if ((diff1 < tol) && (diff2 < tol) && (diff3 < tol) && (is_unique == 1)) {
        is_unique = 0;
        (*mapping)[i] = j;
        nrs->coupling_vmap[idM] = j;
      }
    }
    if (is_unique == 1) {
      vertices_temp[3 * unique_count + 0] = vertices_temp[3 * i + 0];
      vertices_temp[3 * unique_count + 1] = vertices_temp[3 * i + 1];
      vertices_temp[3 * unique_count + 2] = vertices_temp[3 * i + 2];
      (*mapping)[i] = unique_count;
      nrs->coupling_vmap[idM] = unique_count;
      unique_count ++;
    }
  }

#ifdef NEKRS_COUPLING_CPL
  cplState->points.assign(vertices_temp, vertices_temp + 3 * unique_count);
  cplState->wall.assign(interior_vertices_temp, interior_vertices_temp + 3 * interior_total_count);
  cplState->data1.assign(3 * unique_count, 0.0);
  cplState->data2.assign(3 * unique_count, 0.0);
  double *host_data1 = cplState->data1.data();
  double *host_data2 = cplState->data2.data();
  int *host_mapping = cplState->mapping.data();
#else
  coupling->Set_vertices(vertices_temp, unique_count);
  coupling->Set_interior_vertices(interior_vertices_temp, interior_total_count);
  double *host_data1 = coupling->Get_data1();
  double *host_data2 = coupling->Get_data2();
  int *host_mapping = coupling->Get_mapping();
#endif

  nrs->o_coupling_data1 = platform->device.malloc(sizeof(double) * unique_count * 3, host_data1);
  nrs->o_coupling_data2 = platform->device.malloc(sizeof(double) * unique_count * 3, host_data2);
  nrs->o_coupling_mapping = platform->device.malloc(sizeof(int) * boundary_points_counter, host_mapping);

  nrs->o_coupling_data1.copyFrom(host_data1);
  nrs->o_coupling_data2.copyFrom(host_data2);
  nrs->o_coupling_mapping.copyFrom(host_mapping);

  nrs->o_coupling_vmap = platform->device.malloc(mesh->Nelements * mesh->Np * sizeof(dlong), nrs->coupling_vmap);
  nrs->o_coupling_vmap.copyFrom(nrs->coupling_vmap);

  nrs->o_coupling_bbox = platform->device.malloc(6 * sizeof(dlong), nrs->coupling_bbox);
  nrs->o_coupling_bbox.copyFrom(nrs->coupling_bbox);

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

#ifdef NEKRS_COUPLING_CPL
  // ---- cpl setup (contract S1-S7; audit N2-N3, N11) ----
  cplState_t &c = *cplState;
  const size_t np = c.points.size() / 3;
  const size_t nw = c.wall.size() / 3;
  // S1: handshake; the grid descriptor and split keys of MURPHY come back
  c.nek = std::make_unique<cpl::Nek>(platform->comm.mpiComm, std::string(config_file), std::string(solver_name));

  // the cover: MURPHY blocks touched by findpts' own element boxes (the boxes find() uses)
  auto *finder = new pointInterpolation_t(nrs);
  std::vector<cpl::CoverEntry> cover;
  {
    std::vector<dfloat> bmin, bmax;
    finder->ptr()->elementBoxes(bmin, bmax);
    const size_t nel = bmin.size() / 3;
    std::vector<double> boxes(6 * nel);
    for (size_t e = 0; e < nel; e++) {
      for (int d = 0; d < 3; d++) {
        boxes[6 * e + 2 * d + 0] = bmin[3 * e + d];
        boxes[6 * e + 2 * d + 1] = bmax[3 * e + d];
      }
    }
    cover = c.nek->cover_from_boxes(boxes.data(), nel);
  }
  // S2-S4: points and wall points -> MURPHY; back come the blocks this rank is the contact for
  const cpl::Blocks &blk = c.nek->setup_begin(c.points.data(), np, c.wall.data(), nw, cover);
  c.recvIndex = blk.recv_index;
  nrsCheck(c.recvIndex.size() != np, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "cpl: the receive plan does not hold every boundary point once");

  // findpts on every point of my contact blocks, rebuilt from the block descriptors. Found = the
  // rule couplingWrite() applies on the preCICE path: not CODE_NOT_FOUND, and a CODE_BORDER hit only
  // if it lies on the mesh boundary itself (dist2 <= 10 * newton_tol).
  const double border_dist2_tol = 10 * 5e-13;
  const auto isFound = [&](pointInterpolation_t *interp, const size_t k) {
    const auto &fp_code = interp->data().code;
    const auto &fp_dist2 = interp->data().dist2;
    if (fp_code[k] == findpts::CODE_NOT_FOUND) return false;
    if (fp_code[k] == findpts::CODE_BORDER && fp_dist2[k] > border_dist2_tol) return false;
    return true;
  };
  const size_t wpb = (size_t) blk.words_per_block;
  const size_t nblk = blk.blocks.size();
  const size_t b3 = (nblk > 0) ? (size_t) blk.blocks[0].bn * blk.blocks[0].bn * blk.blocks[0].bn : 0;
  std::vector<uint64_t> flags(nblk * wpb, 0);
  long n_found = 0;
  {
    std::vector<dfloat> xp(nblk * b3), yp(nblk * b3), zp(nblk * b3);
    for (size_t b = 0; b < nblk; b++) {
      for (size_t pos = 0; pos < b3; pos++) {
        double x[3];
        cpl::BlockPoint(blk.blocks[b], pos, x);
        xp[b * b3 + pos] = x[0];
        yp[b * b3 + pos] = x[1];
        zp[b * b3 + pos] = x[2];
      }
    }
    finder->setPoints((int) (nblk * b3), xp.data(), yp.data(), zp.data());
    finder->find(pointInterpolation_t::VerbosityLevel::None);
    for (size_t b = 0; b < nblk; b++) {
      for (size_t pos = 0; pos < b3; pos++) {
        if (isFound(finder, b * b3 + pos)) {
          cpl::SetBit(&flags[b * wpb], pos);
          n_found++;
        }
      }
    }
  }
  delete finder;

  // S5-S7: found bitmasks -> MURPHY; back come the needed bitmasks and MURPHY's state at t0 (U^0).
  // A restart does not know MURPHY's window number: window0 = -1 takes MURPHY's, the time is checked.
  c.Un.assign(6 * np, 0.0);
  c.Unp1.assign(6 * np, 0.0);
  const cpl::Needs &needs = c.nek->setup_end(flags, cpl::Buf(c.Un), c.t0, c.restart ? -1 : 0);
  c.nSend = needs.n_send;
  c.send.assign(3 * c.nSend, 0.0);

  // the interpolator of the run: the needed points only, in send order (bitmask order per block)
  c.xs.resize(c.nSend);
  c.ys.resize(c.nSend);
  c.zs.resize(c.nSend);
  {
    std::vector<uint32_t> pos;
    size_t s = 0;
    for (size_t b = 0; b < nblk; b++) {
      pos.clear();
      cpl::BitPositions(&needs.bits[b * wpb], wpb, pos);
      nrsCheck(needs.offsets[b] != s, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "cpl: send offsets do not follow the needed bitmasks");
      for (const uint32_t q : pos) {
        double x[3];
        cpl::BlockPoint(blk.blocks[b], q, x);
        c.xs[s] = x[0];
        c.ys[s] = x[1];
        c.zs[s] = x[2];
        s++;
      }
    }
    nrsCheck(s != c.nSend, MPI_COMM_SELF, EXIT_FAILURE, "%s\n", "cpl: wrong number of needed points");
  }
  nrs->interpolator = new pointInterpolation_t(nrs);
  nrs->interpolator->setPoints((int) c.nSend, c.xs.data(), c.ys.data(), c.zs.data());
  nrs->interpolator->find(pointInterpolation_t::VerbosityLevel::None);
  long n_lost = 0;
  for (size_t s = 0; s < c.nSend; s++) n_lost += !isFound(nrs->interpolator, s);
  nrs->o_fields1D = platform->device.malloc(3 * std::max(c.nSend, (size_t) 1) * sizeof(dfloat));

  {
    long loc[6] = {(long) np, (long) nw, (long) nblk, n_found, (long) c.nSend, n_lost}, glob[6];
    MPI_Allreduce(loc, glob, 6, MPI_LONG, MPI_SUM, platform->comm.mpiComm);
    if (platform->comm.mpiRank == 0) {
      printf("CPL nek adapter [%s]: boundary points = %ld, wall points = %ld, contact blocks = %ld (%ld candidate points), "
             "found = %ld, needed = %ld, needed but not found again = %ld, t0 = %.12g%s\n",
             std::string(solver_name).c_str(), glob[0], glob[1], glob[2], glob[2] * (long) (c.nek->grid().bn) * c.nek->grid().bn * c.nek->grid().bn,
             glob[3], glob[4], glob[5], c.t0, c.restart ? " (restart: window number taken from MURPHY)" : "");
      fflush(stdout);
    }
    nrsCheck(glob[5] > 0, platform->comm.mpiComm, EXIT_FAILURE, "%s\n", "cpl: a needed point was not found again by findpts");
  }
#else
  coupling->Setup(mesh_name, interior_mesh_name, direct_mesh_name, data_name, nrs->coupling_bbox, data2_name, direct_data_name, direct_data_name_cum, staggered, M_VPM);
  
  //setting up the interpolator

  const int np = coupling->direct_mesh_size();
  const auto offset = np;
  nrs->interpolator = new pointInterpolation_t(nrs);
  int n_VPM_mesh;
  if (staggered) n_VPM_mesh = 3;
  else n_VPM_mesh = 1;
  nrs->o_fields1D = platform->device.malloc(n_VPM_mesh * 3 * offset * sizeof(dfloat));
  std::vector<dfloat> xp, yp, zp;
  
  const std::vector<dfloat> *vertices = coupling->direct_vertices();
  const double h_VPM =  1. /((double) M_VPM);
  if (staggered) {
    // for u
    for (int i = 0; i < np; i++) {
      xp.push_back((*vertices)[3 * i + 0]);
      yp.push_back((*vertices)[3 * i + 1] + 0.5 * h_VPM);
      zp.push_back((*vertices)[3 * i + 2] + 0.5 * h_VPM);
    }
    // for v
    for (int i = 0; i < np; i++) {
      xp.push_back((*vertices)[3 * i + 0] + 0.5 * h_VPM);
      yp.push_back((*vertices)[3 * i + 1]);
      zp.push_back((*vertices)[3 * i + 2] + 0.5 * h_VPM);
    }
    // for w
    for (int i = 0; i < np; i++) {
      xp.push_back((*vertices)[3 * i + 0] + 0.5 * h_VPM);
      yp.push_back((*vertices)[3 * i + 1] + 0.5 * h_VPM);
      zp.push_back((*vertices)[3 * i + 2]);
    }
    
  } else {
    for (int i = 0; i < np; i++) {
      xp.push_back((*vertices)[3 * i + 0]);
      yp.push_back((*vertices)[3 * i + 1]);
      zp.push_back((*vertices)[3 * i + 2]);
    }
  }

  nrs->interpolator->setPoints(n_VPM_mesh * np, xp.data(), yp.data(), zp.data());
  nrs->interpolator->find();
  // the init loop just below writes n_VPM_mesh * fieldOffset entries; allocating only
  // fieldOffset overran the heap by 3x on the staggered path
  nrs->coupling_cum = (dfloat *)calloc(n_VPM_mesh * nrs->fieldOffset, sizeof(dfloat));
  nrs->o_coupling_cum = platform->device.malloc(nrs->fieldOffset * sizeof(dfloat), nrs->coupling_cum);
  for (int i = 0; i < n_VPM_mesh * nrs->fieldOffset; i++) {
    nrs->coupling_cum[i] = 1.0;
  }
  nrs->o_coupling_cum.copyFrom(nrs->coupling_cum);
  nrs->o_fields1D_cum = platform->device.malloc(n_VPM_mesh * offset * sizeof(dfloat));  
#endif // NEKRS_COUPLING_CPL
}

void couplingFinalize() {
#ifdef NEKRS_COUPLING_CPL
  cplState->nek->finalize();
  delete cplState;
  cplState = nullptr;
#else
  delete nrs->coupling;
#endif
  free(nrs->coupling_vmap);
  nrs->o_coupling_data1.free();
  nrs->o_coupling_data2.free();
  nrs->o_coupling_mapping.free();
  nrs->o_coupling_vmap.free();
  nrs->o_coupling_bbox.free();
  delete nrs->interpolator;
  nrs->o_fields1D.free();
  free(nrs->coupling_flux);
  free(nrs->coupling_area);
  free(nrs->coupling_tmp1);
  free(nrs->coupling_tmp2);
  nrs->o_coupling_flux.free();
  nrs->o_coupling_area.free();
  nrs->o_coupling_tmp1.free();
  nrs->o_coupling_tmp2.free();
#ifndef NEKRS_COUPLING_CPL // the cum field and its samples do not exist with the cpl backend
  nrs->o_coupling_cum.free();
  free(nrs->coupling_cum);
  nrs->o_fields1D_cum.free();
#endif
  

}
void copyFromNek(double time, int tstep) { nek::ocopyToNek(time, tstep); }

void udfExecuteStep(double time, int tstep, int isOutputStep)
{
  platform->timer.tic("udfExecuteStep", 1);
  if (isOutputStep) {
    nek::ifoutfld(1);
    nrs->isOutputStep = 1;
  }

  if (udf.executeStep)
    udf.executeStep(nrs, time, tstep);

  nek::ifoutfld(0);
  nrs->isOutputStep = 0;
  platform->timer.toc("udfExecuteStep");
}

void nekUserchk(void) { nek::userchk(); }

double dt(int tstep)
{
  if (platform->options.compareArgs("VARIABLE DT", "TRUE")) {
    if (tstep == 1) {
      double initialDt = 0.0;
      platform->options.getArgs("DT", initialDt);
      if (initialDt > 0.0) {
        nrs->dt[0] = initialDt;
        return nrs->dt[0];
      }
    }
    const double dtOld = nrs->dt[0];
    timeStepper::adjustDt(nrs, tstep);

    double maxDt = 0;
    platform->options.getArgs("MAX DT", maxDt);
    if (maxDt > 0)
      nrs->dt[0] = std::min(nrs->dt[0], maxDt);
  }

  nrsCheck(nrs->dt[0] < 1e-10 || std::isnan(nrs->dt[0]) || std::isinf(nrs->dt[0]),
           platform->comm.mpiComm,
           EXIT_FAILURE,
           "Invalid time step size %.2e\n",
           nrs->dt[0]);

  // during a neknek simulation, sync dt across all ranks
  if (nrs->neknek) {
    MPI_Allreduce(MPI_IN_PLACE, &nrs->dt[0], 1, MPI_DFLOAT, MPI_MIN, platform->comm.mpiCommParent);
  }

  return nrs->dt[0];
}

double writeInterval(void)
{
  double val = -1;
  platform->options.getArgs("SOLUTION OUTPUT INTERVAL", val);
  return val;
}

int writeControlRunTime(void)
{
  return platform->options.compareArgs("SOLUTION OUTPUT CONTROL", "SIMULATIONTIME");
}

int outputStep(double time, int tStep)
{
  int outputStep = 0;
  if (writeControlRunTime()) {
    double val;
    platform->options.getArgs("START TIME", val);
    if (lastOutputTime == 0 && val > 0)
      lastOutputTime = val;
    outputStep = ((time - lastOutputTime) + 1e-10) > nekrs::writeInterval();
  }
  else {
    if (writeInterval() > 0)
      outputStep = (tStep % (int)writeInterval() == 0);
  }

  if (enforceOutputStep) {
    enforceOutputStep = 0;
    return 1;
  }
  return outputStep;
}

void outputStep(int val) { nrs->isOutputStep = val; }

// nek5000 names its dumps <prefix><case><fid>.f<NNNNN>. NNNNN is NOT the time step: it is
// a counter (nfld) held in a SAVEd local array of mfo_open_files (nek5000/core/prepost.f)
// that is bumped once per dump and zero-initialised in every new process. Nothing on disk
// is ever consulted, so a restarted run numbers from 1 again and overwrites the files of
// the run it is continuing.
//
// That counter is a non-external symbol inside the nek5000 library, so it cannot be set
// from here and nothing passed down influences the name. Instead, when a shift is active
// we never let nek write under the real name at all: the dump goes out under a temporary
// prefix and is then moved into the continued sequence, so the previous run's files are
// never opened for writing. Shifting happens only when [CASEDATA] restart = 1; each of the
// two sequences gets its own shift (see resolveCheckpointOffset below).
//
// Both sequences are shifted: the classic one (empty suffix -> <case>0.f*) and the restart
// checkpoints ("restart" suffix -> restart<case>0.f*). nek keys its counters by prefix and
// i_find_prefix() matches them by substring, so the two temporaries must never be a
// substring of one another -- keeping them the same length guarantees that. The optional
// diagnostics sequence (diaSuffix, see diagnosticsDump) is shifted the same way, under a
// third temporary of that same length.
static constexpr const char *chkSuffix = "restart";
static constexpr const char *tmpPrefixFld = "tmpfld"; // classic sequence   (empty suffix)
static constexpr const char *tmpPrefixChk = "tmpchk"; // checkpoint sequence (chkSuffix)
static constexpr const char *tmpPrefixDia = "tmpdia"; // diagnostics sequence (diaSuffix)

static std::string fldName(const std::string &base, int fid, int n)
{
  char buf[32];
  snprintf(buf, sizeof(buf), "%d.f%05d", fid, n);
  return base + buf;
}

// Move the dump nek just wrote under tmpPrefix into slot (count + writeStepOffset) of the
// real sequence, and rewrite that sequence's .nek5000 index over the shifted names.
static void shiftLastDump(const std::string &realPrefix,
                          const std::string &tmpPrefix,
                          int count,
                          int writeStepOffset)
{
  std::string casename;
  platform->options.getArgs("CASENAME", casename);

  const std::string realBase = realPrefix + casename;
  const std::string tmpBase = tmpPrefix + casename;
  const int shifted = count + writeStepOffset;

  // one file per nek output group (nfileo); with a single output file this runs once
  int nMoved = 0;
  for (int fid = 0;; ++fid) {
    const auto src = fldName(tmpBase, fid, count);
    if (!fs::exists(src))
      break;

    const auto dst = fldName(realBase, fid, shifted);
    std::error_code ec;
    fs::rename(src, dst, ec);
    if (ec) {
      std::cout << "WARNING: could not move " << src << " -> " << dst << " (" << ec.message()
                << "); dump left under its temporary name\n";
      return;
    }
    ++nMoved;
  }

  if (nMoved == 0) {
    std::cout << "WARNING: expected dump " << fldName(tmpBase, 0, count)
              << " not found; numbering NOT shifted\n";
    return;
  }

  // nek wrote the index as <tmpBase>.nek5000, pointing at the tmp names and carrying its
  // own un-shifted count. Rewrite it as <realBase>.nek5000 over the continued sequence.
  std::ifstream in(tmpBase + ".nek5000");
  if (!in)
    return;

  std::vector<std::string> lines;
  for (std::string line; std::getline(in, line);) {
    const auto at = line.find(tmpBase);
    if (at != std::string::npos)
      line.replace(at, tmpBase.size(), realBase); // filetemplate: drop the tmp prefix
    if (line.find("numtimesteps") != std::string::npos)
      line = " numtimesteps: " + std::to_string(shifted);
    lines.push_back(line);
  }
  in.close();

  std::ofstream out(realBase + ".nek5000", std::ios::trunc);
  for (const auto &line : lines)
    out << line << "\n";
  out.close();

  std::error_code ec;
  fs::remove(tmpBase + ".nek5000", ec);
}

// The two sequences advance at unrelated rates -- the classic one on writeInterval, the
// checkpoints once per coupling window -- so a single offset cannot serve both. The classic
// shift is [CASEDATA] writeStepOffset. The checkpoint shift is not a parameter at all: it is
// the number in [GENERAL] startFrom, which by construction is the last valid checkpoint of
// the run being continued. Resolved once and cached, so the warning is printed at most once.
static int resolveCheckpointOffset()
{
  static int cached = -1;
  if (cached >= 0)
    return cached;

  std::string startFrom;
  platform->options.getArgs("RESTART FILE NAME", startFrom);

  // startFrom looks like "restart<case>0.f00021" -- take the trailing .f<NNNNN>
  const auto at = startFrom.rfind(".f");
  int n = 0;
  if (at != std::string::npos && sscanf(startFrom.c_str() + at + 2, "%d", &n) == 1 && n > 0) {
    cached = n;
  }
  else {
    cached = 0;
    if (platform->comm.mpiRank == 0)
      std::cout << "WARNING: restart = 1 but no checkpoint number could be read from [GENERAL] "
                   "startFrom (\""
                << startFrom
                << "\"); restart checkpoints will renumber from 1 and overwrite the previous run\n";
  }
  return cached;
}

// Table mapping every restart checkpoint on disk to the classic dump number and time it
// corresponds to, so a later run can read off the writeStepOffset / startTime to continue
// from any checkpoint -- not just the last one. Rewritten in full at every checkpoint;
// rows at or beyond the checkpoint being written describe a future this run has just
// superseded and are dropped, so the table always matches what is actually on disk.
static void writeRestartIndex(int checkpoint, int lastDump, double t, double dt, int tStep)
{
  std::string casename;
  platform->options.getArgs("CASENAME", casename);

  // Coupling_dir/restart, so nek's and MURPHY's restart indices sit side by side next to
  // HOW_TO_RESTART.txt; fall back to the run directory if preciceConfig was never read.
  const fs::path dir = (couplingDir.empty() ? fs::path(".") : fs::path(couplingDir)) / "restart";
  std::error_code dirEc;
  fs::create_directories(dir, dirEc);
  const auto path = (dir / "nek.restartinfo").string();

  struct Row {
    int chk;
    int dump;
    double time;
    double dt;
    int step;
  };
  std::vector<Row> rows;

  std::ifstream in(path);
  if (in) {
    for (std::string line; std::getline(in, line);) {
      if (line.empty() || line[0] == '#')
        continue;

      Row r{};
      // a table written before the dt column existed still parses, with dt left at 0
      const bool ok =
          sscanf(line.c_str(), "%d %d %lg %lg %d", &r.chk, &r.dump, &r.time, &r.dt, &r.step) == 5 ||
          sscanf(line.c_str(), "%d %d %lg %d", &r.chk, &r.dump, &r.time, &r.step) == 4;
      if (ok && r.chk < checkpoint)
        rows.push_back(r);
    }
    in.close();
  }
  rows.push_back({checkpoint, lastDump, t, dt, tStep});

  std::ofstream out(path, std::ios::trunc);
  if (!out) {
    std::cout << "WARNING: could not write " << path << "\n";
    return;
  }

  char buf[256];
  out << "# nekRS restart index -- case '" << casename << "'\n"
      << "# Rewritten at every restart checkpoint. One row per " << chkSuffix << casename
      << "0.f<checkpoint> on disk.\n"
      << "#\n"
      << "# To continue from a given checkpoint, put in the .par:\n"
      << "#   [GENERAL]  startFrom = " << chkSuffix << casename << "0.f<checkpoint>\n"
      << "#   [CASEDATA] restart = 1 ; startTime = <time> ; writeStepOffset = <lastDump>\n"
      << "# dt is the step size nekRS was running with at that checkpoint.\n"
      << "#\n";
  snprintf(buf, sizeof(buf), "# %10s %11s %24s %24s %10s", "checkpoint", "lastDump", "time", "dt",
           "tStep");
  out << buf << "\n";

  for (const auto &r : rows) {
    char chkStr[16];
    snprintf(chkStr, sizeof(chkStr), "%05d", r.chk);
    snprintf(buf, sizeof(buf), "  %10s %11d %24.15e %24.15e %10d", chkStr, r.dump, r.time, r.dt,
             r.step);
    out << buf << "\n";
  }
}

void outfld(double time, int step, std::string suffix, int writeStepOffset, bool restart)
{
  std::string oldValue;
  platform->options.getArgs("CHECKPOINT OUTPUT MESH", oldValue);

  const bool isChk = (suffix == chkSuffix);
  const std::string tmpPrefix = isChk ? tmpPrefixChk : tmpPrefixFld;

  // Write the mesh into the first file of EACH sequence, not just the first file of the
  // process. nek5000 has its own "first file carries the mesh" rule, but it is keyed on a
  // prefx3 that mfo_open_files never resets: chcopy(prefx3,prefix,min(len(prefix),3)) copies
  // nothing when the prefix is empty, so once a "restart" dump has set prefx3 to "res" the
  // blank-prefix test `prefx3.eq.'   '.and.nfld.eq.1` can no longer fire. With two sequences
  // running, whichever one dumps second is then left without coordinates and reads as
  // garbage geometry in ParaView.
  bool &firstOfSequence = isChk ? firstChkDump : firstFldDump;
  if (firstOfSequence)
    platform->options.setArgs("CHECKPOINT OUTPUT MESH", "TRUE");

  if (platform->options.compareArgs("MOVING MESH", "TRUE"))
    platform->options.setArgs("CHECKPOINT OUTPUT MESH", "TRUE");

  if (restart && writeStepOffset <= 0 && firstOutfld && platform->comm.mpiRank == 0)
    std::cout << "WARNING: restart = 1 but writeStepOffset = " << writeStepOffset
              << "; classic dumps will renumber from 1 and overwrite the previous run\n";

  // each sequence carries its own shift; 0 means "write where nek would have written"
  const int fldOff = restart ? writeStepOffset : 0;
  const int chkOff = restart ? resolveCheckpointOffset() : 0;
  const int off = isChk ? chkOff : fldOff;
  const bool shift = (off > 0);

  writeFld(nrs, time, step, shift ? tmpPrefix : suffix);

  // mirror nek's per-prefix counter, whether or not we are shifting: the restart index
  // needs the classic dump number in a first run too.
  int &count = isChk ? nekChkCount : nekDumpCount;
  ++count;

  if (shift || isChk) {
    // nek's I/O ranks (pid0 of each output group) must have closed their files first
    MPI_Barrier(platform->comm.mpiComm);
    if (platform->comm.mpiRank == 0) {
      if (shift)
        shiftLastDump(suffix, tmpPrefix, count, off);
      if (isChk)
        writeRestartIndex(nekChkCount + chkOff, nekDumpCount + fldOff, time, nrs->dt[0], step);
    }
  }

  lastOutputTime = time;
  firstOutfld = 0;
  firstOfSequence = false;

  platform->options.setArgs("CHECKPOINT OUTPUT MESH", oldValue);
}

void outfld(double time, int step, int writeStepOffset, bool restart) { outfld(time, step, "", writeStepOffset, restart); }

double endTime(void)
{
  double endTime = -1;
  platform->options.getArgs("END TIME", endTime);
  return endTime;
}

int numSteps(void)
{
  int numSteps = -1;
  platform->options.getArgs("NUMBER TIMESTEPS", numSteps);
  return numSteps;
}

void lastStep(int val) { nrs->lastStep = val; }

int lastStep(double time, int tstep, double elapsedTime)
{
  if (!platform->options.getArgs("STOP AT ELAPSED TIME").empty()) {
    double maxElaspedTime;
    platform->options.getArgs("STOP AT ELAPSED TIME", maxElaspedTime);
    if (elapsedTime > 60.0 * maxElaspedTime)
      nrs->lastStep = 1;
  }
  else if (endTime() >= 0) {
    const double eps = 1e-12;
    nrs->lastStep = fabs((time + nrs->dt[0]) - endTime()) < eps || (time + nrs->dt[0]) > endTime();
  }
  else {
    nrs->lastStep = (tstep == numSteps());
  }

  if (enforceLastStep)
    return 1;
  return nrs->lastStep;
}

void *nekPtr(const char *id) { return nek::ptr(id); }

void *nrsPtr(void) { return nrs; }

int finalize(void) { return nrsFinalize(nrs); }

int runTimeStatFreq()
{
  int freq = 500;
  platform->options.getArgs("RUNTIME STATISTICS FREQUENCY", freq);
  return freq;
}

int printInfoFreq()
{
  int freq = 1;
  platform->options.getArgs("PRINT INFO FREQUENCY", freq);
  return freq;
}

int updateFileCheckFreq()
{
  int freq = 20;
  platform->options.getArgs("UPDATE FILE CHECK FREQUENCY", freq);
  return freq;
}

void printRuntimeStatistics(int step) { platform->timer.printRunStat(step); }

void processUpdFile()
{
  char *rbuf = nullptr;
  long long int fsize = 0;
  const std::string updFile = "nekrs.upd";

  if (rank == 0) {
    if (fs::exists(updFile)) {
      FILE *f = fopen(updFile.c_str(), "r");
      fseek(f, 0, SEEK_END);
      fsize = ftell(f);
      fseek(f, 0, SEEK_SET);
      rbuf = new char[fsize];
      fread(rbuf, 1, fsize, f);
      fclose(f);
      remove(updFile.c_str());
    }
  }

  MPI_Bcast(&fsize, 1, MPI_LONG_LONG_INT, 0, comm);

  if (fsize) {
    exit(1);
    if (rank == 0)
      std::cout << "processing " << updFile << " ...\n";

    if (rank != 0)
      rbuf = new char[fsize];
    MPI_Bcast(rbuf, fsize, MPI_CHAR, 0, comm);
    std::stringstream is;
    is.write(rbuf, fsize);
    inipp::Ini ini;
    ini.parse(is, false);

    std::string end;
    ini.extract("", "end", end);
    if (end == "true") {
      enforceLastStep = 1;
      platform->options.setArgs("END TIME", "-1");
    }

    std::string checkpoint;
    ini.extract("", "checkpoint", checkpoint);
    if (checkpoint == "true")
      enforceOutputStep = 1;

    std::string endTime;
    ini.extract("general", "endtime", endTime);
    if (!endTime.empty()) {
      if (rank == 0)
        std::cout << "  set endTime = " << endTime << "\n";
      platform->options.setArgs("END TIME", endTime);
    }

    std::string numSteps;
    ini.extract("general", "numsteps", numSteps);
    if (!numSteps.empty()) {
      if (rank == 0)
        std::cout << "  set numSteps = " << numSteps << "\n";
      platform->options.setArgs("NUMBER TIMESTEPS", numSteps);
    }

    std::string writeInterval;
    ini.extract("general", "writeinterval", writeInterval);
    if (!writeInterval.empty()) {
      if (rank == 0)
        std::cout << "  set writeInterval = " << writeInterval << "\n";
      platform->options.setArgs("SOLUTION OUTPUT INTERVAL", writeInterval);
    }

    delete[] rbuf;
  }
}

void printInfo(double time, int tstep, bool printStepInfo, bool printVerboseInfo)
{
  timeStepper::printInfo(nrs, time, tstep, printStepInfo, printVerboseInfo);
}

void verboseInfo(bool enabled)
{
  platform->options.setArgs("VERBOSE SOLVER INFO", "FALSE");
  if (enabled)
    platform->options.setArgs("VERBOSE SOLVER INFO", "TRUE");
}

void updateTimer(const std::string &key, double time) { platform->timer.set(key, time); }

void resetTimer(const std::string &key) { platform->timer.reset(key); }

int exitValue() { return platform->exitValue; }

void initStep(double time, double dt, int tstep) { timeStepper::initStep(nrs, time, dt, tstep); }

bool runStep(std::function<bool(int)> convergenceCheck, int corrector)
{
  return timeStepper::runStep(nrs, convergenceCheck, corrector);
}

bool runStep(int corrector)
{

  auto _nrs = &nrs;
  auto _udf = &udf;

  std::function<bool(int)> convergenceCheck = [](int corrector) -> bool {
    if (udf.timeStepConverged)
      return udf.timeStepConverged(nrs, corrector);
    else
      return true;
  };

  return timeStepper::runStep(nrs, convergenceCheck, corrector);
}

double finishStep()
{
  timeStepper::finishStep(nrs);
  return nrs->timePrevious + nrs->dt[0];
}

bool stepConverged() { return nrs->timeStepConverged; }

#ifdef NEKRS_COUPLING_CPL
// cpl backend, W3: open the next window if none is open. Blocks (sleeping) until MURPHY has closed
// it; the library checks nek's time against MURPHY's t_n, then nek's clock is reset to t_n so the
// two codes never drift (contract G4). U^{n+1} lands in Unp1, receive order.
void couplingCplBeginWindow(double &time) {
  cplState_t &c = *cplState;
  if (c.inWindow || c.done) return;
  c.w = c.nek->begin_window(cpl::Buf(c.Unp1), time);
  time = c.w.t;
  c.elapsed = 0.0;
  c.inWindow = true;
}

// start time and restart flag of this run, to be given before couplingSetup()
void couplingCplStart(double time, bool restart) {
  cplStartTime = time;
  cplRestart = restart;
}

void readCouplingCplParameters(std::string *config_file, std::string *instance) {
  // both quoted in the .par: inipp lowercases unquoted values
  platform->par->extract("casedata", "cplConfig", *config_file);
  platform->par->extract("casedata", "cplInstance", *instance);
  nrsCheck(config_file->empty() || instance->empty(), platform->comm.mpiComm, EXIT_FAILURE, "%s\n",
           "the cpl coupling backend needs [CASEDATA] cplConfig = \"<path to coupling.cfg>\" and cplInstance = \"<name in nek_instances>\"");
  // the restart index lives next to coupling.cfg, as it lives next to precice-config.xml on the preCICE path
  couplingDir = fs::path(*config_file).parent_path().string();
}
#endif

void couplingRead (double dt) {
#ifdef NEKRS_COUPLING_CPL
  // The substep t -> t + dt takes MURPHY's data at its end: tau = (elapsed + dt) / dt_w, linear blend
  // of U^n (previous window's end, or MURPHY's t0 state in the first window) and U^{n+1}; the closing
  // substep takes U^{n+1} itself (audit N6). Host loop, then one copy to the device.
  cplState_t &c = *cplState;
  const double left = c.w.dt - c.elapsed;
  const bool closes = std::fabs(dt - left) < 1.e-10;
  const double tau = (c.elapsed + dt) / c.w.dt;
  const size_t np = c.recvIndex.size();
  for (size_t j = 0; j < np; j++) {
    const size_t i = c.recvIndex[j];
    for (int d = 0; d < 3; d++) {
      const double u0 = c.Un[6 * j + d], u1 = c.Unp1[6 * j + d];
      const double w0 = c.Un[6 * j + 3 + d], w1 = c.Unp1[6 * j + 3 + d];
      c.data1[3 * i + d] = closes ? u1 : u0 + tau * (u1 - u0);
      c.data2[3 * i + d] = closes ? w1 : w0 + tau * (w1 - w0);
    }
  }
  nrs->o_coupling_data1.copyFrom(c.data1.data());
  nrs->o_coupling_data2.copyFrom(c.data2.data());
#else
  nrs->coupling->Read(dt);
  nrs->o_coupling_data1.copyFrom(nrs->coupling->Get_data1());
  nrs->o_coupling_data2.copyFrom(nrs->coupling->Get_data2());
#endif
}

// Opt-in debug dump (both backends), for comparing two runs: with the environment variable
// COUPLING_DEBUG_DUMP_DIR set, writes <dir>/nek_recv.<window>.<substep>.<rank>.bin, raw doubles
// (x, y, z, u[3], omega[3]) per boundary point: the MURPHY data the step about to run will use.
// Windows above COUPLING_DEBUG_DUMP_WINDOWS (default 3) are skipped.
void couplingDebugDump(int window, int substep) {
  const char *dir = std::getenv("COUPLING_DEBUG_DUMP_DIR");
  if (dir == nullptr || dir[0] == '\0') return;
  const char *nmax = std::getenv("COUPLING_DEBUG_DUMP_WINDOWS");
  if (window > ((nmax != nullptr) ? std::atoi(nmax) : 3)) return;
  mesh_t *mesh = nrs->meshV;
  const size_t n = nrs->o_coupling_data1.size() / (3 * sizeof(double));
  std::vector<double> d1(3 * n), d2(3 * n);
  if (n > 0) {
    nrs->o_coupling_data1.copyTo(d1.data());
    nrs->o_coupling_data2.copyTo(d2.data());
  }
  const std::string fname = std::string(dir) + "/nek_recv." + std::to_string(window) + "." + std::to_string(substep) + "." + std::to_string(rank) + ".bin";
  FILE *out = fopen(fname.c_str(), "wb");
  if (out == nullptr) return;
  std::vector<char> seen(n, 0);
  for (dlong id = 0; id < mesh->Nelements * mesh->Np; id++) {
    const dlong j = nrs->coupling_vmap[id];
    if (j < 0 || seen[j]) continue;
    seen[j] = 1;
    const double rec[9] = {mesh->x[id], mesh->y[id], mesh->z[id], d1[3 * j], d1[3 * j + 1], d1[3 * j + 2], d2[3 * j], d2[3 * j + 1], d2[3 * j + 2]};
    fwrite(rec, sizeof(double), 9, out);
  }
  fclose(out);
}

// Corrected mixed-BC closure, called after every converged step. During the step the mixed-BC
// kernel builds the boundary velocity from the EXTRAPOLATED velocity Ue (EXT2 of the previous
// steps). That closure is unstable above a face CFL of about 0.3 where the vorticity is matched at
// the boundary node (outflow), and of about 0.4 at the second GLL node (inflow, when vortices
// enter). Re-applying the BC with the SOLVED velocity in both slots replaces those boundary values
// by the ones consistent with the new interior field; they are what the next step's extrapolation
// and the output see. Stable up to the interior BDF2/EXT2 limit (BC_stability phases 2b-7:
// coupled slab to face CFL 0.51, standalone curved faces to 0.68). In the classic-Dirichlet
// pre-simulation steps it rewrites the same VPM values. Cost: one extra applyDirichletVelocity.
void couplingCorrection(double timeNew)
{
  ::applyDirichletVelocity(nrs, timeNew, nrs->o_U, nrs->o_U, nrs->o_P);
}

#ifdef NEKRS_COUPLING_CPL
// cpl backend, W5 (audit N8): nek's velocity at the needed MURPHY points (all found, by
// construction), straight into the send buffer, then end_window. No cum field, no zero fill.
void couplingWrite() {
  cplState_t &c = *cplState;
  const dlong n = (dlong) c.nSend;
  nrs->interpolator->eval(3, nrs->fieldOffset, nrs->o_U, n, nrs->o_fields1D);
  if (n > 0) {
    std::vector<dfloat> U_eval(3 * (size_t) n);
    nrs->o_fields1D.copyTo(U_eval.data(), 3 * (size_t) n * sizeof(dfloat));
    for (dlong s = 0; s < n; s++) {
      c.send[3 * s + 0] = U_eval[s + 0 * n];
      c.send[3 * s + 1] = U_eval[s + 1 * n];
      c.send[3 * s + 2] = U_eval[s + 2 * n];
    }
  }
  if (platform->comm.mpiRank == 0) {
    printf("Interpolating nek velocity onto the needed murphy points, closing cpl window %d%s\n", c.w.index, c.w.last ? " (last)" : "");
  }
  c.nek->end_window(cpl::CBuf(c.send));
  c.Un.swap(c.Unp1); // U^n of the next window
  c.elapsed = 0.0;
  c.inWindow = false;
  c.done = c.w.last;
}

// nothing goes to the library per substep (audit N9): nek only tracks the time done in the window
void couplingAdvance(double dt) {
  if (cplState->inWindow) cplState->elapsed += dt;
}

// what is left of the open window, the role of preCICE's getMaxTimeStepSize() (audit N5)
double couplingMaxTimeStep() { return cplState->w.dt - cplState->elapsed; }

bool isCouplingOngoing() { return !cplState->done; }
#else
void couplingWrite() {
  const auto Nfields = 3;
  const int np = nrs->coupling->direct_mesh_size();
  const auto offset = np;

  int n_VPM_mesh;
  if (nrs->coupling->staggered()) n_VPM_mesh = 3;
  else n_VPM_mesh = 1;
  nrs->interpolator->eval(Nfields,   // evaluation of the field o_U at the previously defined points, stored in o_fields1D
    nrs->fieldOffset, 
    nrs->o_U, 
    n_VPM_mesh * np, 
    nrs->o_fields1D);

  nrs->interpolator->eval(1,   // evaluation of the field o_U at the previously defined points, stored in o_fields1D
    nrs->fieldOffset, 
    nrs->o_coupling_cum, 
    n_VPM_mesh * np, 
    nrs->o_fields1D_cum );

  std::vector<dfloat> U_eval(n_VPM_mesh * np * Nfields);
  nrs->o_fields1D.copyTo(U_eval.data());
  std::vector<dfloat> cum_eval(n_VPM_mesh * np);
  nrs->o_fields1D_cum.copyTo(cum_eval.data());
  std::vector<double> * direct_data = nrs->coupling->direct_data();
  std::vector<double> * direct_data_cum = nrs->coupling->direct_data_cum();
  // The direct mesh hands us every MURPHY vertex inside nekRS's *axis-aligned* bounding
  // box, but the mesh is a curved O-mesh, so many of those points lie outside it. findpts
  // marks them CODE_NOT_FOUND and interpolator->eval leaves their entry in U_eval/cum_eval
  // UNDEFINED. Copying that on shipped uninitialised memory to MURPHY every step. Send an
  // explicit zero instead, cum included, so MURPHY's "no NW data here" test is meaningful.
  // Same guard nekRS uses throughout src/plugins/lpm.cpp.
  //
  // CODE_NOT_FOUND alone is not enough: a point OUTSIDE the mesh that still falls inside some
  // element's (oriented, tolerance-inflated) bounding box comes back as CODE_BORDER, with r
  // clamped onto that element's face and dist2 > 0. eval then returns the face value, i.e.
  // cum = 1 and the boundary velocity. On big, strongly curved farfield elements the box pokes
  // far outside the arc: with horrible_mesh_P7 (airfoil_production) MURPHY got cum = 1 up to
  // ~7 cells upstream of the leading-edge farfield. A border hit is only a real sample if it
  // lies on the boundary itself (dist2 ~ 0, e.g. the periodic z faces). The threshold is the
  // one pointInterpolation_t::find uses for "point on boundary or outside the mesh"
  // (10 * newton_tol, newton_tol = 5e-13 by default).
  const auto &fp_code = nrs->interpolator->data().code;
  const auto &fp_dist2 = nrs->interpolator->data().dist2;
  const double border_dist2_tol = 10 * 5e-13;
  long n_border_out = 0;
  const auto isFound = [&](const int k) {
    if (fp_code[k] == findpts::CODE_NOT_FOUND) return false;
    if (fp_code[k] == findpts::CODE_BORDER && fp_dist2[k] > border_dist2_tol) {
      n_border_out++;
      return false;
    }
    return true;
  };
  long n_unfound = 0;
  if (nrs->coupling->staggered()) {
    for (int i = 0; i < np; i++) {
      const bool f0 = isFound(0 * np + i);
      const bool f1 = isFound(1 * np + i);
      const bool f2 = isFound(2 * np + i);
      n_unfound += (!f0) + (!f1) + (!f2);
      (*direct_data)[3 * i + 0] = f0 ? U_eval[i + 0 * np] : 0.0;
      (*direct_data)[3 * i + 1] = f1 ? U_eval[3 * np + i + 1 * np] : 0.0;
      (*direct_data)[3 * i + 2] = f2 ? U_eval[6 * np + i + 2 * np] : 0.0;
      (*direct_data_cum)[3 * i + 0] = f0 ? std::round(cum_eval[i + 0 * np]) : 0.0;
      (*direct_data_cum)[3 * i + 1] = f1 ? std::round(cum_eval[1 * np + i ]) : 0.0;
      (*direct_data_cum)[3 * i + 2] = f2 ? std::round(cum_eval[2 * np + i ]) : 0.0;
    }
  } else {
    for (int i = 0; i < np; i++) {
      const bool found = isFound(i);
      n_unfound += (!found);
      const double cval = found ? std::round(cum_eval[i]) : 0.0;
      (*direct_data)[3 * i + 0] = found ? U_eval[i + 0 * np] : 0.0;
      (*direct_data)[3 * i + 1] = found ? U_eval[i + 1 * np] : 0.0;
      (*direct_data)[3 * i + 2] = found ? U_eval[i + 2 * np] : 0.0;
      (*direct_data_cum)[3 * i + 0] = cval;
      (*direct_data_cum)[3 * i + 1] = cval;
      (*direct_data_cum)[3 * i + 2] = cval;
    }
  }
  {
    // audit what we actually put on the wire, and how many points were unfound
    long n_bad = 0; double worst = 0.0;
    for (int i = 0; i < 3 * np; i++) {
      const double v = (*direct_data)[i], c = (*direct_data_cum)[i];
      if (!std::isfinite(v) || std::fabs(v) > 1.0e10 || !std::isfinite(c) || std::fabs(c) > 1.0e10) {
        n_bad++; if (std::fabs(v) > std::fabs(worst)) worst = v;
      }
    }
    long n_tot = (long)(nrs->coupling->staggered() ? 3 : 1) * (long)np;
    long g_unf = 0, g_tot = 0, g_bad = 0, g_bo = 0;
    MPI_Reduce(&n_unfound, &g_unf, 1, MPI_LONG, MPI_SUM, 0, platform->comm.mpiComm);
    MPI_Reduce(&n_border_out, &g_bo, 1, MPI_LONG, MPI_SUM, 0, platform->comm.mpiComm);
    MPI_Reduce(&n_tot,     &g_tot, 1, MPI_LONG, MPI_SUM, 0, platform->comm.mpiComm);
    MPI_Reduce(&n_bad,     &g_bad, 1, MPI_LONG, MPI_SUM, 0, platform->comm.mpiComm);
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
    {
      const auto *vtx = nrs->coupling->direct_vertices();
      for (int i = 0; i < np; i++)
        for (int d = 0; d < 3; d++) {
          const double q = (*vtx)[3 * i + d];
          if (q < lo[d]) lo[d] = q;
          if (q > hi[d]) hi[d] = q;
        }
      double glo[3], ghi[3];
      MPI_Reduce(lo, glo, 3, MPI_DOUBLE, MPI_MIN, 0, platform->comm.mpiComm);
      MPI_Reduce(hi, ghi, 3, MPI_DOUBLE, MPI_MAX, 0, platform->comm.mpiComm);
      for (int d = 0; d < 3; d++) { lo[d] = glo[d]; hi[d] = ghi[d]; }
    }
    static bool reported = false;
    if (platform->comm.mpiRank == 0 && !reported) {
      printf("coupling: vertices nekRS RECEIVED span x[%g,%g] y[%g,%g] z[%g,%g]\n",
             lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]);
      printf("coupling: %ld of %ld vertices outside the nek mesh (sent as zero), of which %ld "
             "were findpts CODE_BORDER hits off the mesh (dist2 > tol); "
             "send-buffer bad entries = %ld\n", g_unf, g_tot, g_bo, g_bad);
      fflush(stdout); reported = true;
    }
  }
  if (platform->comm.mpiRank == 0) {
    printf("Interpolating nek velocity onto murphy vertices, and writing to preCICE\n");
  }

  nrs->coupling->Write();
 }

void couplingAdvance(double dt) { nrs->coupling->Advance(dt); }

double couplingMaxTimeStep() { return nrs->coupling->GetMaxTimeStep(); }
#endif // NEKRS_COUPLING_CPL

// [CASEDATA] restartEveryWindows: write the "restart" checkpoint at every k-th coupling window
// boundary (default 1 = every window, 0 = never). Not checked against MURPHY: a coupled restart
// needs a nek and a MURPHY checkpoint of the same window, so pick k as a multiple of MURPHY's
// --iter-save (one MURPHY iteration per window), or the nek checkpoints have no MURPHY partner.
int couplingRestartEveryWindows() {
  int k = 1;
  platform->par->extract("casedata", "restarteverywindows", k);
  return k;
}

// Reference dt handed to coupling_dt() below. With a variable dt, adjustDt() has already
// produced nrs->dt[0] from the dt that was actually taken last step, and its measured CFL
// only makes sense against that dt, so the caller's value is passed straight through. With
// a constant dt, dt(tstep) just returns nrs->dt[0], which coupling_dt() itself wrote the
// step before: using it as the reference lets every window fit-up compound into the next
// one, and the dt ratchets away from what the .par asked for. Fall back to the .par value.
double couplingReferenceDt(double dt_solver) {
  if (platform->options.compareArgs("VARIABLE DT", "TRUE")) {
    return dt_solver;
  }
  double dt_par = 0.0;
  platform->options.getArgs("DT", dt_par);
  return (dt_par > 0.0) ? dt_par : dt_solver;
}

double coupling_dt(double coupling_max_dt, double dt_solver, double tol_floor_dt) {
  double dt; //final dt decided by the coupling
  double quotient = coupling_max_dt / dt_solver;

  // coupling_max_dt/dt_solver is usually an exact integer mathematically, but in double
  // precision it lands a hair below one: 0.087/0.001 evaluates to 86.99999999999999.
  // Flooring the raw ratio then throws away a whole substep and inflates dt by roughly
  // 1/N, which the tol_floor_dt test accepts because the inflation is under 10%. Snap the
  // ratio to the nearest integer first when it is within round-off of one. The epsilon is
  // relative so it scales with the substep count. nearest_quotient > 0 keeps the last
  // substep of a window, where the remainder is smaller than dt_solver and the nearest
  // integer is zero, on the existing path: floor 0 -> infinite floored_dt -> ceil 1 ->
  // dt = coupling_max_dt.
  const double quotient_eps = 1.e-9;
  const double nearest_quotient = std::round(quotient);
  if (nearest_quotient > 0. &&
      std::fabs(quotient - nearest_quotient) <= quotient_eps * nearest_quotient) {
    quotient = nearest_quotient;
  }

  double floored_quotient = std::floor(quotient);
  int floored_ratio = (int) floored_quotient;
  double floored_dt = coupling_max_dt / floored_quotient;

  double ceiled_quotient = std::ceil(quotient);
  int ceiled_ratio = (int) ceiled_quotient;
  double ceiled_dt = coupling_max_dt / ceiled_quotient;

  if ( (floored_dt - dt_solver) / dt_solver < tol_floor_dt) { //if proposed dt is larger than solver dt but within 10% (tol_floor_dt), we keep the proposed dt
    dt = floored_dt;
  } else { // else, we take the smaller dt
    dt = ceiled_dt;
  }
  nrs->dt[0] = dt;
  return dt;
}

#ifndef NEKRS_COUPLING_CPL
bool isCouplingOngoing() {return nrs->coupling->IsCouplingOngoing(); }
#endif

void readCouplingParameters(std::string *config_file, bool *periodic_dir, double * periodic_bounds, int *M_VPM, bool *staggered, double *time, int *writeStepOffset, bool *restart, bool *pre_simulation, int *pre_sim_expected_last_step) {
  platform->par->extract("casedata", "preciceConfig", *config_file);
  // the restart index lives next to precice-config.xml (Coupling_dir), alongside MURPHY's
  couplingDir = fs::path(*config_file).parent_path().string();
  platform->par->extract("casedata", "periodicX", periodic_dir[0]);
  platform->par->extract("casedata", "periodicY", periodic_dir[1]);
  platform->par->extract("casedata", "periodicZ", periodic_dir[2]);
  platform->par->extract("casedata", "periodicXmin", periodic_bounds[0]);
  platform->par->extract("casedata", "periodicXmax", periodic_bounds[1]);
  platform->par->extract("casedata", "periodicYmin", periodic_bounds[2]);
  platform->par->extract("casedata", "periodicYmax", periodic_bounds[3]);
  platform->par->extract("casedata", "periodicZmin", periodic_bounds[4]);
  platform->par->extract("casedata", "periodicZmax", periodic_bounds[5]);
  platform->par->extract("casedata", "M_VPM", M_VPM[0]);
  platform->par->extract("casedata", "staggered", staggered[0]);
  platform->par->extract("casedata", "restart", restart[0]);
  if (restart[0]) {//if restart s false, dont read the startTime and writeStepOffset, as they are not needed. If restart is true, read them from the par file
    platform->par->extract("casedata", "startTime", time[0]); //for the restart, the user has to set the startTime in the par file to the restart time
    platform->par->extract("casedata", "writeStepOffset", writeStepOffset[0]); //offset for the output step counter
  }
  platform->par->extract("casedata", "pre_simulation", pre_simulation[0]);
  if (pre_simulation[0]) {
    platform->par->extract("casedata", "pre_sim_expected_last_step", pre_sim_expected_last_step[0]);
  }
}

// Body force dump. [CASEDATA] computeForces = 1 (default) / 0 integrates the force of the fluid
// on every face whose velocity BC is a wall (postProcessing::aeroForces) and rank 0 appends
// "iter time fx fy fz fpx fpy fpz fvx fvy fvz" (total, pressure, viscous; nek mesh frame) to
// forcesFileName in the run directory. computeForces costs one strain-rate evaluation over the
// whole mesh per call, so [CASEDATA] forcesAtWindowEnd = 1 restricts it to the nek step that
// closes each coupling window (default 0 = every nek step).
// Without restart the file is started afresh. With [CASEDATA] restart = 1 the existing file is
// cut back to its lines with time <= startTime, which drops whatever a previous run wrote after
// the checkpoint it restarts from, and appended to; iter then continues from the last kept iter
// (tStep restarts at 1 in every run).
static const char *forcesFileName = "forces.dat";
static bool forcesOn = false;
static bool forcesAtWindowEnd = false;
static int forcesNbID = 0;
static occa::memory o_forcesBID;
static long long forcesIterOffset = 0;
static FILE *forcesFile = nullptr;

void forcesSetup(double startTime, bool restart) {
  int on = 1;
  platform->par->extract("casedata", "computeforces", on);
  int windowEnd = 0;
  platform->par->extract("casedata", "forcesatwindowend", windowEnd);
  forcesOn = (on != 0);
  forcesAtWindowEnd = (windowEnd != 0);
  if (!forcesOn) return;

  std::vector<int> wallIDs;
  for (int bid = 1; bid <= bcMap::size("velocity"); bid++) {
    if (bcMap::id(bid, "velocity") == bcMap::bcTypeW) wallIDs.push_back(bid);
  }
  if (wallIDs.empty()) {
    if (rank == 0) printf("forces: no wall boundary, computeForces ignored\n");
    forcesOn = false;
    return;
  }
  forcesNbID = wallIDs.size();
  o_forcesBID = platform->device.malloc(wallIDs.size() * sizeof(int), wallIDs.data());

  if (rank == 0) {
    std::vector<std::string> kept;
    if (restart && fs::exists(forcesFileName)) {
      const double tol = 1.e-9 * std::max(1.0, std::fabs(startTime));
      std::ifstream in(forcesFileName);
      std::string line;
      while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] != '#') {
          long long iter;
          double t;
          if (sscanf(line.c_str(), "%lld %lf", &iter, &t) != 2 || t > startTime + tol) continue;
          forcesIterOffset = iter;
        }
        kept.push_back(line);
      }
    }
    if (restart && kept.empty())
      printf("forces: restart but no %s to append to, starting a new one\n", forcesFileName);

    forcesFile = fopen(forcesFileName, "w");
    if (!forcesFile) {
      printf("forces: cannot open %s, forces are computed but not written\n", forcesFileName);
    } else {
      if (kept.empty()) {
        fprintf(forcesFile, "# force of the fluid on the wall boundaries, nek mesh frame; f = fp + fv\n");
        fprintf(forcesFile, "# iter time fx fy fz fpx fpy fpz fvx fvy fvz\n");
      }
      for (const auto &l : kept) fprintf(forcesFile, "%s\n", l.c_str());
      fflush(forcesFile);
    }

    printf("forces: wall boundary IDs");
    for (int bid : wallIDs) printf(" %d", bid);
    printf(", %s, -> %s", forcesAtWindowEnd ? "at coupling-window ends" : "every nek step", forcesFileName);
    if (restart) printf(" (kept up to t = %g, iter continues from %lld)", startTime, forcesIterOffset);
    printf("\n");
  }
}

void forcesCompute(double time, int tStep, bool windowEnd) {
  if (!forcesOn || (forcesAtWindowEnd && !windowEnd)) return;

  auto o_Sij = platform->o_mempool.slice0;
  postProcessing::strainRate(nrs, true, o_Sij);
  const auto af = postProcessing::aeroForces(nrs, forcesNbID, o_forcesBID, o_Sij);

  if (forcesFile) {
    const auto f = af.total();
    const auto fp = af.pressure();
    const auto fv = af.viscous();
    fprintf(forcesFile, "%lld %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e\n",
            forcesIterOffset + tStep, time, f[0], f[1], f[2], fp[0], fp[1], fp[2], fv[0], fv[1], fv[2]);
    fflush(forcesFile);
  }
}

void forcesFinalize() {
  if (forcesFile) fclose(forcesFile);
  forcesFile = nullptr;
}

// CFL / mesh Reynolds dump. Each of
//   [CASEDATA] dumpCFL     = 0 (default) | 1   local CFL, as nekRS defines it (cflHex3D.okl)
//   [CASEDATA] dumpReU     = 0 (default) | 1   |u| h / nu
//   [CASEDATA] dumpReOmega = 0 (default) | 1   |omega| h^2 / nu
// adds one scalar, in that order, to a separate sequence dia<case>0.f<NNNNN> written at every
// regular dump with the same number, time and step. nek stores the first scalar as the
// temperature, so readers show them as temperature, s1, s2 (the mapping is printed at setup). h is the largest physical GLL spacing at
// the node, nu = mue / rho; see kernels/postProcessing/cflMeshReynolds.okl. The fields are
// those of the regular dump (start of the step) and dt is the step about to be taken, after
// the coupling-window fit. On restart = 1 the sequence is shifted by writeStepOffset like the
// regular one. Re_omega costs one strain/rotation-rate evaluation per dump.
static constexpr const char *diaSuffix = "dia";
static int diaSlotCFL = -1, diaSlotReU = -1, diaSlotReW = -1;
static int diaNfields = 0;
static occa::memory o_diaIdH, o_diaOut;

void diagnosticsSetup() {
  int cfl = 0, reU = 0, reW = 0;
  platform->par->extract("casedata", "dumpcfl", cfl);
  platform->par->extract("casedata", "dumpreu", reU);
  platform->par->extract("casedata", "dumpreomega", reW);
  if (cfl) diaSlotCFL = diaNfields++;
  if (reU) diaSlotReU = diaNfields++;
  if (reW) diaSlotReW = diaNfields++;
  if (!diaNfields) return;

  // inverse local GLL spacing per reference direction, as in cfl.cpp
  mesh_t *mesh = nrs->meshV;
  std::vector<dfloat> idH(mesh->Nq);
  for (int n = 0; n < mesh->Nq; n++) {
    if (n == 0)
      idH[n] = mesh->gllz[n + 1] - mesh->gllz[n];
    else if (n == mesh->N)
      idH[n] = mesh->gllz[n] - mesh->gllz[n - 1];
    else
      idH[n] = 0.5 * (mesh->gllz[n + 1] - mesh->gllz[n - 1]);
    idH[n] = 1.0 / idH[n];
  }
  o_diaIdH = platform->device.malloc(mesh->Nq * sizeof(dfloat), idH.data());
  o_diaOut = platform->device.malloc(diaNfields * nrs->fieldOffset * sizeof(dfloat));

  // nek stores the first scalar as the temperature, so readers list them under these names
  if (rank == 0) {
    const char *name[3] = {"temperature", "s1", "s2"};
    std::string casename;
    platform->options.getArgs("CASENAME", casename);
    printf("diagnostics: %s%s0.f* at every regular dump,", diaSuffix, casename.c_str());
    if (diaSlotCFL >= 0) printf(" %s = CFL", name[diaSlotCFL]);
    if (diaSlotReU >= 0) printf(" %s = |u|h/nu", name[diaSlotReU]);
    if (diaSlotReW >= 0) printf(" %s = |omega|h^2/nu", name[diaSlotReW]);
    printf("\n");
  }
}

void diagnosticsDump(double time, int step, double dt, int writeStepOffset, bool restart) {
  if (!diaNfields) return;

  mesh_t *mesh = nrs->meshV;
  const bool movingMesh = platform->options.compareArgs("MOVING MESH", "TRUE");

  auto o_SO = platform->o_mempool.slice0;
  if (diaSlotReW >= 0) postProcessing::strainRotationRate(nrs, true, true, o_SO);

  platform->kernels.get("cflMeshReynolds")(mesh->Nelements,
                                           nrs->fieldOffset,
                                           (dfloat) dt,
                                           (int) movingMesh,
                                           diaSlotCFL,
                                           diaSlotReU,
                                           diaSlotReW,
                                           mesh->o_vgeo,
                                           o_diaIdH,
                                           nrs->o_U,
                                           movingMesh ? mesh->o_U : nrs->o_U,
                                           nrs->o_mue,
                                           nrs->o_rho,
                                           (diaSlotReW >= 0) ? o_SO : nrs->o_U,
                                           o_diaOut);

  // same precision and mesh rule as outfld(): coordinates in the first file of the sequence
  std::string precision;
  platform->options.getArgs("CHECKPOINT PRECISION", precision);
  const int FP64 = (precision == "DP" || precision == "FP64");
  const int outXYZ = firstDiaDump || movingMesh ||
                     !platform->options.compareArgs("CHECKPOINT OUTPUT MESH", "FALSE");

  const int off = restart ? writeStepOffset : 0;
  const bool shift = (off > 0);
  writeFld(shift ? tmpPrefixDia : diaSuffix, time, step, outXYZ, FP64, &o_diaOut, diaNfields);
  ++nekDiaCount;

  if (shift) {
    MPI_Barrier(platform->comm.mpiComm);
    if (platform->comm.mpiRank == 0) shiftLastDump(diaSuffix, tmpPrefixDia, nekDiaCount, off);
  }
  firstDiaDump = false;
}
}//namespace nekrs

int nrsFinalize(nrs_t *nrs)
{
  auto exitValue = nekrs::exitValue();
  if (platform->options.compareArgs("BUILD ONLY", "FALSE")) {
    if (nrs->uSolver)
      delete nrs->uSolver;
    if (nrs->vSolver)
      delete nrs->vSolver;
    if (nrs->wSolver)
      delete nrs->wSolver;
    if (nrs->uvwSolver)
      delete nrs->uvwSolver;
    if (nrs->pSolver)
      delete nrs->pSolver;
    for (int is; is < nrs->Nscalar; is++) {
      if (nrs->cds->solver[is])
        delete nrs->cds->solver[is];
    }
    if (nrs->cvode)
      delete nrs->cvode;
    if (nrs->meshSolver)
      delete nrs->meshSolver;

    hypreWrapper::finalize();
    hypreWrapperDevice::finalize();
    AMGXfinalize();
    nek::finalize();
  }

  if (platform->comm.mpiRank == 0)
    std::cout << "finished with exit code " << exitValue << std::endl;

  return exitValue;
}
