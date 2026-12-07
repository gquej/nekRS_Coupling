#if !defined(nekrs_coupling_hpp_)
#define nekrs_coupling_hpp_

// nekRS as a coupling library: the public API a host code (MURPHY) uses to run one nek instance in
// its own process. This header needs nothing of nek's internal headers (only MPI and the standard
// library), and no compile definition.
//
// Rules
// - One instance per process (nek keeps global state); setup() once, finalize() once.
// - EVERY call below is collective on the instance's communicator: all nek ranks call it, in the
//   same order; a rank without points passes empty arrays (n = 0). Accessors that only return
//   rank-local data (num*/boundaryPoints/wallPoints/time/tStep/forces) are the exception.
// - Working directory = the nek case folder (par, re2, .cache, outputs); nek never calls chdir.
// - Errors abort with MPI_Abort(MPI_COMM_WORLD) (nrsCheck), also the Nek5000 Fortran ones.
// - Buffers are (pointer, size, location). Host: host memory. Device: memory of the device nek runs on
//   (a CUDA/HIP pointer; on a CPU backend a host pointer), used in place, never staged through the host.
//   A buffer read by nek must be ready when the call starts (the caller has synchronised its own
//   stream); a buffer written by nek is complete when the call returns; nek keeps no pointer to it.
//
// Call order, fresh start:
//   setup -> [boundaryPoints, wallPoints, elementBoxes, findCandidates ..., setNeeded]
//         -> setInitialData(U^0) -> [setClassicDirichlet(true) for the pre-simulation windows]
//         -> per window: setWindowData(U^{n+1}); runWindow(t_n, dt_w, last, u)     (or
//            beginWindow; while (!substep()) {}; endWindow(u))
//         -> [checkpoint()] at window ends -> finalize
// Restart: setup with parOverrides (general.startFrom, casedata.restart = 1, casedata.startTime,
//   casedata.writeStepOffset), then as above with loadUn() instead of (or after) setInitialData.

#include <mpi.h>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace nekrs
{
namespace coupling
{

enum class Location { Host, Device };

// a buffer of doubles in the caller's memory (host or device, see the rules above)
struct Buf {
  double *ptr = nullptr;
  std::size_t size = 0; // number of doubles
  Location loc = Location::Host;
};
struct CBuf {
  const double *ptr = nullptr;
  std::size_t size = 0;
  Location loc = Location::Host;
};

// "section.key" -> value, applied to the .par right after it is parsed (before nek interprets it),
// e.g. {"general.startFrom", "restartuniform0.f00003+U+P"}, {"casedata.restart", "1"}.
using ParOverrides = std::vector<std::pair<std::string, std::string>>;

struct CheckpointInfo {
  std::string file;    // nek restart file, e.g. restart<case>0.f00003 (U^n is in <file>.un)
  double time = 0;     // nek time of the checkpoint
  int writeStepOffset = 0; // number of the last regular dump: [CASEDATA] writeStepOffset of a restart from it
};

// ---- setup ------------------------------------------------------------------------------------
// nek on (a duplicate of) comm, as global and local communicator (single session). backend / deviceID
// as nekrs --backend / --device-id ("" = the .par / NEKRS_OCCA_MODE_DEFAULT). The case must be
// pre-built (nekrs --build-only). Builds the coupling points and device arrays, sets up the force
// and diagnostics dumps, runs the pre-loop udf.executeStep(t0, 0).
void setup(MPI_Comm comm,
           const std::string &setupFile,
           const std::string &backend,
           const std::string &deviceID,
           const ParOverrides &parOverrides = {});

// the part of setup() after nekrs::setup(), for a caller that ran nekrs::setup() itself (bin/nekrs)
void init();

void finalize(); // nek finalize (prints run-time statistics if the last step did not); does not finalize MPI

// ---- geometry (rank-local, valid after setup) ---------------------------------------------------
// boundary points: mixed-BC faces (EToB = 3) + their second GLL layer, per-rank dedup, periodic
// directions snapped to the lower bound; 3 doubles per point (x, y, z). The order is the order of
// every (u, omega) buffer below.
std::size_t numBoundaryPoints();
const double *boundaryPoints();
// wall points (EToB = 1 face nodes, not dedup'ed): flood-fill seeds of the host's body mask
std::size_t numWallPoints();
const double *wallPoints();
// boxes of findpts' local elements (the boxes find() uses): 6 per element, xmin xmax ymin ymax zmin zmax
void elementBoxes(std::vector<double> &boxes);

// ---- point location -----------------------------------------------------------------------------
// found[i] = 1 if nek can interpolate at xyz[3 i ..] (findpts: not NOT_FOUND, a BORDER hit only if
// dist2 <= 5e-12). The points may lie on any nek rank. May be called several times.
void findCandidates(std::size_t n, const double *xyz, unsigned char *found);
// the points nek's velocity is evaluated at for the rest of the run (replaces a previous set); every
// one must be found, else abort. The order given is the order of evalNeeded's output.
void setNeeded(std::size_t n, const double *xyz);
std::size_t numNeeded();
// nek's current velocity at the needed points, 3 per point (u, v, w)
void evalNeeded(Buf u);

// ---- data and windows ---------------------------------------------------------------------------
// (u, omega) of the host at the boundary points, 6 per point (u, v, w, ox, oy, oz).
void setInitialData(CBuf U0);  // the state at the start time: U^n of the first window
void setWindowData(CBuf Unp1); // the state at the end of the window about to run
// U^n from the file written by checkpoint() next to the restart file nek started from. Returns false
// (on every rank, nothing changed) if there is no such file or it does not match this run (point
// count, time, or point coordinates, i.e. another rank layout or partition); the log says which.
bool loadUn();

// Boundary mode of the coupled (mixed-BC) faces for the following windows, until changed. Off
// (default): the mixed condition. On: the classic Dirichlet condition, i.e. the host's velocity
// (minus the uniform net-flux shift) is imposed and its vorticity is not used; this is the
// pre-simulation, a coupled run that converges the interface fields at start-up. Everything else
// is the same in both modes (blend of U^n / U^{n+1}, sub-steps, endWindow's velocity), and the run
// goes on directly from one mode to the other: same clock, step counter and time-stepping history.
// Not inside a window.
void setClassicDirichlet(bool on);

// A window [t_n, t_n + dt_w]. beginWindow sets nek's clock to t_n (abort if it is off by more than
// 1e-6 dt_w). substep() = one nek step: CFL dt fitted to what is left of the window, boundary data =
// U^n + tau (U^{n+1} - U^n) at the end of the substep (the closing substep takes U^{n+1}), solve,
// mixed-BC correction, forces, info; returns true when it closed the window. endWindow evaluates
// nek's velocity at the needed points into u (as evalNeeded) and sets U^n <- U^{n+1}.
void beginWindow(double tn, double dtw, bool last);
bool substep();
void endWindow(Buf u);
void runWindow(double tn, double dtw, bool last, Buf u); // beginWindow; substeps; endWindow

// ---- state --------------------------------------------------------------------------------------
double time(); // nek's clock (start time after setup: the restart file's time on a restart)
int tStep();   // nek steps done by this process
// force of the fluid on the wall boundaries at nek's current state (total, pressure, viscous; mesh
// frame). Returns false if the case has no wall boundary or [CASEDATA] computeForces = 0.
bool forces(double F[3], double Fp[3], double Fv[3]);
// nek restart checkpoint (restart<case>0.f*) + U^n at the boundary points (<file>.un), at a window end
CheckpointInfo checkpoint();

} // namespace coupling
} // namespace nekrs

#endif
