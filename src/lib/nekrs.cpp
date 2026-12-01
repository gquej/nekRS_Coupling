#include <stdlib.h>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <functional>
#include "nrs.hpp"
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
static std::string couplingDir; // folder of the restart index (empty = the run directory)
static std::string lastChkFile; // name of the last restart checkpoint written by this process
static int lastChkDump = 0;     // number of the last regular dump when it was written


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
           int debug,
           const std::vector<std::pair<std::string, std::string>> &parOverrides)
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
  parRead(par, _setupFile + ".par", comm, options, parOverrides);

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
  if (isChk) {
    std::string casename;
    platform->options.getArgs("CASENAME", casename);
    lastChkFile = fldName(std::string(chkSuffix) + casename, 0, nekChkCount + chkOff);
    lastChkDump = nekDumpCount + fldOff;
  }

  lastOutputTime = time;
  firstOutfld = 0;
  firstOfSequence = false;

  platform->options.setArgs("CHECKPOINT OUTPUT MESH", oldValue);
}

void outfld(double time, int step, int writeStepOffset, bool restart) { outfld(time, step, "", writeStepOffset, restart); }

// name of the last "restart" checkpoint written by outfld() in this process and the number of the
// last regular dump at that moment (the writeStepOffset of a restart from it)
void lastCheckpoint(std::string &file, int &lastDump)
{
  file = lastChkFile;
  lastDump = lastChkDump;
}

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
static double forcesLast[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}; // f, fp, fv of the last evaluation
static double forcesLastTime = 0;
static int forcesLastStep = -1;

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
  {
    const auto f = af.total();
    const auto fp = af.pressure();
    const auto fv = af.viscous();
    for (int d = 0; d < 3; d++) {
      forcesLast[d] = f[d];
      forcesLast[3 + d] = fp[d];
      forcesLast[6 + d] = fv[d];
    }
    forcesLastTime = time;
    forcesLastStep = tStep;
  }

  if (forcesFile) {
    const auto f = af.total();
    const auto fp = af.pressure();
    const auto fv = af.viscous();
    fprintf(forcesFile, "%lld %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e\n",
            forcesIterOffset + tStep, time, f[0], f[1], f[2], fp[0], fp[1], fp[2], fv[0], fv[1], fv[2]);
    fflush(forcesFile);
  }
}

// The forces at nek's state after step tStep (total, pressure, viscous), for a host code: the
// values forcesCompute() just wrote if it ran for that step, else evaluated now (nothing written).
// Returns false when the forces are off (computeForces = 0 or no wall boundary).
bool forcesGet(double time, int tStep, double f[3], double fp[3], double fv[3]) {
  if (!forcesOn) return false;
  if (forcesLastStep != tStep || forcesLastTime != time) {
    FILE *keep = forcesFile;
    const bool keepAtEnd = forcesAtWindowEnd;
    forcesFile = nullptr;
    forcesAtWindowEnd = false;
    forcesCompute(time, tStep, true);
    forcesFile = keep;
    forcesAtWindowEnd = keepAtEnd;
  }
  for (int d = 0; d < 3; d++) {
    f[d] = forcesLast[d];
    fp[d] = forcesLast[3 + d];
    fv[d] = forcesLast[6 + d];
  }
  return true;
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
    for (int is = 0; is < nrs->Nscalar; is++) {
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
