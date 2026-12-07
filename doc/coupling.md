# nekRS as a coupling library (`nekrs::coupling`)

On the `coupling-nim` branch nek runs **inside a host code** (MURPHY's VPM) instead of beside it: the host links
`libnekrs` and drives nek window by window through the public header `src/lib/nekrsCoupling.hpp` (installed as
`$NEKRS_HOME/include/lib/nekrsCoupling.hpp`). There is no preCICE and no coupling library. The host side is documented
in MURPHY (`doc/coupling/index.md` of its `coupling-nim` branch).

## 1. Rules

- One nek instance per process (nek keeps global state): `setup()` once, `finalize()` once.
- Every call is **collective on nek's communicator**: all nek ranks call it, in the same order; a rank without points
  passes empty arrays. The accessors of rank-local data (`num*`, `boundaryPoints`, `wallPoints`, `time`, `tStep`,
  `forces`) are the exception.
- The working directory is the nek case folder (`.par`, `.re2`, `.cache`, outputs); nek never calls `chdir`.
- The case is pre-built: `nekrs --setup <case> --build-only <n>` in that folder; nek never compiles inside the host.
- Errors abort with `MPI_Abort(MPI_COMM_WORLD)`, also the Nek5000 Fortran ones.
- Buffers are (pointer, size, location). `Host`: host memory. `Device`: memory of the device nek runs on (a CUDA/HIP
  pointer; on a CPU backend a host pointer), used in place (wrapped, copied device to device), never staged through the
  host. A buffer nek reads must be ready when the call starts (the host has synchronised its own stream); a buffer nek
  writes is complete when the call returns; nek keeps no pointer to either.
- The header needs only MPI and the standard library, no nek header and no compile definition.

## 2. Call order

Fresh start:

```
setup(comm, setupFile, backend, deviceID, parOverrides)
  -> boundaryPoints, wallPoints, elementBoxes, findCandidates ..., setNeeded
  -> setInitialData(U^0)
  -> [setClassicDirichlet(true) for the pre-simulation windows, false afterwards]
  -> per window: setWindowData(U^{n+1}); runWindow(t_n, dt_w, last, u)
                 (or beginWindow; while (!substep()) {}; endWindow(u))
  -> [checkpoint()] at window ends
  -> finalize()
```

Restart: `setup` with the overrides `general.startFrom = <file>+U+P`, `casedata.restart = 1`, `casedata.startTime`,
`casedata.writeStepOffset` (MURPHY sets them from its checkpoint), then `loadUn()` instead of `setInitialData`.

## 3. The calls

**Setup.** `setup(comm, setupFile, backend, deviceID, parOverrides)`: nek on (a duplicate of) `comm`; `backend` /
`deviceID` as `nekrs --backend` / `--device-id` ("" = the `.par` default); `parOverrides` = `"section.key" -> value`
pairs applied to the `.par` right after parsing. Builds the coupling points and device arrays, sets up the force and
diagnostics dumps, runs the pre-loop `udf.executeStep(t0, 0)`. `init()` is the part after `nekrs::setup()`, for a
caller that ran it itself (`bin/nekrs`). `finalize()` does not finalize MPI.

**Geometry** (rank-local, valid after setup):
- `numBoundaryPoints()`, `boundaryPoints()`: the nodes of the coupled faces and of their second GLL layer, 3 doubles
  per point. The coupled faces are the faces of velocity boundary type `codedFixedValue` / `inlet` (`bcTypeV` = 3,
  the `v` faces of the mesh). Duplicates are removed within a rank; in a periodic direction the nodes on the upper
  bound are given at the lower one. Their order is the order of every (u, ω) buffer.
- `numWallPoints()`, `wallPoints()`: the nodes of the wall faces (`zeroValue` / `wall`, `bcTypeW` = 1), not
  deduplicated: the seeds of the host's body mask.
- `elementBoxes(boxes)`: the boxes of the local elements used by the point location, 6 per element.

**Point location.**
- `findCandidates(n, xyz, found)`: `found[i] = 1` if nek can interpolate at the point (findpts not NOT_FOUND; a BORDER
  hit only if dist² ≤ 5e-12). The points may lie on any nek rank; may be called several times.
- `setNeeded(n, xyz)`: the points where nek gives its velocity for the rest of the run (every one must be found);
  `numNeeded()`; `evalNeeded(u)`: nek's current velocity there, 3 per point, in the order given.

**Data and windows.** A (u, ω) buffer has 6 doubles per boundary point (u, v, w, ωx, ωy, ωz).
- `setInitialData(U0)`: the host state at the start time (U^n of the first window).
- `setWindowData(Unp1)`: the host state at the end of the window about to run.
- `loadUn()`: U^n from the file `checkpoint()` wrote next to the restart file; returns false on every rank (nothing
  changed) if there is none or it does not match the run (point count, time, coordinates: another layout or
  partition), and the log says why.
- `setClassicDirichlet(on)`: the boundary mode of the coupled faces for the next windows. Off (default): the mixed
  condition. On: the classic Dirichlet condition (the host's velocity, minus the uniform net-flux shift; its
  vorticity unused), the pre-simulation. Everything else is identical and the run goes on from one mode to the other
  on the same clock and time-stepping history. Not inside a window.
- `beginWindow(tn, dtw, last)`: sets nek's clock to t_n (abort if it is off by more than 1e-6 dt_w).
  `substep()`: one nek step, its dt fitted to what is left of the window (it may exceed nek's own dt by 10 %),
  boundary data U^n + τ (U^{n+1} − U^n) at the end of the sub-step (U^{n+1} for the closing one), solve, mixed-BC
  correction, forces, info; returns true when it closed the window. `endWindow(u)`: nek's velocity at the needed
  points, then U^n ← U^{n+1}. `runWindow(tn, dtw, last, u)` does the three.
- Where the data live: U^n and U^{n+1} are device arrays (6 per boundary point); `setInitialData` / `setWindowData`
  copy into them (a `Host` buffer is uploaded once per window); the blend of each sub-step is one kernel
  (`kernels/nrs/couplingBlend.okl`) writing the mixed-BC arrays; `evalNeeded` / `endWindow` reorder the interpolated
  velocity (component-major) into a `Device` buffer with `kernels/nrs/couplingReorder.okl` (a `Host` buffer gets a copy
  and a host loop). `loadUn`, `checkpoint` and the debug dump read the device arrays back (rare). Both kernels are
  registered with the nrs kernels (`src/core/registerNrsKernels.cpp`), so `--build-only` puts them in the case cache:
  a case built before them must be built again.

**State.** `time()` (the restart file's time after a restart setup), `tStep()`, `forces(F, Fp, Fv)` (force of the fluid
on the walls: total, pressure, viscous; false if no wall or `computeForces = 0`), `checkpoint()` (the restart file
`restart<case>0.f*` + U^n in `<file>.un`, at a window end; returns the file, its time and the number of the last dump).

## 4. Case settings (`[CASEDATA]` of the `.par`)

| key | default | meaning |
|---|---|---|
| `periodicX/Y/Z` | 0 | periodic directions of the case |
| `periodicXmin` ... `periodicZmax` | 0 | their bounds (in a periodic direction, those of the host's domain) |
| `restart`, `startTime`, `writeStepOffset` | 0 | restart (set by the host through `parOverrides`) |
| `computeForces` | 1 | force on the walls, appended to `forces.dat` (iter, time, F, Fp, Fv) |
| `forcesAtWindowEnd` | 0 | 1 = compute the force only at the sub-step closing a window |
| `imposeLS` | 0 | 0 = exact tangential-vorticity closure in the mixed condition, 1 = least squares |
| `cornerRule` | 3 | mixed-BC nodes shared by elements: 3 = average of the element copies |
| `dumpCFL`, `dumpReU`, `dumpReOmega` | 0 | local CFL / mesh Reynolds dumps with the regular output |
| `staggered` | 0 | not supported (abort if 1) |
| `pre_simulation` | | ignored: the host calls `setClassicDirichlet` |

nek's own time step settings apply inside a window; keep its CFL below 0.5 (e.g. a variable dt with a target CFL of 0.4).

## 5. Running nek without a host

`bin/nekrs` runs the same sub-steps alone under frozen boundary data: `NEKRS_NIM_SPIKE=1
NEKRS_NIM_SPIKE_UINF=ux,uy,uz` (u given, ω = 0 at the boundary points), windows of `NEKRS_NIM_SPIKE_WINDOW` (default:
the `.par` dt). A case with coupled faces does not run there without that switch.

`examples/couplingDriver/` is a test host over the public header only (`NEKRS_HOME=<prefix> bash build.sh`): frozen
or replayed host data, checkpoint and restart, classic Dirichlet windows; options in the header of
`couplingDriver.cpp`.

## 6. Debugging

`COUPLING_DEBUG_DUMP_DIR=<dir>` (+ `COUPLING_DEBUG_DUMP_WINDOWS`, default 3): the boundary data nek uses at every
sub-step, per rank (`nek_recv.<window>.<substep>.<rank>.bin`), in the format MURPHY's comparison tools read.

## 7. What changed from the preCICE branch

- `src/lib/nekrsCoupling.{hpp,cpp}`: the API above; the preCICE and `cpl` backends are removed (`src/coupling`, the
  PETSc link, the old coupling arrays).
- `src/main.cpp`: the nek-alone loop over the same API.
- `kernels/nrs/velocityMixedBCHex3D.okl`: one `classic_dirichlet` flag replaces the pre-simulation arguments; the
  kernel translates with OCCA's CUDA backend.
- `kernels/nrs/couplingBlend.okl`, `couplingReorder.okl` (branch `coupling-nim-gpu`): the blend of U^n / U^{n+1} and
  the reorder of the interpolated velocity on the device, registered in `src/core/registerNrsKernels.cpp`.
- Nek5000 `nek_die`: `MPI_Abort` on a non-zero error code.
