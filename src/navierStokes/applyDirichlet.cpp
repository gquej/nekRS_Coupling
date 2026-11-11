#include "nrs.hpp"
#include "bcMap.hpp"

// lower than any other possible Dirichlet value
static constexpr dfloat TINY = -1e30;

void createZeroNormalMask(nrs_t *nrs, mesh_t *mesh, occa::memory &o_EToB, occa::memory& o_EToBV, occa::memory &o_mask)
{
  nrs->initializeZeroNormalMaskKernel(mesh->Nlocal, nrs->fieldOffset, o_EToBV, o_mask);

  // normal + count (4 fields)
  auto o_avgNormal = platform->o_mempool.slice0;
  int bcType = ZERO_NORMAL;
  nrs->averageNormalBcTypeKernel(mesh->Nelements,
                                 nrs->fieldOffset,
                                 bcType,
                                 mesh->o_sgeo,
                                 mesh->o_vmapM,
                                 o_EToB,
                                 o_avgNormal);

  oogs::startFinish(o_avgNormal, nrs->NVfields+1, nrs->fieldOffset, ogsDfloat, ogsAdd, mesh->oogs);

  nrs->fixZeroNormalMaskKernel(mesh->Nelements,
                     nrs->fieldOffset,
                     mesh->o_sgeo,
                     mesh->o_vmapM,
                     o_EToB,
                     o_avgNormal,
                     o_mask);

  oogs::startFinish(o_mask, nrs->NVfields, nrs->fieldOffset, ogsDfloat, ogsMin, mesh->oogs);
}

void applyZeroNormalMask(nrs_t *nrs,
                         mesh_t *mesh,
                         dlong Nelements,
                         occa::memory &o_elementList,
                         occa::memory &o_EToB,
                         occa::memory &o_mask,
                         occa::memory &o_x)
{
  if (Nelements == 0)
    return;

  nrs->applyZeroNormalMaskKernel(Nelements,
                                 nrs->fieldOffset,
                                 o_elementList,
                                 mesh->o_sgeo,
                                 o_mask,
                                 mesh->o_vmapM,
                                 o_EToB,
                                 o_x);
}

void applyZeroNormalMask(nrs_t *nrs, mesh_t *mesh, occa::memory &o_EToB, occa::memory &o_mask, occa::memory &o_x)
{
  nrs->applyZeroNormalMaskKernel(mesh->Nelements,
                                 nrs->fieldOffset,
                                 mesh->o_elementList,
                                 mesh->o_sgeo,
                                 o_mask,
                                 mesh->o_vmapM,
                                 o_EToB,
                                 o_x);
}

void applyDirichletVelocity(nrs_t *nrs, double time, occa::memory& o_U,occa::memory& o_Ue,occa::memory& o_P)
{
  if (bcMap::unalignedMixedBoundary("velocity")) {
    applyZeroNormalMask(nrs, nrs->meshV, nrs->uvwSolver->o_EToB, nrs->o_zeroNormalMaskVelocity, o_U);
    applyZeroNormalMask(nrs, nrs->meshV, nrs->uvwSolver->o_EToB, nrs->o_zeroNormalMaskVelocity, o_Ue);
  }

  mesh_t *mesh = nrs->meshV;

  // int p_Nfaces = 6;
  // int p_Nfp = 9;
  

  // platform->linAlg->fill((1 + nrs->NVfields) * nrs->fieldOffset, TINY, platform->o_mempool.slice0);

  // for (dlong e = 0; e < mesh->Nelements; e++) {
  //   printf("Element %d \n", e);

  //   for (int f = 0; f < p_Nfaces; f++) {
  //     const dlong bcType = nrs->EToB[f + p_Nfaces * e];
  //     printf("\t Face  %d BC %d \n", f, bcType);
      
  //     for (int m = 0; m < p_Nfp; ++m) {
  //       printf("\t \t Node  %d \n", m);
  //       const int n = m + f * p_Nfp;
  //       const int sk = e * p_Nfp * p_Nfaces + n;
  //       const dlong idM = ((mesh->vmapM))[sk];
        
        
        

        
  //     }
  //   }
  // }
  for (int sweep = 0; sweep < 2; sweep++) {
    nrs->pressureDirichletBCKernel(mesh->Nelements,
                                   time,
                                   nrs->fieldOffset,
                                   mesh->o_sgeo,
                                   mesh->o_x,
                                   mesh->o_y,
                                   mesh->o_z,
                                   mesh->o_vmapM,
                                   mesh->o_EToB,
                                   nrs->o_EToB,
                                   nrs->o_rho,
                                   nrs->o_mue,
                                   nrs->o_usrwrk,
                                   o_Ue,
                                   platform->o_mempool.slice0);
    // Compute the net flux through the NW outer boundary (coming from VPM), to be used for the correction of the normal velocity 
    const int NfpTotal = mesh->Nelements * mesh->Nfaces * mesh->Nfp;
    const int Nblock = (NfpTotal + BLOCKSIZE - 1) / BLOCKSIZE;
    nrs->getBCFluxKernel(mesh->Nelements,
                  nrs->fieldOffset,
                  nrs->o_coupling_data1,
                  nrs->o_coupling_vmap, 
                  mesh->o_vmapM,
                  nrs->o_EToB, // velocity BC types (the kernel tests p_bcTypeV); mesh->o_EToB holds
                               // boundary IDs, which only matched when the "v" faces had ID 3
                  mesh->o_sgeo,
                  nrs->o_coupling_area,
                  nrs->o_coupling_flux,
                  NfpTotal,
                  nrs->o_coupling_tmp1,
                  nrs->o_coupling_tmp2);

  nrs->o_coupling_tmp1.copyTo(nrs->coupling_tmp1);
  nrs->o_coupling_tmp2.copyTo(nrs->coupling_tmp2);
  dfloat sbuf[2] = {0, 0};
  for (int n = 0; n < Nblock; n++) {
    sbuf[0] += nrs->coupling_tmp1[n];
    sbuf[1] += nrs->coupling_tmp2[n];
  }
  MPI_Allreduce(MPI_IN_PLACE, sbuf, 2, MPI_DFLOAT, MPI_SUM, platform->comm.mpiComm);

    // the original per-face mixed-BC kernel (inside an element the last face of the loop wins)
    auto mixedKernel = [&](occa::memory &o_out) {
      nrs->velocityMixedBCKernel(mesh->Nelements,
                                     nrs->fieldOffset,
                                     time,
                                     mesh->o_sgeo,
                                     nrs->o_zeroNormalMaskVelocity,
                                     mesh->o_x,
                                     mesh->o_y,
                                     mesh->o_z,
                                     mesh->o_vmapM,
                                     mesh->o_EToB,
                                     nrs->o_EToB,
                                     nrs->o_rho,
                                     nrs->o_mue,
                                     nrs->neknek ? nrs->neknek->o_pointMap : o_NULL,
                                     nrs->neknek ? nrs->neknek->o_U : o_NULL,
                                     nrs->o_usrwrk,
                                     o_U,
                                     o_out,
                                     nrs->o_coupling_data1,
                                     nrs->o_coupling_data2,
                                     nrs->o_coupling_mapping, 
                                     mesh->o_vgeo,
                                     mesh->o_D, 
                                     o_Ue, 
                                     nrs->o_coupling_vmap,
                                     nrs->o_coupling_bbox,
                                     nrs->tstep,
                                     sbuf[0], //total NW outer area
                                     sbuf[1],
                                     nrs->coupling_pre_simulation, 
                                     nrs->coupling_pre_sim_expected_last_step); // total NW outer flux
    };

    // Mixed-BC nodes shared by several elements ([CASEDATA] cornerRule, read once). Each element
    // copy of such a node holds its own element's value, and the copies disagree: the closure's
    // tangential derivatives are element-local, so this happens at every element edge drawn on the
    // coupling surface, not only at domain edges and corners.
    //   3 (default): AVERAGE the copies (ogsAdd of the values and of a copy count, then divide);
    //                the ogsMax/ogsMin sweeps below then see identical copies.
    //   0: original nekRS assembly, the ogsMax/ogsMin sweeps alone, i.e. a component-wise min
    //      over the copies: biased, mixes components of different faces' solutions, and amplifies
    //      velocity-data noise 2-4x at element edges.
    // Inside an element the last face still wins with either rule. Rule 3 costs +0.9% per step and
    // gives ~95% of the gain of a fully assembled least-squares closure (BC_stability/studies/
    // corners, C4/C5). The classic-Dirichlet pre-simulation steps keep rule 0: their values are the
    // VPM data, the same for every copy.
    static int cornerRule = -1;
    if (cornerRule < 0) {
      cornerRule = 3;
      platform->par->extract("casedata", "cornerrule", cornerRule);
      nrsCheck(cornerRule != 0 && cornerRule != 3, platform->comm.mpiComm, EXIT_FAILURE,
               "[CASEDATA] cornerRule = %d is not available (0 = original, 3 = average copies)\n",
               cornerRule);
      if (platform->comm.mpiRank == 0)
        printf("mixed BC: cornerRule = %d\n", cornerRule);
    }
    const bool averageCopies = cornerRule == 3 &&
        !(nrs->coupling_pre_simulation && nrs->tstep != nrs->coupling_pre_sim_expected_last_step);
    if (averageCopies) {
      static occa::memory o_Usol, o_cnt, o_ones;
      static occa::kernel writeKernel;
      if (o_Usol.size() == 0) {
        o_Usol = platform->device.malloc(nrs->NVfields * nrs->fieldOffset * sizeof(dfloat));
        o_cnt = platform->device.malloc(nrs->NVfields * nrs->fieldOffset * sizeof(dfloat));
        o_ones = platform->device.malloc(nrs->NVfields * nrs->fieldOffset * sizeof(dfloat));
        platform->linAlg->fill(nrs->NVfields * nrs->fieldOffset, 0.0, o_Usol);
        platform->linAlg->fill(nrs->NVfields * nrs->fieldOffset, 1.0, o_ones);
        writeKernel = platform->kernels.get("nrs-velocityMixedBCWriteHex3D");
      }
      if (sweep == 0) {
        // per-element values (as rule 0), plus 1 at every mixed-face copy, summed over the copies
        platform->linAlg->fill(nrs->NVfields * nrs->fieldOffset, 0.0, o_Usol);
        platform->linAlg->fill(nrs->NVfields * nrs->fieldOffset, 0.0, o_cnt);
        mixedKernel(o_Usol);
        writeKernel(mesh->Nelements, nrs->fieldOffset, mesh->o_vmapM, nrs->o_EToB, o_ones, o_cnt);
        ogsGatherScatterMany(o_Usol, nrs->NVfields, nrs->fieldOffset, ogsDfloat, ogsAdd, mesh->ogs);
        ogsGatherScatterMany(o_cnt, nrs->NVfields, nrs->fieldOffset, ogsDfloat, ogsAdd, mesh->ogs);
        // Usol /= cnt (nodes off the mixed faces get 0/0, never read by the write kernel)
        platform->linAlg->aydx(nrs->NVfields * nrs->fieldOffset, 1.0, o_cnt, o_Usol);
      }
      writeKernel(mesh->Nelements, nrs->fieldOffset, mesh->o_vmapM, nrs->o_EToB, o_Usol,
                  platform->o_mempool.slice1);
    } else {
      mixedKernel(platform->o_mempool.slice1);
    }
    if (sweep == 0)
      oogs::startFinish(platform->o_mempool.slice0,
                        1 + nrs->NVfields,
                        nrs->fieldOffset,
                        ogsDfloat,
                        ogsMax,
                        nrs->gsh);
    if (sweep == 1)
      oogs::startFinish(platform->o_mempool.slice0,
                        1 + nrs->NVfields,
                        nrs->fieldOffset,
                        ogsDfloat,
                        ogsMin,
                        nrs->gsh);
  }

  if (nrs->pSolver->Nmasked)
    nrs->maskCopyKernel(nrs->pSolver->Nmasked,
                        0,
                        0,
                        nrs->pSolver->o_maskIds,
                        platform->o_mempool.slice0,
                        o_P);

  if (nrs->uvwSolver) {
    if (nrs->uvwSolver->Nmasked) {
      nrs->maskCopy2Kernel(nrs->uvwSolver->Nmasked,
                          0 * nrs->fieldOffset,
                          0 * nrs->fieldOffset,
                          nrs->uvwSolver->o_maskIds,
                          platform->o_mempool.slice1,
                          o_U, o_Ue);
    }
  } else {
    if (nrs->uSolver->Nmasked) {
      nrs->maskCopy2Kernel(nrs->uSolver->Nmasked,
                          0 * nrs->fieldOffset,
                          0 * nrs->fieldOffset,
                          nrs->uSolver->o_maskIds,
                          platform->o_mempool.slice1,
                          o_U, o_Ue);
    }
    if (nrs->vSolver->Nmasked) {
      nrs->maskCopy2Kernel(nrs->vSolver->Nmasked,
                          1 * nrs->fieldOffset,
                          1 * nrs->fieldOffset,
                          nrs->vSolver->o_maskIds,
                          platform->o_mempool.slice1,
                          o_U, o_Ue);
    }
    if (nrs->wSolver->Nmasked) {
      nrs->maskCopy2Kernel(nrs->wSolver->Nmasked,
                          2 * nrs->fieldOffset,
                          2 * nrs->fieldOffset,
                          nrs->wSolver->o_maskIds,
                          platform->o_mempool.slice1,
                          o_U, o_Ue);
    }
  }
}

void applyDirichletScalars(nrs_t *nrs, double time, occa::memory& o_S, occa::memory& o_Se)
{
  cds_t *cds = nrs->cds;
  for (int is = 0; is < cds->NSfields; is++) {
    if (!cds->compute[is])
      continue;
    if (cds->cvodeSolve[is])
      continue;
    mesh_t *mesh = cds->mesh[0];
    oogs_t *gsh = cds->gshT;
    if (is) {
      mesh = cds->meshV;
      gsh = cds->gsh;
    }

    auto o_diff_i = cds->o_diff + cds->fieldOffsetScan[is] * sizeof(dfloat);
    auto o_rho_i = cds->o_rho + cds->fieldOffsetScan[is] * sizeof(dfloat);

    platform->linAlg->fill(cds->fieldOffset[is], TINY, platform->o_mempool.slice0);

    for (int sweep = 0; sweep < 2; sweep++) {
      cds->dirichletBCKernel(mesh->Nelements,
                             cds->fieldOffset[is],
                             is,
                             time,
                             mesh->o_sgeo,
                             mesh->o_x,
                             mesh->o_y,
                             mesh->o_z,
                             mesh->o_vmapM,
                             mesh->o_EToB,
                             cds->o_EToB + is * cds->EToBOffset * sizeof(int),
                             cds->o_Ue,
                             o_diff_i,
                             o_rho_i,
                             cds->neknek ? cds->neknek->o_pointMap : o_NULL,
                             cds->neknek ? cds->neknek->o_U : o_NULL,
                             cds->neknek ? cds->neknek->o_S : o_NULL,
                             *(cds->o_usrwrk),
                             platform->o_mempool.slice0);

      if (sweep == 0)
        oogs::startFinish(platform->o_mempool.slice0, 1, cds->fieldOffset[is], ogsDfloat, ogsMax, gsh);
      if (sweep == 1)
        oogs::startFinish(platform->o_mempool.slice0, 1, cds->fieldOffset[is], ogsDfloat, ogsMin, gsh);
    }
    occa::memory o_Si =
        o_S.slice(cds->fieldOffsetScan[is] * sizeof(dfloat), cds->fieldOffset[is] * sizeof(dfloat));
    
    if(o_Se.isInitialized()){
      occa::memory o_Si_e =
          o_Se.slice(cds->fieldOffsetScan[is] * sizeof(dfloat), cds->fieldOffset[is] * sizeof(dfloat));

      if (cds->solver[is]->Nmasked)
        cds->maskCopy2Kernel(cds->solver[is]->Nmasked,
                            0,
                            0,
                            cds->solver[is]->o_maskIds,
                            platform->o_mempool.slice0,
                            o_Si, o_Si_e);
    } else {
      if (cds->solver[is]->Nmasked)
        cds->maskCopyKernel(cds->solver[is]->Nmasked,
                            0,
                            0,
                            cds->solver[is]->o_maskIds,
                            platform->o_mempool.slice0,
                            o_Si);
    }
  }
}

void applyDirichletMesh(nrs_t *nrs, double time, occa::memory& o_UM, occa::memory& o_UMe, occa::memory& o_U)
{
  mesh_t *mesh = nrs->_mesh;
  if (bcMap::unalignedMixedBoundary("mesh")) {
    applyZeroNormalMask(nrs, mesh, nrs->meshSolver->o_EToB, nrs->o_zeroNormalMaskMeshVelocity, o_UM);
    applyZeroNormalMask(nrs, mesh, nrs->meshSolver->o_EToB, nrs->o_zeroNormalMaskMeshVelocity, o_UMe);
  }

  platform->linAlg->fill(nrs->NVfields * nrs->fieldOffset, TINY, platform->o_mempool.slice0);

  for (int sweep = 0; sweep < 2; sweep++) {
    mesh->velocityDirichletKernel(mesh->Nelements,
                                  nrs->fieldOffset,
                                  time,
                                  (int) bcMap::useDerivedMeshBoundaryConditions(),
                                  mesh->o_sgeo,
                                  nrs->o_zeroNormalMaskMeshVelocity,
                                  mesh->o_x,
                                  mesh->o_y,
                                  mesh->o_z,
                                  mesh->o_vmapM,
                                  mesh->o_EToB,
                                  nrs->o_EToBMeshVelocity,
                                  nrs->o_meshRho,
                                  nrs->o_meshMue,
                                  nrs->o_usrwrk,
                                  o_U,
                                  platform->o_mempool.slice0);

    if (sweep == 0)
      oogs::startFinish(platform->o_mempool.slice0,
                        nrs->NVfields,
                        nrs->fieldOffset,
                        ogsDfloat,
                        ogsMax,
                        nrs->gshMesh);
    if (sweep == 1)
      oogs::startFinish(platform->o_mempool.slice0,
                        nrs->NVfields,
                        nrs->fieldOffset,
                        ogsDfloat,
                        ogsMin,
                        nrs->gshMesh);
  }

  if (nrs->meshSolver->Nmasked)
    nrs->maskCopy2Kernel(nrs->meshSolver->Nmasked,
                        0 * nrs->fieldOffset,
                        0 * nrs->fieldOffset,
                        nrs->meshSolver->o_maskIds,
                        platform->o_mempool.slice0,
                        o_UM, o_UMe);
}

void applyDirichlet(nrs_t *nrs, double time)
{
  if (nrs->flow)
    applyDirichletVelocity(nrs, time, nrs->o_U, nrs->o_Ue, nrs->o_P);  

  if (nrs->Nscalar) 
    applyDirichletScalars(nrs, time, nrs->cds->o_S, nrs->cds->o_Se); 

  if (!platform->options.compareArgs("MESH SOLVER", "NONE"))
    applyDirichletMesh(nrs, time, nrs->_mesh->o_U, nrs->_mesh->o_Ue, nrs->o_U);
}
