#pragma once
//=============================================================================
// This plugin example illustrates how to create a new material.
// It requires FEBio 3.0 (or up)
//
// Author : Steve Maas
// Copyright (c) 2015 - 2020
// All rights reserved
//
//=============================================================================

//-----------------------------------------------------------------------------
// We need to include this file since our new material class will inherit from
// FEElasticMaterial, which is defined in this include file.

#include <FEBioMech/FEElasticMaterial.h>
#include <cassert>
#include <iostream>

// FEBio material model class
class OctFibMat : public FEElasticMaterial {

public: // material params --- to be defined
  vec3d av, bv, cv, pv1, pv2, pv3, pv4;
  double a, b, c;
  double Ec, Ef;       // stiffnesses, to be defined
  double nc, nf;       // exponents, to be defined
  double En, nu;       // neohookean E and nu
  double vol0_inv = 1; // inverse of init vol

public:
  OctFibMat(FEModel *pfem); // constructor

  virtual mat3ds fiberStress(FEMaterialPoint &mp, const vec3d &v, double n,
                             double E);
  virtual tens4ds fiberTangent(FEMaterialPoint &mp, const vec3d &v, double n,
                               double E);

  virtual mat3ds Stress(FEMaterialPoint &mp) override;
  virtual mat3ds StressIso(FEMaterialPoint &mp);
  virtual tens4ds Tangent(FEMaterialPoint &mp) override;
  virtual tens4ds TangentIso(FEMaterialPoint &mp);
  virtual bool Init() override;     // initalizer
  virtual bool Validate() override; // validator --- on param value change
  DECLARE_FECORE_CLASS();
};
