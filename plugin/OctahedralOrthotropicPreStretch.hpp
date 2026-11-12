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
class OctahedralOrthotropicPreStretch : public FEElasticMaterial {

public:                          // material params
  double alpha1, alpha2, alpha3; // angles
  double lam0_axial, lam0_diag;  // pre-stretch along axial and diagonal dir
  double phi_f, phi_n;           // volume fraction of fiber & matrix
  double Ed, Ea;                 // stiffnesses, to be defined
  double md, ma;                 // exponents, to be defined
  double En, nu;                 // neohookean E and nu

  // useful during formulations
  double vol0_inv = 1;    // inverse of init vol
  double prefactor_f;     // phi_f related prefactor
  double lam0_axial_sq;   // square of lam0_axial
  double lam0_diag_sq;    // square of lam0_diag
  double lam0_axial_quat; // fourth power of lam0_axial
  double lam0_diag_quat;  // fourth power of lam0_diag

public:
  OctahedralOrthotropicPreStretch(FEModel *pfem); // constructor

  virtual mat3ds fiberStress(const vec3d &v, double I4, double E, double m,
                             double alpha);
  virtual tens4ds fiberTangent(const vec3d &v, double I4, double E, double m,
                               double alpha);
  virtual double FiberSED(double I4, double E, double m, double alpha);

  virtual mat3ds Stress(FEMaterialPoint &mp) override;
  virtual mat3ds StressIso(FEMaterialPoint &mp);
  virtual tens4ds Tangent(FEMaterialPoint &mp) override;
  virtual tens4ds TangentIso(FEMaterialPoint &mp);
  virtual double StrainEnergyDensity(FEMaterialPoint &mp) override;
  virtual bool Init() override;     // initalizer
  virtual bool Validate() override; // validator --- on param value change
  DECLARE_FECORE_CLASS();
};
