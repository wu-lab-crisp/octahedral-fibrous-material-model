#include "OctFibMatModel.hpp"
#include <iostream>

//-----------------------------------------------------------------------------
// These macros define the material parameter list for the FEAutoGradMat
// material.
// The END_PARAMETER_LIST macro just defines the end of the parameter list.
// required params for the material model in FEBio/GUI
// NOTE: Apparently these does not accept `float`, only `double` and `int`
BEGIN_FECORE_CLASS(OctFibMat, FEElasticMaterial)
ADD_PARAMETER(a, FE_RANGE_GREATER(0.0), "a")->setUnits(UNIT_LENGTH);
ADD_PARAMETER(b, FE_RANGE_GREATER(0.0), "b")->setUnits(UNIT_LENGTH);
ADD_PARAMETER(c, FE_RANGE_GREATER(0.0), "c")->setUnits(UNIT_LENGTH);
ADD_PARAMETER(Ef, FE_RANGE_GREATER(0.0), "Ef")->setUnits(UNIT_PRESSURE);
ADD_PARAMETER(Ec, FE_RANGE_GREATER(0.0), "Ec")->setUnits(UNIT_PRESSURE);
ADD_PARAMETER(nf, FE_RANGE_GREATER_OR_EQUAL(2.0), "nf");
ADD_PARAMETER(nc, FE_RANGE_GREATER_OR_EQUAL(2.0), "nc");
ADD_PARAMETER(En, FE_RANGE_GREATER_OR_EQUAL(0.0), "En");
ADD_PARAMETER(nu, FE_RANGE_CLOSED(-1.0, 0.5), "nu");

ADD_PROPERTY(m_Q, "mat_axis")->SetFlags(FEProperty::Optional);
END_FECORE_CLASS();

//-----------------------------------------------------------------------------
OctFibMat::OctFibMat(FEModel *pfem) : FEElasticMaterial(pfem) {}

//-----------------------------------------------------------------------------
// This (optional) function is called during initialization. This can be done
// to do one-time initialization. Since for this material this is not required,
// this function could have been ommitted.
// Make sure to always call the base class (usually first).
bool OctFibMat::Init() {
  // Don't forget the base class initialization first.
  if (FEElasticMaterial::Init() == false)
    return false;

  return true;
}

//-----------------------------------------------------------------------------
// This (optional) function is used to validate material parameters.
// It is recommended to provide a valid range during material parameter
// definition (using ADD_PARAMETER2), but any additional verification can be
// done here. For instance, here it is done to set the m_lam and m_mu
// parameters which depend on the material parameters. Make sure to always call
// the base class (usually first).
bool OctFibMat::Validate() {
  if (FEElasticMaterial::Validate() == false)
    return false;

  av = vec3d{a, 0, 0};
  bv = vec3d{0, b, 0};
  cv = vec3d{0, 0, c};

  pv1 = av + bv + cv;
  pv2 = av + bv - cv;
  pv3 = av - bv + cv;
  pv4 = av - bv - cv;

  vol0_inv = 1 / (a * b * c);
  return true;
}

mat3ds OctFibMat::fiberStress(FEMaterialPoint &mp, const vec3d &v, double n,
                              double E) {
  FEElasticMaterialPoint &pt = *mp.ExtractData<FEElasticMaterialPoint>();
  double vn = v.norm(); // vector length
  mat3ds C = pt.RightCauchyGreen();
  double L = sqrt(v * (C * v)) / v.norm();    // stretch of fiber
  mat3ds vv = dyad(v);                        // dyad(v, v)
  mat3ds DLC = 1 / (2 * L * pow(vn, 2)) * vv; // dL/dC

  // PK2 contribution
  mat3ds S = 2 * E / (n - 1) * (pow(L, n - 1) - 1 / L) * DLC;
  return vn * S; // multiply by vector length for total energy in the eng func
}

tens4ds OctFibMat::fiberTangent(FEMaterialPoint &mp, const vec3d &v, double n,
                                double E) {
  FEElasticMaterialPoint &pt = *mp.ExtractData<FEElasticMaterialPoint>();
  double vn = v.norm(); // vector length
  mat3ds C = pt.RightCauchyGreen();
  double L = sqrt(v * (C * v)) / v.norm(); // stretch of fiber
  mat3ds vv = dyad(v);                     // dyad(v, v)
  tens4ds vvvv = dyad1s(vv);
  tens4ds DDLC = -1 / (4 * pow(L, 3) * pow(vn, 4)) * vvvv;  // d2L/dC2
  tens4ds DLC_sq = 1 / (4 * pow(L, 2) * pow(vn, 4)) * vvvv; // (dL/dC) (dL/dC)
  // compute stiffness contribution in material frame
  tens4ds Cm = 4 * E / (n - 1) *
               (((n - 1) * pow(L, n - 2) + 1 / pow(L, 2)) * DLC_sq +
                (pow(L, n - 1) - 1 / L) * DDLC);
  return vn * Cm; // multiply by vector length for total energy in the eng func
}

// from FEBio implementation of neo-Hookean
mat3ds OctFibMat::StressIso(FEMaterialPoint &mp) {
  FEElasticMaterialPoint &pt = *mp.ExtractData<FEElasticMaterialPoint>();
  // Identity
  mat3dd I(1);

  // calculate right Cauchy-Green tensor
  mat3ds C = pt.RightCauchyGreen();
  mat3ds Ci = C.inverse();

  double detF = sqrt(C.det());
  double lndetF = log(detF);

  // lame parameters
  double lam = nu * En / ((1 + nu) * (1 - 2 * nu));
  double mu = 0.5 * En / (1 + nu);

  // calculate stress --- PK2 stress in material frame
  mat3ds S = (I - Ci) * mu + Ci * (lam * lndetF);
  return S;
}

mat3ds OctFibMat::Stress(FEMaterialPoint &mp) {
  FEElasticMaterialPoint &pt = *mp.ExtractData<FEElasticMaterialPoint>();
  mat3d Q = GetLocalCS(mp); // push from ref (global) to current (local) coords
  mat3ds sa = fiberStress(mp, Q * av, nf, Ef);
  mat3ds sb = fiberStress(mp, Q * bv, nf, Ef);
  mat3ds sc = fiberStress(mp, Q * cv, nf, Ef);
  // from center to corners, use nc and Ec
  mat3ds sp1 = fiberStress(mp, Q * pv1, nc, Ec);
  mat3ds sp2 = fiberStress(mp, Q * pv2, nc, Ec);
  mat3ds sp3 = fiberStress(mp, Q * pv3, nc, Ec);
  mat3ds sp4 = fiberStress(mp, Q * pv4, nc, Ec);
  // multiple by 2 due to symmetry (only 3 face and 4 corner fibers modeled)
  mat3ds S_aniso = 2 * (sa + sb + sc + sp1 + sp2 + sp3 + sp4) * vol0_inv;
  mat3ds S_iso = StressIso(mp);
  mat3ds S = S_iso + S_aniso; // weighted sum
  double Jinv = 1 / pt.m_J;
  mat3d F = pt.m_F;
  mat3d T = (F * mat3d(S) * F.transpose()) * Jinv; // convert to Cauchy
  // convert to mat3ds and return (note the initialization order)
  return mat3ds(T(0, 0), T(1, 1), T(2, 2), T(0, 1), T(1, 2), T(0, 2));
}

// from FEBio implementation of neo-Hookean
tens4ds OctFibMat::TangentIso(FEMaterialPoint &mp) {
  // calculate right Cauchy-Green tensor
  FEElasticMaterialPoint &pt = *mp.ExtractData<FEElasticMaterialPoint>();
  mat3ds C = pt.RightCauchyGreen();
  mat3ds Ci = C.inverse();
  double J = sqrt(C.det());

  // lame parameters
  double lam = nu * En / ((1 + nu) * (1 - 2 * nu));
  double mu = 0.5 * En / (1 + nu);

  // tangent in material frame
  tens4ds c = dyad1s(Ci) * lam + dyad4s(Ci) * (2 * (mu - lam * log(J)));
  return c;
}

tens4ds OctFibMat::Tangent(FEMaterialPoint &mp) {
  FEElasticMaterialPoint &pt = *mp.ExtractData<FEElasticMaterialPoint>();
  mat3d Q = GetLocalCS(mp); // push from ref (global) to current (local) coords
  // compute tangent contribution for a, b, c, p1...p4
  // along center to face, use nf and Ef
  tens4ds ca = fiberTangent(mp, Q * av, nf, Ef);
  tens4ds cb = fiberTangent(mp, Q * bv, nf, Ef);
  tens4ds cc = fiberTangent(mp, Q * cv, nf, Ef);
  // from center to corners, use nc and Ec
  tens4ds cp1 = fiberTangent(mp, Q * pv1, nc, Ec);
  tens4ds cp2 = fiberTangent(mp, Q * pv2, nc, Ec);
  tens4ds cp3 = fiberTangent(mp, Q * pv3, nc, Ec);
  tens4ds cp4 = fiberTangent(mp, Q * pv4, nc, Ec);

  tens4ds C_aniso = 2 * (ca + cb + cc + cp1 + cp2 + cp3 + cp4) * vol0_inv;
  tens4ds C_iso = TangentIso(mp);
  tens4ds C = C_iso + C_aniso; // weighted sum
  return pt.push_forward(C);   // push to spatial coordinate and return
}
