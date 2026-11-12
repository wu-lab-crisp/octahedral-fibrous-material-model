#include "OctahedralOrthotropicPreStretch.hpp"
#include <iostream>

//-----------------------------------------------------------------------------
// These macros define the material parameter list for the FEAutoGradMat
// material.
// The END_PARAMETER_LIST macro just defines the end of the parameter list.
// required params for the material model in FEBio/GUI
// NOTE: Apparently these does not accept `float`, only `double` and `int`
BEGIN_FECORE_CLASS(OctahedralOrthotropicPreStretch, FEElasticMaterial)
ADD_PARAMETER(alpha1, FE_RANGE_OPEN(0.0, 1.0), "alpha_1");
ADD_PARAMETER(alpha2, FE_RANGE_OPEN(0.0, 1.0), "alpha_2");
ADD_PARAMETER(lam0_axial, FE_RANGE_GREATER(0.0), "lam0_axial");
ADD_PARAMETER(lam0_diag, FE_RANGE_GREATER(0.0), "lam0_diag");
ADD_PARAMETER(phi_f, FE_RANGE_CLOSED(0.0, 1.0), "phi_f");
ADD_PARAMETER(Ea, FE_RANGE_GREATER_OR_EQUAL(0.0), "Ea")
    ->setUnits(UNIT_PRESSURE);
ADD_PARAMETER(Ed, FE_RANGE_GREATER_OR_EQUAL(0.0), "Ed")
    ->setUnits(UNIT_PRESSURE);
ADD_PARAMETER(ma, FE_RANGE_GREATER(1.0), "ma");
ADD_PARAMETER(md, FE_RANGE_GREATER(1.0), "md");
ADD_PARAMETER(En, FE_RANGE_GREATER(0.0), "En")->setUnits(UNIT_PRESSURE);
ADD_PARAMETER(nu, FE_RANGE_OPEN(-1.0, 0.5), "nu");

ADD_PROPERTY(m_Q, "mat_axis")->SetFlags(FEProperty::Optional);
END_FECORE_CLASS();

//-----------------------------------------------------------------------------
OctahedralOrthotropicPreStretch::OctahedralOrthotropicPreStretch(FEModel *pfem)
    : FEElasticMaterial(pfem) {}

//-----------------------------------------------------------------------------
// This (optional) function is called during initialization. This can be done
// to do one-time initialization. Since for this material this is not required,
// this function could have been ommitted.
// Make sure to always call the base class (usually first).
bool OctahedralOrthotropicPreStretch::Init() {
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
bool OctahedralOrthotropicPreStretch::Validate() {
  if (FEElasticMaterial::Validate() == false)
    return false;
  double x = 1.0 - alpha1 * alpha1 - alpha2 * alpha2;
  if (x < 0.0) // check if alpha1^2 + alpha2^2 < 1.0, otherwise return false
    return false;
  alpha3 = sqrt(x);
  phi_n = 1 - phi_f;
  prefactor_f = phi_f / (alpha1 + alpha2 + alpha3 + 4.0);
  static bool firstTime = true;

  lam0_axial_sq = lam0_axial * lam0_axial;
  lam0_diag_sq = lam0_diag * lam0_diag;
  lam0_axial_quat = lam0_axial_sq * lam0_axial_sq;
  lam0_diag_quat = lam0_diag_sq * lam0_diag_sq;

  if (firstTime) {
    std::cout << "OctahedralOrthotropicPreStretch: alpha1 = " << alpha1
              << ", alpha2 = " << alpha2 << ", alpha3 = " << alpha3
              << ", prefactor = " << prefactor_f << std::endl;

    // std::cin.get(); // wait for user input to continue
    firstTime = false;
  }
  return true;
}

mat3ds OctahedralOrthotropicPreStretch::fiberStress(const vec3d &v, double I4,
                                                    double E, double m,
                                                    double alpha) {
  return E * alpha / (2.0 * m - 1) * (pow(I4, m - 1) - 1.0 / I4) * dyad(v);
}

tens4ds OctahedralOrthotropicPreStretch::fiberTangent(const vec3d &v, double I4,
                                                      double E, double m,
                                                      double alpha) {
  mat3ds vv = dyad(v); // dyad(v, v)
  tens4ds vvvv = dyad1s(vv);
  // compute stiffness contribution in material frame
  return 2.0 * E * alpha / (2 * m - 1) *
         ((m - 1.0) * pow(I4, m - 2) + 1 / (I4 * I4)) * vvvv;
}

mat3ds OctahedralOrthotropicPreStretch::StressIso(FEMaterialPoint &mp) {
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

mat3ds OctahedralOrthotropicPreStretch::Stress(FEMaterialPoint &mp) {
  FEElasticMaterialPoint &pt = *mp.ExtractData<FEElasticMaterialPoint>();
  mat3d Q = GetLocalCS(mp); // push from ref (global) to current (local) coords
  vec3d a1 = Q.col(0);
  vec3d a2 = Q.col(1);
  vec3d a3 = Q.col(2);
  vec3d d1 = vec3d(alpha1 * a1.x + alpha2 * a2.x + alpha3 * a3.x,
                   alpha1 * a1.y + alpha2 * a2.y + alpha3 * a3.y,
                   alpha1 * a1.z + alpha2 * a2.z + alpha3 * a3.z)
                 .normalized();
  vec3d d2 = vec3d(alpha1 * a1.x - alpha2 * a2.x + alpha3 * a3.x,
                   alpha1 * a1.y - alpha2 * a2.y + alpha3 * a3.y,
                   alpha1 * a1.z - alpha2 * a2.z + alpha3 * a3.z)
                 .normalized();
  vec3d d3 = vec3d(alpha1 * a1.x + alpha2 * a2.x - alpha3 * a3.x,
                   alpha1 * a1.y + alpha2 * a2.y - alpha3 * a3.y,
                   alpha1 * a1.z + alpha2 * a2.z - alpha3 * a3.z)
                 .normalized();
  vec3d d4 = vec3d(alpha1 * a1.x - alpha2 * a2.x - alpha3 * a3.x,
                   alpha1 * a1.y - alpha2 * a2.y - alpha3 * a3.y,
                   alpha1 * a1.z - alpha2 * a2.z - alpha3 * a3.z)
                 .normalized();

  mat3ds C = pt.RightCauchyGreen();
  double I4_a1 = C.dotdot(dyad(a1)) * lam0_axial_sq;
  double I4_a2 = C.dotdot(dyad(a2)) * lam0_axial_sq;
  double I4_a3 = C.dotdot(dyad(a3)) * lam0_axial_sq;

  double I4_d1 = C.dotdot(dyad(d1)) * lam0_diag_sq;
  double I4_d2 = C.dotdot(dyad(d2)) * lam0_diag_sq;
  double I4_d3 = C.dotdot(dyad(d3)) * lam0_diag_sq;
  double I4_d4 = C.dotdot(dyad(d4)) * lam0_diag_sq;

  mat3ds sa = lam0_axial_sq * fiberStress(a1, I4_a1, Ea, ma, alpha1);
  mat3ds sb = lam0_axial_sq * fiberStress(a2, I4_a2, Ea, ma, alpha2);
  mat3ds sc = lam0_axial_sq * fiberStress(a3, I4_a3, Ea, ma, alpha3);
  // from center to corners, use nc and Ec
  mat3ds sp1 = lam0_diag_sq * fiberStress(d1, I4_d1, Ed, md, 1.0);
  mat3ds sp2 = lam0_diag_sq * fiberStress(d2, I4_d2, Ed, md, 1.0);
  mat3ds sp3 = lam0_diag_sq * fiberStress(d3, I4_d3, Ed, md, 1.0);
  mat3ds sp4 = lam0_diag_sq * fiberStress(d4, I4_d4, Ed, md, 1.0);
  mat3ds S_fiber = (sa + sb + sc + sp1 + sp2 + sp3 + sp4);
  mat3ds S = prefactor_f * S_fiber;
  if (phi_n > 0.0) { // compute the istropic stress contribution if necessary
    mat3ds S_iso = StressIso(mp);
    S += phi_n * S_iso;
  }
  // convert to Cauchy stress and return (note the initialization order)
  double Jinv = 1 / pt.m_J;
  mat3d F = pt.m_F;
  mat3d T = (F * mat3d(S) * F.transpose()) * Jinv;
  return mat3ds(T(0, 0), T(1, 1), T(2, 2), T(0, 1), T(1, 2), T(0, 2));
}

tens4ds OctahedralOrthotropicPreStretch::TangentIso(FEMaterialPoint &mp) {
  // calculate right Cauchy-Green tensor
  FEElasticMaterialPoint &pt = *mp.ExtractData<FEElasticMaterialPoint>();
  mat3ds C = pt.RightCauchyGreen();
  mat3ds Ci = C.inverse();
  double J = sqrt(C.det());

  // lame parameters
  double lam = nu * En / ((1 + nu) * (1 - 2 * nu));
  double mu = 0.5 * En / (1 + nu);

  // tangent in material frame ...?  #TODO: verify
  tens4ds c = dyad1s(Ci) * lam + dyad4s(Ci) * (2 * (mu - lam * log(J)));
  return c;
}

tens4ds OctahedralOrthotropicPreStretch::Tangent(FEMaterialPoint &mp) {
  FEElasticMaterialPoint &pt = *mp.ExtractData<FEElasticMaterialPoint>();
  mat3d Q = GetLocalCS(mp); // push from ref (global) to current (local) coords
  vec3d a1 = Q.col(0);
  vec3d a2 = Q.col(1);
  vec3d a3 = Q.col(2);
  vec3d d1 = vec3d(alpha1 * a1.x + alpha2 * a2.x + alpha3 * a3.x,
                   alpha1 * a1.y + alpha2 * a2.y + alpha3 * a3.y,
                   alpha1 * a1.z + alpha2 * a2.z + alpha3 * a3.z)
                 .normalized();
  vec3d d2 = vec3d(alpha1 * a1.x - alpha2 * a2.x + alpha3 * a3.x,
                   alpha1 * a1.y - alpha2 * a2.y + alpha3 * a3.y,
                   alpha1 * a1.z - alpha2 * a2.z + alpha3 * a3.z)
                 .normalized();
  vec3d d3 = vec3d(alpha1 * a1.x + alpha2 * a2.x - alpha3 * a3.x,
                   alpha1 * a1.y + alpha2 * a2.y - alpha3 * a3.y,
                   alpha1 * a1.z + alpha2 * a2.z - alpha3 * a3.z)
                 .normalized();
  vec3d d4 = vec3d(alpha1 * a1.x - alpha2 * a2.x - alpha3 * a3.x,
                   alpha1 * a1.y - alpha2 * a2.y - alpha3 * a3.y,
                   alpha1 * a1.z - alpha2 * a2.z - alpha3 * a3.z)
                 .normalized();
  mat3ds C = pt.RightCauchyGreen();

  double I4_a1 = C.dotdot(dyad(a1)) * lam0_axial_sq;
  double I4_a2 = C.dotdot(dyad(a2)) * lam0_axial_sq;
  double I4_a3 = C.dotdot(dyad(a3)) * lam0_axial_sq;

  double I4_d1 = C.dotdot(dyad(d1)) * lam0_diag_sq;
  double I4_d2 = C.dotdot(dyad(d2)) * lam0_diag_sq;
  double I4_d3 = C.dotdot(dyad(d3)) * lam0_diag_sq;
  double I4_d4 = C.dotdot(dyad(d4)) * lam0_diag_sq;
  // compute tangent contribution for a, b, c, p1...p4
  // along center to face, use nf and Ef
  tens4ds ca1 = lam0_axial_quat * fiberTangent(a1, I4_a1, Ea, ma, alpha1);
  tens4ds ca2 = lam0_axial_quat * fiberTangent(a2, I4_a2, Ea, ma, alpha2);
  tens4ds ca3 = lam0_axial_quat * fiberTangent(a3, I4_a3, Ea, ma, alpha3);
  // from center to corners, use nc and Ec
  tens4ds cd1 = lam0_diag_quat * fiberTangent(d1, I4_d1, Ed, md, 1.0);
  tens4ds cd2 = lam0_diag_quat * fiberTangent(d2, I4_d2, Ed, md, 1.0);
  tens4ds cd3 = lam0_diag_quat * fiberTangent(d3, I4_d3, Ed, md, 1.0);
  tens4ds cd4 = lam0_diag_quat * fiberTangent(d4, I4_d4, Ed, md, 1.0);

  tens4ds C_fiber = (ca1 + ca2 + ca3 + cd1 + cd2 + cd3 + cd4);
  tens4ds C_mat = prefactor_f * C_fiber;
  if (phi_n > 0.0) { // compute the istropic stress contribution if necessary
    tens4ds C_iso = TangentIso(mp);
    C_mat += phi_n * C_iso;
  }

  return pt.push_forward(C_mat); // push to spatial coordinate and return
}

double OctahedralOrthotropicPreStretch::FiberSED(double I4, double E, double m,
                                                 double alpha) {
  return E * alpha / (2 * m - 1) * (pow(I4, m) / (2 * m) - 1.0 - log(I4) / 2);
}

double
OctahedralOrthotropicPreStretch::StrainEnergyDensity(FEMaterialPoint &mp) {
  FEElasticMaterialPoint &pt = *mp.ExtractData<FEElasticMaterialPoint>();
  mat3d Q = GetLocalCS(mp); // push from ref (global) to current (local) coords
  vec3d a1 = Q.col(0);
  vec3d a2 = Q.col(1);
  vec3d a3 = Q.col(2);
  vec3d d1 = vec3d(alpha1 * a1.x + alpha2 * a2.x + alpha3 * a3.x,
                   alpha1 * a1.y + alpha2 * a2.y + alpha3 * a3.y,
                   alpha1 * a1.z + alpha2 * a2.z + alpha3 * a3.z)
                 .normalized();
  vec3d d2 = vec3d(alpha1 * a1.x - alpha2 * a2.x + alpha3 * a3.x,
                   alpha1 * a1.y - alpha2 * a2.y + alpha3 * a3.y,
                   alpha1 * a1.z - alpha2 * a2.z + alpha3 * a3.z)
                 .normalized();
  vec3d d3 = vec3d(alpha1 * a1.x + alpha2 * a2.x - alpha3 * a3.x,
                   alpha1 * a1.y + alpha2 * a2.y - alpha3 * a3.y,
                   alpha1 * a1.z + alpha2 * a2.z - alpha3 * a3.z)
                 .normalized();
  vec3d d4 = vec3d(alpha1 * a1.x - alpha2 * a2.x - alpha3 * a3.x,
                   alpha1 * a1.y - alpha2 * a2.y - alpha3 * a3.y,
                   alpha1 * a1.z - alpha2 * a2.z - alpha3 * a3.z)
                 .normalized();
  mat3ds C = pt.RightCauchyGreen();

  double I4_a1 = C.dotdot(dyad(a1)) * lam0_axial_sq;
  double I4_a2 = C.dotdot(dyad(a2)) * lam0_axial_sq;
  double I4_a3 = C.dotdot(dyad(a3)) * lam0_axial_sq;

  double I4_d1 = C.dotdot(dyad(d1)) * lam0_diag_sq;
  double I4_d2 = C.dotdot(dyad(d2)) * lam0_diag_sq;
  double I4_d3 = C.dotdot(dyad(d3)) * lam0_diag_sq;
  double I4_d4 = C.dotdot(dyad(d4)) * lam0_diag_sq;

  // energy from fiber system
  double phi_fs_zero =
      prefactor_f *
      (FiberSED(1.0, Ea, ma, alpha1) + FiberSED(1.0, Ea, ma, alpha2) +
       FiberSED(1.0, Ea, ma, alpha3) + FiberSED(1.0, Ed, md, 1.0) +
       FiberSED(1.0, Ed, md, 1.0) + FiberSED(1.0, Ed, md, 1.0) +
       FiberSED(1.0, Ed, md, 1.0)); // base line, subtract
  double psi_fs =
      (prefactor_f *
           (FiberSED(I4_a1, Ea, ma, alpha1) + FiberSED(I4_a2, Ea, ma, alpha2) +
            FiberSED(I4_a3, Ea, ma, alpha3) + FiberSED(I4_d1, Ed, md, 1.0) +
            FiberSED(I4_d2, Ed, md, 1.0) + FiberSED(I4_d3, Ed, md, 1.0) +
            FiberSED(I4_d4, Ed, md, 1.0)) -
       phi_fs_zero);

  // energy from isotropic matrix
  if (phi_n > 0.0) {
    double J = sqrt(C.det());
    double lndetF = log(J);
    double lam = nu * En / ((1 + nu) * (1 - 2 * nu));
    double mu = 0.5 * En / (1 + nu);
    double psi_iso =
        0.5 * mu * (C.tr() - 3) - mu * lndetF + 0.5 * lam * lndetF * lndetF;
    return psi_fs + phi_n * psi_iso;
  } else {
    return psi_fs;
  }
}