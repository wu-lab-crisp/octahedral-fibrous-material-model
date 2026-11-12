# Mitral valve simulations

These FEBio decks use the octahedral model for the leaflets and an Ogden model for the chordae. The baseline uses a fiber volume fraction of 0.1 and axial and diagonal fiber prestretches of 1.3. The valve and calibration decks use different local material coordinate conventions, which accounts for the order of the baseline `alpha_1` and `alpha_2` values.

| Input deck | Case |
| --- | --- |
| [mitral_prestretch_ogden_regular.feb](mitral_prestretch_ogden_regular.feb) | Baseline |
| [mitral_prestretch_ogden_rotated.feb](mitral_prestretch_ogden_rotated.feb) | Widespread fiber reorientation |
| [mitral_prestretch_ogden_spot.feb](mitral_prestretch_ogden_spot.feb) | Localized fiber reorientation |
| [mitral_prestretch_ogden_softer.feb](mitral_prestretch_ogden_softer.feb) | Softer chordae with Ogden `c1` reduced from 100 to 10 kPa |

Keep [valve_mesh.xml](valve_mesh.xml), [valve_mat_axes.xml](valve_mat_axes.xml), and [valve_mat_axes_spot.xml](valve_mat_axes_spot.xml) beside the decks. The localized reorientation case uses the spot material-axis file.

After configuring FEBio to load the [plugin](../../plugin/README.md), run the baseline from the repository root:

```sh
cd simulations/mitral_valve
febio4 mitral_prestretch_ogden_regular.feb
```

Substitute a filename from the table to run another case. Check the solver log for successful completion and use the FEBio plot output to inspect leaflet deformation and contact at peak pressure (10 kPa).
