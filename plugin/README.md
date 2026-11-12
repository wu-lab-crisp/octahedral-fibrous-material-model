# FEBio material plugin

The plugin registers the material type `OctahedralOrthotropicPreStretch` used by the calibration and mitral valve input decks.

## Load the macOS binary

The supplied [library](libOctahedralOrthotropicPreStretch.dylib) is built for Intel macOS (`x86_64`) and links against FEBio's `libfecore.dylib`. Use a compatible FEBio build of the same architecture. Build from source for native Apple Silicon.

Check that FEBio reports loading the plugin before running the models.

## Build from source

The source build requires CMake 4.0 or later, a C++17 compiler, and a compatible FEBio SDK. The current [CMakeLists.txt](CMakeLists.txt) uses the SDK at `/Applications/FEBioStudio/sdk/` and targets `x86_64` on macOS. Update the SDK path and target architecture as needed to match your FEBio installation.

From the repository root:

```sh
cmake -S plugin -B build/plugin
cmake --build build/plugin --config Release
```

Use the resulting library in the FEBio configuration entry above.
