# Cloth Simulator

A real-time cloth simulation that runs entirely on the GPU. A 129×129-particle sheet falls onto a ball and drapes onto the floor, with self-collision, wind and soft shadows, at 60 fps. You can grab it, throw it and cut it with the mouse.

![Gingham cloth draped over a ball](docs/screenshot.png)

## Features

- **GPU simulation:** OpenGL 4.3 compute shaders. Particle data stays on the GPU, and the render mesh is built there too.
- **XPBD solver** (extended position-based dynamics): springs are solved as distance constraints, so the simulation stays stable with realistic cloth mass and stiffness.
- **Self-collision** via a GPU spatial hash, so folds don't pass through each other.
- **Collisions** with a ball and a floor, with friction.
- **Air drag and wind** on every triangle.
- **Tearing:** a spring breaks if it is stretched past twice its rest length.
- **Mouse interaction:** grab the cloth and throw it, cut it by dragging across it, and orbit and zoom the camera.
- **Fabric presets:** cotton gingham, silk and denim. Each sets both the physics (weight, stiffness, drag) and the look.
- **Live controls:** wind (calm, breeze, gusty) and moving the ball while the simulation runs.
- **Fabric rendering:**
  - woven gingham, plain silk and twill denim patterns, generated in the shader;
  - soft lighting, a sheen at grazing angles, and light showing through the fabric when it's backlit;
  - soft shadows from a shadow map, and darkening near the ball;
  - a tiled floor and a gradient backdrop that fade into distance fog.
- **Self-test mode** that measures speed, collisions and stretch on your GPU, and can save screenshots.

## Requirements

- A GPU and driver with **OpenGL 4.3** (compute shaders). Windows and Linux are supported. macOS is not: Apple's OpenGL stops at 4.1.
- CMake 3.16+, a C++20 compiler, **freeglut** and **GLEW**.

## Building

### Windows (MSYS2)

1. Install [MSYS2](https://www.msys2.org/), for example with `winget install MSYS2.MSYS2`.
2. Open the **MSYS2 UCRT64** terminal and install the tools:
   ```sh
   pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake \
       mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-freeglut mingw-w64-ucrt-x86_64-glew
   ```
3. Build from the project folder:
   ```sh
   cmake -B build-win -G Ninja
   cmake --build build-win
   ```

To build from PowerShell instead, run the same commands through MSYS2's shell:
```powershell
$env:MSYSTEM = "UCRT64"; $env:CHERE_INVOKING = "1"
C:\msys64\usr\bin\bash.exe -lc "cmake -B build-win -G Ninja && cmake --build build-win"
```

### Linux (Debian/Ubuntu)

```sh
sudo apt install cmake ninja-build g++ freeglut3-dev libglew-dev
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

## Running

The executable `OpenGLProject` (`OpenGLProject.exe` on Windows) is written to the project folder.

On Windows, run it from the MSYS2 UCRT64 terminal (`./OpenGLProject.exe`). From PowerShell, first add the MSYS2 libraries to the path:
```powershell
$env:Path = "C:\msys64\ucrt64\bin;$env:Path"; .\OpenGLProject.exe
```

On laptops with two GPUs, if it reports that OpenGL 4.3 is unavailable, set `OpenGLProject.exe` to use the high-performance GPU in your graphics driver's settings.

### Controls

| Mouse | Action |
|---|---|
| Left-drag on the cloth | Grab it; release while moving to throw it |
| Left-drag elsewhere | Orbit the camera |
| Right-drag | Cut the cloth along the dragged line |
| Wheel | Zoom |

| Key | Action |
|---|---|
| `1` `2` `3` | Fabric: cotton gingham, silk, denim |
| `w` | Cycle the wind: calm, breeze, gusty |
| Arrows, `PgUp` / `PgDn` | Move the ball (sideways, then up and down) |
| `Space` | Pause / resume |
| `s` | Advance one frame (useful while paused) |
| `r` | Reset the cloth and the ball |
| `c` | Switch between the sheet and a curtain pinned along its top edge |
| `b` | Toggle the ball |
| `p` | Toggle the floor |
| `f` | Toggle between the fabric shader and the classic flat look |
| `h` | Show / hide the help overlay |
| `Esc` | Quit |

## Self-test

`--selftest` runs the simulation without user input, reads the particles back from the GPU and reports on them:

```sh
./OpenGLProject --selftest 360        # 6 s of simulated time
```

```
Cotton gingham, 129x129 particles, substeps 20, gauss-seidel stretch x4, jacobi 0.50
GPU: Quadro M1000M/PCIe/SSE2 (OpenGL 4.6.0 NVIDIA 538.18)
self-collision ON  | 360 frames (6.00 s simulated) in 4544 ms = 12.62 ms/frame
  particles: 16641  non-finite: 0  inside ball: 0  touching ball: 1084  below floor: 0
  non-neighbour pairs closer than half the spacing: 0
  stretched springs: mean 0.74%  max 9.57%  over 5%: 30 of 19719  (separated: 0)
```

| Line | What it shows |
|---|---|
| `ms/frame` | Simulation cost; under 16.7 ms keeps up with 60 fps |
| `non-finite` | Particles with invalid positions (should be 0) |
| `inside ball` / `below floor` | Collision failures (should be 0) |
| `closer than half the spacing` | Places where the cloth passed through itself (should be 0) |
| `stretched springs` | How far the cloth stretches compared with its rest shape; `separated` counts springs pulled past 1.5× (torn or about to tear) |

Options (combine freely):

| Option | Effect |
|---|---|
| `--curtain` | Test the pinned curtain instead of the sheet |
| `--preset n` | Use fabric preset n (1 cotton, 2 silk, 3 denim) |
| `--cut` | Cut a slit across the middle of the cloth at the start |
| `--grab` | Grab a corner and lift it 1.2 m, then report whether it got there |
| `--no-self-collision` | Turn self-collision off |
| `--screenshot file.ppm` | Save a 1200×1200 image of the final frame |
| `--classic` | Use the classic look for the screenshot |
| `--light x y z` | Move the light for the screenshot |
| `--render-bench` | Time 120 rendered frames at the window size |
| `--substeps n`, `--iterations n`, `--gs-iterations n`, `--jacobi x`, `--no-gs` | Override solver settings, for tuning |

## How it works

Each 1/60 s frame is split into 20 substeps. Each substep runs these compute passes, with one GPU thread per particle:

1. **Predict:** apply gravity and air drag (gathered from the 6 triangles around the particle), then move the particle along its velocity.
2. **Stretch:** Gauss-Seidel sweeps over the horizontal and vertical springs. Each sweep is 4 passes over groups of springs that share no particles, so each spring can be corrected in place.
3. **Shear and bend:** one Jacobi pass over the diagonal and skip-one springs. This pass also resolves the ball and floor, and sets velocity from the change in position.
4. **Self-collision** (every other substep): bucket particles into a spatial hash, then push apart particles from different parts of the cloth that are closer than the cloth's thickness.

Grabbing pins a small patch of particles around the picked one and moves it with the mouse, so the pull is spread out and doesn't tear the cloth. Cutting projects each spring to the screen and breaks the ones that cross the dragged line.

Rendering builds the triangle mesh in another compute pass, leaving out triangles next to broken springs. It then draws a shadow map from the light, followed by the scene with the fabric shader.

## Tuning

Physical and solver settings are in `ClothParams` in [GpuCloth.h](GpuCloth.h), with comments explaining each one:
- fabric density;
- stretch, shear and bend compliance (inverse stiffness);
- tearing threshold;
- solver passes;
- self-collision thickness and frequency.

Grid size, spacing and substeps are at the top of [main.cpp](main.cpp). The fabric presets, each with its physics and its look (pattern, colours, sheen, translucency), are in `makePresets` in [main.cpp](main.cpp).

## Project layout

| File | Contents |
|---|---|
| [main.cpp](main.cpp) | Window, scene setup, fabric presets, mouse and keyboard controls, self-test |
| [GpuCloth.h](GpuCloth.h), [GpuCloth.cpp](GpuCloth.cpp) | The simulation: buffers, compute shaders, solver loop |
| [Renderer.h](Renderer.h), [Renderer.cpp](Renderer.cpp) | Shadow map, backdrop, and the fabric, floor and ball shaders |
| [CMakeLists.txt](CMakeLists.txt) | Build configuration |
