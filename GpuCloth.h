#ifndef GPU_CLOTH_H
#define GPU_CLOTH_H

#include <GL/glew.h>

// Physical parameters, in SI units. Defaults approximate a light cotton sheet.
//
// The integrator is explicit, so stiffness, mass and timestep are linked:
// roughly dt < 2 / sqrt(8 * structuralKs / particleMass). With the defaults
// below at 2.5 cm spacing that limit is ~2.5e-4 s; main.cpp uses 1e-4 s.
// If you raise the stiffness or shrink the spacing, lower dt to match.
struct ClothParams
{
    float arealDensity = 0.3f;    // kg/m^2 (cotton ~0.1-0.3). Particle mass = this * spacing^2
    float structuralKs = 1500.0f; // N/m, resists stretching
    float shearKs = 225.0f;       // N/m, ~15% of structural: fabric shears easily
    float bendKs = 20.0f;         // N/m, resists folding
    float damping = 0.05f;        // N*s/m along each spring (~5% of critical)
    float gravity = -9.81f;       // m/s^2
    float airDensity = 1.225f;    // kg/m^3
    float drag = 1.0f;
};

// Cloth simulated entirely on the GPU with OpenGL 4.3 compute shaders.
//
// Particle state lives in shader storage buffers (SSBOs). Every substep runs
// one compute dispatch with one thread per particle: the thread gathers spring
// forces from its 12 neighbours and wind forces from its 6 adjacent triangles,
// integrates, resolves collisions and writes into the other half of a pair of
// ping-pong buffers. Rendering reads the same buffers through a second compute
// pass that builds the triangle vertex buffer, so positions never come back to
// the CPU.
class GpuCloth
{
public:
    struct Vec3
    {
        float x, y, z;
    };

    struct SphereCollider
    {
        bool enabled;
        Vec3 center;
        float radius;
        float offset;
        float friction;
    };

    struct PlatformCollider
    {
        bool enabled;
        float y;
        float offset;
        float friction;
    };

    GpuCloth(int rows, int cols, const Vec3 &startPos, float dist,
             const ClothParams &params = ClothParams());
    ~GpuCloth();

    GpuCloth(const GpuCloth &) = delete;
    GpuCloth &operator=(const GpuCloth &) = delete;

    int getRows() const { return rows; }
    int getCols() const { return cols; }

    void setWindVelocity(const Vec3 &w) { wind = w; }

    // Pins (or releases) a particle. Fixed particles ignore forces.
    void setFixed(int row, int col, bool fixed);

    // Advances the simulation by `substeps` steps of `delta` seconds each.
    void update(float delta, int substeps,
                const SphereCollider &sphere, const PlatformCollider &platform);

    // Draws the cloth with the current fixed-function state (colour, lighting).
    void draw(float maxEdgeLength);

private:
    int rows, cols;
    int numParticles;
    int numQuads;

    ClothParams params;
    Vec3 wind;
    float mass; // per particle

    // Ping-pong state: index `current` holds the latest positions/velocities.
    GLuint posBuf[2];
    GLuint velBuf[2];
    int current;

    GLuint initPosBuf; // rest-state positions, used to derive spring rest lengths
    GLuint brokenBuf;  // per-particle bitmask of torn springs
    GLuint vertexBuf;  // render output: 6 vertices per quad, {vec4 pos, vec4 normal}

    GLuint stepProgram;
    GLuint meshProgram;
};

#endif
