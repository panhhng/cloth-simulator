#ifndef GPU_CLOTH_H
#define GPU_CLOTH_H

#include <GL/glew.h>

#include <vector>

// Physical parameters, in SI units. Defaults approximate a light cotton sheet.
//
// The cloth is solved with XPBD (extended position-based dynamics): instead of
// spring forces, every spring is a distance constraint with a compliance
// (inverse stiffness, m/N). Compliance 0 means the cloth cannot stretch at all.
// Because constraints are solved on positions, the simulation stays stable at
// much larger timesteps than the old spring integrator.
struct ClothParams
{
    float arealDensity = 0.3f; // kg/m^2 (cotton ~0.1-0.3). Particle mass = this * spacing^2

    float stretchCompliance = 0.0f;       // m/N, structural springs: woven cloth barely stretches
    float shearCompliance = 1.0f / 225.0f; // m/N, diagonals: fabric shears easily
    float bendCompliance = 1.0f / 20.0f;   // m/N, skip-one springs: resistance to folding
    float tearFactor = 2.0f;               // a spring breaks beyond this multiple of its rest length

    // Solver, tuned with `--selftest` on a Quadro M1000M (97x97 cloth, 20
    // substeps per 60 fps frame): ~7.6 ms/frame, mean stretch ~0.6%.
    //
    // Structural (stretch) springs use Gauss-Seidel: `stretchIterations`
    // sweeps of 4 dispatches each. The other constraints (shear, bend) use
    // `iterations` Jacobi passes; `jacobiScale` under-relaxes them because each
    // particle sums up to 8 corrections at once. 0.5 is stable with margin;
    // 0.7 was still stable in tests, higher than that oscillates.
    bool gaussSeidelStretch = true;
    int stretchIterations = 4;
    int iterations = 1;
    float jacobiScale = 0.5f;

    float gravity = -9.81f;    // m/s^2
    float airDensity = 1.225f; // kg/m^3
    float drag = 1.0f;

    // Self-collision: particles from different parts of the cloth are kept at
    // least `thickness` apart. 0 = use the grid spacing.
    bool selfCollision = true;
    float thickness = 0.0f;
    float selfFriction = 0.1f;
    // Run self-collision every N substeps. Keep N * substep * max speed well
    // under `thickness`: 2 substeps of 0.83 ms at 5 m/s is 8 mm against 25 mm.
    int selfCollisionInterval = 2;
};

// Cloth simulated entirely on the GPU with OpenGL 4.3 compute shaders.
//
// Particle state lives in shader storage buffers (SSBOs). Each substep runs:
//   1. predict: one thread per particle applies gravity and wind, and moves the
//      particle along its velocity;
//   2. solve:   `iterations` Jacobi passes; each particle gathers the XPBD
//      corrections of its 12 distance constraints. The last pass also resolves
//      the ball and floor and derives velocity from the change in position;
//   3. self-collision (every few substeps): spatial hash + push-apart.
// Passes read one buffer and write the other (ping-pong), so every thread sees
// a consistent state. Rendering builds the triangle vertex buffer in another
// compute pass, so positions never come back to the CPU.
class GpuCloth
{
public:
    struct Vec3
    {
        float x, y, z;
    };

    // `friction` is a rate (1/s): while in contact, tangential velocity decays
    // as exp(-friction * t), independent of the substep size.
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

    // Changes the physical parameters live (e.g. a fabric preset). The
    // self-collision thickness is kept from construction.
    void setParams(const ClothParams &p);

    // Grabbing: a small patch around particle `index` follows `target`
    // (interpolated across the substeps of each update) until release(). Its
    // motion carries over on release, so the cloth can be thrown.
    void grab(int index, const Vec3 &target);
    void release();
    int grabbedIndex() const { return grabIndex; }

    // Cuts every spring that crosses the screen-space segment (x0,y0)-(x1,y1),
    // in pixels with y up, for the given view-projection matrix and viewport.
    void cut(const float viewProj[16], float viewportW, float viewportH,
             float x0, float y0, float x1, float y1);

    // Pins (or releases) a particle. Fixed particles never move.
    void setFixed(int row, int col, bool fixed);

    // Advances the simulation by `frameDt` seconds, split into `substeps`.
    void update(float frameDt, int substeps,
                const SphereCollider &sphere, const PlatformCollider &platform);

    // Rebuilds the render mesh from the current positions (a compute pass).
    // Triangles with an edge longer than maxEdgeLength (torn) are hidden.
    void buildMesh(float maxEdgeLength);

    // Draws the last built mesh. For shaders, vertex attribute 0 = (position, u)
    // and 1 = (normal, v), with (u, v) the rest-state cloth coordinates in
    // metres. With fixedFunction, uses the legacy vertex and normal arrays.
    void drawMesh(bool fixedFunction = false) const;

    // Copy particle positions (current, or the initial rest state) back to the
    // CPU as x,y,z,w quadruples. Slow: for tests and debugging only.
    void readPositions(std::vector<float> &out) const;
    void readRestPositions(std::vector<float> &out) const;

    ClothParams &getParams() { return params; }

private:
    int rows, cols;
    int numParticles;
    int numQuads;

    ClothParams params;
    Vec3 wind;
    float mass; // per particle
    float thickness;
    float spacing;

    int grabIndex = -1;
    Vec3 grabFrom = {0, 0, 0}; // target at the start of the next update
    Vec3 grabTo = {0, 0, 0};   // latest target

    // Ping-pong state. Positions and velocities flip independently, so each
    // has its own index of the buffer holding the latest values.
    GLuint posBuf[2];
    GLuint velBuf[2];
    int posCur;
    int velCur;
    GLuint prevBuf; // positions at the start of the substep (for velocity)

    GLuint initPosBuf; // rest-state positions, used to derive spring rest lengths
    GLuint brokenBuf;  // per-particle bitmask of torn springs
    GLuint grabOffsetBuf; // per-particle offset from the grab point; w = 1 if grabbed
    GLuint vertexBuf;  // render output: 6 vertices per quad, {vec4 pos, vec4 normal}

    // Self-collision spatial hash: fixed-size buckets of particle indices.
    GLuint hashCountBuf;
    GLuint hashItemsBuf;
    GLuint hashTableSize;

    GLuint predictProgram;
    GLuint solveProgram;
    GLuint stretchProgram;
    GLuint cutProgram;
    GLuint meshProgram;
    GLuint hashProgram;
    GLuint selfProgram;

    void selfCollide();
    void readBuffer(GLuint buf, std::vector<float> &out) const;
};

#endif
