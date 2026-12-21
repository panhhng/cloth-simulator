#include "GpuCloth.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace
{
const int LOCAL_SIZE = 16;

// ---------------------------------------------------------------------------
// Simulation step: one thread per particle.
// Mirrors Cloth::update / SpringDamper::computeForce /
// Triangle::computeAerodynamicForce, but gathers forces per particle instead
// of scattering them per spring / triangle, so no atomics are needed.
// ---------------------------------------------------------------------------
const char *STEP_SRC = R"GLSL(
#version 430
layout(local_size_x = 16, local_size_y = 16) in;

layout(std430, binding = 0) readonly  buffer PosIn   { vec4 posIn[];   }; // xyz = pos, w = 1 if fixed
layout(std430, binding = 1) readonly  buffer VelIn   { vec4 velIn[];   };
layout(std430, binding = 2) writeonly buffer PosOut  { vec4 posOut[];  };
layout(std430, binding = 3) writeonly buffer VelOut  { vec4 velOut[];  };
layout(std430, binding = 4) readonly  buffer InitPos { vec4 initPos[]; };
layout(std430, binding = 5)           buffer Broken  { uint broken[];  };

uniform int   uRows;
uniform int   uCols;
uniform float uDt;
uniform float uMass;
uniform vec3  uGravity;
uniform vec3  uKs;      // structural, shear, bend
uniform float uKd;
uniform vec3  uWind;
uniform float uAirDensity;
uniform float uDrag;

uniform int   uSphereOn;
uniform vec3  uSphereCenter;
uniform vec3  uSphereParams;   // radius, offset, friction
uniform int   uPlatformOn;
uniform vec3  uPlatformParams; // y, offset, friction

// Neighbour offsets as (row, col). Opposite directions are k and k ^ 1.
// 0..3 structural, 4..7 shear, 8..11 bend.
const ivec2 OFFS[12] = ivec2[12](
    ivec2( 0,  1), ivec2( 0, -1), ivec2( 1,  0), ivec2(-1,  0),
    ivec2( 1,  1), ivec2(-1, -1), ivec2( 1, -1), ivec2(-1,  1),
    ivec2( 0,  2), ivec2( 0, -2), ivec2( 2,  0), ivec2(-2,  0));

int idx(int r, int c) { return r * uCols + c; }

vec3 springForce(int self, int other, vec3 vSelf, float ks, float kd, int k, inout uint mask)
{
    if ((mask & (1u << k)) != 0u) return vec3(0.0);

    // Measure from the lower index to the higher one so both endpoints
    // compute bit-identical lengths and agree on when the spring tears.
    int a = min(self, other);
    int b = max(self, other);
    vec3 d = posIn[b].xyz - posIn[a].xyz;
    float len = length(d);
    if (len == 0.0) return vec3(0.0);

    float restLen = length(initPos[b].xyz - initPos[a].xyz);

    if (len > restLen * 2.0)
    {
        mask |= (1u << k);
        return vec3(0.0);
    }

    vec3 dir = d / len;
    if (self == b) dir = -dir; // now points from self towards other

    float maxLen = restLen * 1.25;
    if (len > maxLen)
    {
        return dir * (ks * (maxLen - restLen));
    }

    vec3 vOther = velIn[other].xyz;
    // Damping opposes the rate of stretch: (vOther - vSelf) . dir > 0 when the
    // spring is lengthening, which must pull self towards other.
    // (The original SpringDamper.cpp had this reversed, which injects energy.)
    float magnitude = ks * (len - restLen) + kd * dot(vOther - vSelf, dir);
    return dir * magnitude;
}

vec3 triForce(int a, int b, int c)
{
    vec3 pa = posIn[a].xyz;
    vec3 cr = cross(posIn[b].xyz - pa, posIn[c].xyz - pa);
    float crLen = length(cr);
    if (crLen == 0.0) return vec3(0.0);

    vec3 n = cr / crLen;
    float area = 0.5 * crLen;

    vec3 surfaceVel = (velIn[a].xyz + velIn[b].xyz + velIn[c].xyz) / 3.0;
    vec3 relVel = surfaceVel - uWind;

    // Drag along the normal, opposing the normal component of the relative
    // velocity whichever way the triangle faces:
    //   f = -1/2 rho |v|^2 Cd (area * (v.n)/|v|) n  =  -1/2 rho Cd area |v| (v.n) n
    // (The original Triangle.cpp used abs(v.n) and skipped one side, so for
    // triangles facing away from the motion it pushed the cloth *along* its
    // motion, making it fall faster than gravity.)
    float dp = dot(n, relVel);
    float relLen = length(relVel);
    float magnitude = -0.5 * uAirDensity * uDrag * area * relLen * dp;
    return n * magnitude / 3.0;
}

bool quadValid(int i, int j) { return i >= 0 && j >= 0 && i < uRows - 1 && j < uCols - 1; }

// Quad (i, j) is split into T0 = (i,j) (i,j+1) (i+1,j)
//                      and T1 = (i,j+1) (i+1,j+1) (i+1,j), as in Cloth::initTris.
vec3 t0(int i, int j) { return quadValid(i, j) ? triForce(idx(i, j), idx(i, j + 1), idx(i + 1, j)) : vec3(0.0); }
vec3 t1(int i, int j) { return quadValid(i, j) ? triForce(idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)) : vec3(0.0); }

void main()
{
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (r >= uRows || c >= uCols) return;

    int self = idx(r, c);
    vec4 p4 = posIn[self];
    vec3 p = p4.xyz;
    vec3 v = velIn[self].xyz;
    bool isFixed = p4.w != 0.0;

    vec3 force = uGravity * uMass;

    uint mask = broken[self];
    for (int k = 0; k < 12; k++)
    {
        int rr = r + OFFS[k].x;
        int cc = c + OFFS[k].y;
        if (rr < 0 || cc < 0 || rr >= uRows || cc >= uCols) continue;

        float ks = (k < 4) ? uKs.x : (k < 8) ? uKs.y : uKs.z;
        force += springForce(self, idx(rr, cc), v, ks, uKd, k, mask);
    }
    broken[self] = mask;

    // The six triangles that touch this particle.
    force += t0(r, c) + t0(r, c - 1) + t0(r - 1, c)
           + t1(r, c - 1) + t1(r - 1, c - 1) + t1(r - 1, c);

    if (!isFixed)
    {
        v += force * (1.0 / uMass) * uDt;
        p += v * uDt;
    }

    if (uPlatformOn != 0)
    {
        float floorY = uPlatformParams.x + uPlatformParams.y;
        if (p.y < floorY)
        {
            p.y = floorY;
            if (v.y < 0.0) v.y = 0.0;
            v.xz *= (1.0 - uPlatformParams.z);
        }
    }

    if (uSphereOn != 0)
    {
        vec3 dir = p - uSphereCenter;
        float dist = length(dir);
        float limit = uSphereParams.x + uSphereParams.y;
        if (dist < limit && dist > 0.0)
        {
            vec3 n = dir / dist;
            p = uSphereCenter + n * limit;

            float vn = dot(v, n);
            vec3 vNormal = n * vn;
            vec3 vTangent = v - vNormal;
            if (vn < 0.0) vNormal = vec3(0.0);

            v = vNormal + (1.0 - uSphereParams.z) * vTangent;
        }
    }

    posOut[self] = vec4(p, p4.w);
    velOut[self] = vec4(v, 0.0);
}
)GLSL";

// ---------------------------------------------------------------------------
// Mesh build: one thread per quad, writes 6 vertices with flat normals.
// Triangles with an over-stretched edge collapse to a point so they are not
// drawn (the same test as isTriangleValid in the old renderer).
// ---------------------------------------------------------------------------
const char *MESH_SRC = R"GLSL(
#version 430
layout(local_size_x = 16, local_size_y = 16) in;

struct Vertex { vec4 pos; vec4 normal; };

layout(std430, binding = 0) readonly  buffer Pos  { vec4 pos[]; };
layout(std430, binding = 6) writeonly buffer Mesh { Vertex verts[]; };

uniform int   uRows;
uniform int   uCols;
uniform float uMaxEdge;

vec3 P(int r, int c) { return pos[r * uCols + c].xyz; }

// Smooth per-vertex normal from central differences across the grid
// (one-sided at the border). Same winding as the triangles below.
vec3 vertexNormal(ivec2 rc)
{
    int r = rc.x, c = rc.y;
    vec3 dc = P(r, min(c + 1, uCols - 1)) - P(r, max(c - 1, 0));
    vec3 dr = P(min(r + 1, uRows - 1), c) - P(max(r - 1, 0), c);
    vec3 n = cross(dc, dr);
    float len = length(n);
    return len > 0.0 ? n / len : vec3(0.0, 1.0, 0.0);
}

void emitTri(int base, ivec2 ia, ivec2 ib, ivec2 ic)
{
    vec3 a = P(ia.x, ia.y), b = P(ib.x, ib.y), c = P(ic.x, ic.y);
    vec3 na = vertexNormal(ia), nb = vertexNormal(ib), nc = vertexNormal(ic);

    bool ok = distance(a, b) < uMaxEdge && distance(b, c) < uMaxEdge && distance(c, a) < uMaxEdge;
    if (!ok) { b = a; c = a; } // collapse torn triangles so they are not drawn

    verts[base + 0] = Vertex(vec4(a, 1.0), vec4(na, 0.0));
    verts[base + 1] = Vertex(vec4(b, 1.0), vec4(nb, 0.0));
    verts[base + 2] = Vertex(vec4(c, 1.0), vec4(nc, 0.0));
}

void main()
{
    int j = int(gl_GlobalInvocationID.x);
    int i = int(gl_GlobalInvocationID.y);
    if (i >= uRows - 1 || j >= uCols - 1) return;

    ivec2 tl = ivec2(i, j);
    ivec2 tr = ivec2(i, j + 1);
    ivec2 bl = ivec2(i + 1, j);
    ivec2 br = ivec2(i + 1, j + 1);

    int base = (i * (uCols - 1) + j) * 6;
    emitTri(base,     tl, tr, bl);
    emitTri(base + 3, tr, br, bl);
}
)GLSL";

GLuint compileCompute(const char *src, const char *name)
{
    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);

    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok)
    {
        char log[4096];
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Failed to compile %s compute shader:\n%s\n", name, log);
        std::exit(1);
    }

    GLuint program = glCreateProgram();
    glAttachShader(program, shader);
    glLinkProgram(program);
    glDeleteShader(shader);

    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok)
    {
        char log[4096];
        glGetProgramInfoLog(program, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Failed to link %s compute program:\n%s\n", name, log);
        std::exit(1);
    }

    return program;
}

GLuint makeBuffer(GLsizeiptr size, const void *data)
{
    GLuint buf;
    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, size, data, GL_DYNAMIC_COPY);
    return buf;
}

GLuint groupsFor(int n)
{
    return (GLuint)((n + LOCAL_SIZE - 1) / LOCAL_SIZE);
}
} // namespace

GpuCloth::GpuCloth(int r, int c, const Vec3 &startPos, float dist, const ClothParams &p)
    : rows(r), cols(c),
      numParticles(r * c),
      numQuads((r - 1) * (c - 1)),
      params(p),
      wind{1.5f, 0.0f, -1.0f}, // light horizontal breeze, m/s
      mass(p.arealDensity * dist * dist),
      current(0)
{
    // Jittered grid like Cloth::initParticles, with the jitter scaled to the
    // spacing so finer grids don't start out crumpled.
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> jitter(-1.0f, 1.0f);

    std::vector<float> pos(numParticles * 4);
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            float *p = &pos[(i * cols + j) * 4];
            p[0] = startPos.x + j * dist + jitter(rng) * dist * 0.2f;
            p[1] = startPos.y + jitter(rng) * dist * 0.2f;
            p[2] = startPos.z - i * dist + jitter(rng) * dist * 0.02f;
            p[3] = 0.0f; // not fixed
        }
    }

    std::vector<float> vel(numParticles * 4, 0.0f);
    std::vector<GLuint> broken(numParticles, 0u);

    for (int k = 0; k < 2; k++)
    {
        posBuf[k] = makeBuffer(pos.size() * sizeof(float), pos.data());
        velBuf[k] = makeBuffer(vel.size() * sizeof(float), vel.data());
    }
    initPosBuf = makeBuffer(pos.size() * sizeof(float), pos.data());
    brokenBuf = makeBuffer(broken.size() * sizeof(GLuint), broken.data());
    vertexBuf = makeBuffer((GLsizeiptr)numQuads * 6 * 8 * sizeof(float), nullptr);

    stepProgram = compileCompute(STEP_SRC, "cloth step");
    meshProgram = compileCompute(MESH_SRC, "cloth mesh");
}

GpuCloth::~GpuCloth()
{
    glDeleteBuffers(2, posBuf);
    glDeleteBuffers(2, velBuf);
    glDeleteBuffers(1, &initPosBuf);
    glDeleteBuffers(1, &brokenBuf);
    glDeleteBuffers(1, &vertexBuf);
    glDeleteProgram(stepProgram);
    glDeleteProgram(meshProgram);
}

void GpuCloth::setFixed(int row, int col, bool fixed)
{
    float w = fixed ? 1.0f : 0.0f;
    GLintptr offset = (GLintptr)((row * cols + col) * 4 + 3) * sizeof(float);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, posBuf[current]);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, offset, sizeof(float), &w);
}

void GpuCloth::update(float delta, int substeps,
                      const SphereCollider &sphere, const PlatformCollider &platform)
{
    glUseProgram(stepProgram);

    glUniform1i(glGetUniformLocation(stepProgram, "uRows"), rows);
    glUniform1i(glGetUniformLocation(stepProgram, "uCols"), cols);
    glUniform1f(glGetUniformLocation(stepProgram, "uDt"), delta);
    glUniform1f(glGetUniformLocation(stepProgram, "uMass"), mass);
    glUniform3f(glGetUniformLocation(stepProgram, "uGravity"), 0.0f, params.gravity, 0.0f);
    glUniform3f(glGetUniformLocation(stepProgram, "uKs"), params.structuralKs, params.shearKs, params.bendKs);
    glUniform1f(glGetUniformLocation(stepProgram, "uKd"), params.damping);
    glUniform3f(glGetUniformLocation(stepProgram, "uWind"), wind.x, wind.y, wind.z);
    glUniform1f(glGetUniformLocation(stepProgram, "uAirDensity"), params.airDensity);
    glUniform1f(glGetUniformLocation(stepProgram, "uDrag"), params.drag);

    glUniform1i(glGetUniformLocation(stepProgram, "uSphereOn"), sphere.enabled ? 1 : 0);
    glUniform3f(glGetUniformLocation(stepProgram, "uSphereCenter"),
                sphere.center.x, sphere.center.y, sphere.center.z);
    glUniform3f(glGetUniformLocation(stepProgram, "uSphereParams"),
                sphere.radius, sphere.offset, sphere.friction);
    glUniform1i(glGetUniformLocation(stepProgram, "uPlatformOn"), platform.enabled ? 1 : 0);
    glUniform3f(glGetUniformLocation(stepProgram, "uPlatformParams"),
                platform.y, platform.offset, platform.friction);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, initPosBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, brokenBuf);

    for (int s = 0; s < substeps; s++)
    {
        int next = 1 - current;
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, posBuf[current]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, velBuf[current]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, posBuf[next]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, velBuf[next]);

        glDispatchCompute(groupsFor(cols), groupsFor(rows), 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        current = next;
    }

    glUseProgram(0);
}

void GpuCloth::draw(float maxEdgeLength)
{
    glUseProgram(meshProgram);
    glUniform1i(glGetUniformLocation(meshProgram, "uRows"), rows);
    glUniform1i(glGetUniformLocation(meshProgram, "uCols"), cols);
    glUniform1f(glGetUniformLocation(meshProgram, "uMaxEdge"), maxEdgeLength);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, posBuf[current]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, vertexBuf);

    glDispatchCompute(groupsFor(cols - 1), groupsFor(rows - 1), 1);
    glMemoryBarrier(GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT);
    glUseProgram(0);

    // Draw straight from the GPU buffer with the fixed-function pipeline,
    // so the existing lighting / glColor setup keeps working.
    const GLsizei stride = 8 * sizeof(float);
    glBindBuffer(GL_ARRAY_BUFFER, vertexBuf);
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_NORMAL_ARRAY);
    glVertexPointer(3, GL_FLOAT, stride, (const void *)0);
    glNormalPointer(GL_FLOAT, stride, (const void *)(4 * sizeof(float)));

    glDrawArrays(GL_TRIANGLES, 0, numQuads * 6);

    glDisableClientState(GL_NORMAL_ARRAY);
    glDisableClientState(GL_VERTEX_ARRAY);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}
