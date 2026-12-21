#include "GpuCloth.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace
{
const int LOCAL_SIZE = 16;

// ---------------------------------------------------------------------------
// Shared by the predict and solve passes.
// ---------------------------------------------------------------------------
const char *SIM_COMMON = R"GLSL(
layout(local_size_x = 16, local_size_y = 16) in;

uniform int   uRows;
uniform int   uCols;
uniform float uDt;      // substep length
uniform float uMass;    // per particle
// Grabbing moves a small patch of particles rigidly with the mouse:
// grabOffset[i].xyz is particle i's offset from the grab point, w = 1 if it
// belongs to the patch. Spreading the pull over a patch keeps it from tearing.
layout(std430, binding = 10) readonly buffer GrabOffset { vec4 grabOffset[]; };
uniform int   uGrabActive;
uniform vec3  uGrabPos;

bool grabbed(int i) { return uGrabActive != 0 && grabOffset[i].w != 0.0; }

int idx(int r, int c) { return r * uCols + c; }

// Neighbour offsets as (row, col). Opposite directions are k and k ^ 1.
// 0..3 structural (stretch), 4..7 shear, 8..11 bend.
const ivec2 OFFS[12] = ivec2[12](
    ivec2( 0,  1), ivec2( 0, -1), ivec2( 1,  0), ivec2(-1,  0),
    ivec2( 1,  1), ivec2(-1, -1), ivec2( 1, -1), ivec2(-1,  1),
    ivec2( 0,  2), ivec2( 0, -2), ivec2( 2,  0), ivec2(-2,  0));
)GLSL";

// ---------------------------------------------------------------------------
// Pass 1, predict: one thread per particle. Applies gravity and aerodynamic
// drag (gathered from the 6 triangles touching the particle), then moves the
// particle along its new velocity. Remembers where it started in `prev`.
// ---------------------------------------------------------------------------
const char *PREDICT_SRC = R"GLSL(
layout(std430, binding = 0) readonly  buffer PosIn  { vec4 posIn[];  }; // xyz = pos, w = 1 if fixed
layout(std430, binding = 1) readonly  buffer VelIn  { vec4 velIn[];  };
layout(std430, binding = 2) writeonly buffer PosOut { vec4 posOut[]; };
layout(std430, binding = 3) writeonly buffer VelOut { vec4 velOut[]; };
layout(std430, binding = 9) writeonly buffer Prev   { vec4 prev[];   };

uniform vec3  uGravity;
uniform vec3  uWind;
uniform float uAirDensity;
uniform float uDrag;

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
    float dp = dot(n, relVel);
    float relLen = length(relVel);
    float magnitude = -0.5 * uAirDensity * uDrag * area * relLen * dp;
    return n * magnitude / 3.0;
}

bool quadValid(int i, int j) { return i >= 0 && j >= 0 && i < uRows - 1 && j < uCols - 1; }

// Quad (i, j) is split into T0 = (i,j) (i,j+1) (i+1,j)
//                      and T1 = (i,j+1) (i+1,j+1) (i+1,j).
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

    prev[self] = p4;

    if (grabbed(self))
    {
        p = uGrabPos + grabOffset[self].xyz;
    }
    else if (p4.w == 0.0)
    {
        vec3 force = uGravity * uMass
                   + t0(r, c) + t0(r, c - 1) + t0(r - 1, c)
                   + t1(r, c - 1) + t1(r - 1, c - 1) + t1(r - 1, c);
        v += force * (uDt / uMass);
        p += v * uDt;
    }
    else
    {
        v = vec3(0.0);
    }

    posOut[self] = vec4(p, p4.w);
    velOut[self] = vec4(v, 0.0);
}
)GLSL";

// ---------------------------------------------------------------------------
// Pass 2a, stretch (Gauss-Seidel): one thread per structural constraint of one
// colour. Constraints of the same colour share no particle (horizontal springs
// alternate by column, vertical ones by row), so each thread can move both
// endpoints in place. Four dispatches - 2 directions x 2 colours - cover every
// structural spring, each seeing the corrections of the previous ones. This
// converges much faster than the Jacobi pass, which is why stretch uses it.
// ---------------------------------------------------------------------------
const char *STRETCH_SRC = R"GLSL(
layout(std430, binding = 0)           buffer Pos     { vec4 pos[];     };
layout(std430, binding = 4) readonly  buffer InitPos { vec4 initPos[]; };
layout(std430, binding = 5)           buffer Broken  { uint broken[];  };

uniform ivec2 uOff;    // (0,1) horizontal or (1,0) vertical
uniform int   uColor;  // 0 or 1
uniform float uCompliance;
uniform float uTearFactor;

void main()
{
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    int rr = r + uOff.x;
    int cc = c + uOff.y;
    if (rr >= uRows || cc >= uCols) return;
    if (((uOff.y == 1 ? c : r) & 1) != uColor) return;

    int a = idx(r, c);
    int b = idx(rr, cc);
    int k = (uOff.y == 1) ? 0 : 2; // direction bit from a to b; b to a is k ^ 1
    if ((broken[a] & (1u << k)) != 0u) return;

    vec4 pa = pos[a];
    vec4 pb = pos[b];
    vec3 d = pb.xyz - pa.xyz;
    float len = length(d);
    float restLen = length(initPos[b].xyz - initPos[a].xyz);

    if (len > restLen * uTearFactor)
    {
        atomicOr(broken[a], 1u << k);
        atomicOr(broken[b], 1u << (k ^ 1));
        return;
    }
    if (len < 1e-9) return;

    float wa = (pa.w != 0.0 || grabbed(a)) ? 0.0 : 1.0 / uMass;
    float wb = (pb.w != 0.0 || grabbed(b)) ? 0.0 : 1.0 / uMass;
    float alpha = uCompliance / (uDt * uDt);
    if (wa + wb == 0.0) return;

    vec3 n = d / len;
    float dLambda = -(len - restLen) / (wa + wb + alpha);
    pos[a] = vec4(pa.xyz - wa * dLambda * n, pa.w);
    pos[b] = vec4(pb.xyz + wb * dLambda * n, pb.w);
}
)GLSL";

// ---------------------------------------------------------------------------
// Pass 2b, solve: one Jacobi iteration over the XPBD distance constraints.
// Each particle sums the corrections of its own 12 constraints, reading the
// neighbours' positions from the previous iteration (ping-pong), so threads
// never race. The final iteration also resolves the ball and floor and sets
// velocity = (position - start of substep) / dt.
// ---------------------------------------------------------------------------
const char *SOLVE_SRC = R"GLSL(
layout(std430, binding = 0) readonly  buffer PosIn   { vec4 posIn[];   };
layout(std430, binding = 2) writeonly buffer PosOut  { vec4 posOut[];  };
layout(std430, binding = 3)           buffer Vel     { vec4 vel[];     }; // written in the final pass only
layout(std430, binding = 4) readonly  buffer InitPos { vec4 initPos[]; };
layout(std430, binding = 5)           buffer Broken  { uint broken[];  };
layout(std430, binding = 9) readonly  buffer Prev    { vec4 prev[];    };

uniform vec3  uCompliance; // stretch, shear, bend (m/N)
uniform float uJacobiScale;
uniform float uTearFactor;
uniform int   uFinal;
uniform int   uFirstK; // 4 = skip the structural springs (solved by the stretch pass)

uniform int   uSphereOn;
uniform vec3  uSphereCenter;
uniform vec3  uSphereParams;   // radius, offset, friction rate
uniform int   uPlatformOn;
uniform vec3  uPlatformParams; // y, offset, friction rate

void main()
{
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (r >= uRows || c >= uCols) return;

    int self = idx(r, c);
    vec4 p4 = posIn[self];
    vec3 p = p4.xyz;
    bool isFixed = p4.w != 0.0;
    bool isGrabbed = grabbed(self);
    float wSelf = (isFixed || isGrabbed) ? 0.0 : 1.0 / uMass;

    if (wSelf != 0.0)
    {
        vec3 corr = vec3(0.0);
        uint mask = broken[self];

        for (int k = uFirstK; k < 12; k++)
        {
            if ((mask & (1u << k)) != 0u) continue;

            int rr = r + OFFS[k].x;
            int cc = c + OFFS[k].y;
            if (rr < 0 || cc < 0 || rr >= uRows || cc >= uCols) continue;
            int other = idx(rr, cc);

            // Measure from the lower index to the higher one so both endpoints
            // compute bit-identical lengths and agree on when a spring tears.
            int a = min(self, other);
            int b = max(self, other);
            vec3 d = posIn[b].xyz - posIn[a].xyz;
            float len = length(d);
            float restLen = length(initPos[b].xyz - initPos[a].xyz);

            if (len > restLen * uTearFactor)
            {
                mask |= (1u << k);
                continue;
            }
            if (len < 1e-9) continue;

            // Gradient of C = |x_self - x_other| - rest with respect to x_self.
            vec3 n = d / len;
            if (self == a) n = -n;

            float wOther = (posIn[other].w != 0.0 || grabbed(other)) ? 0.0 : 1.0 / uMass;
            float compliance = (k < 4) ? uCompliance.x : (k < 8) ? uCompliance.y : uCompliance.z;
            float alpha = compliance / (uDt * uDt);

            float dLambda = -(len - restLen) / (wSelf + wOther + alpha);
            corr += wSelf * dLambda * n;
        }

        broken[self] = mask;
        p += uJacobiScale * corr;
    }

    if (uFinal != 0)
    {
        bool onFloor = false;
        bool onSphere = false;
        vec3 sphereN = vec3(0.0);

        if (wSelf != 0.0 && uPlatformOn != 0)
        {
            float floorY = uPlatformParams.x + uPlatformParams.y;
            if (p.y < floorY)
            {
                p.y = floorY;
                onFloor = true;
            }
        }

        if (wSelf != 0.0 && uSphereOn != 0)
        {
            vec3 dir = p - uSphereCenter;
            float dist = length(dir);
            float limit = uSphereParams.x + uSphereParams.y;
            if (dist < limit && dist > 0.0)
            {
                sphereN = dir / dist;
                p = uSphereCenter + sphereN * limit;
                onSphere = true;
            }
        }

        vec3 v = (isFixed && !isGrabbed) ? vec3(0.0) : (p - prev[self].xyz) / uDt;

        if (onFloor)
        {
            if (v.y < 0.0) v.y = 0.0;
            v.xz *= exp(-uPlatformParams.z * uDt);
        }
        if (onSphere)
        {
            float vn = dot(v, sphereN);
            vec3 vNormal = sphereN * max(vn, 0.0);
            vec3 vTangent = v - sphereN * vn;
            v = vNormal + vTangent * exp(-uSphereParams.z * uDt);
        }

        vel[self] = vec4(v, 0.0);
    }

    posOut[self] = vec4(p, p4.w);
}
)GLSL";

// ---------------------------------------------------------------------------
// Cut: one thread per particle. Marks as broken every spring of the particle
// whose screen-space projection crosses the cut segment. Both endpoints test
// the spring with the same (lower index, higher index) order, so they agree.
// ---------------------------------------------------------------------------
const char *CUT_SRC = R"GLSL(
layout(std430, binding = 0) readonly buffer Pos    { vec4 pos[];    };
layout(std430, binding = 5)          buffer Broken { uint broken[]; };

uniform mat4 uViewProj;
uniform vec2 uViewport;
uniform vec4 uSegment; // x0, y0, x1, y1 in pixels, y up

bool toScreen(vec3 p, out vec2 s)
{
    vec4 c = uViewProj * vec4(p, 1.0);
    s = (c.xy / c.w * 0.5 + 0.5) * uViewport;
    return c.w > 0.0;
}

float cross2(vec2 a, vec2 b) { return a.x * b.y - a.y * b.x; }

bool segmentsCross(vec2 p1, vec2 p2, vec2 q1, vec2 q2)
{
    vec2 r = p2 - p1, s = q2 - q1;
    float d = cross2(r, s);
    if (abs(d) < 1e-9) return false;
    float t = cross2(q1 - p1, s) / d;
    float u = cross2(q1 - p1, r) / d;
    return t >= 0.0 && t <= 1.0 && u >= 0.0 && u <= 1.0;
}

void main()
{
    int c = int(gl_GlobalInvocationID.x);
    int r = int(gl_GlobalInvocationID.y);
    if (r >= uRows || c >= uCols) return;

    int self = idx(r, c);
    uint mask = broken[self];

    for (int k = 0; k < 12; k++)
    {
        int rr = r + OFFS[k].x;
        int cc = c + OFFS[k].y;
        if (rr < 0 || cc < 0 || rr >= uRows || cc >= uCols) continue;
        int other = idx(rr, cc);

        vec2 sa, sb;
        bool okA = toScreen(pos[min(self, other)].xyz, sa);
        bool okB = toScreen(pos[max(self, other)].xyz, sb);
        if (okA && okB && segmentsCross(sa, sb, uSegment.xy, uSegment.zw))
        {
            mask |= 1u << k;
        }
    }

    broken[self] = mask;
}
)GLSL";

// ---------------------------------------------------------------------------
// Mesh build: one thread per quad, writes 6 vertices with smooth normals.
// pos.w and normal.w carry the (u, v) texture coordinates: the particle's
// rest-state position on the cloth, in metres.
// Triangles with an over-stretched edge collapse to a point so they are not
// drawn (the same test as isTriangleValid in the old renderer).
// ---------------------------------------------------------------------------
const char *MESH_SRC = R"GLSL(
layout(local_size_x = 16, local_size_y = 16) in;

struct Vertex { vec4 pos; vec4 normal; };

layout(std430, binding = 0) readonly  buffer Pos  { vec4 pos[]; };
layout(std430, binding = 6) writeonly buffer Mesh { Vertex verts[]; };
layout(std430, binding = 5) readonly  buffer Broken { uint broken[]; };

uniform int   uRows;
uniform int   uCols;
uniform float uMaxEdge;
uniform float uSpacing;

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

// True if the spring from particle rc in neighbour direction k is broken
// (k as in the solver: 0 = +col, 2 = +row, 6 = +row -col).
bool isBroken(ivec2 rc, int k) { return (broken[rc.x * uCols + rc.y] & (1u << k)) != 0u; }

void emitTri(int base, ivec2 ia, ivec2 ib, ivec2 ic, bool edgeBroken)
{
    vec3 a = P(ia.x, ia.y), b = P(ib.x, ib.y), c = P(ic.x, ic.y);
    vec3 na = vertexNormal(ia), nb = vertexNormal(ib), nc = vertexNormal(ic);

    bool ok = !edgeBroken &&
              distance(a, b) < uMaxEdge && distance(b, c) < uMaxEdge && distance(c, a) < uMaxEdge;
    if (!ok) { b = a; c = a; } // collapse torn triangles so they are not drawn

    vec2 ta = vec2(ia.y, ia.x) * uSpacing;
    vec2 tb = vec2(ib.y, ib.x) * uSpacing;
    vec2 tc = vec2(ic.y, ic.x) * uSpacing;

    verts[base + 0] = Vertex(vec4(a, ta.x), vec4(na, ta.y));
    verts[base + 1] = Vertex(vec4(b, tb.x), vec4(nb, tb.y));
    verts[base + 2] = Vertex(vec4(c, tc.x), vec4(nc, tc.y));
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
    // Each triangle is hidden as soon as one of its three edges is cut or torn.
    bool diag = isBroken(tr, 6); // tr - bl, shared by both triangles
    emitTri(base,     tl, tr, bl, diag || isBroken(tl, 0) || isBroken(tl, 2));
    emitTri(base + 3, tr, br, bl, diag || isBroken(tr, 2) || isBroken(bl, 0));
}
)GLSL";

// ---------------------------------------------------------------------------
// Self-collision, pass 1: bucket every particle into a spatial hash grid whose
// cells are `thickness` wide. Each bucket holds up to BUCKET_SIZE indices.
// ---------------------------------------------------------------------------
const char *HASH_COMMON = R"GLSL(
const uint BUCKET_SIZE = 16u;
uniform float uCellSize;
uniform uint  uTableMask;

ivec3 cellOf(vec3 p) { return ivec3(floor(p / uCellSize)); }

uint hashCell(ivec3 c)
{
    return ((uint(c.x) * 73856093u) ^ (uint(c.y) * 19349663u) ^ (uint(c.z) * 83492791u)) & uTableMask;
}
)GLSL";

const char *HASH_SRC = R"GLSL(
layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly  buffer Pos   { vec4 pos[];       };
layout(std430, binding = 7)           buffer Count { uint cellCount[]; };
layout(std430, binding = 8) writeonly buffer Items { uint cellItems[]; };

uniform int uNum;

void main()
{
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(uNum)) return;

    uint b = hashCell(cellOf(pos[i].xyz));
    uint slot = atomicAdd(cellCount[b], 1u);
    if (slot < BUCKET_SIZE) cellItems[b * BUCKET_SIZE + slot] = i;
}
)GLSL";

// ---------------------------------------------------------------------------
// Self-collision, pass 2: push apart particles from different parts of the
// cloth that are closer than `thickness`, and cancel their approach velocity.
// Grid neighbours within 2 rows/cols are skipped: springs already handle them.
// Each particle of a pair moves half the overlap, so the result is symmetric.
// ---------------------------------------------------------------------------
const char *SELF_SRC = R"GLSL(
layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly  buffer PosIn  { vec4 posIn[];     };
layout(std430, binding = 1) readonly  buffer VelIn  { vec4 velIn[];     };
layout(std430, binding = 2) writeonly buffer PosOut { vec4 posOut[];    };
layout(std430, binding = 3) writeonly buffer VelOut { vec4 velOut[];    };
layout(std430, binding = 7) readonly  buffer Count  { uint cellCount[]; };
layout(std430, binding = 8) readonly  buffer Items  { uint cellItems[]; };

uniform int   uNum;
uniform int   uCols;
uniform float uThickness;
uniform float uFriction;
uniform int   uGrabActive;
layout(std430, binding = 10) readonly buffer GrabOffset { vec4 grabOffset[]; };

void main()
{
    int i = int(gl_GlobalInvocationID.x);
    if (i >= uNum) return;

    vec4 p4 = posIn[i];
    vec3 p = p4.xyz;
    vec3 v = velIn[i].xyz;

    bool isGrabbed = uGrabActive != 0 && grabOffset[i].w != 0.0;
    if (p4.w == 0.0 && !isGrabbed) // fixed and grabbed particles don't move
    {
        int r = i / uCols, c = i % uCols;
        ivec3 base = cellOf(p);
        vec3 corr = vec3(0.0);
        vec3 dv = vec3(0.0);

        for (int dz = -1; dz <= 1; dz++)
        for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
        {
            ivec3 cell = base + ivec3(dx, dy, dz);
            uint b = hashCell(cell);
            uint n = min(cellCount[b], BUCKET_SIZE);

            for (uint s = 0u; s < n; s++)
            {
                int j = int(cellItems[b * BUCKET_SIZE + s]);
                if (j == i) continue;
                if (abs(j / uCols - r) <= 2 && abs(j % uCols - c) <= 2) continue;

                vec3 pj = posIn[j].xyz;
                if (cellOf(pj) != cell) continue; // another cell sharing this bucket

                vec3 d = p - pj;
                float dist = length(d);
                if (dist >= uThickness || dist < 1e-7) continue;

                vec3 nrm = d / dist;
                corr += nrm * (uThickness - dist) * 0.5;

                vec3 vrel = v - velIn[j].xyz;
                float vn = dot(vrel, nrm);
                if (vn < 0.0)
                {
                    vec3 vt = vrel - nrm * vn;
                    dv -= nrm * vn * 0.5 + vt * uFriction * 0.5;
                }
            }
        }

        // Limit the push in dense piles so many contacts can't overshoot.
        float maxCorr = uThickness * 0.5;
        float cl = length(corr);
        if (cl > maxCorr) corr *= maxCorr / cl;

        p += corr;
        v += dv;
    }

    posOut[i] = vec4(p, p4.w);
    velOut[i] = vec4(v, 0.0);
}
)GLSL";

// `common` (optional) is inserted after the #version line.
GLuint compileCompute(const char *src, const char *name, const char *common = nullptr)
{
    const char *parts[3] = {"#version 430\n", common ? common : "", src};
    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(shader, 3, parts, nullptr);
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
      thickness(p.thickness > 0.0f ? p.thickness : dist),
      spacing(dist),
      posCur(0),
      velCur(0)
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
    prevBuf = makeBuffer(pos.size() * sizeof(float), pos.data());
    initPosBuf = makeBuffer(pos.size() * sizeof(float), pos.data());
    brokenBuf = makeBuffer(broken.size() * sizeof(GLuint), broken.data());
    grabOffsetBuf = makeBuffer(vel.size() * sizeof(float), vel.data()); // zeros: nothing grabbed
    vertexBuf = makeBuffer((GLsizeiptr)numQuads * 6 * 8 * sizeof(float), nullptr);

    // Hash table: power of two, ~2 buckets per particle.
    hashTableSize = 1;
    while (hashTableSize < (GLuint)numParticles * 2) hashTableSize <<= 1;
    hashCountBuf = makeBuffer(hashTableSize * sizeof(GLuint), nullptr);
    hashItemsBuf = makeBuffer((GLsizeiptr)hashTableSize * 16 * sizeof(GLuint), nullptr);

    predictProgram = compileCompute(PREDICT_SRC, "cloth predict", SIM_COMMON);
    solveProgram = compileCompute(SOLVE_SRC, "cloth solve", SIM_COMMON);
    stretchProgram = compileCompute(STRETCH_SRC, "cloth stretch", SIM_COMMON);
    cutProgram = compileCompute(CUT_SRC, "cloth cut", SIM_COMMON);
    meshProgram = compileCompute(MESH_SRC, "cloth mesh");
    hashProgram = compileCompute(HASH_SRC, "self-collision hash", HASH_COMMON);
    selfProgram = compileCompute(SELF_SRC, "self-collision", HASH_COMMON);

    for (GLuint prog : {predictProgram, solveProgram, stretchProgram, cutProgram})
    {
        glProgramUniform1i(prog, glGetUniformLocation(prog, "uRows"), rows);
        glProgramUniform1i(prog, glGetUniformLocation(prog, "uCols"), cols);
        glProgramUniform1f(prog, glGetUniformLocation(prog, "uMass"), mass);
    }
    for (GLuint prog : {hashProgram, selfProgram})
    {
        glProgramUniform1f(prog, glGetUniformLocation(prog, "uCellSize"), thickness);
        glProgramUniform1ui(prog, glGetUniformLocation(prog, "uTableMask"), hashTableSize - 1);
        glProgramUniform1i(prog, glGetUniformLocation(prog, "uNum"), numParticles);
    }
    glProgramUniform1i(selfProgram, glGetUniformLocation(selfProgram, "uCols"), cols);
    glProgramUniform1f(selfProgram, glGetUniformLocation(selfProgram, "uThickness"), thickness);
}

GpuCloth::~GpuCloth()
{
    glDeleteBuffers(2, posBuf);
    glDeleteBuffers(2, velBuf);
    glDeleteBuffers(1, &prevBuf);
    glDeleteBuffers(1, &initPosBuf);
    glDeleteBuffers(1, &brokenBuf);
    glDeleteBuffers(1, &grabOffsetBuf);
    glDeleteBuffers(1, &vertexBuf);
    glDeleteBuffers(1, &hashCountBuf);
    glDeleteBuffers(1, &hashItemsBuf);
    glDeleteProgram(predictProgram);
    glDeleteProgram(solveProgram);
    glDeleteProgram(stretchProgram);
    glDeleteProgram(cutProgram);
    glDeleteProgram(meshProgram);
    glDeleteProgram(hashProgram);
    glDeleteProgram(selfProgram);
}

void GpuCloth::setFixed(int row, int col, bool fixed)
{
    float w = fixed ? 1.0f : 0.0f;
    GLintptr offset = (GLintptr)((row * cols + col) * 4 + 3) * sizeof(float);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, posBuf[posCur]);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, offset, sizeof(float), &w);
}

void GpuCloth::update(float frameDt, int substeps,
                      const SphereCollider &sphere, const PlatformCollider &platform)
{
    const float h = frameDt / substeps;
    const int iterations = params.iterations < 1 ? 1 : params.iterations;
    const GLint finalLoc = glGetUniformLocation(solveProgram, "uFinal");

    glProgramUniform1f(predictProgram, glGetUniformLocation(predictProgram, "uDt"), h);
    glProgramUniform3f(predictProgram, glGetUniformLocation(predictProgram, "uGravity"), 0.0f, params.gravity, 0.0f);
    glProgramUniform3f(predictProgram, glGetUniformLocation(predictProgram, "uWind"), wind.x, wind.y, wind.z);
    glProgramUniform1f(predictProgram, glGetUniformLocation(predictProgram, "uAirDensity"), params.airDensity);
    glProgramUniform1f(predictProgram, glGetUniformLocation(predictProgram, "uDrag"), params.drag);

    glProgramUniform1f(solveProgram, glGetUniformLocation(solveProgram, "uDt"), h);
    glProgramUniform3f(solveProgram, glGetUniformLocation(solveProgram, "uCompliance"),
                       params.stretchCompliance, params.shearCompliance, params.bendCompliance);
    glProgramUniform1f(solveProgram, glGetUniformLocation(solveProgram, "uJacobiScale"), params.jacobiScale);
    glProgramUniform1f(solveProgram, glGetUniformLocation(solveProgram, "uTearFactor"), params.tearFactor);
    glProgramUniform1i(solveProgram, glGetUniformLocation(solveProgram, "uSphereOn"), sphere.enabled ? 1 : 0);
    glProgramUniform3f(solveProgram, glGetUniformLocation(solveProgram, "uSphereCenter"),
                       sphere.center.x, sphere.center.y, sphere.center.z);
    glProgramUniform3f(solveProgram, glGetUniformLocation(solveProgram, "uSphereParams"),
                       sphere.radius, sphere.offset, sphere.friction);
    glProgramUniform1i(solveProgram, glGetUniformLocation(solveProgram, "uPlatformOn"), platform.enabled ? 1 : 0);
    glProgramUniform3f(solveProgram, glGetUniformLocation(solveProgram, "uPlatformParams"),
                       platform.y, platform.offset, platform.friction);

    glProgramUniform1i(solveProgram, glGetUniformLocation(solveProgram, "uFirstK"), params.gaussSeidelStretch ? 4 : 0);

    glProgramUniform1f(stretchProgram, glGetUniformLocation(stretchProgram, "uDt"), h);
    glProgramUniform1f(stretchProgram, glGetUniformLocation(stretchProgram, "uCompliance"), params.stretchCompliance);
    glProgramUniform1f(stretchProgram, glGetUniformLocation(stretchProgram, "uTearFactor"), params.tearFactor);
    const GLint offLoc = glGetUniformLocation(stretchProgram, "uOff");
    const GLint colorLoc = glGetUniformLocation(stretchProgram, "uColor");

    glProgramUniform1f(selfProgram, glGetUniformLocation(selfProgram, "uFriction"), params.selfFriction);

    for (GLuint prog : {predictProgram, solveProgram, stretchProgram, selfProgram})
    {
        glProgramUniform1i(prog, glGetUniformLocation(prog, "uGrabActive"), grabIndex >= 0 ? 1 : 0);
    }
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, grabOffsetBuf);
    const GLint grabPosLoc = glGetUniformLocation(predictProgram, "uGrabPos");

    const GLuint gx = groupsFor(cols), gy = groupsFor(rows);

    for (int s = 0; s < substeps; s++)
    {
        // 1. Predict: forces and free motion. A grabbed particle moves along
        // the straight line from last frame's mouse target to this one's.
        if (grabIndex >= 0)
        {
            float t = (float)(s + 1) / substeps;
            glProgramUniform3f(predictProgram, grabPosLoc,
                               grabFrom.x + (grabTo.x - grabFrom.x) * t,
                               grabFrom.y + (grabTo.y - grabFrom.y) * t,
                               grabFrom.z + (grabTo.z - grabFrom.z) * t);
        }
        glUseProgram(predictProgram);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, posBuf[posCur]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, velBuf[velCur]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, posBuf[1 - posCur]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, velBuf[1 - velCur]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, prevBuf);
        glDispatchCompute(gx, gy, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        posCur = 1 - posCur;
        velCur = 1 - velCur;

        // 2a. Stretch: Gauss-Seidel over the structural springs, in place.
        if (params.gaussSeidelStretch)
        {
            glUseProgram(stretchProgram);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, posBuf[posCur]);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, initPosBuf);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, brokenBuf);
            for (int it = 0; it < params.stretchIterations; it++)
            {
                for (int dir = 0; dir < 2; dir++)
                {
                    for (int color = 0; color < 2; color++)
                    {
                        glUniform2i(offLoc, dir == 0 ? 0 : 1, dir == 0 ? 1 : 0);
                        glUniform1i(colorLoc, color);
                        glDispatchCompute(gx, gy, 1);
                        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
                    }
                }
            }
        }

        // 2b. Remaining constraints (Jacobi); the last iteration also collides
        // and sets velocity.
        glUseProgram(solveProgram);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, velBuf[velCur]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, initPosBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, brokenBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, prevBuf);
        for (int it = 0; it < iterations; it++)
        {
            glUniform1i(finalLoc, it == iterations - 1 ? 1 : 0);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, posBuf[posCur]);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, posBuf[1 - posCur]);
            glDispatchCompute(gx, gy, 1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
            posCur = 1 - posCur;
        }

        // 3. Self-collision.
        if (params.selfCollision && (s + 1) % params.selfCollisionInterval == 0)
        {
            selfCollide();
        }
    }

    glUseProgram(0);
    grabFrom = grabTo;
}

void GpuCloth::setParams(const ClothParams &p)
{
    params = p;
    mass = p.arealDensity * spacing * spacing;
    for (GLuint prog : {predictProgram, solveProgram, stretchProgram, cutProgram})
    {
        glProgramUniform1f(prog, glGetUniformLocation(prog, "uMass"), mass);
    }
}

void GpuCloth::grab(int index, const Vec3 &target)
{
    if (index != grabIndex)
    {
        // New grab: the patch is every particle within GRAB_RADIUS grid steps
        // of the picked one; each keeps its current offset from it.
        const int GRAB_RADIUS = 3;
        std::vector<float> pos;
        readPositions(pos);
        const float *c = &pos[index * 4];
        const int r0 = index / cols, c0 = index % cols;

        std::vector<float> offsets((size_t)numParticles * 4, 0.0f);
        for (int r = r0 - GRAB_RADIUS; r <= r0 + GRAB_RADIUS; r++)
        {
            for (int cc = c0 - GRAB_RADIUS; cc <= c0 + GRAB_RADIUS; cc++)
            {
                if (r < 0 || cc < 0 || r >= rows || cc >= cols) continue;
                if ((r - r0) * (r - r0) + (cc - c0) * (cc - c0) > GRAB_RADIUS * GRAB_RADIUS) continue;
                int i = r * cols + cc;
                for (int k = 0; k < 3; k++) offsets[i * 4 + k] = pos[i * 4 + k] - c[k];
                offsets[i * 4 + 3] = 1.0f;
            }
        }
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, grabOffsetBuf);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, offsets.size() * sizeof(float), offsets.data());

        grabFrom = {c[0], c[1], c[2]};
        grabIndex = index;
    }
    grabTo = target;
}

void GpuCloth::release()
{
    grabIndex = -1;
}

void GpuCloth::cut(const float viewProj[16], float viewportW, float viewportH,
                   float x0, float y0, float x1, float y1)
{
    glUseProgram(cutProgram);
    glUniformMatrix4fv(glGetUniformLocation(cutProgram, "uViewProj"), 1, GL_FALSE, viewProj);
    glUniform2f(glGetUniformLocation(cutProgram, "uViewport"), viewportW, viewportH);
    glUniform4f(glGetUniformLocation(cutProgram, "uSegment"), x0, y0, x1, y1);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, posBuf[posCur]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, brokenBuf);
    glDispatchCompute(groupsFor(cols), groupsFor(rows), 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    glUseProgram(0);
}

void GpuCloth::selfCollide()
{
    const GLuint groups = (GLuint)((numParticles + 255) / 256);

    // Pass 1: rebuild the spatial hash from the current positions.
    const GLuint zero = 0;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, hashCountBuf);
    glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    glUseProgram(hashProgram);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, posBuf[posCur]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, hashCountBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, hashItemsBuf);
    glDispatchCompute(groups, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // Pass 2: resolve contacts into the other half of the ping-pong buffers.
    glUseProgram(selfProgram);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, posBuf[posCur]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, velBuf[velCur]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, posBuf[1 - posCur]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, velBuf[1 - velCur]);
    glDispatchCompute(groups, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    posCur = 1 - posCur;
    velCur = 1 - velCur;
}

void GpuCloth::readBuffer(GLuint buf, std::vector<float> &out) const
{
    out.resize((size_t)numParticles * 4);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, out.size() * sizeof(float), out.data());
}

void GpuCloth::readPositions(std::vector<float> &out) const { readBuffer(posBuf[posCur], out); }
void GpuCloth::readRestPositions(std::vector<float> &out) const { readBuffer(initPosBuf, out); }

void GpuCloth::buildMesh(float maxEdgeLength)
{
    GLint prevProgram = 0;
    glGetIntegerv(GL_CURRENT_PROGRAM, &prevProgram);

    glUseProgram(meshProgram);
    glUniform1i(glGetUniformLocation(meshProgram, "uRows"), rows);
    glUniform1i(glGetUniformLocation(meshProgram, "uCols"), cols);
    glUniform1f(glGetUniformLocation(meshProgram, "uMaxEdge"), maxEdgeLength);
    glUniform1f(glGetUniformLocation(meshProgram, "uSpacing"), spacing);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, posBuf[posCur]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, vertexBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, brokenBuf);

    glDispatchCompute(groupsFor(cols - 1), groupsFor(rows - 1), 1);
    glMemoryBarrier(GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT);
    glUseProgram(prevProgram);
}

void GpuCloth::drawMesh(bool fixedFunction) const
{
    // Draw straight from the GPU buffer: positions never visit the CPU.
    const GLsizei stride = 8 * sizeof(float);
    glBindBuffer(GL_ARRAY_BUFFER, vertexBuf);

    if (fixedFunction)
    {
        glEnableClientState(GL_VERTEX_ARRAY);
        glEnableClientState(GL_NORMAL_ARRAY);
        glVertexPointer(3, GL_FLOAT, stride, (const void *)0);
        glNormalPointer(GL_FLOAT, stride, (const void *)(4 * sizeof(float)));
        glDrawArrays(GL_TRIANGLES, 0, numQuads * 6);
        glDisableClientState(GL_NORMAL_ARRAY);
        glDisableClientState(GL_VERTEX_ARRAY);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        return;
    }

    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, stride, (const void *)0);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, stride, (const void *)(4 * sizeof(float)));

    glDrawArrays(GL_TRIANGLES, 0, numQuads * 6);

    glDisableVertexAttribArray(1);
    glDisableVertexAttribArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}
