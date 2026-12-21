#include "Renderer.h"

#include "GpuCloth.h"

#include <GL/freeglut.h>
#include <cstdio>
#include <cstdlib>

namespace
{
// ---------------------------------------------------------------------------
// Lighting helpers shared by both fragment shaders. Lighting is done in world
// space, in linear colour; the result is gamma-encoded at the end.
// ---------------------------------------------------------------------------
const char *LIGHTING_COMMON = R"GLSL(
uniform sampler2DShadow uShadowMap;
uniform mat4  uLightVP;
uniform vec3  uLightPos;
uniform vec3  uCameraPos;
uniform int   uSphereOn;
uniform vec3  uSphereCenter;
uniform float uSphereRadius;

const vec3 LIGHT_COLOR  = vec3(1.15, 1.10, 1.04);
const vec3 SKY_AMBIENT  = vec3(0.10, 0.11, 0.13);
const vec3 GROUND_AMBIENT = vec3(0.04, 0.035, 0.03);

const vec2 POISSON[16] = vec2[16](
    vec2(-0.94201624, -0.39906216), vec2( 0.94558609, -0.76890725),
    vec2(-0.09418410, -0.92938870), vec2( 0.34495938,  0.29387760),
    vec2(-0.91588581,  0.45771432), vec2(-0.81544232, -0.87912464),
    vec2(-0.38277543,  0.27676845), vec2( 0.97484398,  0.75648379),
    vec2( 0.44323325, -0.97511554), vec2( 0.53742981, -0.47373420),
    vec2(-0.26496911, -0.41893023), vec2( 0.79197514,  0.19090188),
    vec2(-0.24188840,  0.99706507), vec2(-0.81409955,  0.91437590),
    vec2( 0.19984126,  0.78641367), vec2( 0.14383161, -0.14100790));

vec3 toLinear(vec3 c) { return pow(c, vec3(2.2)); }
vec3 toGamma(vec3 c)  { return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)); }

// 1 = fully lit, 0 = fully shadowed. Soft edges from 16 filtered taps.
float shadowFactor(vec3 worldPos, vec3 n)
{
    vec3 L = normalize(uLightPos - worldPos);
    // Offset the lookup towards the light so a surface doesn't shadow itself.
    // Along L rather than along +-n: flipping n where the cloth turns edge-on
    // to the light made the shadow switch on and off in ragged patches.
    float edgeOn = 1.0 - abs(dot(n, L));
    vec4 c = uLightVP * vec4(worldPos + L * (0.006 + 0.012 * edgeOn), 1.0);
    vec3 p = c.xyz / c.w * 0.5 + 0.5;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThan(p, vec3(1.0)))) return 1.0;

    float radius = 4.0 / float(textureSize(uShadowMap, 0).x);
    float sum = 0.0;
    for (int i = 0; i < 16; i++)
    {
        sum += texture(uShadowMap, vec3(p.xy + POISSON[i] * radius, p.z - 0.0004));
    }
    return sum / 16.0;
}

// Ambient occlusion from the ball (analytic sphere occlusion).
float sphereOcclusion(vec3 p, vec3 n)
{
    if (uSphereOn == 0) return 1.0;
    vec3 d = uSphereCenter - p;
    float l = length(d);
    float occ = clamp(dot(n, d / l), 0.0, 1.0) * (uSphereRadius * uSphereRadius) / (l * l);
    return 1.0 - 0.85 * occ;
}

vec3 ambient(vec3 n) { return mix(GROUND_AMBIENT, SKY_AMBIENT, n.y * 0.5 + 0.5); }

// Studio backdrop: darker overhead, lighter towards the horizon. Things fade
// into it with distance, which hides the edge of the floor.
const vec3 BACKDROP_TOP     = vec3(0.20, 0.23, 0.28);
const vec3 BACKDROP_HORIZON = vec3(0.58, 0.60, 0.62);
const float FOG_START = 4.0;
const float FOG_END   = 14.0;

vec3 backdrop(vec3 dir)
{
    float t = pow(clamp(dir.y, 0.0, 1.0), 0.6);
    return toLinear(mix(BACKDROP_HORIZON, BACKDROP_TOP, t));
}

vec3 applyFog(vec3 color, vec3 worldPos)
{
    vec3 d = worldPos - uCameraPos;
    float f = smoothstep(FOG_START, FOG_END, length(d));
    return mix(color, backdrop(normalize(d)), f);
}
)GLSL";

// ---------------------------------------------------------------------------
// Floor and ball: drawn with GLUT shapes (gl_Vertex / gl_Normal), plus a
// world transform that is a translation and an axis-aligned scale.
// ---------------------------------------------------------------------------
const char *SOLID_VS = R"GLSL(
uniform mat4 uModel;
uniform vec3 uInvScale;

out vec3 vWorldPos;
out vec3 vWorldNormal;

void main()
{
    vWorldPos = (uModel * gl_Vertex).xyz;
    vWorldNormal = normalize(gl_Normal * uInvScale);
    gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;
}
)GLSL";

const char *SOLID_FS = R"GLSL(
uniform vec3  uColor;
uniform float uSpecular;
uniform float uShininess;
uniform int   uReceiveSphereAO;
uniform int   uTiles; // 1 = stone tiles with grout lines (the floor)

in vec3 vWorldPos;
in vec3 vWorldNormal;
out vec4 fragColor;

void main()
{
    vec3 N = normalize(vWorldNormal);
    vec3 L = normalize(uLightPos - vWorldPos);
    vec3 V = normalize(uCameraPos - vWorldPos);
    vec3 H = normalize(L + V);

    vec3 albedo = toLinear(uColor);
    if (uTiles != 0)
    {
        const float TILE = 0.6, GROUT = 0.006;
        vec2 g = vWorldPos.xz / TILE;
        vec2 cell = floor(g);
        vec2 f = fract(g);
        float h = fract(sin(dot(cell, vec2(12.9898, 78.233))) * 43758.5453);
        albedo *= 0.82 + 0.3 * h; // each tile a slightly different shade

        vec2 fw = fwidth(g);
        float gw = GROUT / TILE;
        vec2 inside = smoothstep(vec2(gw) - fw, vec2(gw) + fw, f)
                    * (1.0 - smoothstep(vec2(1.0 - gw) - fw, vec2(1.0 - gw) + fw, f));
        albedo = mix(albedo * 0.45, albedo, inside.x * inside.y);
    }
    float shadow = shadowFactor(vWorldPos, N);
    float ao = uReceiveSphereAO != 0 ? sphereOcclusion(vWorldPos, N) : 1.0;

    float diff = max(dot(N, L), 0.0);
    float spec = diff > 0.0 ? pow(max(dot(N, H), 0.0), uShininess) * uSpecular : 0.0;

    vec3 color = albedo * ambient(N) * ao
               + (albedo * diff + vec3(spec)) * LIGHT_COLOR * shadow;
    fragColor = vec4(toGamma(applyFog(color, vWorldPos)), 1.0);
}
)GLSL";

// ---------------------------------------------------------------------------
// Cloth: positions are already in world space. Attribute 0 = (pos, u),
// attribute 1 = (normal, v); (u, v) are rest-state cloth coordinates (metres).
// ---------------------------------------------------------------------------
const char *CLOTH_VS = R"GLSL(
layout(location = 0) in vec4 aPosU;
layout(location = 1) in vec4 aNormalV;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec2 vUV;

void main()
{
    vWorldPos = aPosU.xyz;
    vWorldNormal = aNormalV.xyz;
    vUV = vec2(aPosU.w, aNormalV.w);
    gl_Position = gl_ModelViewProjectionMatrix * vec4(aPosU.xyz, 1.0);
}
)GLSL";

const char *CLOTH_FS = R"GLSL(
uniform int   uPattern;         // 0 gingham, 1 solid, 2 twill
uniform vec3  uColorA;          // dye colour
uniform vec3  uColorB;          // second thread colour
uniform float uCheckSize;       // gingham check, metres
uniform float uThreadsPerMeter; // fine weave, fades out when too small to see
uniform float uWrap;            // soft "wrap" diffuse: light reaches past the terminator
uniform float uSheen;           // brightening at grazing angles (fibres catching light)
uniform float uTranslucency;    // light passing through the fabric

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec2 vUV;
out vec4 fragColor;

const float PI = 3.14159265;

// Gingham: dyed warp and weft stripes over undyed threads. Where both
// cross the cloth is fully dyed, where one crosses it is half dyed.
vec3 gingham(vec2 uv)
{
    vec2 g = uv / uCheckSize;
    vec2 w = fwidth(g) * 0.75;
    vec2 f = fract(g);
    vec2 s = smoothstep(0.5 - w, 0.5 + w, f) * (1.0 - smoothstep(1.0 - w, vec2(1.0), f));
    float dye = (s.x + s.y) * 0.5;
    return mix(uColorB, uColorA, dye);
}

// Plain weave: threads alternate over and under. Returns a brightness factor
// around 1, faded out when the threads are smaller than a couple of pixels.
float weave(vec2 uv)
{
    vec2 g = uv * uThreadsPerMeter;
    vec2 cell = floor(g);
    vec2 f = fract(g);
    bool warpOnTop = mod(cell.x + cell.y, 2.0) < 1.0;
    float warp = sin(f.x * PI);
    float weft = sin(f.y * PI);
    float h = warpOnTop ? warp * (0.65 + 0.35 * weft) : weft * (0.65 + 0.35 * warp);
    float pattern = mix(0.9, 1.02, h);

    vec2 fw = fwidth(g);
    float visible = clamp(1.5 - 2.0 * max(fw.x, fw.y), 0.0, 1.0);
    return mix(0.97, pattern, visible);
}

// Twill (denim): dyed warp over light weft in diagonal ribs. From a distance
// the ribs average out to a mottled mix of the two colours.
vec3 twill(vec2 uv)
{
    vec2 g = uv * uThreadsPerMeter;
    float rib = 0.5 + 0.5 * sin((g.x + g.y) * PI * 0.5);
    vec2 fw = fwidth(g);
    float visible = clamp(1.5 - 2.0 * max(fw.x, fw.y), 0.0, 1.0);
    float mottle = fract(sin(dot(floor(uv * 25.0), vec2(12.9898, 78.233))) * 43758.5453);
    return mix(uColorA, uColorB, mix(0.25, rib * 0.5, visible) + 0.06 * (mottle - 0.5));
}

vec3 fabricColor(vec2 uv)
{
    if (uPattern == 0) return gingham(uv);
    if (uPattern == 2) return twill(uv);
    return uColorA;
}

void main()
{
    vec3 L = normalize(uLightPos - vWorldPos);
    vec3 V = normalize(uCameraPos - vWorldPos);

    // Two-sided: shade the side we are looking at. Decide by the smooth normal,
    // not gl_FrontFacing: on fine wrinkles a triangle's winding can disagree
    // with its interpolated normal, which flipped patches dark.
    vec3 N = normalize(vWorldNormal);
    if (dot(N, V) < 0.0) N = -N;

    vec3 albedo = toLinear(fabricColor(vUV)) * weave(vUV);
    float shadow = shadowFactor(vWorldPos, N);
    float ao = sphereOcclusion(vWorldPos, N);

    float NdotL = dot(N, L);
    float NdotV = max(dot(N, V), 0.0);

    float diff = max((NdotL + uWrap) / (1.0 + uWrap), 0.0);
    float trans = max(-NdotL, 0.0) * uTranslucency;
    float sheen = uSheen * pow(1.0 - NdotV, 4.0) * (0.35 + 0.65 * max(NdotL, 0.0) * shadow);

    vec3 color = albedo * ambient(N) * ao
               + albedo * (diff + trans) * LIGHT_COLOR * shadow
               + mix(albedo, vec3(1.0), 0.5) * sheen * LIGHT_COLOR;
    fragColor = vec4(toGamma(applyFog(color, vWorldPos)), 1.0);
}
)GLSL";

// ---------------------------------------------------------------------------
// Backdrop: one full-screen triangle; the colour depends on the view direction
// through each pixel, so it stays put as the camera orbits.
// ---------------------------------------------------------------------------
const char *SKY_VS = R"GLSL(
out vec2 vNdc;
void main()
{
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
    vNdc = p;
    gl_Position = vec4(p, 0.0, 1.0);
}
)GLSL";

const char *SKY_FS = R"GLSL(
uniform mat4 uInvViewProj;
in vec2 vNdc;
out vec4 fragColor;
void main()
{
    vec4 nearP = uInvViewProj * vec4(vNdc, -1.0, 1.0);
    vec4 farP  = uInvViewProj * vec4(vNdc,  1.0, 1.0);
    vec3 dir = normalize(farP.xyz / farP.w - nearP.xyz / nearP.w);
    fragColor = vec4(toGamma(backdrop(dir)), 1.0);
}
)GLSL";

GLuint compileShader(GLenum type, const char *common, const char *src, const char *name)
{
    const char *parts[3] = {"#version 430 compatibility\n", common ? common : "", src};
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 3, parts, nullptr);
    glCompileShader(shader);

    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok)
    {
        char log[4096];
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Failed to compile %s shader:\n%s\n", name, log);
        std::exit(1);
    }
    return shader;
}

GLuint linkProgram(const char *vs, const char *fs, const char *name)
{
    GLuint v = compileShader(GL_VERTEX_SHADER, nullptr, vs, name);
    GLuint f = compileShader(GL_FRAGMENT_SHADER, LIGHTING_COMMON, fs, name);
    GLuint program = glCreateProgram();
    glAttachShader(program, v);
    glAttachShader(program, f);
    glLinkProgram(program);
    glDeleteShader(v);
    glDeleteShader(f);

    GLint ok = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok)
    {
        char log[4096];
        glGetProgramInfoLog(program, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Failed to link %s program:\n%s\n", name, log);
        std::exit(1);
    }
    return program;
}

// Column-major 4x4: out = a * b.
void mul4(const float *a, const float *b, float *out)
{
    for (int c = 0; c < 4; c++)
    {
        for (int r = 0; r < 4; r++)
        {
            float s = 0.0f;
            for (int k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
            out[c * 4 + r] = s;
        }
    }
}

// General 4x4 inverse (column-major); returns false if singular.
bool invert4(const float *m, float *out)
{
    float inv[16];
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];

    float det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if (det == 0.0f) return false;
    for (int i = 0; i < 16; i++) out[i] = inv[i] / det;
    return true;
}

// Translation followed by axis-aligned scale, column-major.
void translateScale(float tx, float ty, float tz, float sx, float sy, float sz, float *m)
{
    for (int i = 0; i < 16; i++) m[i] = 0.0f;
    m[0] = sx;
    m[5] = sy;
    m[10] = sz;
    m[12] = tx;
    m[13] = ty;
    m[14] = tz;
    m[15] = 1.0f;
}

GLint loc(GLuint program, const char *name) { return glGetUniformLocation(program, name); }
} // namespace

SceneRenderer::~SceneRenderer()
{
    glDeleteFramebuffers(1, &shadowFbo);
    glDeleteTextures(1, &shadowTex);
    glDeleteProgram(solidProgram);
    glDeleteProgram(clothProgram);
    glDeleteProgram(skyProgram);
}

void SceneRenderer::init()
{
    glGenTextures(1, &shadowTex);
    glBindTexture(GL_TEXTURE_2D, shadowTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, SHADOW_SIZE, SHADOW_SIZE, 0,
                 GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    const float border[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
    glBindTexture(GL_TEXTURE_2D, 0);

    glGenFramebuffers(1, &shadowFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, shadowFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, shadowTex, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
    {
        std::fprintf(stderr, "Shadow map framebuffer is incomplete\n");
        std::exit(1);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    solidProgram = linkProgram(SOLID_VS, SOLID_FS, "solid");
    clothProgram = linkProgram(CLOTH_VS, CLOTH_FS, "cloth");
    skyProgram = linkProgram(SKY_VS, SKY_FS, "backdrop");

    // Default look: red gingham cotton.
    Fabric cotton = {Fabric::GINGHAM, {0.72f, 0.10f, 0.10f}, {0.92f, 0.89f, 0.84f},
                     0.08f, 120.0f, 0.15f, 0.45f, 0.6f};
    setFabric(cotton);
}

void SceneRenderer::setFabric(const Fabric &f)
{
    glProgramUniform1i(clothProgram, loc(clothProgram, "uPattern"), (int)f.pattern);
    glProgramUniform3fv(clothProgram, loc(clothProgram, "uColorA"), 1, f.colorA);
    glProgramUniform3fv(clothProgram, loc(clothProgram, "uColorB"), 1, f.colorB);
    glProgramUniform1f(clothProgram, loc(clothProgram, "uCheckSize"), f.checkSize);
    glProgramUniform1f(clothProgram, loc(clothProgram, "uThreadsPerMeter"), f.threadsPerMeter);
    glProgramUniform1f(clothProgram, loc(clothProgram, "uWrap"), f.wrap);
    glProgramUniform1f(clothProgram, loc(clothProgram, "uSheen"), f.sheen);
    glProgramUniform1f(clothProgram, loc(clothProgram, "uTranslucency"), f.translucency);
}

void SceneRenderer::renderShadowMap(const Scene &scene)
{
    // A perspective "camera" at the light, aimed at the middle of the scene.
    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    gluPerspective(50.0, 1.0, 1.0, 12.0);
    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();
    gluLookAt(scene.lightPos[0], scene.lightPos[1], scene.lightPos[2],
              0.0, -0.4, 0.0,
              0.0, 1.0, 0.0);

    float proj[16], view[16];
    glGetFloatv(GL_PROJECTION_MATRIX, proj);
    glGetFloatv(GL_MODELVIEW_MATRIX, view);
    mul4(proj, view, lightVP);

    glBindFramebuffer(GL_FRAMEBUFFER, shadowFbo);
    glViewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);
    glClear(GL_DEPTH_BUFFER_BIT);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(2.0f, 4.0f);
    glDisable(GL_LIGHTING);
    glUseProgram(0);

    // Casters: the cloth and the ball (the floor only receives).
    scene.cloth->drawMesh(true);
    if (scene.sphereOn)
    {
        glPushMatrix();
        glTranslatef(scene.sphereCenter[0], scene.sphereCenter[1], scene.sphereCenter[2]);
        glutSolidSphere(scene.sphereRadius, 48, 48);
        glPopMatrix();
    }

    glDisable(GL_POLYGON_OFFSET_FILL);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glMatrixMode(GL_MODELVIEW);
    glPopMatrix();
}

void SceneRenderer::setCommonUniforms(GLuint program, const Scene &scene, const float cameraPos[3])
{
    glUniformMatrix4fv(loc(program, "uLightVP"), 1, GL_FALSE, lightVP);
    glUniform3fv(loc(program, "uLightPos"), 1, scene.lightPos);
    glUniform3fv(loc(program, "uCameraPos"), 1, cameraPos);
    glUniform1i(loc(program, "uSphereOn"), scene.sphereOn ? 1 : 0);
    glUniform3fv(loc(program, "uSphereCenter"), 1, scene.sphereCenter);
    glUniform1f(loc(program, "uSphereRadius"), scene.sphereRadius);
    glUniform1i(loc(program, "uShadowMap"), 0);
}

void SceneRenderer::render(const Scene &scene)
{
    scene.cloth->buildMesh(scene.maxEdgeLength);

    // Remember where we were drawing (window or screenshot framebuffer).
    GLint prevFbo = 0, viewport[4];
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevFbo);
    glGetIntegerv(GL_VIEWPORT, viewport);

    // Camera position in world space, from the view matrix: -R^T t.
    float view[16];
    glGetFloatv(GL_MODELVIEW_MATRIX, view);
    float cameraPos[3];
    for (int i = 0; i < 3; i++)
    {
        cameraPos[i] = -(view[i * 4 + 0] * view[12] + view[i * 4 + 1] * view[13] + view[i * 4 + 2] * view[14]);
    }

    renderShadowMap(scene);

    glBindFramebuffer(GL_FRAMEBUFFER, prevFbo);
    glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);

    // Backdrop, behind everything.
    float proj[16], viewProj[16], invViewProj[16];
    glGetFloatv(GL_PROJECTION_MATRIX, proj);
    mul4(proj, view, viewProj);
    if (invert4(viewProj, invViewProj))
    {
        glUseProgram(skyProgram);
        glUniformMatrix4fv(loc(skyProgram, "uInvViewProj"), 1, GL_FALSE, invViewProj);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glDepthMask(GL_TRUE);
        glEnable(GL_DEPTH_TEST);
    }

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, shadowTex);

    // Floor and ball.
    glUseProgram(solidProgram);
    setCommonUniforms(solidProgram, scene, cameraPos);
    float model[16];

    if (scene.floorOn)
    {
        const float sy = scene.floorThickness;
        translateScale(0.0f, scene.floorY, 0.0f, scene.floorSize, sy, scene.floorSize, model);
        glUniformMatrix4fv(loc(solidProgram, "uModel"), 1, GL_FALSE, model);
        glUniform3f(loc(solidProgram, "uInvScale"), 1.0f / scene.floorSize, 1.0f / sy, 1.0f / scene.floorSize);
        glUniform3f(loc(solidProgram, "uColor"), 0.42f, 0.40f, 0.38f);
        glUniform1f(loc(solidProgram, "uSpecular"), 0.05f);
        glUniform1f(loc(solidProgram, "uShininess"), 16.0f);
        glUniform1i(loc(solidProgram, "uReceiveSphereAO"), 1);
        glUniform1i(loc(solidProgram, "uTiles"), 1);

        glPushMatrix();
        glTranslatef(0.0f, scene.floorY, 0.0f);
        glScalef(scene.floorSize, sy, scene.floorSize);
        glutSolidCube(1.0);
        glPopMatrix();
    }

    if (scene.sphereOn)
    {
        translateScale(scene.sphereCenter[0], scene.sphereCenter[1], scene.sphereCenter[2], 1.0f, 1.0f, 1.0f, model);
        glUniformMatrix4fv(loc(solidProgram, "uModel"), 1, GL_FALSE, model);
        glUniform3f(loc(solidProgram, "uInvScale"), 1.0f, 1.0f, 1.0f);
        glUniform3f(loc(solidProgram, "uColor"), 0.05f, 0.40f, 0.85f);
        glUniform1f(loc(solidProgram, "uSpecular"), 0.5f);
        glUniform1f(loc(solidProgram, "uShininess"), 64.0f);
        glUniform1i(loc(solidProgram, "uReceiveSphereAO"), 0);
        glUniform1i(loc(solidProgram, "uTiles"), 0);

        glPushMatrix();
        glTranslatef(scene.sphereCenter[0], scene.sphereCenter[1], scene.sphereCenter[2]);
        glutSolidSphere(scene.sphereRadius, 64, 64);
        glPopMatrix();
    }

    // Cloth.
    glUseProgram(clothProgram);
    setCommonUniforms(clothProgram, scene, cameraPos);
    scene.cloth->drawMesh(false);

    glUseProgram(0);
    glBindTexture(GL_TEXTURE_2D, 0);
}
