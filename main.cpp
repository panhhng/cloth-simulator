#include <GL/glew.h>
#include <GL/freeglut.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "GpuCloth.h"
#include "Renderer.h"

GpuCloth *cloth = nullptr;
SceneRenderer renderer;
bool fancy = true;    // 'f' toggles between the fabric shader and the classic look
bool showHelp = true; // 'h' toggles the on-screen help
bool offscreen = false; // rendering into a test framebuffer: don't swap (it waits for v-sync)
bool lightOverride = false;
float overrideLight[3];

// The sheet is 2.4 m square and the curtain 0.9 m, at 1.875 cm spacing.
const float SPACING = 2.4f / 128.0f;
const int SHEET_N = 129;
const int CURTAIN_N = 65; // 1.2 m wide

// Hide triangles stretched past 8x the spacing (torn apart by the physics).
const float MAX_EDGE = SPACING * 8.0f;

// Each update advances one 60 fps frame, split into XPBD substeps.
const float FRAME_DT = 1.0f / 60.0f;
int SUBSTEPS = 20;
const int FRAME_MS = 16;
float simTime = 0.0f;

int w = 800;
int h = 800;

bool isCurtain = false;
bool paused = false;

GpuCloth::SphereCollider sphere = {
    true,
    {0.0f, -0.15f, 0.0f},
    0.25,
    0.02,
    500.0f}; // friction rate (1/s): sliding speed decays as exp(-500 t)

GpuCloth::PlatformCollider platform = {
    true,
    -0.8,
    0.02,
    500.0f};

// ---------------------------------------------------------------------------
// Fabric presets: physics and look together.
// ---------------------------------------------------------------------------
struct Preset
{
    const char *name;
    ClothParams params;
    SceneRenderer::Fabric fabric;
};

std::vector<Preset> makePresets()
{
    std::vector<Preset> presets(3);

    presets[0].name = "Cotton gingham";
    presets[0].fabric = {SceneRenderer::Fabric::GINGHAM, {0.72f, 0.10f, 0.10f}, {0.92f, 0.89f, 0.84f},
                         0.08f, 120.0f, 0.15f, 0.45f, 0.6f};

    // Light, floppy and shiny; catches the wind.
    presets[1].name = "Silk";
    presets[1].params.arealDensity = 0.08f;
    presets[1].params.shearCompliance = 1.0f / 40.0f;
    presets[1].params.bendCompliance = 1.0f;
    presets[1].params.drag = 1.2f;
    presets[1].fabric = {SceneRenderer::Fabric::SOLID, {0.08f, 0.36f, 0.33f}, {0.08f, 0.36f, 0.33f},
                         0.08f, 400.0f, 0.3f, 1.1f, 0.7f};

    // Heavy and stiff; holds big folds.
    presets[2].name = "Denim";
    presets[2].params.arealDensity = 0.45f;
    presets[2].params.shearCompliance = 1.0f / 1500.0f;
    presets[2].params.bendCompliance = 1.0f / 400.0f;
    presets[2].fabric = {SceneRenderer::Fabric::TWILL, {0.10f, 0.17f, 0.35f}, {0.62f, 0.66f, 0.74f},
                         0.08f, 140.0f, 0.1f, 0.2f, 0.15f};
    return presets;
}

std::vector<Preset> presets;
int presetIndex = 0;

void applyPreset(int index)
{
    presetIndex = index;
    if (cloth) cloth->setParams(presets[index].params);
    renderer.setFabric(presets[index].fabric);
}

// ---------------------------------------------------------------------------
// Wind: 'w' cycles calm, a light breeze, and strong gusts.
// ---------------------------------------------------------------------------
int windMode = 1;
const char *WIND_NAMES[3] = {"calm", "breeze", "gusty"};

GpuCloth::Vec3 currentWind()
{
    if (windMode == 0) return {0.0f, 0.0f, 0.0f};
    if (windMode == 1) return {1.5f, 0.0f, -1.0f};
    float gust = 0.6f + 0.5f * std::sin(simTime * 1.7f) + 0.3f * std::sin(simTime * 4.3f + 1.0f);
    return {4.0f * gust, 0.8f * std::sin(simTime * 2.3f), -2.5f * gust};
}

// ---------------------------------------------------------------------------
// Scenes.
// ---------------------------------------------------------------------------

// Centred over the ball (x and z from -1.2 to 1.2), so it drapes instead of sliding off.
GpuCloth *makeSheet()
{
    return new GpuCloth(SHEET_N, SHEET_N, {-1.2f, 0.8f, 1.2f}, SPACING, presets[presetIndex].params);
}

GpuCloth *makeCurtain()
{
    GpuCloth *c = new GpuCloth(CURTAIN_N, CURTAIN_N, {-0.5f, 0.5f, 0.0f}, SPACING, presets[presetIndex].params);
    for (int j = 0; j < c->getCols(); j++)
    {
        c->setFixed(0, j, true);
    }
    return c;
}

// ---------------------------------------------------------------------------
// Camera: orbits the origin. The defaults reproduce the original fixed view.
// ---------------------------------------------------------------------------
float camYaw = -25.0f;
float camPitch = 25.0f;
float camDist = 3.0f;

// The camera matrices of the last frame, for mouse picking and cutting.
GLdouble viewMatrix[16], projMatrix[16];
GLint viewport[4];

void setupCamera()
{
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    gluLookAt(0.0, 0.2, camDist,
              0.0, 0.0, 0.0,
              0.0, 1.0, 0.0);
    glRotatef(camPitch, 1, 0, 0);
    glRotatef(camYaw, 0, 1, 0);

    glGetDoublev(GL_MODELVIEW_MATRIX, viewMatrix);
    glGetDoublev(GL_PROJECTION_MATRIX, projMatrix);
    glGetIntegerv(GL_VIEWPORT, viewport);
}

void reshape(int width, int height)
{
    if (height < 1) height = 1;
    w = width;
    h = height;

    glViewport(0, 0, w, h);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluPerspective(45.0, (double)w / h, 0.05, 100.0);
    glMatrixMode(GL_MODELVIEW);
}

void init()
{
    glClearColor(0.1, 0.1, 0.1, 1.0);
    glEnable(GL_DEPTH_TEST);

    reshape(w, h);

    glEnable(GL_COLOR_MATERIAL);
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);

    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glEnable(GL_NORMALIZE);

    // Light the back of the cloth correctly when it folds over (classic look).
    glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE);

    GLfloat ambient[] = {0.35, 0.35, 0.35, 1.0};
    GLfloat diffuse[] = {0.9, 0.9, 0.9, 1.0};
    GLfloat specular[] = {0.4, 0.4, 0.4, 1.0};
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, ambient);
    glLightfv(GL_LIGHT0, GL_DIFFUSE, diffuse);
    glLightfv(GL_LIGHT0, GL_SPECULAR, specular);

    glEnable(GL_MULTISAMPLE);
    renderer.init();

    presets = makePresets();
    applyPreset(0);
    cloth = makeSheet();
}

// ---------------------------------------------------------------------------
// Drawing.
// ---------------------------------------------------------------------------

// The original look: fixed-function lighting, flat colours, no shadows.
void renderClassic()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_LIGHTING);

    if (platform.enabled)
    {
        glPushMatrix();
        glColor3f(0.3, 0.3, 0.3);
        glTranslatef(0.0, platform.y, 0.0);
        glScalef(5.0, 0.03, 5.0);
        glutSolidCube(1.0);
        glPopMatrix();
    }

    if (sphere.enabled)
    {
        glPushMatrix();
        glColor3f(0.0, 0.45, 1.0);
        glTranslatef(sphere.center.x, sphere.center.y, sphere.center.z);
        glutSolidSphere(sphere.radius, 40, 40);
        glPopMatrix();
    }

    glColor3f(0.7, 0.3, 0.3);
    cloth->buildMesh(MAX_EDGE);
    cloth->drawMesh(true);
}

double fps = 0.0;

void drawText(int x, int y, const std::string &text)
{
    // Dark outline first so the text reads on any background.
    glColor3f(0.0f, 0.0f, 0.0f);
    glWindowPos2i(x + 1, y - 1);
    glutBitmapString(GLUT_BITMAP_HELVETICA_12, (const unsigned char *)text.c_str());
    glColor3f(1.0f, 1.0f, 1.0f);
    glWindowPos2i(x, y);
    glutBitmapString(GLUT_BITMAP_HELVETICA_12, (const unsigned char *)text.c_str());
}

void drawHelp()
{
    glUseProgram(0);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_LIGHTING);

    char status[160];
    std::snprintf(status, sizeof(status), "%s  |  wind: %s  |  %.0f fps%s",
                  presets[presetIndex].name, WIND_NAMES[windMode], fps, paused ? "  |  PAUSED" : "");
    const std::string lines[] = {
        status,
        "Left-drag cloth: grab and throw    Left-drag elsewhere: orbit    Wheel: zoom",
        "Right-drag: cut    Arrows, PgUp/PgDn: move ball    1-3: fabric    w: wind",
        "Space: pause    s: step    r: reset    c: curtain    b/p: ball/floor    f: classic look    h: hide help",
    };
    for (int i = 0; i < 4; i++)
    {
        drawText(10, h - 20 - i * 17, lines[i]);
    }

    glEnable(GL_DEPTH_TEST);
}

void display()
{
    static auto lastFrame = std::chrono::steady_clock::now();
    auto now = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(now - lastFrame).count();
    lastFrame = now;
    if (dt > 0.0) fps = fps * 0.9 + (1.0 / dt) * 0.1;

    setupCamera();

    const float curtainLight[3] = {2.0f, 1.0f, -2.0f};
    const float sheetLight[3] = {-2.5f, 4.0f, 1.5f}; // upper left, so shadows show
    const float *light = lightOverride ? overrideLight : isCurtain ? curtainLight : sheetLight;

    GLfloat light_position[] = {light[0], light[1], light[2], 1.0f};
    glLightfv(GL_LIGHT0, GL_POSITION, light_position);

    if (fancy)
    {
        glClear(GL_DEPTH_BUFFER_BIT); // the backdrop covers every pixel

        SceneRenderer::Scene scene = {};
        scene.cloth = cloth;
        scene.maxEdgeLength = MAX_EDGE;
        scene.sphereOn = sphere.enabled;
        scene.sphereCenter[0] = sphere.center.x;
        scene.sphereCenter[1] = sphere.center.y;
        scene.sphereCenter[2] = sphere.center.z;
        scene.sphereRadius = sphere.radius;
        scene.floorOn = platform.enabled;
        scene.floorY = platform.y;
        scene.floorSize = 30.0f;
        scene.floorThickness = 0.03f;
        for (int i = 0; i < 3; i++) scene.lightPos[i] = light[i];
        renderer.render(scene);
    }
    else
    {
        renderClassic();
    }

    if (showHelp)
    {
        drawHelp();
    }

    if (!offscreen) glutSwapBuffers();
}

// ---------------------------------------------------------------------------
// Simulation.
// ---------------------------------------------------------------------------
void step()
{
    cloth->setWindVelocity(currentWind());
    cloth->update(FRAME_DT, SUBSTEPS, sphere, platform);
    simTime += FRAME_DT;
}

void timer(int value)
{
    if (!paused)
    {
        step();
    }
    glutPostRedisplay();
    glutTimerFunc(FRAME_MS, timer, 0);
}

// ---------------------------------------------------------------------------
// Mouse: orbit, zoom, grab, cut.
// ---------------------------------------------------------------------------
enum DragMode { DRAG_NONE, DRAG_ORBIT, DRAG_GRAB, DRAG_CUT };
DragMode dragMode = DRAG_NONE;
int lastMouseX = 0, lastMouseY = 0;
double grabDepth = 0.0; // window depth of the grabbed particle

GpuCloth::Vec3 unproject(int x, int y, double depth)
{
    GLdouble px, py, pz;
    gluUnProject(x, viewport[3] - y, depth, viewMatrix, projMatrix, viewport, &px, &py, &pz);
    return {(float)px, (float)py, (float)pz};
}

// The particle under the mouse (nearest to the camera along the mouse ray,
// within a small radius), or -1. Also returns its window depth.
int pickParticle(int x, int y, double *depth)
{
    std::vector<float> pos;
    cloth->readPositions(pos);

    GpuCloth::Vec3 a = unproject(x, y, 0.0), b = unproject(x, y, 1.0);
    float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
    float len = std::sqrt(dx * dx + dy * dy + dz * dz);
    dx /= len, dy /= len, dz /= len;

    const float radius = SPACING * 2.5f;
    int best = -1;
    float bestT = 1e30f;
    for (int i = 0; i < cloth->getRows() * cloth->getCols(); i++)
    {
        float vx = pos[i * 4] - a.x, vy = pos[i * 4 + 1] - a.y, vz = pos[i * 4 + 2] - a.z;
        float t = vx * dx + vy * dy + vz * dz;
        if (t <= 0.0f || t >= bestT) continue;
        float ox = vx - dx * t, oy = vy - dy * t, oz = vz - dz * t;
        if (ox * ox + oy * oy + oz * oz < radius * radius)
        {
            best = i;
            bestT = t;
        }
    }

    if (best >= 0)
    {
        GLdouble wx, wy, wz;
        gluProject(pos[best * 4], pos[best * 4 + 1], pos[best * 4 + 2], viewMatrix, projMatrix, viewport, &wx, &wy, &wz);
        *depth = wz;
    }
    return best;
}

// Cuts the cloth along a mouse movement (window coordinates, y down).
void cutAlong(int x0, int y0, int x1, int y1)
{
    float viewProj[16];
    for (int c = 0; c < 4; c++)
    {
        for (int r = 0; r < 4; r++)
        {
            double s = 0.0;
            for (int k = 0; k < 4; k++) s += projMatrix[k * 4 + r] * viewMatrix[c * 4 + k];
            viewProj[c * 4 + r] = (float)s;
        }
    }
    const float H = (float)viewport[3];
    cloth->cut(viewProj, (float)viewport[2], H, (float)x0, H - y0, (float)x1, H - y1);
}

void mouse(int button, int state, int x, int y)
{
    if (button == GLUT_LEFT_BUTTON)
    {
        if (state == GLUT_DOWN)
        {
            int index = pickParticle(x, y, &grabDepth);
            if (index >= 0)
            {
                dragMode = DRAG_GRAB;
                cloth->grab(index, unproject(x, y, grabDepth));
            }
            else
            {
                dragMode = DRAG_ORBIT;
            }
        }
        else
        {
            if (dragMode == DRAG_GRAB) cloth->release();
            dragMode = DRAG_NONE;
        }
    }
    else if (button == GLUT_RIGHT_BUTTON)
    {
        dragMode = state == GLUT_DOWN ? DRAG_CUT : DRAG_NONE;
    }
    lastMouseX = x;
    lastMouseY = y;
}

void motion(int x, int y)
{
    if (dragMode == DRAG_ORBIT)
    {
        camYaw += (x - lastMouseX) * 0.4f;
        camPitch += (y - lastMouseY) * 0.4f;
        if (camPitch < -5.0f) camPitch = -5.0f;
        if (camPitch > 89.0f) camPitch = 89.0f;
    }
    else if (dragMode == DRAG_GRAB)
    {
        cloth->grab(cloth->grabbedIndex(), unproject(x, y, grabDepth));
    }
    else if (dragMode == DRAG_CUT)
    {
        cutAlong(lastMouseX, lastMouseY, x, y);
    }
    lastMouseX = x;
    lastMouseY = y;
    glutPostRedisplay();
}

void wheel(int wheelNumber, int direction, int x, int y)
{
    camDist *= direction > 0 ? 0.9f : 1.1f;
    if (camDist < 0.8f) camDist = 0.8f;
    if (camDist > 12.0f) camDist = 12.0f;
    glutPostRedisplay();
}

// ---------------------------------------------------------------------------
// Keyboard.
// ---------------------------------------------------------------------------
void resetCloth(GpuCloth *fresh)
{
    if (dragMode == DRAG_GRAB) dragMode = DRAG_NONE;
    delete cloth;
    cloth = fresh;
}

void keyboard(unsigned char key, int x, int y)
{
    if (key == 27)
    {
        exit(0);
    }
    else if (key == ' ')
    {
        paused = !paused;
    }
    else if (key == 's')
    {
        step(); // single step, handy while paused
    }
    else if (key == 'f')
    {
        fancy = !fancy;
    }
    else if (key == 'h')
    {
        showHelp = !showHelp;
    }
    else if (key == 'w')
    {
        windMode = (windMode + 1) % 3;
    }
    else if (key >= '1' && key <= '3')
    {
        applyPreset(key - '1');
    }
    else if (key == 'r')
    {
        isCurtain = false;
        sphere.enabled = true;
        platform.enabled = true;
        sphere.center = {0.0f, -0.15f, 0.0f};
        resetCloth(makeSheet());
    }
    else if (key == 'b')
    {
        sphere.enabled = !sphere.enabled;
    }
    else if (key == 'p')
    {
        platform.enabled = !platform.enabled;
    }
    else if (key == 'c')
    {
        isCurtain = !isCurtain;
        sphere.enabled = !isCurtain;
        resetCloth(isCurtain ? makeCurtain() : makeSheet());
    }
    glutPostRedisplay();
}

// Arrow keys move the ball across the floor, Page Up / Page Down raise and lower it.
void special(int key, int x, int y)
{
    const float d = 0.05f;
    if (key == GLUT_KEY_LEFT) sphere.center.x -= d;
    else if (key == GLUT_KEY_RIGHT) sphere.center.x += d;
    else if (key == GLUT_KEY_UP) sphere.center.z -= d;
    else if (key == GLUT_KEY_DOWN) sphere.center.z += d;
    else if (key == GLUT_KEY_PAGE_UP) sphere.center.y += d;
    else if (key == GLUT_KEY_PAGE_DOWN) sphere.center.y -= d;

    // Keep the ball resting on or above the floor.
    float minY = platform.y + sphere.radius;
    if (sphere.center.y < minY) sphere.center.y = minY;
    glutPostRedisplay();
}

// ---------------------------------------------------------------------------
// Self-test: headless checks on the real GPU.
// ---------------------------------------------------------------------------
bool testGrab = false; // lift the sheet by a corner during the test
bool testCut = false;  // cut a slit across the sheet before the test

// Cuts across the sheet between two rows near the middle, leaving the ends
// attached, the way a user would with the mouse.
void scriptedCut()
{
    setupCamera();
    std::vector<float> pos;
    cloth->readPositions(pos);
    const int cols = cloth->getCols();
    const int r = cloth->getRows() / 2;
    auto screenMid = [&](int c, double *sx, double *sy)
    {
        double x = 0, y = 0;
        for (int rr : {r, r + 1})
        {
            const float *p = &pos[(rr * cols + c) * 4];
            GLdouble wx, wy, wz;
            gluProject(p[0], p[1], p[2], viewMatrix, projMatrix, viewport, &wx, &wy, &wz);
            x += wx * 0.5;
            y += (viewport[3] - wy) * 0.5; // to window coordinates, y down
        }
        *sx = x;
        *sy = y;
    };
    double x0, y0, x1, y1;
    screenMid(cols / 8, &x0, &y0);
    screenMid(cols - 1 - cols / 8, &x1, &y1);
    cutAlong((int)x0, (int)y0, (int)x1, (int)y1);
}

// Simulates `frames` frames, then reads the particles back and reports timing,
// collisions, self-intersections and stretch.
int selfTest(int frames)
{
    std::vector<float> pos;
    if (testCut) scriptedCut();

    GpuCloth::Vec3 grabStart = {0, 0, 0};
    if (testGrab)
    {
        cloth->readPositions(pos);
        grabStart = {pos[0], pos[1], pos[2]}; // corner particle (0, 0)
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < frames; f++)
    {
        if (testGrab)
        {
            // Lift the corner 1.2 m over the first half, then hold it there.
            float t = std::fmin(1.0f, 2.0f * f / frames);
            cloth->grab(0, {grabStart.x, grabStart.y + 1.2f * t, grabStart.z});
        }
        step();
    }
    glFinish();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    cloth->readPositions(pos);
    const int rows = cloth->getRows(), cols = cloth->getCols(), n = rows * cols;

    int nonFinite = 0, insideBall = 0, onBall = 0, belowFloor = 0, tooClose = 0;
    for (int i = 0; i < n; i++)
    {
        const float *p = &pos[i * 4];
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) nonFinite++;
        float dx = p[0] - sphere.center.x, dy = p[1] - sphere.center.y, dz = p[2] - sphere.center.z;
        float d = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (sphere.enabled && d < sphere.radius) insideBall++;
        if (sphere.enabled && d < sphere.radius + sphere.offset + 0.005f) onBall++;
        if (platform.enabled && p[1] < platform.y) belowFloor++;
    }
    // Pairs from different parts of the cloth closer than half the spacing:
    // a sign that layers have passed through each other.
    const float minD2 = (SPACING * 0.5f) * (SPACING * 0.5f);
    for (int i = 0; i < n; i++)
    {
        for (int j = i + 1; j < n; j++)
        {
            if (std::abs(i / cols - j / cols) <= 2 && std::abs(i % cols - j % cols) <= 2) continue;
            float dx = pos[i * 4] - pos[j * 4], dy = pos[i * 4 + 1] - pos[j * 4 + 1], dz = pos[i * 4 + 2] - pos[j * 4 + 2];
            if (dx * dx + dy * dy + dz * dz < minD2) tooClose++;
        }
    }

    // Stretch of the structural (horizontal/vertical) springs vs. rest length.
    // Springs stretched past 1.5x are counted as cut or torn, not as stretch.
    std::vector<float> rest;
    cloth->readRestPositions(rest);
    double strainSum = 0, strainMax = 0;
    int springs = 0, over5 = 0, separated = 0;
    auto dist = [](const float *a, const float *b)
    {
        float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };
    for (int r = 0; r < rows; r++)
    {
        for (int c = 0; c < cols; c++)
        {
            int i = r * cols + c;
            for (int j : {c + 1 < cols ? i + 1 : -1, r + 1 < rows ? i + cols : -1})
            {
                if (j < 0) continue;
                double strain = dist(&pos[i * 4], &pos[j * 4]) / dist(&rest[i * 4], &rest[j * 4]) - 1.0;
                if (strain > 0.5)
                {
                    separated++;
                    continue;
                }
                if (strain < 0) continue; // only count stretching
                strainSum += strain;
                strainMax = std::fmax(strainMax, strain);
                if (strain > 0.05) over5++;
                springs++;
            }
        }
    }

    const ClothParams &cp = cloth->getParams();
    std::printf("%s, %dx%d particles, substeps %d, gauss-seidel stretch x%d, jacobi %.2f\n",
                presets[presetIndex].name, rows, cols, SUBSTEPS, cp.stretchIterations, cp.jacobiScale);
    std::printf("GPU: %s (OpenGL %s)\n", (const char *)glGetString(GL_RENDERER), (const char *)glGetString(GL_VERSION));
    std::printf("self-collision %s | %d frames (%.2f s simulated) in %.0f ms = %.2f ms/frame\n",
                cp.selfCollision ? "ON " : "OFF", frames, frames * FRAME_DT, ms, ms / frames);
    std::printf("  particles: %d  non-finite: %d  inside ball: %d  touching ball: %d  below floor: %d\n",
                n, nonFinite, insideBall, onBall, belowFloor);
    std::printf("  non-neighbour pairs closer than half the spacing: %d\n", tooClose);
    std::printf("  stretched springs: mean %.2f%%  max %.2f%%  over 5%%: %d of %d  (separated: %d)\n",
                springs ? 100.0 * strainSum / springs : 0.0, 100.0 * strainMax, over5, springs, separated);
    if (testGrab)
    {
        std::printf("  grabbed corner at y = %.3f (target %.3f)\n", pos[1], grabStart.y + 1.2f);
    }
    return nonFinite == 0 ? 0 : 1;
}

// Renders offscreen into a 4x MSAA framebuffer. If `path` is set, saves the
// last frame as a binary PPM image; returns the average ms per frame.
double renderOffscreen(int width, int height, int frames, const char *path)
{
    GLuint msFbo, msColor, msDepth, outFbo, outColor;

    glGenRenderbuffers(1, &msColor);
    glBindRenderbuffer(GL_RENDERBUFFER, msColor);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_RGBA8, width, height);
    glGenRenderbuffers(1, &msDepth);
    glBindRenderbuffer(GL_RENDERBUFFER, msDepth);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_DEPTH_COMPONENT24, width, height);
    glGenFramebuffers(1, &msFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, msFbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, msColor);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, msDepth);

    glGenRenderbuffers(1, &outColor);
    glBindRenderbuffer(GL_RENDERBUFFER, outColor);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, width, height);
    glGenFramebuffers(1, &outFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, outFbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, outColor);

    int oldW = w, oldH = h;
    glBindFramebuffer(GL_FRAMEBUFFER, msFbo);
    reshape(width, height);
    offscreen = true;

    glFinish();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < frames; i++)
    {
        display();
    }
    glFinish();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / frames;
    offscreen = false;

    glBindFramebuffer(GL_READ_FRAMEBUFFER, msFbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, outFbo);
    glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);

    std::vector<unsigned char> pixels((size_t)width * height * 3);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, outFbo);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &msFbo);
    glDeleteFramebuffers(1, &outFbo);
    glDeleteRenderbuffers(1, &msColor);
    glDeleteRenderbuffers(1, &msDepth);
    glDeleteRenderbuffers(1, &outColor);
    reshape(oldW, oldH);

    if (path)
    {
        FILE *f = std::fopen(path, "wb");
        if (!f) return -1.0;
        std::fprintf(f, "P6\n%d %d\n255\n", width, height);
        for (int y = height - 1; y >= 0; y--) // OpenGL rows run bottom-up
        {
            std::fwrite(&pixels[(size_t)y * width * 3], 1, (size_t)width * 3, f);
        }
        std::fclose(f);
        std::printf("saved %dx%d screenshot to %s\n", width, height, path);
    }
    return ms;
}

int main(int argc, char **argv)
{
    glutInit(&argc, argv);
    glutSetOption(GLUT_MULTISAMPLE, 4);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH | GLUT_MULTISAMPLE);

    // Compute shaders need OpenGL 4.3. The compatibility profile keeps the
    // fixed-function matrices and GLUT shapes used for the scene working.
    glutInitContextVersion(4, 3);
    glutInitContextProfile(GLUT_COMPATIBILITY_PROFILE);

    glutInitWindowSize(w, h);
    glutCreateWindow("Cloth");

    GLenum err = glewInit();
    if (err != GLEW_OK)
    {
        std::fprintf(stderr, "glewInit failed: %s\n", (const char *)glewGetErrorString(err));
        return 1;
    }
    if (!GLEW_VERSION_4_3)
    {
        std::fprintf(stderr, "OpenGL 4.3 (compute shaders) is required, got %s\n", (const char *)glGetString(GL_VERSION));
        return 1;
    }

    glutDisplayFunc(display);
    glutKeyboardFunc(keyboard);
    glutSpecialFunc(special);
    glutMouseFunc(mouse);
    glutMotionFunc(motion);
    glutMouseWheelFunc(wheel);
    glutReshapeFunc(reshape);

    init();

    // --selftest [frames] [options]: run headless checks and exit. Options:
    //   --curtain, --preset n, --cut, --grab, --no-self-collision,
    //   --screenshot file.ppm, --classic, --light x y z, --render-bench,
    //   solver overrides --substeps --iterations --gs-iterations --jacobi --no-gs
    for (int i = 1; i < argc; i++)
    {
        if (std::strcmp(argv[i], "--selftest") != 0) continue;

        int frames = (i + 1 < argc && argv[i + 1][0] != '-') ? std::atoi(argv[i + 1]) : 200;
        showHelp = false;

        // Scene and preset first: they replace or reconfigure the cloth.
        for (int k = 1; k < argc; k++)
        {
            if (std::strcmp(argv[k], "--curtain") == 0) keyboard('c', 0, 0);
        }
        for (int k = 1; k + 1 < argc; k++)
        {
            if (std::strcmp(argv[k], "--preset") == 0) applyPreset((std::atoi(argv[k + 1]) - 1) % 3);
        }
        for (int k = 1; k < argc; k++)
        {
            if (std::strcmp(argv[k], "--no-self-collision") == 0) cloth->getParams().selfCollision = false;
            else if (std::strcmp(argv[k], "--cut") == 0) testCut = true;
            else if (std::strcmp(argv[k], "--grab") == 0) testGrab = true;
            else if (std::strcmp(argv[k], "--classic") == 0) fancy = false;
            else if (std::strcmp(argv[k], "--no-gs") == 0) cloth->getParams().gaussSeidelStretch = false;
            else if (k + 1 < argc && std::strcmp(argv[k], "--substeps") == 0) SUBSTEPS = std::atoi(argv[k + 1]);
            else if (k + 1 < argc && std::strcmp(argv[k], "--iterations") == 0) cloth->getParams().iterations = std::atoi(argv[k + 1]);
            else if (k + 1 < argc && std::strcmp(argv[k], "--gs-iterations") == 0) cloth->getParams().stretchIterations = std::atoi(argv[k + 1]);
            else if (k + 1 < argc && std::strcmp(argv[k], "--jacobi") == 0) cloth->getParams().jacobiScale = (float)std::atof(argv[k + 1]);
            else if (k + 3 < argc && std::strcmp(argv[k], "--light") == 0)
            {
                lightOverride = true;
                for (int c = 0; c < 3; c++) overrideLight[c] = (float)std::atof(argv[k + 1 + c]);
            }
        }

        int result = selfTest(frames);
        for (int k = 1; k < argc; k++)
        {
            if (std::strcmp(argv[k], "--render-bench") == 0)
            {
                std::printf("render: %.2f ms/frame at %dx%d\n", renderOffscreen(w, h, 120, nullptr), w, h);
            }
            else if (k + 1 < argc && std::strcmp(argv[k], "--screenshot") == 0)
            {
                if (renderOffscreen(1200, 1200, 1, argv[k + 1]) < 0.0) result = 1;
            }
        }
        return result;
    }

    glutTimerFunc(FRAME_MS, timer, 0);

    glutMainLoop();

    return 0;
}
