#include <GL/glew.h>
#include <GL/freeglut.h>
#include <cstdio>
#include <cstdlib>
#include "GpuCloth.h"

GpuCloth *cloth = nullptr;

// Same physical size as before (~2.4 m and ~0.9 m), at 4x the resolution.
const float SPACING = 0.025f;
const int SHEET_N = 97;   // 96 * 0.025 = 2.4
const int CURTAIN_N = 37; // 36 * 0.025 = 0.9

// 150 steps of 0.1 ms = 15 ms of simulated time per update.
const float DT = 0.0001f;
const int SUBSTEPS = 150;

// Centred over the ball (x and z from -1.2 to 1.2), so it drapes instead of sliding off.
GpuCloth *makeSheet() { return new GpuCloth(SHEET_N, SHEET_N, {-1.2f, 0.8f, 1.2f}, SPACING); }

int w = 600;
int h = 600;

bool isCurtain = false;

GpuCloth::SphereCollider sphere = {
    true,
    {0.0f, -0.15f, 0.0f},
    0.25,
    0.02,
    0.05};

GpuCloth::PlatformCollider platform = {
    true,
    -0.8,
    0.02,
    0.05};

void init()
{
    glClearColor(0.1, 0.1, 0.1, 1.0);
    glEnable(GL_DEPTH_TEST);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluPerspective(45.0, 1.0, 0.1, 100.0);

    glEnable(GL_COLOR_MATERIAL);
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);

    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glEnable(GL_NORMALIZE);

    // Light the back of the cloth correctly when it folds over.
    glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE);

    GLfloat ambient[] = {0.35, 0.35, 0.35, 1.0};
    GLfloat diffuse[] = {0.9, 0.9, 0.9, 1.0};
    GLfloat specular[] = {0.4, 0.4, 0.4, 1.0};
    GLfloat light_position[] = {2.0, 3.0, 4.0, 1.0};

    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, ambient);
    glLightfv(GL_LIGHT0, GL_DIFFUSE, diffuse);
    glLightfv(GL_LIGHT0, GL_SPECULAR, specular);
    glLightfv(GL_LIGHT0, GL_POSITION, light_position);

    cloth = makeSheet();
}

void renderCloth()
{
    glColor3f(0.7, 0.3, 0.3);
    // Hide triangles stretched past 8x the spacing (torn areas), as before.
    cloth->draw(SPACING * 8.0f);
}

void display()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    gluLookAt(
        0.0, 0.2, 3.0,
        0.0, 0.0, 0.0,
        0.0, 1.0, 0.0);

    glRotatef(25, 1, 0, 0);
    glRotatef(-25, 0, 1, 0);

    if (isCurtain)
    {
        GLfloat light_position[] = {2.0, 1.0, -2.0, 1.0};
        glLightfv(GL_LIGHT0, GL_POSITION, light_position);
    }
    else
    {
        GLfloat light_position[] = {2.0, 3.0, 4.0, 1.0};
        glLightfv(GL_LIGHT0, GL_POSITION, light_position);
    }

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

    renderCloth();
    glutSwapBuffers();
}

void update(int value)
{
    cloth->update(DT, SUBSTEPS, sphere, platform);

    glutPostRedisplay();
}

void keyboard(unsigned char key, int x, int y)
{
    if (key == 27)
    {
        exit(0);
    }
    else if (key == 's')
    {
        update(0);
    }
    else if (key == 'r')
    {
        delete cloth;

        isCurtain = false;
        sphere.enabled = true;
        platform.enabled = true;

        cloth = makeSheet();

        glutPostRedisplay();
    }
    else if (key == 'b')
    {
        sphere.enabled = !sphere.enabled;
        glutPostRedisplay();
    }
    else if (key == 'p')
    {
        platform.enabled = !platform.enabled;
        glutPostRedisplay();
    }
    else if (key == 'c')
    {
        delete cloth;

        isCurtain = !isCurtain;

        if (isCurtain)
        {
            sphere.enabled = false;
            platform.enabled = false;

            cloth = new GpuCloth(CURTAIN_N, CURTAIN_N, {-0.5f, 0.5f, 0.0f}, SPACING);

            for (int j = 0; j < cloth->getCols(); j++)
            {
                cloth->setFixed(0, j, true);
            }
        }
        else
        {
            sphere.enabled = true;
            platform.enabled = true;

            cloth = makeSheet();
        }

        glutPostRedisplay();
    }
}

int main(int argc, char **argv)
{
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH);

    // Compute shaders need OpenGL 4.3. The compatibility profile keeps the
    // fixed-function lighting and GLUT shapes used for the scene working.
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

    init();

    glutMainLoop();

    return 0;
}