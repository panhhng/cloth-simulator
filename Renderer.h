#ifndef RENDERER_H
#define RENDERER_H

#include <GL/glew.h>

class GpuCloth;

// Draws the scene with per-pixel lighting and soft shadows.
//
// Each frame:
//   1. shadow pass: the cloth and ball are rendered into a depth map as seen
//      from the light;
//   2. main pass: the floor and ball use a Blinn-Phong shader, the cloth a
//      fabric shader (woven gingham pattern, soft wrap lighting, sheen at
//      grazing angles, light through the fabric). Everything samples the
//      shadow map with soft filtering, and darkens near the ball.
//
// Uses the fixed-function matrix stacks for the camera, so the caller sets up
// GL_PROJECTION and GL_MODELVIEW (view only) as before calling render().
class SceneRenderer
{
public:
    struct Scene
    {
        GpuCloth *cloth;
        float maxEdgeLength; // hide torn triangles longer than this

        bool sphereOn;
        float sphereCenter[3];
        float sphereRadius;

        bool floorOn;
        float floorY;
        float floorSize;
        float floorThickness;

        float lightPos[3]; // world space
    };

    SceneRenderer() = default;
    ~SceneRenderer();

    SceneRenderer(const SceneRenderer &) = delete;
    SceneRenderer &operator=(const SceneRenderer &) = delete;

    // Needs a current OpenGL 4.3 compatibility context.
    void init();

    void render(const Scene &scene);

private:
    static const int SHADOW_SIZE = 2048;

    GLuint shadowFbo = 0;
    GLuint shadowTex = 0;
    GLuint solidProgram = 0;
    GLuint clothProgram = 0;

    float lightVP[16];

    void renderShadowMap(const Scene &scene);
    void setCommonUniforms(GLuint program, const Scene &scene, const float cameraPos[3]);
};

#endif
