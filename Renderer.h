#ifndef RENDERER_H
#define RENDERER_H

#include <GL/glew.h>

class GpuCloth;

// Draws the scene with per-pixel lighting and soft shadows.
//
// Each frame:
//   1. shadow pass: the cloth and ball are rendered into a depth map as seen
//      from the light;
//   2. main pass: a gradient backdrop; the floor (tiled) and ball use a
//      Blinn-Phong shader, the cloth a fabric shader (woven pattern, soft wrap
//      lighting, sheen at grazing angles, light through the fabric).
//      Everything samples the shadow map with soft filtering, darkens near
//      the ball, and fades into the backdrop with distance.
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

    // How the cloth looks. Colours are sRGB (0-1).
    struct Fabric
    {
        enum Pattern { GINGHAM = 0, SOLID = 1, TWILL = 2 };
        Pattern pattern;
        float colorA[3];       // dye colour (solid: the colour)
        float colorB[3];       // second thread colour (gingham, twill)
        float checkSize;       // gingham check, metres
        float threadsPerMeter; // fine weave; fades out when too small to see
        float wrap;            // soft diffuse: light reaches past the terminator
        float sheen;           // brightening at grazing angles
        float translucency;    // light passing through when backlit
    };

    SceneRenderer() = default;
    ~SceneRenderer();

    SceneRenderer(const SceneRenderer &) = delete;
    SceneRenderer &operator=(const SceneRenderer &) = delete;

    // Needs a current OpenGL 4.3 compatibility context.
    void init();

    void setFabric(const Fabric &fabric);

    void render(const Scene &scene);

private:
    static const int SHADOW_SIZE = 2048;

    GLuint shadowFbo = 0;
    GLuint shadowTex = 0;
    GLuint solidProgram = 0;
    GLuint clothProgram = 0;
    GLuint skyProgram = 0;

    float lightVP[16];

    void renderShadowMap(const Scene &scene);
    void setCommonUniforms(GLuint program, const Scene &scene, const float cameraPos[3]);
};

#endif
