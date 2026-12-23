// Portable (no Apple APIs) brain of the camera: exposure planning, DNG metadata, colour science,
// auto-exposure of the finished photo, and the exact list of GPU passes. The app and the desktop
// tests run the same list, so what is tested is what ships.
#ifndef BURST_CORE_H
#define BURST_CORE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define BC_FRAMES_MAX 12
#define BC_SEEN_AT {0.10f, 0.25f, 0.50f, 0.75f, 0.90f}

typedef struct { double duration; float iso; } BCExposure;

typedef struct {
    double meteredDuration, minDuration, maxDuration;
    float meteredISO, minISO, maxISO;
    float shake;            // RMS rotation rate in rad/s
    bool night;
} BCPlanInput;

// Fills `out` (at least BC_FRAMES_MAX entries), returns the number of frames.
int bc_plan_burst(const BCPlanInput *in, BCExposure *out);

typedef struct {
    float black[4];         // per CFA position
    float white;
    float neutral[3];
    float cm1[9], cm2[9], fm1[9], fm2[9];
    int illum1, illum2;
    bool hasColor, hasForward, hasNoise;
    float noiseS, noiseR;
    int gmW, gmH;           // 0 when there is no lens shading map
    float gainMap[64 * 64 * 4];
} BCDng;

bool bc_parse_dng(const uint8_t *data, size_t size, BCDng *out);

typedef struct BCPipeline BCPipeline;

typedef struct {
    int width, height, frameCount;
    int cfa[4];                       // 0=R 1=G 2=B at (0,0) (1,0) (0,1) (1,1)
    BCExposure exposure[BC_FRAMES_MAX];
    double meteredDuration;
    float meteredISO;
    float bias;                       // exposure compensation in EV, already part of the metered exposure
    float seen[5];                    // viewfinder brightness (0...1) at BC_SEEN_AT of its pixels; all 0 = unknown
    bool night;
} BCBurst;

// iPhones hand over 14-bit samples, while the DNG may describe the same frame in 12 bits. Finds the scale
// between the two from the pixels and applies it to black and white. `hint` is the scale of the last sure
// answer (0 = none), used when a flat scene fits several. Returns the scale; `sure` tells if it was unambiguous.
float bc_match_levels(const uint16_t *frames, const BCBurst *burst, BCDng *dng, float hint, bool *sure);

// Sharpest of the first three normally exposed frames ("lucky imaging").
int bc_pick_reference(const uint16_t *frames, const BCBurst *burst);

BCPipeline *bc_pipeline_create(const BCBurst *burst, const BCDng *dng, int reference);
void bc_pipeline_destroy(BCPipeline *);

int bc_buffer_count(const BCPipeline *);
size_t bc_buffer_size(const BCPipeline *, int id);
int bc_raw_buffer(void);              // tightly packed uint16 frames, filled by the caller
float bc_corner_gain(const BCDng *);  // how much the lens shading correction brightens the corners
int bc_gainmap_buffer(void);          // filled from bc_gainmap_data
int bc_luma_buffer(void);             // read back between the two stages
int bc_output_buffer(void);           // RGBA8, Display P3
int bc_hdr_buffer(void);              // RGBA16F, width/4 x height/4: linear gain for HDR screens, 1...4
float bc_hdr_headroom(const BCPipeline *, const uint16_t *gains);     // the largest gain in it
const float *bc_gainmap_data(const BCPipeline *);

// Between stage 0 and stage 1: analyses the quarter-size luminance and builds stage 1.
void bc_auto_tone(BCPipeline *, const uint16_t *halfLuma);

typedef struct { int buffer; size_t offset; } BCBinding;
int bc_pass_count(const BCPipeline *, int stage);
const char *bc_pass_kernel(const BCPipeline *, int stage, int pass);
int bc_pass_binding_count(const BCPipeline *, int stage, int pass);
BCBinding bc_pass_binding(const BCPipeline *, int stage, int pass, int slot);
const void *bc_pass_params(const BCPipeline *, int stage, int pass);
size_t bc_params_size(void);
void bc_pass_grid(const BCPipeline *, int stage, int pass, int *x, int *y);
bool bc_pass_is_tiled(const BCPipeline *, int stage, int pass);   // grid counts threadgroups of 16x1

int bc_kernel_count(void);
const char *bc_kernel_name(int index);

#ifdef __cplusplus
}
#endif
#endif
