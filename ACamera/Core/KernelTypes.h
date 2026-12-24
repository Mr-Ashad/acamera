// Shared by Metal, the C++ core and the desktop test harness. 32-bit scalars only, so layout is identical everywhere.
#ifndef KERNEL_TYPES_H
#define KERNEL_TYPES_H
#define BC_MAX_FRAMES 12
#define BC_PARAMS_SLOT 8

struct KP {
    int w, h;               // raw size
    int pw, ph;             // Bayer-plane size (w/2, h/2)
    int sw, sh, dw, dh;     // source / destination size of the current pass
    int frame, refFrame, nFrames;
    int tile, stride, radius, norm;
    int tilesX, tilesY, prevX, prevY, ratioLevel, prevStride;
    int parityX, parityY;
    int step, dirX, dirY, flag;
    int gmW, gmH;           // lens shading map size
    int cfa[4];             // colour (0=R 1=G 2=B) at (0,0) (1,0) (0,1) (1,1)
    float black[4];
    float invRange;
    float clipLevel;
    float ratio[BC_MAX_FRAMES];   // exposure relative to the reference frame
    float noiseS, noiseR;         // variance = S * x + R, normalised to white = 1
    float tau, spatial;
    float wb[4];            // per CFA position
    float ccm[9];           // white balanced camera RGB -> linear Display P3
    float expo, lift, shoulder;   // the lighting curve: overall gain, extra light for shadows, where highlights level off
    float blackPoint, contrast, vibrance;
    float sharp[3], core[3];
    float chromaSigma, eps;
    float clarity;          // extra mid-size contrast
    float sharpCap;
    float colorFloor;       // linear brightness below which colour is mostly noise
    float srPrior;          // weight of the demosaiced guide in multi-frame super-res
    float fusHigh;          // synthetic short exposure factor for exposure fusion (<= 1)
    float fusShadow;        // synthetic long exposure factor for exposure fusion (>= 1)
    float fusMidWeight;     // relative anchor weight of the base exposure in exposure fusion
};
#endif
