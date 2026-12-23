# ACamera

ACamera is an iPhone camera that builds each photo from a burst of RAW frames, using Google's published HDR+ method (the basis of the Pixel look).

## What happens on each tap

1. **Plan**: 5-12 frames, deliberately underexposed to protect highlights, plus longer frames for clean shadows when your hand is steady (HDR+ with bracketing).
2. **Capture**: Bayer RAW brackets, straight from the sensor, skipping Apple's processing.
3. **Align and merge**: 4-level tile alignment, then a per-frequency merge that rejects anything that moved.
4. **Finish**: stuck pixels, lens shading (iPhones store it as a formula in the DNG), white balance, demosaic, colour noise removal, edge-aware local tone mapping, dehaze, S-curve, vibrance that spares skin tones, three-scale sharpening.
5. **Match the viewfinder**: one lighting curve for every photo, fitted to what the live view showed, a little brighter. Night keeps dark skies and the colour of the lamps.
6. **Save**: HEIC in Display P3, to Photos. With HDR on (the switch at the top, iOS 18 and later) the file also holds a gain map, so bright areas shine on HDR screens and the photo looks normal everywhere else.

If a camera has no Bayer RAW, the app falls back to Apple's standard capture and saves that instead.

## Lens

Lens mode scans the live viewfinder, and the shutter freezes the frame for a closer look. The Lens button on your last photo does the same there. It uses free tools:

- On the phone: text, barcodes, QR codes and general object labels (Apple Vision), plus Live Text and Visual Look Up (VisionKit).
- Barcode look-up: [Open Food Facts](https://world.openfoodfacts.org) and its sister databases, open data under the ODbL licence. Only the barcode number is sent, and only when you tap Look up.
- Links and web searches open on top of the camera. For an exact visual match, share the photo to an app such as Google.

Before a public release, add a contact address to the `User-Agent` in `LensView.swift`; Open Food Facts asks apps for one.

## Put it on your iPhone from Windows

You need a GitHub account and your paid Apple Developer account.

1. In [App Store Connect](https://appstoreconnect.apple.com), create an app. Pick your own bundle ID, such as `com.yourname.acamera` (register it first under Identifiers on the developer site).
2. Under Users and Access > Integrations, create an App Store Connect API key with the **Admin** role and download the `.p8` file. Apple lets you download it only once.
3. Push this folder to a GitHub repository.
4. In the repository, open Settings > Secrets and variables > Actions.
   - Secrets: `ASC_KEY_ID`, `ASC_ISSUER_ID`, `ASC_KEY_P8` (the full text of the `.p8` file), `APPLE_TEAM_ID`
   - Variable: `BUNDLE_ID`
5. Actions > iOS > Run workflow. When it finishes and Apple has processed the build, install it from the TestFlight app.

Every push also compiles the app without signing, so errors show up in the Actions tab.

## Layout

| Path | Contents |
| --- | --- |
| `ACamera/App` | Swift: camera session, GPU runner, interface |
| `ACamera/Shaders/Pipeline.metal` | All image processing |
| `ACamera/Core` | C++: exposure planning, DNG calibration, colour, tone decisions, list of GPU passes |
| `tests` | Runs the real shaders and core on a Windows PC against simulated bursts |

The look is set in `bc_auto_tone` in `ACamera/Core/BurstCore.cpp` (brightness, contrast, vibrance, sharpness).

## Tests (Windows)

    pip install ziglang numpy scipy pillow
    sh tests/build.sh "python -m ziglang c++" harness.exe
    python tests/simulate.py harness.exe work hdr      # or indoor, night, single; BIAS=1 brightens by 1 EV, RAWSCALE=1 tests 12-bit samples,
                                                       # SEEN=0 ignores the viewfinder, SCENE=photo.png photographs a picture, NOISE=0.3 is a cleaner sensor,
                                                       # LENS=map describes the lens shading as a map instead of a formula

The HDR photo file is checked on the Mac of every push build (`tests/hdr`).

## References

- Hasinoff et al. 2016, [Burst photography for high dynamic range and low-light imaging on mobile cameras](https://research.google/pubs/burst-photography-for-high-dynamic-range-and-low-light-imaging-on-mobile-cameras/)
- Monod, Delon, Veit 2021, [An Analysis and Implementation of the HDR+ Burst Denoising Method](https://www.ipol.im/pub/art/2021/336/)
- Google Research: [HDR+ with Bracketing](https://research.google/blog/hdr-with-bracketing-on-pixel-phones/), [Night Sight](https://research.google/blog/night-sight-seeing-in-the-dark-on-pixel-phones/)
- Apple WWDC26: [Build a responsive camera app that launches quickly](https://developer.apple.com/videos/play/wwdc2026/303/), [Implement high resolution photo capture](https://developer.apple.com/videos/play/wwdc2026/304/)
