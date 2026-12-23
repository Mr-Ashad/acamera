"""Simulates handheld RAW bursts with known ground truth, runs the real pipeline code on them, and measures the result.
usage: simulate.py <harness exe> <work dir> <scenario>"""
import sys, os, struct, subprocess, numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates, gaussian_filter
exe, work, name = sys.argv[1:4]
SC = {  # exposure of the reference relative to a normal exposure, noise (S,R), exposure ratios, shake px, night
 'hdr':     dict(under=2.4, S=6e-4, R=2e-6, ratios=[1]*5+[4], shake=5, night=0),
 'indoor':  dict(under=1.6, S=4e-3, R=3e-5, ratios=[1]*8+[2], shake=6, night=0),
 'night':   dict(under=1.0, S=1.5e-2, R=3e-4, ratios=[1]*9+[2]*3, shake=10, night=1),
 'single':  dict(under=2.4, S=6e-4, R=2e-6, ratios=[1], shake=0, night=0)}
c = SC[name]; bias = float(os.environ.get('BIAS', '0')); noise = float(os.environ.get('NOISE', '1')); c['S'] *= noise; c['R'] *= noise**2; c['under'] /= 2**bias     # exposure compensation in EV
W, H = map(int, os.environ.get('SIZE', '1024x768').split('x')); rng = np.random.default_rng(7)
d = os.path.join(work, name); os.makedirs(d, exist_ok=True)

def fractal(h, w, beta, r):
    f = np.fft.fft2(r.normal(size=(h, w))); fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing='ij')
    a = np.real(np.fft.ifft2(f / np.maximum(np.hypot(fx, fy), 1/w)**beta)); return (a - a.mean()) / a.std()
S2 = 2; w2, h2 = W*S2, H*S2
img = Image.new('RGB', (w2, h2), (120, 112, 100)); dr = ImageDraw.Draw(img)
pal = [(115,82,68),(194,150,130),(98,122,157),(87,108,67),(133,128,177),(103,189,170),(214,126,44),(80,91,166),(193,90,99),(94,60,108),(157,188,64),(224,163,46),
       (56,61,150),(70,148,73),(175,54,60),(231,199,31),(187,86,149),(8,133,161),(243,243,242),(200,200,200),(160,160,160),(122,122,121),(85,85,85),(52,52,52)]
for i, p in enumerate(pal): x, y = 80+(i%6)*110, 900+(i//6)*110; dr.rectangle([x, y, x+98, y+98], fill=p)
font = lambda s: ImageFont.truetype('arial.ttf', s)
dr.rectangle([860, 880, 1420, 1340], fill=(235,232,225))
for i, s in enumerate((60, 40, 28, 20, 15)): dr.text((890, 900+[0,80,140,185,215][i]), 'Burst camera 0123', fill=(25,25,30), font=font(s))
for i in range(12): dr.line([(890+i*(6+i), 1180), (890+i*(6+i), 1320)], fill=(20,20,20), width=1+i//3)
srgb = np.asarray(img).astype(np.float64)/255
lin = np.where(srgb <= .04045, srgb/12.92, ((srgb+.055)/1.055)**2.4)
tex = fractal(h2, w2, 1.0, rng)
lin[780:880, :] *= np.exp(.35*tex[780:880, :, None]); lin[1380:, :] *= np.exp(.5*tex[1380:, :, None])*np.array([.5,.9,.4])
lin[:780, 1000:] *= np.exp(.15*tex[:780, 1000:, None])
light = np.full((h2, w2), .35 if not c['night'] else .5)
light *= np.linspace(.5, 1.3, w2)[None, :]
wy, wx = slice(80, 700), slice(120, 860)              # window onto a bright landscape
g = np.linspace(0, 1, 620)[:, None]; sky = np.stack([.25+.2*g, .45+.2*g, .85-.05*g], -1)*np.ones((1, 740, 1))
cl = np.clip(fractal(620, 740, 1.6, rng)*.5+.2, 0, 1)[..., None]; sky = sky*(1-cl)+cl*.95
hill = 400+40*np.sin(np.arange(740)/90)+15*fractal(740, 740, 1.5, rng)[0]; m = np.arange(620)[:, None] > hill
green = np.array([.10,.20,.05])*np.exp(.6*fractal(620, 740, .9, rng))[..., None]; sky = np.where(m[..., None], green, sky)
lin[wy, wx] = sky; light[wy, wx] = 2.2 if not c['night'] else .25
light = gaussian_filter(light, 2); scene = lin*light[..., None]
if os.environ.get('SCENE'):       # a photo to photograph, for judging the look on real motifs
    ph = np.asarray(Image.open(os.environ['SCENE']).convert('RGB').resize((w2, h2), Image.LANCZOS)).astype(np.float64)/255
    scene = np.where(ph <= .04045, ph/12.92, ((ph+.055)/1.055)**2.4)*float(os.environ.get('LIGHT', '.45'))
XYZ = np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]])
CM2 = np.array([[.86,-.33,-.09],[-.42,1.26,.17],[-.06,.18,.55]]); CM1 = np.array([[1.05,-.52,-.02],[-.38,1.24,.15],[-.03,.17,.60]])
cam = scene @ (CM2 @ XYZ).T; neutral = CM2 @ np.array([.95047,1,1.08883]); cam /= neutral[1]; neutral = neutral/neutral[1]
sharp = cam[..., 1]; blur = float(os.environ.get('BLUR', '0.6'))        # lens and pixel blur in output pixels (sigma)
if blur: cam = gaussian_filter(cam, (blur*S2, blur*S2, 0))
yy, xx = np.mgrid[0:H, 0:W].astype(float)
gmW, gmH = 17, 13; gy, gx = np.mgrid[0:gmH, 0:gmW]; gm = 1+.9*(((gx/(gmW-1)-.5)**2+(gy/(gmH-1)-.5)**2)*2)
# real iPhones (here an XS) describe lens shading as a formula and leave the corners 3.4 times darker; LENS=map tests the other way DNG files do it
K = (1.512, 4.192, -9.238, 8.718, -2.75); formula = os.environ.get('LENS', 'formula') == 'formula'
r2 = (((xx+.5)/W-.5)**2*W*W+((yy+.5)/H-.5)**2*H*H)/((W*W+H*H)/4)
shade = 1/(1+sum(k*r2**(i+1) for i, k in enumerate(K))) if formula else 1/map_coordinates(gm, [(yy+.5)/H*(gmH-1), (xx+.5)/W*(gmW-1)], order=1)
cfa = [2,1,1,0]; black, white = 528, 4095
scale = int(os.environ.get('RAWSCALE', '4'))     # iPhones deliver 14-bit samples while the DNG describes 12-bit ones; 1 = same scale
STUCK = np.random.default_rng(3).integers((20, 20), (H-20, W-20), (12, 2))
def frame(k, dx, dy, rot, ratio, noise=True):
    cy, cx = H/2, W/2; sx = cx+(xx-cx)*np.cos(rot)-(yy-cy)*np.sin(rot)+dx; sy = cy+(xx-cx)*np.sin(rot)+(yy-cy)*np.cos(rot)+dy
    out = np.zeros((H, W)); bx, by = 700+14*k, 250+5*k; ball = (sx-bx)**2+(sy-by)**2 < 45**2
    for i in range(4):
        a, b = i >> 1, i & 1; ch = cam[..., cfa[i]]
        v = map_coordinates(ch, [sy[a::2, b::2]*S2+.5, sx[a::2, b::2]*S2+.5], order=1, mode='nearest')
        v = np.where(ball[a::2, b::2], [.30,.12,.05][cfa[i]]*neutral[cfa[i]], v); out[a::2, b::2] = v
    x = out*shade/c['under']*ratio
    if noise: x[STUCK[:, 0], STUCK[:, 1]] += .25     # stuck pixels, always in the same place on the sensor
    if noise: x = x+rng.normal(size=x.shape)*np.sqrt(c['S']*np.maximum(x, 0)+c['R'])
    return x
q = lambda x: np.clip(np.round((x*(white-black)+black)*scale), 0, white*scale).astype('<u2')
n = len(c['ratios']); path = np.cumsum(rng.normal(size=(n, 2)), 0)*c['shake']/2; path -= path[0]; rot = np.cumsum(rng.normal(size=n))*4e-4; rot -= rot[0]
with open(d+'/frames.raw', 'wb') as f:
    for k in range(n): f.write(q(frame(k, *path[k], rot[k], c['ratios'][k])).tobytes())
base = .01
# the viewfinder: Apple's normal exposure with an ordinary film-like curve
enc = lambda x: np.where(x <= .0031308, 12.92*x, 1.055*np.maximum(x, 1e-9)**(1/2.4)-.055)
view = enc(1-np.exp(-1.9*np.maximum(scene[::4, ::4] @ np.array([.2126, .7152, .0722]), 0)*2**bias)); at = (10, 25, 50, 75, 90)
seen = np.percentile(view, at) if os.environ.get('SEEN', '1') == '1' else [0]*5
with open(d+'/burst.txt', 'w') as f:
    f.write(f"{W} {H} {n} {c['night']} {base*c['under']*2**bias} 100 {' '.join(map(str, cfa))}\n"+''.join(f'{base*r} 100\n' for r in c['ratios'])+f'{bias} {" ".join(f"{v:.4f}" for v in seen)}\n')
# a small DNG: colour tags in IFD0, sensor tags in a SubIFD, as iPhones write them
def ifd(tags, at):
    tags = sorted(tags); body = b''; head = struct.pack('<H', len(tags)); off = at+2+12*len(tags)+4
    for t, ty, cnt, data in tags:
        if len(data) <= 4: head += struct.pack('<HHI', t, ty, cnt)+data.ljust(4, b'\0')
        else: head += struct.pack('<HHII', t, ty, cnt, off+len(body)); body += data+b'\0'*(len(data)%2)
    return head+b'\0'*4+body
rat = lambda v: b''.join(struct.pack('<ii', int(round(x*10000)), 10000) for x in np.ravel(v))
ops = struct.pack('>I', 4)
for i in range(4):
    body = struct.pack('>10I', i>>1, i&1, H, W, 0, 1, 2, 2, gmH, gmW)+struct.pack('>4dI', 1/(gmH-1), 1/(gmW-1), 0, 0, 1)+gm.astype('>f4').tobytes()
    ops += struct.pack('>4I', 9, 0x01030000, 0, len(body))+body
vig = struct.pack('>I', 1)+struct.pack('>4I', 3, 0x01030000, 0, 56)+struct.pack('>7d', *K, .5, .5)
sub = [(256,4,1,struct.pack('<I',W)),(257,4,1,struct.pack('<I',H)),(50713,3,2,struct.pack('<HH',2,2)),(50714,3,4,struct.pack('<4H',*[black]*4)),(50717,4,1,struct.pack('<I',white)),(51022,7,len(vig),vig) if formula else (51009,7,len(ops),ops)]
top = lambda p: [(330,4,1,struct.pack('<I',p)),(50721,10,9,rat(CM1)),(50722,10,9,rat(CM2)),(50728,5,3,rat(neutral)),(50778,3,1,struct.pack('<H',17)),(50779,3,1,struct.pack('<H',21)),
                 (51041,12,2,struct.pack('<2d',c['S'],c['R']))]
p = 8+len(ifd(top(0), 8)); open(d+'/ref.dng', 'wb').write(b'II'+struct.pack('<HI', 42, 8)+ifd(top(p), 8)+ifd(sub, p))
r = subprocess.run([exe, d], capture_output=True, text=True, timeout=100); print(name, r.stdout, r.stderr, r.returncode)
if r.returncode: sys.exit(1)
ref = int(r.stdout.split('reference ')[1].split()[0])
truth = frame(ref, *path[ref], rot[ref], 1, False)
raw = np.fromfile(d+'/frames.raw', '<u2').reshape(n, H, W)[ref]; one = (raw.astype(float)/scale-black)/(white-black)
mg = np.fromfile(d+'/merged.f16', '<f2').reshape(H//2, W//2, 4).astype(float); me = np.zeros((H, W))
for i in range(4): me[i>>1::2, i&1::2] = mg[..., i]
ok = truth < .97; psnr = lambda a, m=ok: -10*np.log10(np.mean((a-truth)[m & ok]**2))
box = (np.abs(xx-(700+60)) < 180) & (np.abs(yy-(250+20)) < 100)
print(f'{name}: RAW PSNR single frame {psnr(one):.1f} dB -> merged {psnr(me):.1f} dB (noise power down {10**((psnr(me)-psnr(one))/10):.1f}x of {sum(c["ratios"])} ideal); around the moving ball {psnr(one, box):.1f} -> {psnr(me, box):.1f} dB')
lin3 = np.fromfile(d+'/linear.f16', '<f2').reshape(H, W, 4).astype(float)
gp = [lin3[int(955+i//6*110-60+60)//2-3:int(955+i//6*110)//2+15, int(80+(i%6)*110)//2+15:int(80+(i%6)*110)//2+35, :3].mean((0, 1)) for i in range(18, 23)]
print('  neutral patches R/G, B/G:', [f'{a[0]/a[1]:.2f} {a[2]/a[1]:.2f}' for a in gp])
out = np.fromfile(d+'/out.rgba', np.uint8).reshape(H, W, 4)[..., :3]; Image.fromarray(out).save(d+'/out.png')
# detail against the scene without lens blur: contrast (1 = as in reality, relative to coarse structure) and correlation (noise lowers it)
def detail(image):
    a, b = np.log(np.maximum(image, 4e-3)), np.log(np.maximum(gt, 1e-3)); res = []
    band = lambda v, s: gaussian_filter(v, s)-gaussian_filter(v, s*2) if s else v-gaussian_filter(v, .8)
    for s in (6, 0, .8, 1.6):
        u, v = band(a, s)[tex_area], band(b, s)[tex_area]; res.append(((u*v).mean()/(v*v).mean(), np.corrcoef(u, v)[0, 1]))
    return ', '.join(f'{n} {g/res[0][0]:.2f} (r {c:.2f})' for n, (g, c) in zip(('finest', 'fine', 'medium'), res[1:]))
cy, cx = H/2, W/2; a, (dx, dy) = rot[ref], path[ref]
sx = cx+(xx-cx)*np.cos(a)-(yy-cy)*np.sin(a)+dx; sy = cy+(xx-cx)*np.sin(a)+(yy-cy)*np.cos(a)+dy
cam_ = map_coordinates(cam[..., 1], [sy*S2+.5, sx*S2+.5], order=1, mode='nearest')
gt = map_coordinates(sharp, [sy*S2+.5, sx*S2+.5], order=1, mode='nearest')
tex_area = np.zeros((H, W), bool); tex_area[700:-10, 10:-10] = 1; tex_area[395:432, 10:-10] = 1
lum = np.where(out/255. <= .04045, out/255./12.92, ((out/255.+.055)/1.055)**2.4) @ np.array([.2290, .6917, .0793])
print('  brightness viewfinder', np.round(np.percentile(view, at), 2), 'photo', np.round(np.percentile(enc(lum), at), 2))
hdr = np.fromfile(d+'/hdr.f16', '<f2').reshape(H//4, W//4, 4)[..., 0]; print(f'  HDR gain: max {hdr.max():.2f}, area above 1.2x {(hdr > 1.2).mean()*100:.0f}%')
print('  detail kept:', detail(lum)); print('  before tone and sharpening:', detail(lin3[..., :3] @ np.array([.2290, .6917, .0793])))
# even light: on plain surfaces equal scene brightness must give equal photo brightness, whatever is next to it
e = gaussian_filter(enc(lum), 4); t = np.log2(np.maximum(gaussian_filter(gt, 4), 1e-3)); flat = np.zeros((H, W), bool)
flat[12:375, 12:490] = 1; flat[20:370, 40:450] = 0; flat[530:655, 640:700] = 1; flat[450:680, 725:1010] = 1
if not os.environ.get('SCENE'):
    b = np.round(t[flat]*5); v = e[flat]; r = np.concatenate([v[b == k]-v[b == k].mean() for k in np.unique(b) if (b == k).sum() > 200]); print(f'  uneven light on plain surfaces: {r.std()*100:.1f} %, worst {np.percentile(np.abs(r), 99)*100:.1f} %')
    print('  corner light: linear, corners / centre against the truth', [f'{(lin3[a, b, 1].mean()/cam_[a, b].mean())/(lin3[H//2-20:H//2+20, 500:540, 1].mean()/cam_[H//2-20:H//2+20, 500:540].mean()):.2f}' for a, b in ((slice(4, 20), slice(4, 30)), (slice(4, 20), slice(-30, -4)), (slice(-24, -4), slice(4, 30)), (slice(-24, -4), slice(-30, -4)))])
diff = [abs(out[y-1:y+2, x-1:x+2].astype(int)-np.median(out[y-6:y+7, x-6:x+7].reshape(-1, 3), 0)).max() for y, x in STUCK]; print('  stuck pixels left visible:', sum(v > 60 for v in diff), 'of', len(diff))
nv = lambda x: np.clip(np.where(x <= .0031308, 12.92*x, 1.055*np.maximum(x, 1e-9)**(1/2.4)-.055), 0, 1)
hh = one; s = np.stack([hh[1::2, 1::2]/neutral[0], (hh[0::2, 1::2]+hh[1::2, 0::2])/2, hh[0::2, 0::2]/neutral[2]], -1)*c['under']/shade[::2, ::2, None]
Image.fromarray((nv(np.clip(s, 0, 1))*255).astype(np.uint8)).resize((W, H), Image.BICUBIC).save(d+'/single.png')
