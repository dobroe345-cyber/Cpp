"""Apply the tested low-end graphics changes to Cpp f6029ee, then run bash build.sh.
Both files are verified before either is changed. Refuse unrelated source revisions.
"""
from pathlib import Path
from subprocess import check_output

root = Path(__file__).resolve().parents[1]

def blob(b):
    return check_output(['git', 'hash-object', '--stdin'], input=b).decode().strip()

def update(name, old, new, transform):
    path = root/name
    data = path.read_bytes()
    if blob(data) == new:
        return None
    if blob(data) != old:
        raise SystemExit(f'{name}: not the expected revision; no changes made')
    lines = [''] + data.decode().splitlines(keepends=True)
    transform(lines)
    out = ''.join(lines).encode()
    if blob(out) != new:
        raise SystemExit(f'{name}: output {blob(out)} differs from the tested build')
    return path, out

def page(t):
    t[536] = t[536].replace('automatic sharpness]', 'automatic sharpness, performance mode (optional)]')
    t[537] = t[537].replace('0..6', '0..7')
    t[545] = t[545].replace('}],', '},') + " {n:'Максимум FPS',d:'Для слабых устройств: проще земля и вода, без теней, облаков и травы. Карта экономит память при загрузке мира.',q:[.75,1,1,1,1],b:0}],\n"
    t[546] = t[546].replace('GDEF=4', 'GDEF=(navigator.deviceMemory<=4 || navigator.hardwareConcurrency<=4)?7:4')
    t[1186] = t[1186].replace("'Авто']", "'Авто','Адаптивная']")
    t[1187] = t[1187].replace("'Тени',", "'Тени',q[4]?'Выкл':").replace("'Облака',", "'Облака',q[4]?'Выкл':")
    t[1447] = t[1447].replace('S.total=82;', 'S.total=75+GQL.length;')
    t[1496] = t[1496].replace('авто-чёткость]', 'авто-чёткость, максимум FPS (если указан)]')

def engine(t):
    t[76] += '''// GQ[4] opts into the low-end renderer. Older pages and saved preset indices still work.
static bool lite = false;
'''
    t[284] = '''  GLuint p = glCreateProgram();
  for (GLuint shader : {sh(GL_VERTEX_SHADER, vs.c_str()), sh(GL_FRAGMENT_SHADER, fs.c_str())}) {
    glAttachShader(p, shader);
    glDeleteShader(shader); // release when the program is replaced on a quality change
  }
'''
    t[1047] = t[1047].replace('mapM = 2048; mapG = 1024;', 'mapM = lite ? 1024 : 2048; mapG = mapM / 2;')
    t[2046] = t[2046].replace('glUseProgram(ply.prog);', 'glUseProgram(ply.prog); curV = -1;')
    t[2192] += '  if (lite) return;\n'
    t[2204] = t[2204].replace('if (snowAt', 'if (lite || snowAt')
    t[2708] = t[2708].replace('if (ex*ex', 'if (!lite && ex*ex')
    t[3187] = '  const float D0 = lite ? 0.f : (shadow ? 25.f : 81.f), D1 = lite ? 196.f : (shadow ? 400.f : 900.f), DF = lite ? 5184.f : (shadow ? 6400.f : 8100.f);' + t[3187].split(';', 1)[1]
    t[3652] = t[3652].replace('1e9 : 3.0;', '1e9 : (lite ? 1.5 : 3.0);')
    t[3655] = t[3655].replace('if (ord.empty()) for', 'if (ord.empty()) {\n    for')
    t[3656] = '    sort(ord.begin(), ord.end()); // offsets are relative to the player and never change\n  }\n'
    t[3672] = t[3672].replace('if (!over())', 'if (!lite && !over())')
    t[3674] = t[3674].replace('j <= gz + 2;', 'j <= gz + 2 && !over();')
    t[3831] = t[3831].replace('setU(A, sky, lt, 8.f); if (!(dbgF & 2)) drawGrass(fr);', 'if (!lite && !(dbgF & 2)) { setU(A, sky, lt, 8.f); drawGrass(fr); }')
    t[3990] = t[3990].replace('if (dmOn', 'if (!lite && dmOn')
    t[4065] = '  if (!lite) grassBend(dt);\n'
    t[4072] = t[4072].replace('shOn = shOk', 'shOn = !lite && shOk')
    t[4088] = t[4088].replace('cloudOn = pitch', 'cloudOn = !lite && pitch')
    t[4102] = '  if (rpOn && !camDeep && !(dbgF & 32)) {   // skip the entire visibility pass if reflections are off\n'
    t[4104] = t[4104].replace('if (rpOn && !(dbgF & 32)) ', '')
    t[4192] = t[4192].replace('return SFN', 'return lite ? 600 : SFN')
    t[4199] = t[4199].replace('sMin = fminf', 'sMin = lite ? .68f : fminf')
    t[4211] += '''// Two RGBA8 buffers + one shared depth16 = 40 MiB at 2048. Keep only a
// complete 1x1 target in lite mode, including after a live quality change.
static GLuint shadowDepth;
static void resizeShadows() {
  const int size = lite ? 1 : 2048;
  glBindRenderbuffer(GL_RENDERBUFFER, shadowDepth);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, size, size);
  glActiveTexture(GL_TEXTURE0);
  shOk = !lite;
  for (int i = 0; i < 2; ++i) {
    glBindTexture(GL_TEXTURE_2D, i ? shTexB : shTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, i ? shFbo : shFboD);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) { shOk = false; continue; }
    glClearColor(1, 1, 1, 1); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  }
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  shTi = -1; shFirst = shDirty = true;
}
'''
    t[4215] = '''  bool nextLite = gqGet(4) > .5f, changed = nextLite != lite;
  if (changed) {
    lite = nextLite;
    resizeShadows();
    if (lite) {
      for (auto& kv : gcm) { GChunk* g = kv.second; if (g->vbo) glDeleteBuffers(1, &g->vbo); delete g; }
      gcm.clear();
    } else dmReset();
  }
  if (au && (!gqAuto || changed)) autoReset(); gqAuto = au;
'''
    t[4216] = t[4216].replace('if (sh_', 'if (changed || sh_')
    t[4223] += '  const float previousK = K;\n'
    t[4224] += '  if (lite && cw > 0 && ch > 0) K = fminf(K, sqrtf(320000.f/(float)(cw*ch)));\n'
    t[4226] += '''  // Active touch coordinates are in drawing-buffer pixels, not CSS pixels.
  if (previousK > 0 && previousK != K) {
    float r = K / previousK;
    st.x *= r; st.y *= r; st.bx *= r; st.by *= r;
    lk.x *= r; lk.y *= r;
  }
'''
    t[4231] = t[4231].replace('if (!uiCover())', 'if (!uiCover() && !mapOpen())')
    t[4250] += '''// Standalone WebGL 1 shaders keep the expensive material, shadow, wave and
// reflection code out of low-end drivers. vc contains baked light/slope/biome
// on land, depth/shore gradients on water. Preserve roads and day/night cues.
static const char* liteSurface = R"GLSL(
precision highp float;
varying vec3 vc, wp;
varying float d;
uniform vec3 fog, sd, ey, rmo;
uniform float lit, tw, tm, wsn;
uniform sampler2D rm;
void main() {
  float night = 1. - clamp(sd.y*4.+.6, 0., 1.);
  vec3 light = mix(lit,.62,night)*mix(vec3(1.),vec3(.55,.7,1.25),night);
  vec3 ray = normalize(wp-ey);
  float sun = max(dot(ray,sd),0.); sun *= sun;
  vec3 haze = mix(fog,vec3(1.,.5,.22),sun*sun*tw*.8*(1.-abs(ray.y)));
  float a = 1.;
#ifdef LAND
  float sand = max(1.-smoothstep(.8,2.3,wp.y),smoothstep(.2,.8,vc.b));
  float snow = smoothstep(1.2,1.8,-vc.b);
  float rock = smoothstep(.06,.15,1.-vc.g);
  vec3 c = mix(vec3(.27,.43,.13),vec3(.81,.69,.49),sand);
  c = mix(c,vec3(.89,.93,.99),snow*(1.-.5*sand));
  c = mix(c,vec3(.43,.4,.37),rock);
  if (rmo.z > 0.) {
    vec4 mask = texture2D(rm,(wp.xz-rmo.xy)/rmo.z);
    c = mix(c,vec3(.47,.35,.21),smoothstep(.3,.62,mask.g));
    c = mix(c,vec3(.3,.3,.32),smoothstep(.35,.6,mask.r));
    c = mix(c,vec3(.54,.53,.51),smoothstep(.46,.54,mask.b));
    c = mix(c,vec3(.93,.77,.24),mask.a*max(mask.b,mask.r));
  }
  c *= mix(vc.r,1.08,sand*(1.-rock));
  c = mix(c,vec3(.025,.34,.38),1.-smoothstep(-2.,-.2,wp.y));
  c *= light*mix(vec3(1.),vec3(1.,.78,.58),tw*.8);
#else
  float deep = smoothstep(.03,2.9,vc.r);
  float rim = 1.-abs(ray.y); rim *= rim;
  float wave = sin(dot(wp.xz,vec2(.58,.4))-tm*2.2);
  vec3 c = mix(vec3(.13,.72,.66),vec3(.025,.30,.36),deep);
  c = mix((c+.035*wave)*light,haze,.12+.48*rim);
  a = clamp(.21+.6*deep+.52*rim,.2,.99);
#endif
  gl_FragColor = vec4(mix(c,haze,clamp(d/(78.-23.*wsn),0.,1.)),a);
}
)GLSL";
'''
    t[4253] = t[4253].replace('rpOn = mu', 'rpOn = !lite && mu')
    t[4279] += '''  if (lite) {
    fs0 = strRep(fs0, "uniform float ss;", "const float ss=0.;");
    fs0 = strRep(fs0, "110.-50.*wsn", "78.-23.*wsn");
    fs0 = strRep(fs0, "110.-50.*wsn", "78.-23.*wsn");
  }
'''
    t[4285] += '    if (lite && (k == V_T1 || k == V_T2)) fs = string(k == V_T1 ? "#define LAND\\n" : "") + liteSurface;\n'
    t[4289] += '  lite = gqGet(4) > .5f;\n'
    t[4311] = '''    glGenRenderbuffers(1, &shadowDepth);
    glBindRenderbuffer(GL_RENDERBUFFER, shadowDepth); // WebGL requires a first bind before attachment
'''
    t[4312] = t[4312].replace(' shOk = true;', '')
    t[4315] = ''
    t[4319] = t[4319].replace('GL_RENDERBUFFER, rb);','GL_RENDERBUFFER, shadowDepth);')
    t[4320] = t[4321] = ''
    t[4323] = '    resizeShadows();\n'

if __name__ == '__main__':
    changes = [update('index.html', 'a688b3c3ef9b38a94464ad215a4cd571dcd0afd4', '068de2fd65355b609d0853fe315063b87eb00813', page),
               update('main.cpp', '32f67315ee5a0ea93172d760146c9482d73d3bf6', '834f8178f4ee12881bb8c52c472a8119d9fcbcf8', engine)]
    for item in changes:
        if item:
            item[0].write_bytes(item[1])
    print('Max FPS sources verified. Build with bash build.sh (Emscripten 3.1.58).')
