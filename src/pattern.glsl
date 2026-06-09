#ifdef GL_ES
precision mediump float;
#endif

#extension GL_OES_standard_derivatives : enable

uniform vec2 u_resolution;

const float SCALE = 10.0;
const float LINE_WIDTH = 0.015;

const vec3 BG_COLOR = vec3(0.99, 0.96, 0.89);
const vec3 LINE_COLOR = vec3(0.96, 0.80, 0.45);

const float PI = 3.14159265359;

float sdfPattern(vec2 p) {
    p = abs(p);
    if (p.x < p.y) p.xy = p.yx;

    float t = tan(PI / 8.0);
    float k_line = 0.5 * t / (1.0 + t);

    float d1 = p.y - k_line;
    float d2 = (p.x + p.y - 0.5) * sqrt(0.5);

    return min(abs(d1), abs(d2));
}

void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution.xy;

    float aspect = u_resolution.x / u_resolution.y;
    uv.x *= aspect;

    vec2 p = uv * SCALE;
    vec2 pFract = fract(p) - 0.5;

    float d = sdfPattern(pFract);

    float aa = fwidth(d) * 0.7;

    float line = smoothstep(LINE_WIDTH + aa, LINE_WIDTH - aa, d);

    vec3 color = mix(BG_COLOR, LINE_COLOR, line);

    gl_FragColor = vec4(color, 1.0);
}