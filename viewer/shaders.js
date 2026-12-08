export const vertex = `#version 300 es
void main(){ vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2)); gl_Position=vec4(p*2.-1.,0.,1.); }`;
export const screenShader=`#version 300 es
precision highp float;
uniform sampler2D image;uniform vec2 viewport,center;uniform float zoom;uniform int N;uniform ivec2 selected;uniform bool showSelected;
out vec4 color;
void main(){vec2 uv=center+(gl_FragCoord.xy-.5*viewport)/(min(viewport.x,viewport.y)*zoom);if(any(lessThan(uv,vec2(0)))||any(greaterThanEqual(uv,vec2(1)))){color=vec4(.027,.035,.047,1);return;}color=texture(image,uv);if(showSelected){vec2 mark=(uv-(vec2(selected)+.5)/float(N))*min(viewport.x,viewport.y)*zoom;float d=length(mark);if((abs(mark.x)<.8&&abs(mark.y)<11.&&abs(mark.y)>3.)||(abs(mark.y)<.8&&abs(mark.x)<11.&&abs(mark.x)>3.))color=vec4(1.,1.,1.,1.);}}`;
