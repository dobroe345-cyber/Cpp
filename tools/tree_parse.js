// Reads the tree models (models/tree_assets/*.glb) the way the game wants them. It used to run on the phone at every start; now tools/make_light.js runs it once.
// The files are 5-30k vertices per tree, far too heavy to draw hundreds of them, so every model gets three detail levels and its textures are shrunk to 256 / 512 px.
// Vertex layout of every mesh: x, y, z, u, v, code   (code 20 + slot = opaque texture, 30 + slot = alpha-tested texture, slot 0-3).
// Detail levels: 0 = the file as it is | 1 = every 3rd leaf card (bigger), no twigs, branches merged | 2 = every 8th leaf card, trunk only.
window.TR={};window.TRT=[];
var TT={h:{},n:0,jobs:[]};   // texture registry shared by all models (the birches and the bushes use the same twig image, ...)
function fnv(u){var h=2166136261;for(var i=0;i<u.length;i++){h^=u[i];h=Math.imul(h,16777619);}return h>>>0;}

function parse(buf,name){
  var dv=new DataView(buf),off=12,js=null,bin=null;
  while(off<buf.byteLength){var cl=dv.getUint32(off,true),ct=dv.getUint32(off+4,true);
    if(ct===0x4E4F534A)js=JSON.parse(new TextDecoder().decode(new Uint8Array(buf,off+8,cl)));
    else if(ct===0x004E4942)bin=buf.slice(off+8,off+8+cl);
    off+=8+cl;}
  var bd=new DataView(bin);
  function acc(i){var a=js.accessors[i],bv=js.bufferViews[a.bufferView],n={SCALAR:1,VEC2:2,VEC3:3,VEC4:4}[a.type],ct=a.componentType,sz=(ct===5126||ct===5125)?4:(ct===5123||ct===5122)?2:1,st=bv.byteStride||sz*n,o=(bv.byteOffset||0)+(a.byteOffset||0),out=new Float32Array(a.count*n);
    for(var k=0;k<a.count;k++)for(var c=0;c<n;c++){var p=o+k*st+c*sz;out[k*n+c]=ct===5126?bd.getFloat32(p,true):ct===5125?bd.getUint32(p,true):ct===5123?bd.getUint16(p,true):ct===5122?bd.getInt16(p,true):bd.getUint8(p);}return out;}
  function mat(n){if(n.matrix)return n.matrix.slice();var t=n.translation||[0,0,0],q=n.rotation||[0,0,0,1],s=n.scale||[1,1,1],x=q[0],y=q[1],z=q[2],w=q[3];
    return [(1-2*(y*y+z*z))*s[0],(2*(x*y+z*w))*s[0],(2*(x*z-y*w))*s[0],0,(2*(x*y-z*w))*s[1],(1-2*(x*x+z*z))*s[1],(2*(y*z+x*w))*s[1],0,(2*(x*z+y*w))*s[2],(2*(y*z-x*w))*s[2],(1-2*(x*x+y*y))*s[2],0,t[0],t[1],t[2],1];}
  function mm(a,b){var o=new Array(16);for(var i=0;i<4;i++)for(var j=0;j<4;j++){var s=0;for(var k=0;k<4;k++)s+=a[k*4+j]*b[i*4+k];o[i*4+j]=s;}return o;}
  var prims=[],slots=[];
  function texOf(ma,pm){   // global texture index of a material's base colour (image or plain colour)
    var pb=pm.baseColorTexture,key;
    if(pb){var im=js.images[js.textures[pb.index].source],bv=js.bufferViews[im.bufferView],bo=bv.byteOffset||0;key='i'+fnv(new Uint8Array(bin,bo,bv.byteLength))+'_'+bv.byteLength;
      if(TT.h[key]===undefined){TT.h[key]=TT.n++;TT.jobs.push({gi:TT.h[key],blob:new Blob([bin.slice(bo,bo+bv.byteLength)],{type:im.mimeType}),png:/png/.test(im.mimeType),big:/skin|barrel|pear|cactus/i.test((ma.name||'')+name)});}
      return TT.h[key];}
    var bc=pm.baseColorFactor||[1,1,1,1],col=[0,1,2].map(function(x){return Math.round(bc[x]*255);});key='c'+col.join(',');
    if(TT.h[key]===undefined){TT.h[key]=TT.n++;TT.jobs.push({gi:TT.h[key],col:col});}
    return TT.h[key];}
  function slotOf(gi){var s=slots.indexOf(gi);if(s<0){s=slots.length;slots.push(gi);}return Math.min(s,3);}
  function walk(ni,M){var nd=js.nodes[ni],W=mm(M,mat(nd));
    if(nd.mesh!==undefined)js.meshes[nd.mesh].primitives.forEach(function(p){
      if(p.mode!==undefined&&p.mode!==4)return;
      var P=acc(p.attributes.POSITION),U=p.attributes.TEXCOORD_0!==undefined?acc(p.attributes.TEXCOORD_0):null,Ix=p.indices!==undefined?acc(p.indices):null,
          ma=js.materials[p.material||0]||{},pm=ma.pbrMetallicRoughness||{},n=P.length/3,V=new Float32Array(n*5),k;
      for(k=0;k<n;k++){var x=P[k*3],y=P[k*3+1],z=P[k*3+2];
        V[k*5]=W[0]*x+W[4]*y+W[8]*z+W[12];V[k*5+1]=W[1]*x+W[5]*y+W[9]*z+W[13];V[k*5+2]=W[2]*x+W[6]*y+W[10]*z+W[14];V[k*5+3]=U?U[k*2]:0;V[k*5+4]=U?U[k*2+1]:0;}
      var cnt=Ix?Ix.length:n,I=new Uint32Array(cnt);for(k=0;k<cnt;k++)I[k]=Ix?Ix[k]:k;
      prims.push({V:V,I:I,n:n,mask:ma.alphaMode==='MASK',twig:/twig/i.test(ma.name||''),slot:slotOf(texOf(ma,pm))});
    });
    (nd.children||[]).forEach(function(c){walk(c,W);});}
  js.scenes[js.scene||0].nodes.forEach(function(n){walk(n,[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);});
  var mn=[1e9,1e9,1e9],mx=[-1e9,-1e9,-1e9],k,a;
  prims.forEach(function(p){for(k=0;k<p.n;k++)for(a=0;a<3;a++){var v=p.V[k*5+a];if(v<mn[a])mn[a]=v;if(v>mx[a])mx[a]=v;}});
  var H=Math.max(mx[1]-mn[1],.5),tx=0,tz=0,tn=0,tr=0;
  prims.forEach(function(p){if(p.mask||p.twig)return;for(k=0;k<p.n;k++){var y=p.V[k*5+1];if(y>.3&&y<1.1){tx+=p.V[k*5];tz+=p.V[k*5+2];tn++;}}});
  if(tn>5){tx/=tn;tz/=tn;prims.forEach(function(p){if(p.mask||p.twig)return;for(k=0;k<p.n;k++){var y=p.V[k*5+1];if(y>.3&&y<1.1)tr+=Math.hypot(p.V[k*5]-tx,p.V[k*5+2]-tz);}});tr/=tn;}else tr=.3;   // trunk radius (collision)

  function build(lod){
    var o=[{v:[],i:[]},{v:[],i:[]}],cac=/cactus/.test(name),g=cac?(lod===1?Math.max(.06,H*.012):Math.max(.12,H*.03)):(lod===1?Math.max(.2,H*.03):Math.max(.5,H*.07));
    prims.forEach(function(p){
      var d=o[p.mask?1:0],code=(p.mask?30:20)+p.slot,base=d.v.length/6,q,c;
      if(lod>0&&p.twig)return;   // twigs are hidden by the leaf cards from far away
      if(lod===0||(!p.mask&&p.n<=700)){   // the file as it is (small opaque parts are always kept)
        for(q=0;q<p.n;q++)d.v.push(p.V[q*5],p.V[q*5+1],p.V[q*5+2],p.V[q*5+3],p.V[q*5+4],code);
        for(q=0;q<p.I.length;q++)d.i.push(base+p.I[q]);
      }else if(p.mask){   // keep every s-th leaf card (a card = 2 triangles) and make it bigger, so the crown keeps its volume
        var gs=(p.I.length%6===0&&p.I[0]===p.I[3])?6:3,nC=p.I.length/gs,s=Math.max(lod===1?3:8,Math.ceil(nC/(lod===1?1500:450))),sc=Math.sqrt(s)*(lod===1?.84:.72);   /* the card area, not the card count, is what the graphics card pays for (alpha test, overdraw): from 9 m on the crown is a little thinner */
        for(c=0;c<nC;c+=s){
          var map={},ids=[],cx=0,cy=0,cz=0,b2=d.v.length/6;
          for(q=0;q<gs;q++){var vi=p.I[c*gs+q];if(map[vi]===undefined){map[vi]=ids.length;ids.push(vi);}}
          for(q=0;q<ids.length;q++){cx+=p.V[ids[q]*5];cy+=p.V[ids[q]*5+1];cz+=p.V[ids[q]*5+2];}
          cx/=ids.length;cy/=ids.length;cz/=ids.length;
          for(q=0;q<ids.length;q++){var w=ids[q]*5;d.v.push(cx+(p.V[w]-cx)*sc,cy+(p.V[w+1]-cy)*sc,cz+(p.V[w+2]-cz)*sc,p.V[w+3],p.V[w+4],code);}
          for(q=0;q<gs;q++)d.i.push(b2+map[p.I[c*gs+q]]);
        }
      }else{   // big opaque mesh (trunk + branches): merge the vertices that fall into the same grid cell, drop collapsed triangles
        var cell={},cl=[],rm=new Int32Array(p.n),used={},t,A,B,C;
        for(q=0;q<p.n;q++){var key=Math.floor(p.V[q*5]/g)+','+Math.floor(p.V[q*5+1]/g)+','+Math.floor(p.V[q*5+2]/g),ci=cell[key];
          if(ci===undefined){ci=cell[key]=cl.length;cl.push({x:0,y:0,z:0,n:0,u:p.V[q*5+3],v:p.V[q*5+4]});}
          var e=cl[ci];e.x+=p.V[q*5];e.y+=p.V[q*5+1];e.z+=p.V[q*5+2];e.n++;rm[q]=ci;}
        for(t=0;t+2<p.I.length;t+=3){A=rm[p.I[t]];B=rm[p.I[t+1]];C=rm[p.I[t+2]];if(A===B||B===C||A===C)continue;
          [A,B,C].forEach(function(ci){if(used[ci]===undefined){used[ci]=d.v.length/6;var e=cl[ci];d.v.push(e.x/e.n,e.y/e.n,e.z/e.n,e.u,e.v,code);}});
          d.i.push(used[A],used[B],used[C]);}
      }
    });
    return o;}
  var lods=[];
  for(var l=0;l<3;l++){var o=build(l);
    if(o[0].v.length/6>65535||o[1].v.length/6>65535){console.warn('tree model '+name+': more than 65535 vertices in one part, skipped');return;}
    lods.push({op:{v:new Float32Array(o[0].v),i:new Uint16Array(o[0].i)},cut:{v:new Float32Array(o[1].v),i:new Uint16Array(o[1].i)}});}
  window.TR[name]={bb:[mn[0],mn[1],mn[2],mx[0],mx[1],mx[2]],trunk:tr,slots:slots.slice(),lod:lods};
}

function runJobs(done){   // decode every image once, shrink it, keep the raw RGBA bytes (uploaded by main.cpp)
  var left=TT.jobs.length;if(!left){done();return;}
  function fin(){if(--left===0)done();}
  TT.jobs.forEach(function(j){
    if(j.col){var d=new Uint8Array(16);for(var k=0;k<4;k++){d[k*4]=j.col[0];d[k*4+1]=j.col[1];d[k*4+2]=j.col[2];d[k*4+3]=255;}window.TRT[j.gi]={w:2,h:2,d:d};fin();return;}
    (window.createImageBitmap?createImageBitmap(j.blob):new Promise(function(ok,no){var im=new Image();im.onload=function(){ok(im);};im.onerror=no;im.src=URL.createObjectURL(j.blob);})).then(function(bm){
      var sz=(j.png||j.big)?512:256,cv=document.createElement('canvas');cv.width=cv.height=sz;var g=cv.getContext('2d');g.imageSmoothingQuality='high';g.drawImage(bm,0,0,sz,sz);
      var im=g.getImageData(0,0,sz,sz),d=im.data,k;
      if(j.png){   // transparent texels get the average leaf colour: no dark rim around the leaves after filtering / mip-mapping
        var r=0,gg=0,b=0,n=0;for(k=0;k<d.length;k+=4)if(d[k+3]>200){r+=d[k];gg+=d[k+1];b+=d[k+2];n++;}
        if(n){r=Math.round(r/n);gg=Math.round(gg/n);b=Math.round(b/n);for(k=0;k<d.length;k+=4)if(d[k+3]<40){d[k]=r;d[k+1]=gg;d[k+2]=b;}}}
      window.TRT[j.gi]={w:sz,h:sz,d:new Uint8Array(d.buffer,d.byteOffset,d.length)};if(bm.close)bm.close();
    }).catch(function(e){console.warn('tree texture',e);}).then(fin);
  });
}

window.treeParse=parse;window.treeJobs=runJobs;window.treeTT=TT;
