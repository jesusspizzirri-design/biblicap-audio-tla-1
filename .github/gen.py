
import re,json,sys,os,subprocess,numpy as np,time,urllib.request,gzip
from num2words import num2words
import onnxruntime as ort
from kokoro_onnx import Kokoro
VER,PART,W,NW=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
BOOKS=["Génesis", "Éxodo", "Levítico", "Números", "Deuteronomio", "Josué", "Jueces", "Rut", "1 Samuel", "2 Samuel", "1 Reyes", "2 Reyes", "1 Crónicas", "2 Crónicas", "Esdras", "Nehemías", "Ester", "Job", "Salmos", "Proverbios", "Eclesiastés", "Cantares", "Isaías", "Jeremías", "Lamentaciones", "Ezequiel", "Daniel", "Oseas", "Joel", "Amós", "Abdías", "Jonás", "Miqueas", "Nahúm", "Habacuc", "Sofonías", "Hageo", "Zacarías", "Malaquías", "Mateo", "Marcos", "Lucas", "Juan", "Hechos", "Romanos", "1 Corintios", "2 Corintios", "Gálatas", "Efesios", "Filipenses", "Colosenses", "1 Tesalonicenses", "2 Tesalonicenses", "1 Timoteo", "2 Timoteo", "Tito", "Filemón", "Hebreos", "Santiago", "1 Pedro", "2 Pedro", "1 Juan", "2 Juan", "3 Juan", "Judas", "Apocalipsis"]
raw=gzip.decompress(urllib.request.urlopen(urllib.request.Request("https://biblicap.pages.dev/app/data/"+VER+".js.gz",headers={"User-Agent":"Mozilla/5.0 (X11; Linux x86_64) Chrome/120"})).read()).decode("utf-8")
arr=[json.loads(b) for b in json.loads(re.search(r'var R=(\[.*?\]);',raw,re.S).group(1))]
ORD={'1':'Primero','2':'Segundo','3':'Tercero'};ORDF={'1':'Primera','2':'Segunda','3':'Tercera'}
FEM={'Corintios','Tesalonicenses','Timoteo','Pedro','Juan'}
def bname(n):
  m=re.match(r'([123]) (.+)',n)
  if not m:return n
  return (ORDF if m.group(2) in FEM else ORD)[m.group(1)]+' de '+m.group(2)
def clean(v):
  v=re.sub(r'<[^>]+>','',v)
  v=re.sub(r'[«»“”‘’"]','',v).replace('\n',' ')
  v=re.sub(r'(\w)-(\w)',r'\1\2',v).replace('—',', ').replace('(',', ').replace(')',', ')
  v=re.sub(r'\d+',lambda m:num2words(int(m.group()),lang='es'),v)
  v=re.sub(r'\b[A-ZÁÉÍÓÚÑÜ]{2,}\b',lambda m:m.group().capitalize(),v)
  v=re.sub(r'\s*,\s*,',',',v);v=re.sub(r'\s+',' ',v).strip(' ,')
  return v
PA={',':0.28,';':0.42,':':0.42,'.':0.62,'?':0.62,'!':0.62,'…':0.6}
so=ort.SessionOptions();so.intra_op_num_threads=1
sess=ort.InferenceSession('kokoro-v1.0.fp16.onnx',so,providers=['CPUExecutionProvider'])
print(W,'proveedores',sess.get_providers(),flush=True)
K=Kokoro.from_session(sess,'voices-v1.0.bin');SR=24000
def say(c):
  if not re.search(r'[A-Za-zÁÉÍÓÚÑÜáéíóúñü]',c):return np.zeros(int(SR*0.05),np.float32)
  a,sr=K.create(c,voice='em_santa',speed=0.92,lang='es');a=np.asarray(a,np.float32)
  nz=np.nonzero(np.abs(a)>0.004)[0]
  return a[max(0,nz[0]-240):nz[-1]+480] if len(nz) else a
def clauses(v):
  P=[p.strip() for p in re.findall(r'[^,;:.?!…]+[,;:.?!…]*',v) if p.strip()];O=[]
  for p in P:
    if O and len(re.findall(r'\w+',p))<=3:O[-1]=O[-1]+' '+p
    else:O.append(p)
  if len(O)>1 and len(re.findall(r'\w+',O[0]))<=3:O[1]=O[0]+' '+O[1];O.pop(0)
  return O
jobs=[(b,c) for b in (range(0,19) if PART==1 else range(19,66)) for c in range(len(arr[b]))]
t0=time.time();done=0
for k,(b,c) in enumerate(jobs):
  if k%NW!=W:continue
  R='out';os.makedirs('out/t',exist_ok=True)
  fn=f'{R}/{b+1:02d}-{c+1:03d}.m4a';tf=f'{R}/t/{b}_{c}.json'
  if os.path.exists(fn) and os.path.exists(tf):continue
  ch=[];pos=0;marks=[]
  intro=('Salmo '+num2words(c+1,lang='es')) if b==18 else (bname(BOOKS[b])+'. Capítulo '+num2words(c+1,lang='es'))
  for x in [say(intro+'.'),np.zeros(int(SR*0.9),np.float32)]:ch.append(x);pos+=len(x)
  for v in arr[b][c]:
    marks.append(round(pos/SR,2))
    if not v:continue
    for cl in clauses(clean(v)):
      a=say(cl);g=int(SR*PA.get(cl[-1],0.25));ch+=[a,np.zeros(g,np.float32)];pos+=len(a)+g
    z=np.zeros(int(SR*0.45),np.float32);ch.append(z);pos+=len(z)
  y=np.concatenate(ch);y=(y/max(1e-6,np.abs(y).max())*0.9).astype(np.float32)
  tmp=fn.replace('.m4a','.tmp.m4a')
  r=subprocess.run(['ffmpeg','-y','-loglevel','error','-f','f32le','-ar',str(SR),'-ac','1','-i','-','-c:a','aac','-b:a','32k','-movflags','+faststart',tmp],input=y.tobytes())
  if r.returncode==0:
    os.replace(tmp,fn);json.dump({'d':round(len(y)/SR,2),'v':marks},open(tf,'w'))
  done+=1
  if done%10==0:print(W,'capítulo',k+1,'de',len(jobs),'· %.0f min'%((time.time()-t0)/60),flush=True)
print(W,'FIN',flush=True)
