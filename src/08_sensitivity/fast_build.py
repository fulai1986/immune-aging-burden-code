# Private, temporary equivalent arithmetic for designs with many dummy columns.
# No change to installed R libraries. Preserve original summation order.
from pathlib import Path
import tarfile,subprocess,hashlib
p=Path('edgeR_4.8.2.tar.gz')
if hashlib.sha256(p.read_bytes()).hexdigest() != "dc1451f32fc5793001b14e0cae1b0fafcadc3b7081637f2f8e8dba5ee4760da4":
 raise ValueError("Unexpected edgeR source archive")
if Path("edgeR").exists(): raise FileExistsError("Use an empty build directory")
with tarfile.open(p) as z: z.extractall(filter="data")
src=Path('edgeR/src/compute_apl.c')
with tarfile.open(p) as z:
 s=z.extractfile(str(src)).read().decode()
s=s.replace('void compute_xtwx (int nlib','static void dense_xtwx (int nlib')
s+="""
void compute_xtwx (int nlib, int nvar, double* X, double* W, double* out) {
 if(nvar<8 || nvar>128 || nlib>1200 || nlib<1){dense_xtwx(nlib,nvar,X,W,out);return;}
 double *dest=out;
 for(int i=0;i<nvar;i++,dest+=nvar)
   for(int j=0;j<=i;j++)dest[j]=0;
 for(int lib=0;lib<nlib;lib++){
   if(!R_FINITE(W[lib])) {dense_xtwx(nlib,nvar,X,W,out);return;}
   int idx[128],n=0;
   for(int i=0;i<nvar;i++)if(X[lib+i*nlib]!=0)idx[n++]=i;
   for(int a=0;a<n;a++){
     int i=idx[a];
     for(int b=0;b<=a;b++){
       int j=idx[b];
       double prod=X[i*nlib+lib]*X[j*nlib+lib];
       if(lib < nlib-nlib%8){
         volatile double inc=prod*W[lib];
         out[i*nvar+j]+=inc;
       }else out[i*nvar+j]=__builtin_fma(prod,W[lib],out[i*nvar+j]);
     }
   }
 }
 static unsigned int reps=0;
 if(++reps<=10 || reps%500000==0){
   double cmp[128*128];dense_xtwx(nlib,nvar,X,W,cmp);
   for(int i=0;i<nvar;i++)for(int j=0;j<=i;j++)if(cmp[i*nvar+j]!=out[i*nvar+j])error("XTWX mismatch %.18g %.18g",cmp[i*nvar+j],out[i*nvar+j]);
 }
}
"""
src.write_text(s)
Path('edgeR/src/Makevars').write_text('PKG_LIBS=$(LAPACK_LIBS) $(BLAS_LIBS)\n')
Path('local_lib').mkdir(exist_ok=True)
subprocess.run(['R','CMD','INSTALL','--no-docs','--no-help','--no-html','--no-multiarch','-l','local_lib','edgeR'],check=True)
