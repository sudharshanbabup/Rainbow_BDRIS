/* Hot loops of the ALPG objective (float32, M = 8 antennas wide). gcc -O3 -march=native -ffast-math -shared -fPIC
   solve: X = 2 (I+A)^{-1} G for complex symmetric A with Re(A) >= 0, by LDL^T without pivoting (stable, Re(I+A) >= I)
   fim  : sums of the FIM traces over the subcarriers at P angles, and their adjoint */
#include <string.h>
#define V 8
typedef float v8[V] __attribute__((aligned(32)));
typedef struct{float r,i;} c32;
typedef float vf __attribute__((vector_size(32)));
#define L(p) (*(const vf*)(p))
#define S(p) (*(vf*)(p))
#define NM 32
static void ldl(const c32*A,int n,float R[NM][NM],float I[NM][NM]){
  for(int i=0;i<n;i++)for(int j=0;j<n;j++){R[i][j]=A[i*n+j].r+(i==j);I[i][j]=A[i*n+j].i;}
  for(int k=0;k<n;k++){float a=R[k][k],b=I[k][k],q=1/(a*a+b*b),dr=a*q,di=-b*q,cr[NM],ci[NM];R[k][k]=dr;I[k][k]=di;
    for(int j=k+1;j<n;j++){cr[j]=R[j][k];ci[j]=I[j][k];}
    for(int i=k+1;i<n;i++){float lr=cr[i]*dr-ci[i]*di,li=cr[i]*di+ci[i]*dr;R[i][k]=lr;I[i][k]=li;float*r=R[i],*m=I[i];
      for(int j=k+1;j<=i;j++){r[j]-=lr*cr[j]-li*ci[j];m[j]-=lr*ci[j]+li*cr[j];}}}}
/* row i minus sum over j in [J0,J1) ; eight accumulators keep the FMA units busy */
#define ROW(J0,J1,A0,B0,A1,B1) {vf p0={0},p1=p0,p2=p0,p3=p0,q0=p0,q1=p0,q2=p0,q3=p0;int j=J0;for(;j+1<J1;j+=2){vf X0=L(x[j]),Y0=L(y[j]),X1=L(x[j+1]),Y1=L(y[j+1]);\
  p0+=A0*X0;p1+=B0*Y0;p2+=A0*Y0;p3+=B0*X0;q0+=A1*X1;q1+=B1*Y1;q2+=A1*Y1;q3+=B1*X1;}\
  if(j<J1){vf X0=L(x[j]),Y0=L(y[j]);p0+=A0*X0;p1+=B0*Y0;p2+=A0*Y0;p3+=B0*X0;}\
  S(x[i])-=p0+q0-p1-q1;S(y[i])-=p2+q2+p3+q3;}
static void sol(int n,float R[NM][NM],float I[NM][NM],v8*x,v8*y){
  for(int i=0;i<n;i++)ROW(0,i,R[i][j],I[i][j],R[i][j+1],I[i][j+1])
  for(int i=n-1;i>=0;i--){float a=R[i][i],b=I[i][i];for(int m=0;m<V;m++){float t=a*x[i][m]-b*y[i][m];y[i][m]=a*y[i][m]+b*x[i][m];x[i][m]=t;}
    ROW(i+1,n,R[j][i],I[j][i],R[j+1][i],I[j+1][i])}}
/* A [B,nA,G,n,n], Gc,X [B,Nc,G,n,V]; if Xb: Ab = -S X^H, S = (I+A)^{-H} Xb */
void solve(int B,int nA,int Nc,int G,int n,const c32*A,const c32*Gc,c32*X,const c32*Xb,c32*Ab){
  float R[NM][NM],I[NM][NM];v8 x[NM],y[NM];int nn=n*n;if(Xb)memset(Ab,0,sizeof(c32)*(size_t)B*nA*G*nn);
  for(int b=0;b<B;b++)for(int a=0;a<nA;a++)for(int g=0;g<G;g++){ldl(A+((size_t)(b*nA+a)*G+g)*nn,n,R,I);
    int c0=nA==1?0:a,c1=nA==1?Nc:a+1;for(int c=c0;c<c1;c++){size_t o=((size_t)(b*Nc+c)*G+g)*n*V;
      if(!Xb){for(int i=0;i<n;i++)for(int m=0;m<V;m++){x[i][m]=2*Gc[o+i*V+m].r;y[i][m]=2*Gc[o+i*V+m].i;}
        sol(n,R,I,x,y);for(int i=0;i<n;i++)for(int m=0;m<V;m++){X[o+i*V+m].r=x[i][m];X[o+i*V+m].i=y[i][m];}}
      else{for(int i=0;i<n;i++)for(int m=0;m<V;m++){x[i][m]=Xb[o+i*V+m].r;y[i][m]=-Xb[o+i*V+m].i;}
        sol(n,R,I,x,y);c32*P=Ab+((size_t)(b*nA+a)*G+g)*nn;               /* S = conj(x + j y) */
        for(int i=0;i<n;i++)for(int j=0;j<n;j++){float sr=0,si=0;const c32*q=X+o+j*V;
          for(int m=0;m<V;m++){sr+=x[i][m]*q[m].r-y[i][m]*q[m].i;si+=-y[i][m]*q[m].r-x[i][m]*q[m].i;}
          P[i*n+j].r-=sr;P[i*n+j].i-=si;}}}}}
#define KM 4
#define PM 96
#define RM 48
/* T [B,Nc,N,V], W [B,Nc,V,K1], U,Ud [Nc,r,N], C [P,r], w [Nc]; e [B,7,P]; if eb: Tb, Wb */
void fim(int B,int Nc,int N,int K1,int P,int r,const c32*T,const c32*W,const c32*U,const c32*Ud,const float*C,const float*w,
         float*e,const float*eb,c32*Tb,c32*Wb){
  static __thread v8 t[2][2][RM],b[2][2][PM],gb[2][2][PM];
  float wr[V][KM],wi[V][KM];
  if(!eb)memset(e,0,sizeof(float)*B*7*P);
  for(int bb=0;bb<B;bb++)for(int n=0;n<Nc;n++){const c32*Tn=T+(size_t)(bb*Nc+n)*N*V,*Wn=W+(size_t)(bb*Nc+n)*V*K1;
    float ww=w[n];
    for(int m=0;m<V;m++)for(int k=0;k<K1;k++){wr[m][k]=Wn[m*K1+k].r;wi[m][k]=Wn[m*K1+k].i;}
    v8 Tr[NM],Ti[NM];for(int i=0;i<N;i++)for(int m=0;m<V;m++){Tr[i][m]=Tn[i*V+m].r;Ti[i][m]=Tn[i*V+m].i;}
    for(int d=0;d<2;d++){const c32*u=(d?Ud:U)+(size_t)n*r*N;
      for(int j=0;j<r;j+=2){vf p0={0},p1=p0,p2=p0,p3=p0,q0=p0,q1=p0,q2=p0,q3=p0;const c32*u0=u+j*N,*u1=u0+N;
        for(int i=0;i<N;i++){vf X=L(Tr[i]),Y=L(Ti[i]);p0+=u0[i].r*X;p1+=u0[i].i*Y;p2+=u0[i].r*Y;p3+=u0[i].i*X;q0+=u1[i].r*X;q1+=u1[i].i*Y;q2+=u1[i].r*Y;q3+=u1[i].i*X;}
        S(t[d][0][j])=p0-p1;S(t[d][1][j])=p2+p3;S(t[d][0][j+1])=q0-q1;S(t[d][1][j+1])=q2+q3;}
      for(int q=0;q<P;q+=4){vf x0={0},x1=x0,x2=x0,x3=x0,y0=x0,y1=x0,y2=x0,y3=x0;const float*c=C+q*r;
        for(int j=0;j<r;j++){vf X=L(t[d][0][j]),Y=L(t[d][1][j]);float c0=c[j],c1=c[r+j],c2=c[2*r+j],c3=c[3*r+j];
          x0+=c0*X;x1+=c1*X;x2+=c2*X;x3+=c3*X;y0+=c0*Y;y1+=c1*Y;y2+=c2*Y;y3+=c3*Y;}
        S(b[d][0][q])=x0;S(b[d][0][q+1])=x1;S(b[d][0][q+2])=x2;S(b[d][0][q+3])=x3;S(b[d][1][q])=y0;S(b[d][1][q+1])=y1;S(b[d][1][q+2])=y2;S(b[d][1][q+3])=y3;}}
    float GWr[V][KM]={{0}},GWi[V][KM]={{0}};
    for(int q=0;q<P;q++){float*br=b[0][0][q],*bi=b[0][1][q],*dr=b[1][0][q],*di=b[1][1][q];
      float yr[KM]={0},yi[KM]={0},zr[KM]={0},zi[KM]={0},nb=0,nd=0,cr=0,ci=0;
      for(int m=0;m<V;m++){nb+=br[m]*br[m]+bi[m]*bi[m];nd+=dr[m]*dr[m]+di[m]*di[m];cr+=br[m]*dr[m]+bi[m]*di[m];ci+=br[m]*di[m]-bi[m]*dr[m];}
      for(int m=0;m<V;m++)for(int k=0;k<K1;k++){yr[k]+=br[m]*wr[m][k]-bi[m]*wi[m][k];yi[k]+=br[m]*wi[m][k]+bi[m]*wr[m][k];
        zr[k]+=dr[m]*wr[m][k]-di[m]*wi[m][k];zi[k]+=dr[m]*wi[m][k]+di[m]*wr[m][k];}
      float qb=0,qd=0,hr=0,hi=0;for(int k=0;k<K1;k++){qb+=yr[k]*yr[k]+yi[k]*yi[k];qd+=zr[k]*zr[k]+zi[k]*zi[k];hr+=zr[k]*yr[k]+zi[k]*yi[k];hi+=zi[k]*yr[k]-zr[k]*yi[k];}
      if(!eb){float tA=nb*qb,ar=cr*qb+nb*hr,ai=ci*qb+nb*hi,td=nd*qb+2*(cr*hr+ci*hi)+nb*qd;float*E=e+(size_t)bb*7*P+q;
        E[0]+=td;E[P]-=ww*ai;E[2*P]+=ar;E[3*P]+=ai;E[4*P]+=ww*ww*tA;E[5*P]-=ww*tA;E[6*P]+=tA;continue;}
      const float*E=eb+(size_t)bb*7*P+q;float gA=ww*ww*E[4*P]-ww*E[5*P]+E[6*P],gr=E[2*P],gi=E[3*P]-ww*E[P],gt=E[0];
      float gnb=gA*qb+gr*hr+gi*hi+gt*qd,gqb=gA*nb+gr*cr+gi*ci+gt*nd,gnd=gt*qb,gqd=gt*nb;
      float gcr=gr*qb+2*gt*hr,gci=gi*qb+2*gt*hi,ghr=gr*nb+2*gt*cr,ghi=gi*nb+2*gt*ci;
      float Yr[KM],Yi[KM],Zr[KM],Zi[KM];
      for(int k=0;k<K1;k++){Yr[k]=2*gqb*yr[k]+ghr*zr[k]+ghi*zi[k];Yi[k]=2*gqb*yi[k]+ghr*zi[k]-ghi*zr[k];
        Zr[k]=2*gqd*zr[k]+ghr*yr[k]-ghi*yi[k];Zi[k]=2*gqd*zi[k]+ghr*yi[k]+ghi*yr[k];}
      float*Br=gb[0][0][q],*Bi=gb[0][1][q],*Dr=gb[1][0][q],*Di=gb[1][1][q];
      for(int m=0;m<V;m++){Br[m]=2*gnb*br[m]+gcr*dr[m]+gci*di[m];Bi[m]=2*gnb*bi[m]+gcr*di[m]-gci*dr[m];
        Dr[m]=2*gnd*dr[m]+gcr*br[m]-gci*bi[m];Di[m]=2*gnd*di[m]+gcr*bi[m]+gci*br[m];}
      for(int m=0;m<V;m++){float s0=0,s1=0,s2=0,s3=0;for(int k=0;k<K1;k++){float a=wr[m][k],c=wi[m][k];
          s0+=a*Yr[k]+c*Yi[k];s1+=a*Yi[k]-c*Yr[k];s2+=a*Zr[k]+c*Zi[k];s3+=a*Zi[k]-c*Zr[k];
          GWr[m][k]+=br[m]*Yr[k]+bi[m]*Yi[k]+dr[m]*Zr[k]+di[m]*Zi[k];GWi[m][k]+=br[m]*Yi[k]-bi[m]*Yr[k]+dr[m]*Zi[k]-di[m]*Zr[k];}
        Br[m]+=s0;Bi[m]+=s1;Dr[m]+=s2;Di[m]+=s3;}}
    if(!eb)continue;
    v8 Hr[NM],Hi[NM];memset(Hr,0,sizeof Hr);memset(Hi,0,sizeof Hi);
    for(int d=0;d<2;d++){const c32*u=(d?Ud:U)+(size_t)n*r*N;
      for(int j=0;j<r;j+=4){vf x0={0},x1=x0,x2=x0,x3=x0,y0=x0,y1=x0,y2=x0,y3=x0;
        for(int q=0;q<P;q++){vf X=L(gb[d][0][q]),Y=L(gb[d][1][q]);const float*c=C+q*r+j;x0+=c[0]*X;x1+=c[1]*X;x2+=c[2]*X;x3+=c[3]*X;y0+=c[0]*Y;y1+=c[1]*Y;y2+=c[2]*Y;y3+=c[3]*Y;}
        const c32*u0=u+j*N,*u1=u0+N,*u2=u1+N,*u3=u2+N;
        for(int i=0;i<N;i++){S(Hr[i])+=u0[i].r*x0+u0[i].i*y0+u1[i].r*x1+u1[i].i*y1+u2[i].r*x2+u2[i].i*y2+u3[i].r*x3+u3[i].i*y3;
          S(Hi[i])+=u0[i].r*y0-u0[i].i*x0+u1[i].r*y1-u1[i].i*x1+u2[i].r*y2-u2[i].i*x2+u3[i].r*y3-u3[i].i*x3;}}}
    c32*To=Tb+(size_t)(bb*Nc+n)*N*V,*Wo=Wb+(size_t)(bb*Nc+n)*V*K1;
    for(int i=0;i<N;i++)for(int m=0;m<V;m++){To[i*V+m].r=Hr[i][m];To[i*V+m].i=Hi[i][m];}
    for(int m=0;m<V;m++)for(int k=0;k<K1;k++){Wo[m*K1+k].r=GWr[m][k];Wo[m*K1+k].i=GWi[m][k];}}}
