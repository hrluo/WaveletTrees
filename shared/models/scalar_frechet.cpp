// SPDX-License-Identifier: GPL-2.0-only
// Modified by the Wavelet Trees authors from Louis Capitaine's FrechForest
// (commit fa98224fbd35b978371cdeeb5770172a53b4f372). See LICENSES/GPL-2.
// 2026-11-20: Specialized scalar-response trees and ensembles for Rcpp.
// 2026-11-23: Added evaluation of prediction errors along the ensemble path.
// 2026-11-28: Updated edge-case handling and added diagnostic counters.
// 2026-12-07: Added sampling and comparison of multiple candidate coordinates (mtry).
// 2026-12-28: Updated source and licensing notices only.
// This implementation uses R's RNG and the Hartigan-Wong routine used by stats::kmeans.
#include <Rcpp.h>
#include <R_ext/Random.h>
#include <algorithm>
#include <numeric>
#include <unordered_set>
#include <vector>
#include <cmath>
using namespace Rcpp;
using VI=std::vector<int>;
using VD=std::vector<double>;
typedef void (*Kmns)(double*,int*,int*,double*,int*,int*,int*,int*,double*,double*,int*,double*,int*,int*,int*,double*,int*);
struct Node {VI rows; int col=-1,left=-1,right=-1; double a=0,b=0,value=0; bool positive=true;};
double rmean(const VD& v) {
  long double s=0; for(double x:v)s+=x; s/=v.size();
  if(std::isfinite((double)s)){long double t=0;for(double x:v)t+=x-s;s+=t/v.size();}
  return (double)s;
}
bool positive_variance(const VD& v){
  if(v.size()<2)return false;long double m=rmean(v),s=0;
  for(double a:v){long double d=a-m;s+=d*d;}
  return (double)(s/(v.size()-1))>0;
}
std::pair<int,int> sample2(int n){
  int a=(int)R_unif_index(n),j=(int)R_unif_index(n-1);
  return {a, j==a?n-1:j};
}
// Diagnostic counters do not alter fitting decisions or random draws.
static double parity_tree_count=0, parity_small_boot_count=0, parity_no_split_count=0;
struct Tree {std::vector<Node> nodes; VI boot; int warnings=0,failures=0;};
// R sample.int(p, k, replace=FALSE) uses a shrinking pool.
VI coordinates(int p,int k) {
  VI pool(p),result; std::iota(pool.begin(),pool.end(),0);
  for(int j=0;j<k;++j) {
    int at=R_unif_index(p-j); result.push_back(pool[at]); pool[at]=pool[p-j-1];
  }
  return result;
}
double sample_variance(const VD& y) {
  if(y.size()==1) return 0;
  const double mean=rmean(y);
  long double sum=0;
  for(double v:y) { const long double d=v-mean; sum+=d*d; }
  return double(sum/(y.size()-1));
}
Tree fit(const NumericMatrix& X,const VD& y,Kmns kmns,int mtry){
  constexpr int nodesize=1;
  if(mtry<1 || mtry>X.ncol()) stop("invalid mtry");
  int n=X.nrow(),p=X.ncol();Tree t;
  std::vector<bool> seen(n,false);
  for(int i=0;i<n;i++){int b=(int)R_unif_index(n);if(!seen[b]){seen[b]=true;t.boot.push_back(b);}}
  Node root;for(int i=0;i<(int)t.boot.size();i++)root.rows.push_back(i);t.nodes.push_back(root);
  VI active(1,0),assignment(t.boot.size(),0);
  ++parity_tree_count;
  const int bootstrap_size=static_cast<int>(t.boot.size());
  if(bootstrap_size<=2)++parity_small_boot_count;
  // R's 1:(b/2-1) visits 1,0 when b=2. The extra terminal-node
  // pass consumes two sample draws and must not be optimized away.
  int rounds=bootstrap_size<=2 ? 2 :
    std::max(1,(int)std::floor(bootstrap_size/2.0-1));
  for(int depth=0;depth<rounds;depth++){
    int splits=0;
    for(int ni:active){
      for(int j=0;j<mtry;++j) (void)R_unif_index(p-j); // source samples space labels even at leaves
      Node node=t.nodes[ni];int m=node.rows.size();
      if(m<=nodesize || !node.positive)continue;
      double best_score=R_PosInf,best_a=0,best_b=0;
      Node best_left,best_right; int best_col=-1;
      // var_split considers sampled coordinates in order; which.min keeps the first tie.
      for(int col:coordinates(p,mtry)) {
      VD x; x.reserve(m);VD distinct;std::unordered_set<double> ux;
      for(int bi:node.rows){double v=X(t.boot[bi],col);x.push_back(v);if(ux.insert(v).second)distinct.push_back(v);}
      if(distinct.size()==1)continue;
      VI cluster(m,2);
      if(distinct.size()==2){for(int i=0;i<m;i++)if(x[i]==distinct[0])cluster[i]=1;}
      else {
        auto ij=sample2(m);double centers[2]={x[ij.first],x[ij.second]};
        if(centers[0]==centers[1]){ij=sample2(distinct.size());centers[0]=distinct[ij.first];centers[1]=distinct[ij.second];}
        VI c2(m),nc(2),ncp(2),live(2);int itran[3]={50*m,0,0};VD d(m),an1(2),an2(2),wss(2);
        int dim=1,k=2,iter=10,fault=0;
        kmns(x.data(),&m,&dim,centers,&k,cluster.data(),c2.data(),nc.data(),an1.data(),an2.data(),ncp.data(),d.data(),itran,live.data(),&iter,wss.data(),&fault);
        if(fault==1 || fault==3){t.failures++;best_col=-1;break;}
        if(fault==2 || fault==4 || iter>10)t.warnings++;
      }
      Node l,r;VD xl,xr,yl,yr;
      for(int i=0;i<m;i++){
        int bi=node.rows[i],row=t.boot[bi];
        if(cluster[i]==1){l.rows.push_back(bi);xl.push_back(x[i]);yl.push_back(y[row]);}
        else {r.rows.push_back(bi);xr.push_back(x[i]);yr.push_back(y[row]);}
      }
      if(l.rows.empty()||r.rows.empty()){t.failures++;best_col=-1;break;}
      const double vl=sample_variance(yl), vr=sample_variance(yr);
      volatile double weighted_left=vl*(double(yl.size())/m);
      volatile double weighted_right=vr*(double(yr.size())/m);
      const double score=weighted_left+weighted_right;
      if(score<best_score) {
        best_score=score;best_col=col;best_a=rmean(xl);best_b=rmean(xr);
        l.positive=vl>0;r.positive=vr>0;
        best_left=std::move(l);best_right=std::move(r);
      }
      }
      if(best_col<0)continue;
      Node& l=best_left;Node& r=best_right;
      int li=t.nodes.size(),ri=li+1;t.nodes.push_back(l);t.nodes.push_back(r);
      t.nodes[ni].col=best_col;t.nodes[ni].left=li;t.nodes[ni].right=ri;t.nodes[ni].a=best_a;t.nodes[ni].b=best_b;
      for(int bi:l.rows)assignment[bi]=li;for(int bi:r.rows)assignment[bi]=ri;
      splits++;
    }
    if(!splits)break;
    active.clear();std::vector<bool> found(t.nodes.size(),false);
    for(int ni:assignment)if(!found[ni]){found[ni]=true;active.push_back(ni);}
  }
  // Match Rtmax's names<- error for its zero-column split table.
  // Rcpp unwinds normally, publishing the consumed R RNG state.
  if(t.nodes.size()==1){
    ++parity_no_split_count;
    stop("'names' attribute [3] must be the same length as the vector [0]");
  }
  for(auto &node:t.nodes)if(node.col<0){VD v;for(int bi:node.rows)v.push_back(y[t.boot[bi]]);node.value=rmean(v);}
  return t;
}
VD predict_tree(const Tree& t,const NumericMatrix& X){
  VD out(X.nrow());for(int i=0;i<X.nrow();i++){
    int j=0;while(t.nodes[j].col>=0){const Node& n=t.nodes[j];double x=X(i,n.col);j=std::abs(n.a-x)<=std::abs(n.b-x)?n.left:n.right;}out[i]=t.nodes[j].value;
  }return out;
}
// [[Rcpp::export]]
List scalar_tree(NumericMatrix X,NumericVector y,NumericMatrix Xeval,SEXP addr,int mtry=1){
  auto kmns=reinterpret_cast<Kmns>(R_ExternalPtrAddr(addr));VD yy(y.begin(),y.end());Tree t=fit(X,yy,kmns,mtry);
  List nodes(t.nodes.size());for(int i=0;i<(int)t.nodes.size();i++){auto n=t.nodes[i];nodes[i]=List::create(_["col"]=n.col+1,_["left"]=n.left,_["right"]=n.right,_["a"]=n.a,_["b"]=n.b,_["value"]=n.value,_["rows"]=n.rows);}
  return List::create(_["pred"]=predict_tree(t,Xeval),_["train_pred"]=predict_tree(t,X),_["boot"]=t.boot,_["nodes"]=nodes,_["warnings"]=t.warnings,_["failures"]=t.failures);
}
NumericMatrix rotated(const NumericMatrix& X,const NumericMatrix& R){
  NumericMatrix out(X.nrow(),3);for(int j=0;j<3;j++)for(int i=0;i<X.nrow();i++){double v=0;for(int k=0;k<3;k++)v+=X(i,k)*R(j,k);out(i,j)=v;}return out;
}
// [[Rcpp::export]]
List scalar_path(NumericMatrix X,NumericVector y,NumericMatrix Xeval,IntegerVector stages,double eta,bool boosting,bool rotate,Function rotation,SEXP addr,int mtry=1){
  auto kmns=reinterpret_cast<Kmns>(R_ExternalPtrAddr(addr));VD original(y.begin(),y.end()),residual=original;
  double offset=boosting?rmean(original):0;for(double& v:residual)v-=offset;
  int n=X.nrow(),ne=Xeval.nrow(),s=0,maxstage=stages[stages.size()-1],warnings=0,failures=0;
  VD train(n,offset),test(ne,offset);NumericMatrix train_path(stages.size(),n),test_path(stages.size(),ne);
  for(int t=1;t<=maxstage;t++){
    if(t%100==0)checkUserInterrupt();
    NumericMatrix xr=X,xe=Xeval;
    if(rotate){
      // R callbacks call GetRNGstate themselves; publish native draws first.
      PutRNGstate();List pair=rotation(X,Xeval);GetRNGstate();
      xr=as<NumericMatrix>(pair[0]);xe=as<NumericMatrix>(pair[1]);
    }
    Tree tree=fit(xr,boosting?residual:original,kmns,mtry);warnings+=tree.warnings;failures+=tree.failures;
    VD a=predict_tree(tree,xr),b=predict_tree(tree,xe);
    if(boosting){for(int i=0;i<n;i++){residual[i]-=eta*a[i];train[i]+=eta*a[i];}for(int i=0;i<ne;i++)test[i]+=eta*b[i];}
    else {for(int i=0;i<n;i++)train[i]+=a[i];for(int i=0;i<ne;i++)test[i]+=b[i];}
    if(t==stages[s]){for(int i=0;i<n;i++)train_path(s,i)=train[i]/(boosting?1:t);for(int i=0;i<ne;i++)test_path(s,i)=test[i]/(boosting?1:t);s++;}
  }
  return List::create(_["train"]=train_path,_["test"]=test_path,_["warnings"]=warnings,_["failures"]=failures);
}

// [[Rcpp::export]]
List scalar_scores(NumericMatrix X,NumericVector y,NumericMatrix Xeval,IntegerVector stages,double eta,bool boosting,bool rotate,Function rotation,SEXP addr,NumericVector truth,double response_scale,int mtry=1){
  auto kmns=reinterpret_cast<Kmns>(R_ExternalPtrAddr(addr));VD original(y.begin(),y.end()),residual=original;
  double offset=boosting?rmean(original):0;for(double& v:residual)v-=offset;
  int n=X.nrow(),ne=Xeval.nrow(),s=0,maxstage=stages[stages.size()-1],warnings=0,failures=0;
  VD train(n,offset),test(ne,offset);NumericVector mse(stages.size());
  for(int t=1;t<=maxstage;t++){
    if(t%100==0)checkUserInterrupt();
    NumericMatrix xr=X,xe=Xeval;
    if(rotate){
      // R callbacks call GetRNGstate themselves; publish native draws first.
      PutRNGstate();List pair=rotation(X,Xeval);GetRNGstate();
      xr=as<NumericMatrix>(pair[0]);xe=as<NumericMatrix>(pair[1]);
    }
    Tree tree=fit(xr,boosting?residual:original,kmns,mtry);warnings+=tree.warnings;failures+=tree.failures;
    VD a=predict_tree(tree,xr),b=predict_tree(tree,xe);
    if(boosting){for(int i=0;i<n;i++){residual[i]-=eta*a[i];train[i]+=eta*a[i];}for(int i=0;i<ne;i++)test[i]+=eta*b[i];}
    else {for(int i=0;i<n;i++)train[i]+=a[i];for(int i=0;i<ne;i++)test[i]+=b[i];}
    if(t==stages[s]){long double sum=0;for(int i=0;i<ne;i++){double e=test[i]/(boosting?1:t)*response_scale-truth[i];sum+=(long double)e*e;}mse[s]=double(sum/ne);s++;}
  }
  return List::create(_["mse"]=mse,_["warnings"]=warnings,_["failures"]=failures);
}

// [[Rcpp::export]]
NumericVector edge_behavior_counts(bool reset=false){
  NumericVector out=NumericVector::create(_["trees"]=parity_tree_count,
    _["small_bootstrap"]=parity_small_boot_count,_["no_split"]=parity_no_split_count);
  if(reset){parity_tree_count=0;parity_small_boot_count=0;parity_no_split_count=0;}
  return out;
}
