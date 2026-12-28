from pathlib import Path
import argparse,hashlib,json,subprocess,tempfile
import h5py,numpy as np,pandas as pd
from scipy import sparse
from scipy.io import mmwrite
BASE=Path(__file__).resolve().parent
SRC=Path('__WORK__/project/onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad')
MAP={'CD4 Naive':'CD4_T','CD4 TCM':'CD4_T','CD4 TEM':'CD4_T','CD4 CTL':'CD4_T','CD4 Proliferating':'CD4_T','Treg':'CD4_T','CD8 Naive':'CD8_T','CD8 TCM':'CD8_T','CD8 TEM':'CD8_T','CD8 Proliferating':'CD8_T','NK':'NK','NK_CD56bright':'NK','NK Proliferating':'NK','B naive':'B','B intermediate':'B','B memory':'B','Plasmablast':'B','CD14 Mono':'Mono','CD16 Mono':'Mono'}
def dec(g):
 if isinstance(g,h5py.Dataset):return g.asstr()[:] if g.dtype.kind in 'OS' else g[:]
 cats=dec(g['categories']);codes=g['codes'][:];return np.where(codes>=0,cats[np.maximum(codes,0)],'NA')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--chunk-cells',type=int,default=20000);ap.add_argument('--max-chunks',type=int);args=ap.parse_args()
 out=BASE/'full_l2_auc_chunks';out.mkdir(exist_ok=True)
 modules=pd.read_csv(BASE/'geneset_manifest.tsv',sep='\t')[['original_feature_id','lineage','direction','genes']]
 cfg={'source':str(SRC),'chunk_cells':args.chunk_cells,'aucMaxRank':1777,'normAUC':True,'modules_sha256':hashlib.sha256((BASE/'geneset_manifest.tsv').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256((BASE/'run_full_l2_aucell.R').read_bytes()).hexdigest(),'seed_base':20261117}
 cp=out/'run_config.json'
 if cp.exists() and json.loads(cp.read_text())!=cfg:raise RuntimeError('Existing checkpoints were made with a different configuration')
 cp.write_text(json.dumps(cfg,indent=2))
 with h5py.File(SRC) as f:
  genes=dec(f['var/feature_name']);sub=dec(f['obs/predicted.celltype.l2']);don=dec(f['obs/donor_id']);pool=dec(f['obs/pool_number']);ptr=f['X/indptr'][:];n=len(sub);k=0
  assert len(genes)==35528
  for start in range(0,n,args.chunk_cells):
   end=min(n,start+args.chunk_cells);k+=1
   if args.max_chunks and k>args.max_chunks:break
   target=out/f'chunk_{k:04d}.tsv'
   if target.exists():print('skip',k,flush=True);continue
   a,b=int(ptr[start]),int(ptr[end]);mat=sparse.csr_matrix((f['X/data'][a:b],f['X/indices'][a:b],ptr[start:end+1]-a),shape=(end-start,len(genes)))
   mask=np.isin(sub[start:end],list(MAP));idx=np.flatnonzero(mask);mat=mat[idx]
   if len(idx)==0:continue
   ids=np.arange(start,end)[idx];meta=pd.DataFrame({'cell_id':['cell_'+str(i) for i in ids],'donor_id':don[ids],'subtype':sub[ids],'pool':pool[ids],'cell_lineage':[MAP[x] for x in sub[ids]]})
   with tempfile.TemporaryDirectory(dir=out,prefix='batch_') as td:
    t=Path(td);mmwrite(t/'expr.mtx',mat.T.tocoo());pd.DataFrame({'gene':genes}).to_csv(t/'genes.tsv',sep='\t',index=False);meta.to_csv(t/'cells.tsv',sep='\t',index=False);modules.to_csv(t/'modules.tsv',sep='\t',index=False)
    tmp=t/'scores.tsv';subprocess.run(['Rscript',str(BASE/'run_full_l2_aucell.R'),str(t),str(tmp),str(20261117+k)],check=True)
    tmp.replace(target)
   print('done',k,end,n,flush=True)
if __name__=='__main__':main()
