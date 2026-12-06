"""TransMex v3: GA + SA, intervalos diarios u horarios estimados y costos híbridos.
Las horas de la modalidad hourly son escenarios, no observaciones.
Ejecutar --demo para pruebas sintéticas; --help para argumentos.
"""
from __future__ import annotations
from pathlib import Path
import argparse, json, math, time, io, zipfile
from functools import lru_cache
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
CUT=pd.Timestamp('2026-07-23')
WINDOW_COLS=['EARLY_PICKUP_TIMESTAMP','LATE_PICKUP_TIMESTAMP','EARLY_DELIVERY_TIMESTAMP','LATE_DELIVERY_TIMESTAMP']

def hav(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    p,q=np.radians(a[...,0]),np.radians(b[...,0]); dl=np.radians(b[...,1]-a[...,1])
    return 6371*2*np.arcsin(np.sqrt(np.clip(np.sin((q-p)/2)**2+np.cos(p)*np.cos(q)*np.sin(dl/2)**2,0,1)))

def coord(lat,lon):
    try: a,b=float(lat),float(lon)
    except (ValueError,TypeError): return (np.nan,np.nan)
    return (a,b) if np.isfinite([a,b]).all() and abs(a)<=90 and abs(b)<=180 and (a!=0 or b!=0) else (np.nan,np.nan)

def text(x): return '' if pd.isna(x) else str(x).strip()

def day(x): return int(pd.Timestamp(x).normalize().value//86400000000000)

def dhflag(s):
    if pd.api.types.is_bool_dtype(s): return s.fillna(False)
    return s.astype('string').str.upper().isin(['TRUE','1','1.0'])

@dataclass
class Task:
    key: str; order: str; tractor: str; origin: str; dest: str; oc: tuple; dc: tuple
    start: int; end: int; division: str; terminal: str; empty: float; loaded: float; feature: dict
    duration_factor: float = 1.0
    windows: tuple = ()
    order_legs: int = 0

@dataclass
class Tractor:
    key: str; loc: str; xy: tuple; available: int; division: str; terminal: str; tipo: str
    until: int | None = None; next_loc: str = ""; next_xy: tuple = (np.nan,np.nan)
    slot: int = 0

class Predictor:
    def __init__(self, folder, backend="keras"):
        self.info=json.loads((Path(folder)/'config.json').read_text(encoding='utf-8'))
        self.cfg=self.info['config']; self.backend=backend; self.max_empty=float('inf')
        if backend=='keras':
            import keras
            self.model=keras.models.load_model(Path(folder)/'modelo.keras',compile=False)
        else:
            # Exact architecture recovered from the supplied Keras archive. No training.
            import h5py
            with zipfile.ZipFile(Path(folder)/'modelo.keras') as z:
                arch=json.loads(z.read('config.json'))['config']['layers']
                dense=[l['config'] for l in arch if l['class_name']=='Dense']; bn=[l['config'] for l in arch if l['class_name']=='BatchNormalization']
                emb=[l for l in arch if l['class_name']=='Embedding']; allowed={'InputLayer','Embedding','Flatten','Normalization','Concatenate','Dense','BatchNormalization','Dropout'}
                if set(l['class_name'] for l in arch)-allowed or len(emb)!=len(self.cfg['cat']) or [d['activation'] for d in dense]!=['relu']*len(bn)+['softplus'] or len(dense)!=len(bn)+1:
                    raise ValueError('Arquitectura no compatible con backend numpy; utiliza keras.')
                with h5py.File(io.BytesIO(z.read('model.weights.h5'))) as h:
                    def w(kind,i,j):return np.asarray(h[f"layers/{kind+('_'+str(i) if i else '')}/vars/{j}"],dtype=np.float32)
                    self.emb=[w('embedding',i,0) for i in range(len(emb))]
                    self.mean=w('normalization',0,0);self.var=w('normalization',0,1)
                    self.dense=[(w('dense',i,0),w('dense',i,1)) for i in range(len(dense))]
                    self.bn=[tuple(w('batch_normalization',i,j) for j in range(4))+(b['epsilon'],) for i,b in enumerate(bn)]
            if len(self.mean)!=len(self.cfg['num']) or any(e.shape[0]!=len(self.info['vocab'][c])+1 for e,c in zip(self.emb,self.cfg['cat'])):raise ValueError('Dimensiones no compatibles con config.json')
    def raw_numpy(self,x):
        z=np.concatenate([e[x[c].ravel()] for c,e in zip(self.cfg['cat'],self.emb)]+[(x['variables_numericas']-self.mean)/np.maximum(np.sqrt(self.var),1e-7)],axis=1)
        for (w,b),(gamma,beta,mean,var,eps) in zip(self.dense[:-1],self.bn):
            z=np.maximum(z@w+b,0);z=(z-mean)*(gamma/np.sqrt(var+eps))+beta
        w,b=self.dense[-1];return np.logaddexp(0,z@w+b)
    def predict(self, df):
        cfg=self.cfg; info=self.info
        x={c:df[c].astype('string').map(info['vocab'][c]).fillna(0).to_numpy('int32').reshape(-1,1) for c in cfg['cat']}
        x['variables_numericas']=df[cfg['num']].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy('float32')
        raw=self.model.predict(x,batch_size=8192,verbose=0) if self.backend=='keras' else self.raw_numpy(x)
        z=raw*np.asarray(info['scale'])
        p=np.expm1(np.clip(z,0,12)) if cfg['mode']=='log' else z
        return np.maximum(p,0)*np.asarray(info['factor'])

class Instance:
    """Precompute directed costs for every tractor/previous-task -> task.
    Task index >=0; initial tractor node is N+tractor index. Fixed dates;
    decoder inserts in chronological slots, so permutation is priority, not time.
    """
    def __init__(self,tasks,fleet,predictor=None, road=1.2, speed=450, strict_day=False, median=None, fixed=None, allow_same_day=False, cost_mode=None):
        self.tasks=tasks; self.fleet=fleet; self.n=len(tasks); self.k=len(fleet)
        self.cost_mode=cost_mode or ("mlp" if predictor is not None else "distance"); self.speed=speed; self.strict_day=strict_day; self.allow_same_day=allow_same_day; self.fixed=fixed or {}; self.road=road
        n,k=self.n,self.k
        if k*(n+k)*n>30_000_000:raise MemoryError('Instancia demasiado grande para precomputar costos. Reduce ventana/terminal/max_tasks.')
        self.cost=np.full((k,n+k,n),np.inf); self.source=np.zeros((k,n+k,n),np.uint8); self.travel=np.full((n+k,n),np.inf); self.geo=np.full((n+k,n),np.nan); self.return_cost=np.zeros((k,n)); self.return_geo=np.zeros((k,n))
        # Only previous tasks with same candidate division will ever be feasible.
        sources=[(t.dest,t.dc,t.end,'COM') for t in tasks]+[(v.loc,v.xy,v.available,v.tipo) for v in fleet]
        # Vectorize physical cost; no claim that MLP predicted miles are road distance.
        for p,(loc,xy,avail,typ) in enumerate(sources):
            for j,t in enumerate(tasks):
                if p==j: continue
                d=float(hav(xy,t.oc)); same=bool(loc and loc==t.origin)
                self.geo[p,j]=0 if same else d/1.609344
                m=(median or {}).get((loc,t.origin),np.nan)
                self.travel[p,j]=0 if same else (max(d/1.609344,m) if np.isfinite(m) and np.isfinite(d) else m if np.isfinite(m) else d*road/1.609344)
        # Return from the last task of each used slot to the next fixed commitment.
        for h,v in enumerate(fleet):
            if v.until is None: continue
            for j,t in enumerate(tasks):
                d=float(hav(t.dc,v.next_xy))/1.609344
                same=bool(t.dest and t.dest==v.next_loc)
                m=(median or {}).get((t.dest,v.next_loc),np.nan)
                dist=0. if same else (max(d,m) if np.isfinite(d) and np.isfinite(m) else m if np.isfinite(m) else d*road)
                self.return_geo[h,j]=0. if same else d
                self.return_cost[h,j]=dist if np.isfinite(dist) and self.return_possible(t,v,dist) else np.inf
        # Cache MLP evaluations in chunks, one row for candidate state, not historical tractor.
        rows=[]; inds=[]; pending={}; shared={} if predictor is not None else None
        def flush():
            if rows:
                vals=predictor.predict(pd.DataFrame(rows))[:,0]
                for key,ixs,v in zip([x[0] for x in inds],[x[1] for x in inds],vals):
                    if np.isfinite(v) and 0<=v<=getattr(predictor,'max_empty',np.inf):
                        shared[key]=float(v)
                        for ix in ixs:self.set_prediction(ix,float(v))
                    else:shared[key]=None
                rows.clear(); inds.clear(); pending.clear()
        for h,v in enumerate(fleet):
            for p,(loc,xy,avail,typ) in enumerate(sources):
                if p>=n and p!=n+h: continue
                if p<n and tasks[p].division!=v.division: continue
                for j,t in enumerate(tasks):
                    if not v.division or v.division!=t.division or not np.isfinite(self.travel[p,j]): continue
                    if not self.time_ok(p,j,h): continue
                    if loc==t.origin: self.cost[h,p,j]=0.; self.source[h,p,j]=1; continue
                    self.cost[h,p,j]=self.travel[p,j]; self.source[h,p,j]=3
                    if predictor is not None:
                        # The trained GEO_OD_OK was constant 1. Extrapolation to 0 is numerically unsafe.
                        # Use physical fallback if either coordinate pair is missing.
                        if not np.isfinite(hav(xy,t.oc)) or not np.isfinite(hav(t.oc,t.dc)) or float(t.feature.get('GEO_OD_OK',1))!=1:continue
                        # Unknown city or candidate categories are not reliable assignment scores.
                        vocab=getattr(predictor,'info',{}).get('vocab',{})
                        if vocab and any(str(val) not in vocab[c] for c,val in [('C_O',t.feature.get('C_O')),('C_D',t.feature.get('C_D')),('PREV_DEST',loc.split('|')[0]),('TRUCK_TERMINAL',v.terminal),('TRUCK_DIVISION',v.division)]):continue
                        key=(p,j,v.terminal,v.division)
                        ix=(h,p,j)
                        if key in shared:
                            if shared[key] is not None:self.set_prediction(ix,shared[key])
                            continue
                        if key in pending:pending[key].append(ix);continue
                        f=dict(t.feature); d=float(hav(xy,t.oc))
                        f.update(PREV_DEST=loc.split('|')[0],PREV_TIPO=typ,DIAS_LIBRE=np.clip(t.start-math.floor(avail),0,30),MISMA_CIUDAD_PREV=float(loc.split('|')[0]==t.origin.split('|')[0]),DIST_PREV_KM=np.log1p(d) if np.isfinite(d) else 0.,GEO_PREV_OK=float(np.isfinite(d)),ES_PRIMERO=0.,CONTEXTO_VALIDO=1.,TRUCK_TERMINAL=v.terminal,TRUCK_DIVISION=v.division)
                        rows.append(f); xlist=[ix];pending[key]=xlist;inds.append((key,xlist))
                        if len(rows)>=8192: flush()
        flush()
        self.chrono=sorted(range(n),key=lambda j:(tasks[j].start,tasks[j].end,j))
        self.rank={j:i for i,j in enumerate(self.chrono)}
        finite=self.cost[np.isfinite(self.cost)]
        self.penalty=max(10000.,(n+1)*(float(finite.max(initial=0))+float(self.return_cost[np.isfinite(self.return_cost)].max(initial=0)))+1)
    def return_possible(self,t,v,dist):
        return t.end+1+math.ceil(dist/self.speed-1e-10)<=v.until
    def set_prediction(self,ix,value):
        h,p,j=ix
        if self.cost_mode=="hybrid":
            floor=self.geo[p,j]
            if not np.isfinite(floor):return
            self.cost[ix]=max(value,floor);self.source[ix]=5 if value<floor else 4
        else:self.cost[ix]=value;self.source[ix]=2
    def time_ok(self,p,j,h):
        t=self.tasks[j]; v=self.fleet[h]; n=self.n
        if p==j: return False
        if v.until is not None and t.end>=v.until:return False
        avail=self.tasks[p].end if p<n else v.available
        miles=self.travel[p,j]
        if not np.isfinite(miles): return False
        days=math.ceil(miles/self.speed-1e-10)
        # Day-resolution approximation: do not start two tasks on same day;
        # default allows end-day/start-day handoff only at zero distance.
        if p<n:
            prev=self.tasks[p]
            if t.start<prev.start or (t.start==prev.start and (not self.allow_same_day or (t.end,j)<=(prev.end,p))): return False
            if self.strict_day: avail+=1
        elif self.strict_day: avail+=1
        if avail+days>t.start: return False
        # Fixed commitments are represented by slot boundaries, not by a global block.
        return True
    def edge(self,h,p,j): return self.cost[h,p,j]
    def diagnostics(self,result):
        _,routes,un=result
        out=[]
        for j in un:
            t=self.tasks[j]; compatible=[h for h,v in enumerate(self.fleet) if v.division==t.division]
            slot_ok=[h for h in compatible if self.fleet[h].available<=t.start and (self.fleet[h].until is None or t.end<self.fleet[h].until)]
            return_ok=[h for h in slot_ok if np.isfinite(self.return_cost[h,j])]
            direct_ok=[h for h in return_ok if np.isfinite(self.edge(h,self.n+h,j))]
            insertion_ok=0
            for h in slot_ok:
                r=routes[h]
                pos=next((i for i,x in enumerate(r) if self.rank[x]>self.rank[j]),len(r))
                p=r[pos-1] if pos else self.n+h
                if np.isfinite(self.edge(h,p,j)) and (np.isfinite(self.return_cost[h,j]) if pos==len(r) else np.isfinite(self.edge(h,j,r[pos]))):insertion_ok+=1
            reason=('SIN_DIVISION' if not compatible else 'SIN_INTERVALO' if not slot_ok else 'SIN_RETORNO_FACTIBLE' if not return_ok and not insertion_ok else 'SIN_INSERCION_EN_RUTAS_ACTUALES' if not insertion_ok else 'INSERCION_POSIBLE_REVISAR_DECODIFICADOR')
            out.append(dict(TASK_ID=t.key,REASON=reason,COMPATIBLE_SLOTS=len(compatible),TIME_SLOTS=len(slot_ok),RETURN_SLOTS=len(return_ok),DIRECT_FEASIBLE_SLOTS=len(direct_ok),INSERTION_SLOTS=insertion_ok))
        return pd.DataFrame(out,columns=['TASK_ID','REASON','COMPATIBLE_SLOTS','TIME_SLOTS','RETURN_SLOTS','DIRECT_FEASIBLE_SLOTS','INSERTION_SLOTS'])
    def historical_diagnostics(self,result):
        _,routes,viol=result; bad=set(viol); out=[]
        for h,r in enumerate(routes):
            p=self.n+h
            for j in r:
                if j in bad:
                    v=self.fleet[h];t=self.tasks[j]
                    reason=('DIVISION' if v.division!=t.division else 'RETORNO_A_COMPROMISO' if j==r[-1] and not np.isfinite(self.return_cost[h,j]) else 'DISTANCIA_DESCONOCIDA' if not np.isfinite(self.travel[p,j]) else 'TIEMPO_O_SECUENCIA')
                    out.append(dict(TASK_ID=t.key,REASON=reason,SLOT=v.slot,TRAVEL_MILES=self.travel[p,j]))
                p=j
        done={r['TASK_ID'] for r in out}
        for j in viol:
            if self.tasks[j].key not in done:out.append(dict(TASK_ID=self.tasks[j].key,REASON='SIN_INTERVALO_HISTORICO',SLOT=None,TRAVEL_MILES=None))
        return pd.DataFrame(out,columns=['TASK_ID','REASON','SLOT','TRAVEL_MILES'])
    def decode(self,perm):
        routes=[[] for _ in self.fleet]; un=[]; total=0.
        for j in perm:
            j=int(j); best=None
            for h,r in enumerate(routes):
                pos=next((i for i,x in enumerate(r) if self.rank[x]>self.rank[j]),len(r))
                p=r[pos-1] if pos else self.n+h
                c=self.edge(h,p,j)
                if not np.isfinite(c): continue
                if pos==len(r):
                    if not np.isfinite(self.return_cost[h,j]):continue
                    c+=self.return_cost[h,j]-(self.return_cost[h,r[-1]] if r else 0.)
                if pos<len(r):
                    q=r[pos]; new=self.edge(h,j,q)
                    if not np.isfinite(new): continue
                    c+=new-self.edge(h,p,q)
                candidate=(float(c),h,pos)
                if best is None or candidate<best: best=candidate
            if best is None: un.append(j)
            else:
                c,h,pos=best; routes[h].insert(pos,j); total+=c
        return (len(un),max(0.,total)),routes,un
    def historical(self):
        routes=[[] for _ in self.fleet]; un=[]; idx={}
        for h,v in enumerate(self.fleet):idx.setdefault(v.key,[]).append(h)
        for j in self.chrono:
            t=self.tasks[j]
            slots=[h for h in idx.get(t.tractor,[]) if self.fleet[h].available<=t.start and (self.fleet[h].until is None or t.end<self.fleet[h].until)]
            if len(slots)!=1:un.append(j)
            else:routes[slots[0]].append(j)
        total=0.; violations=[]
        for h,r in enumerate(routes):
            p=self.n+h
            for j in r:
                c=self.edge(h,p,j)
                if not np.isfinite(c): violations.append(j)
                else: total+=c
                p=j
            if r:
                if np.isfinite(self.return_cost[h,r[-1]]):total+=self.return_cost[h,r[-1]]
                elif r[-1] not in violations:violations.append(r[-1])
        return (len(un)+len(violations),total),routes,un+violations
    def audit(self,result):
        score,routes,un=result; seen=[]; total=0.
        groups={}
        for v in self.fleet:groups.setdefault(v.key,[]).append(v)
        for slots in groups.values():
            slots=sorted(slots,key=lambda v:v.available)
            assert all(a.until is not None and a.until<=b.available for a,b in zip(slots,slots[1:])), 'Intervalos de tractor superpuestos'

        for h,r in enumerate(routes):
            p=self.n+h
            for j in r:
                assert self.fleet[h].division==self.tasks[j].division
                assert self.time_ok(p,j,h) and np.isfinite(self.edge(h,p,j))
                seen.append(j);total+=self.edge(h,p,j);p=j
            if r:
                assert np.isfinite(self.return_cost[h,r[-1]]), "Retorno a compromiso infactible"
                total+=self.return_cost[h,r[-1]]
        assert sorted(seen+list(un))==list(range(self.n)), 'Cobertura incorrecta o tarea duplicada'
        assert score[0]==len(un) and np.isclose(score[1],total), 'Fitness inconsistente'
        return True
    def rows(self,result):
        score,routes,un=result; out=[]
        for h,r in enumerate(routes):
            p=self.n+h
            for seq,j in enumerate(r,1):
                t=self.tasks[j]; out.append(dict(TASK_ID=t.key,ORDER_NUMBER=t.order,TRACTOR_NUMBER=self.fleet[h].key,SLOT=self.fleet[h].slot,SEQUENCE=seq,RETURN_MILES=self.return_cost[h,j] if seq==len(r) else 0.,GEO_MILES=self.geo[p,j],EMPTY_EST=self.edge(h,p,j),COST_SOURCE={1:'same_city',2:'MLP',3:'distance',4:'hybrid',5:'hybrid_floor'}.get(int(self.source[h,p,j]),'unknown'),TRAVEL_MILES=self.travel[p,j],LOADED_MILES=t.loaded,EMPTY_RECORDED=t.empty,START=str(pd.Timestamp(t.start,unit='D').date()),END=str(pd.Timestamp(t.end,unit='D').date()),FEASIBLE=bool(np.isfinite(self.edge(h,p,j)))))
                p=j
        for j in un:
            t=self.tasks[j]; out.append(dict(TASK_ID=t.key,ORDER_NUMBER=t.order,TRACTOR_NUMBER='',SEQUENCE=0,EMPTY_EST=np.nan,TRAVEL_MILES=np.nan,LOADED_MILES=t.loaded,EMPTY_RECORDED=t.empty,FEASIBLE=False))
        return pd.DataFrame(out)

def ox(a,b,rng):
    n=len(a)
    if n<2:return a.copy()
    l,r=sorted(rng.choice(n+1,2,replace=False)); child=np.full(n,-1,int); child[l:r]=a[l:r]
    used=set(child[l:r]); vals=[int(x) for x in np.r_[b[r:],b[:r]] if x not in used]; slots=list(range(r,n))+list(range(l))
    child[slots]=vals; return child

def neighbor(a,rng):
    b=a.copy()
    if len(b)<2:return b
    i,j=rng.choice(len(b),2,replace=False)
    if rng.random()<.5:b[i],b[j]=b[j],b[i]
    else: b=np.insert(np.delete(b,i),j,b[i])
    return b

def ga(inst,seed=42,pop=40,gens=60,cross=.8,mutation=1.,elite=2,tournament=3,sa_steps=200,alpha=.98):
    rng=np.random.default_rng(seed); n=inst.n; cache={}; trace=[]; evals=0
    def ev(x):
        nonlocal evals
        key=tuple(x)
        if key not in cache: cache[key]=inst.decode(x); evals+=1
        return cache[key]
    population=[np.array(inst.chrono)]+[rng.permutation(n) for _ in range(pop-1)]
    for g in range(gens+1):
        ranked=sorted(population,key=lambda x:ev(x)[0]); best=ranked[0]
        trace.append(dict(generation=g,unassigned=ev(best)[0][0],miles=ev(best)[0][1],evaluations=evals))
        if g==gens:break
        def select():return min((population[i] for i in rng.integers(0,pop,tournament)),key=lambda x:ev(x)[0])
        new=[x.copy() for x in ranked[:elite]]
        while len(new)<pop:
            a,b=select(),select(); c=ox(a,b,rng) if rng.random()<cross else a.copy()
            # Poisson expected mutation moves per chromosome; swap/insertion maintains permutation.
            for _ in range(rng.poisson(mutation)):c=neighbor(c,rng)
            new.append(c)
        population=new
    ga_best=best.copy(); ga_result=ev(ga_best); current=ga_best.copy(); winner=current.copy()
    # Temperature fitted from positive cost increases among neighbors with equal coverage.
    probes=[]
    if sa_steps:
        for _ in range(30):
            q=ev(neighbor(current,rng))[0]; s=ev(current)[0]
            if q[0]==s[0] and q[1]-s[1]>1e-7:probes.append(q[1]-s[1])
    T0=-float(np.median(probes))/math.log(.8) if probes else max(1., .01*ga_result[0][1]/max(1,n-ga_result[0][0])); T=T0
    for i in range(sa_steps):
        cand=neighbor(current,rng); a,b=ev(current)[0],ev(cand)[0]
        if b[0]<a[0] or (b[0]==a[0] and (b[1]<=a[1] or rng.random()<math.exp(-min(700,(b[1]-a[1])/max(T,1e-12))))):current=cand
        if ev(current)[0]<ev(winner)[0]:winner=current.copy()
        T*=alpha
    inst.audit(ga_result); inst.audit(ev(winner))
    return ga_result,ev(winner),pd.DataFrame(trace),dict(T0=T0,T0_positive_neighbors=len(probes),T0_fallback=not bool(probes),evals=evals,penalty_equivalent=inst.penalty)

def read_data(a):
    if not a.features.is_file():raise FileNotFoundError(f"Falta {a.features}: extrae entrenamiento_nn.zip")
    cols=['SOURCE_ROW','ORDER_NUMBER','DISPATCH_NUMBER','TRACTOR_NUMBER','TRUCK_TERMINAL','TRUCK_DIVISION','ORIGIN_CITY','ORIGIN_STATE','DESTINATION_CITY','DESTINATION_STATE','ORIGIN_LAT','ORIGIN_LON','DESTINATION_LAT','DESTINATION_LON','DISPATCH_START_DATE','DISPATCH_END_DATE','IS_DEADHEAD_ORDER','TOTAL_MILES','EMPTY_MILES','LOADED_MILES']
    feat=pd.read_parquet(a.features)
    if a.clean.is_file() and a.full.is_file():
        clean=pd.read_parquet(a.clean,columns=cols+['SPLIT']+WINDOW_COLS); full=pd.read_parquet(a.full,columns=cols+['ORDER_STATUS'])
    elif a.original_csv is not None and a.locations is not None:
        # Recuperación MINIMA de las columnas operativas; las nuevas variables de la MLP
        # ya están en dataset_nn.parquet. No reconstruye el parquet fusionado completo.
        # SOURCE_ROW se contrasta con cada fila de la tabla entrenada; no unir por posición sin validar.
        use=[c for c in cols+['ORDER_STATUS'] if c not in ['SOURCE_ROW','IS_DEADHEAD_ORDER','ORIGIN_LAT','ORIGIN_LON','DESTINATION_LAT','DESTINATION_LON']]
        full=pd.read_csv(a.original_csv,usecols=use,dtype='string')
        full['SOURCE_ROW']=np.arange(len(full))
        for c in full.select_dtypes(include=['string']).columns:full[c]=full[c].str.strip()
        for c in ['EMPTY_MILES','LOADED_MILES','TOTAL_MILES','DISPATCH_NUMBER']:full[c]=pd.to_numeric(full[c],errors='coerce')
        full['IS_DEADHEAD_ORDER']=full.ORDER_NUMBER.str.upper().str.startswith('DH',na=False)
        loc=pd.read_csv(a.locations,dtype={'CITY_CODE':'string','STATE_CODE':'string'})
        for c in ['CITY_CODE','STATE_CODE']:loc[c]=loc[c].str.strip()
        if loc.duplicated(['CITY_CODE','STATE_CODE']).any():raise ValueError('Location Keys no es único por ciudad-estado')
        loc=loc.set_index(['CITY_CODE','STATE_CODE'])
        for role in ['ORIGIN','DESTINATION']:
            idx=pd.MultiIndex.from_arrays([full[role+'_CITY'],full[role+'_STATE']]); xy=loc.reindex(idx)
            full[role+'_LAT']=xy.LATITUDE.to_numpy(); full[role+'_LON']=xy.LONGITUDE.to_numpy()
        clean=full.merge(feat[['SOURCE_ROW','SPLIT']],on='SOURCE_ROW',validate='one_to_one')
        print('Modo recuperación: histórico original + variables fusionadas ya exportadas. Validación obligatoria de claves/objetivos.')
    else:raise FileNotFoundError('Faltan los dos parquet fusionados. Cópialos al proyecto o usa --original-csv y --locations con los archivos originales autorizados.')
    for d in [clean,full]:
        for c in ['DISPATCH_START_DATE','DISPATCH_END_DATE']:d[c]=pd.to_datetime(d[c],errors='coerce')
        d['IS_DEADHEAD_ORDER']=dhflag(d['IS_DEADHEAD_ORDER'])
        for c in ['TRUCK_TERMINAL','TRUCK_DIVISION','TRACTOR_NUMBER','ORDER_NUMBER']:d[c]=d[c].astype('string').str.strip()
        d['O']=d.ORIGIN_CITY.astype('string').str.strip()+'|'+d.ORIGIN_STATE.astype('string').str.strip(); d['D']=d.DESTINATION_CITY.astype('string').str.strip()+'|'+d.DESTINATION_STATE.astype('string').str.strip()
    if not clean.SOURCE_ROW.is_unique or not feat.SOURCE_ROW.is_unique:raise ValueError('SOURCE_ROW no es único')
    check=clean[['SOURCE_ROW','ORDER_NUMBER','EMPTY_MILES','LOADED_MILES','SPLIT']].merge(feat[['SOURCE_ROW','ORDER_NUMBER','EMPTY_MILES','LOADED_MILES','SPLIT']],on='SOURCE_ROW',suffixes=('_a','_b'),validate='one_to_one')
    if len(check)!=len(clean) or len(check)!=len(feat):raise ValueError('Las tablas no tienen la misma población')
    for c in ['ORDER_NUMBER','SPLIT','EMPTY_MILES','LOADED_MILES']:
        if not (check[c+'_a'].astype(str)==check[c+'_b'].astype(str)).all() and (c not in ['EMPTY_MILES','LOADED_MILES'] or not np.allclose(check[c+'_a'],check[c+'_b'])):raise ValueError('Desalineación en '+c)
    if not full.SOURCE_ROW.is_unique:raise ValueError('SOURCE_ROW duplicado en historial completo')
    fullkeys=full.set_index('SOURCE_ROW').loc[clean.SOURCE_ROW]
    for c in ['ORDER_NUMBER','TRACTOR_NUMBER','DISPATCH_START_DATE','DISPATCH_END_DATE']:
        if not fullkeys[c].astype('string').reset_index(drop=True).fillna('').eq(clean[c].astype('string').reset_index(drop=True).fillna('')).all():raise ValueError('Historial completo desalineado: '+c)
    del fullkeys
    # Additional guards for exact task identification and DH consistency.
    aligned=clean.set_index('SOURCE_ROW').loc[feat.SOURCE_ROW]
    for c,fc in [('ORIGIN_CITY','C_O'),('DESTINATION_CITY','C_D'),('TRACTOR_NUMBER',None)]:
        if fc and not aligned[c].astype('string').str.strip().reset_index(drop=True).fillna('').eq(feat[fc].astype('string').str.strip().reset_index(drop=True).fillna('')).all():raise ValueError('Desalineación geográfica: '+c)
    if not np.array_equal(aligned.IS_DEADHEAD_ORDER.to_numpy(bool),dhflag(feat.IS_DH).to_numpy(bool)):raise ValueError('Desalineación DH')
    if 'DISPATCH_SEQUENCE' in feat and not np.allclose(pd.to_numeric(aligned.DISPATCH_NUMBER,errors='coerce'),pd.to_numeric(feat.DISPATCH_SEQUENCE,errors='coerce'),equal_nan=True):
        print('Aviso: DISPATCH_SEQUENCE difiere de DISPATCH_NUMBER; se conserva la feature del equipo (puede ser rango de orden).')
    del aligned,check
    # Historical road approximation based only on single-dispatch DH orders from training.
    tr=clean[(clean.SPLIT=='train') & (clean.DISPATCH_END_DATE<pd.Timestamp('2025-12-26'))]; one=clean.groupby('ORDER_NUMBER').size(); tr=tr[tr.ORDER_NUMBER.map(one).eq(1)&tr.IS_DEADHEAD_ORDER&tr.LOADED_MILES.eq(0)]
    med=tr.groupby(['O','D']).EMPTY_MILES.agg(['median','size']); median=med.loc[med['size']>=3,'median'].to_dict()
    return clean,full,feat.set_index('SOURCE_ROW'),median

def build_instance(a,clean,full,feat,median,start,predictor):
    start=pd.Timestamp(start); end=start+pd.Timedelta(days=a.days)
    if a.split=='test' and start<CUT:raise ValueError('Prueba: usar desde 2026-07-23 (handoff).')
    if a.split=='validation' and (start<pd.Timestamp('2026-03-08') or end>pd.Timestamp('2026-05-14')):raise ValueError('Validación: ventanas completas entre 2026-03-08 y 2026-05-13.')
    mask=clean.TRUCK_TERMINAL.eq(a.terminal)&clean.SPLIT.eq(a.split)&~clean.IS_DEADHEAD_ORDER&clean.DISPATCH_START_DATE.ge(start)&clean.DISPATCH_START_DATE.lt(end)
    d=clean.loc[mask].copy()
    counts=clean.groupby('ORDER_NUMBER').size()
    if a.single_leg:
        d=d[d.ORDER_NUMBER.map(counts).eq(1)]
    if d.empty:raise ValueError('No hay tareas para esta instancia')
    if len(d)>a.max_tasks:raise ValueError(f'{len(d)} tareas exceden --max-tasks; elige ventana menor o aumenta límite conscientemente.')
    if d[['O','D','TRUCK_DIVISION']].isna().any().any():raise ValueError('Tareas con geografía/división faltante: seleccionar otra instancia')
    historical=set(d.TRACTOR_NUMBER.dropna()); scope=set(d.SOURCE_ROW)
    # Candidate fleet observed before horizon only, plus historical tractors (retrospective oracle).
    recent=full[(full.DISPATCH_END_DATE<start)&(full.DISPATCH_END_DATE>=start-pd.Timedelta(days=a.active_days))&full.TRUCK_TERMINAL.eq(a.terminal)]
    candidates=historical|set(recent.TRACTOR_NUMBER.dropna())
    f=full[full.TRACTOR_NUMBER.isin(candidates)&full.TOTAL_MILES.gt(0)&full.ORDER_STATUS.astype('string').str.upper().ne('C')].copy()
    # Exclude tractors with unmodeled commercial or out-of-terminal DH commitments overlapping horizon.
    # This conservative rule can make historical baseline infeasible; never claim savings then.
    planning_end=max(end,d.DISPATCH_END_DATE.max().normalize()+pd.Timedelta(days=1))
    overlap=(f.DISPATCH_START_DATE.lt(planning_end)|f.DISPATCH_START_DATE.isna())&(f.DISPATCH_END_DATE.ge(start)|f.DISPATCH_END_DATE.isna())
    # DH in selected terminal can be replaced; all other positive-mile records not selected remain fixed.
    replaceable=f.SOURCE_ROW.isin(scope)|(f.IS_DEADHEAD_ORDER&f.TRUCK_TERMINAL.eq(a.terminal)&f.DISPATCH_START_DATE.ge(start)&f.DISPATCH_END_DATE.lt(end))
    busy=set(f.loc[overlap&~replaceable,'TRACTOR_NUMBER'])
    prior=f[(f.DISPATCH_END_DATE<start)&(f.DISPATCH_END_DATE>=f.DISPATCH_START_DATE)].sort_values(['DISPATCH_END_DATE','DISPATCH_START_DATE','SOURCE_ROW']).drop_duplicates('TRACTOR_NUMBER',keep='last')
    fleet=[]
    for r in prior.itertuples(index=False):
        if (r.TRACTOR_NUMBER in busy and not a.scope_only and a.availability=="block") or not text(r.D) or not text(r.TRUCK_DIVISION):continue
        fleet.append(Tractor(text(r.TRACTOR_NUMBER),text(r.D),coord(r.DESTINATION_LAT,r.DESTINATION_LON),day(r.DISPATCH_END_DATE),text(r.TRUCK_DIVISION),text(r.TRUCK_TERMINAL),'DH' if r.IS_DEADHEAD_ORDER else 'COM'))
    # New mode: retain all non-selected positive-mile commitments, including DH.
    # Split a physical tractor into non-overlapping free slots; each slot has anchors.
    if a.availability=='intervals' and not a.scope_only:
        fixed=f.loc[overlap&~f.SOURCE_ROW.isin(scope)].copy()
        fleet=make_slots(fleet,fixed,day(start),day(planning_end))
    fixed_log=[]
    if a.availability=='hourly' and not a.scope_only:
        # By default preserve every external DH. Releasing internal DH is a separate sensitivity assumption.
        fixed=f.loc[overlap & ~(replaceable if a.replace_dh else f.SOURCE_ROW.isin(scope))].copy()
        fleet,fixed_log=make_hourly_slots(fleet,fixed,day(start),day(planning_end),median,a.road,a.daily_miles,a.mph,a.service_hours,a.fixed_hour,reference=d if a.anchor_mode=='replay' else None)
    tasks=[]
    for r in d.itertuples(index=False):
        features=feat.loc[r.SOURCE_ROW].to_dict()
        tasks.append(Task(str(r.SOURCE_ROW),text(r.ORDER_NUMBER),text(r.TRACTOR_NUMBER),text(r.O),text(r.D),coord(r.ORIGIN_LAT,r.ORIGIN_LON),coord(r.DESTINATION_LAT,r.DESTINATION_LON),day(r.DISPATCH_START_DATE),day(r.DISPATCH_END_DATE),text(r.TRUCK_DIVISION),text(r.TRUCK_TERMINAL),float(r.EMPTY_MILES),float(r.LOADED_MILES),features,windows=tuple(getattr(r,c,None) for c in WINDOW_COLS),order_legs=int(counts.get(r.ORDER_NUMBER,0))))
    if not fleet:raise ValueError('Sin intervalos libres con estado inicial conocido bajo las restricciones elegidas')
    print(f'Tareas={len(tasks)}, tractores={len({v.key for v in fleet})}, intervalos={len(fleet)}, con compromisos (regla anterior)={len(busy)}; histórico retrospectivo. Costo={a.cost}; disponibilidad={"scope-only" if a.scope_only else a.availability}.',flush=True)
    if a.availability=='hourly' and not a.scope_only:
        inst=HourlyInstance(tasks,fleet,predictor,a.road,a.daily_miles,False,median,cost_mode=a.cost,mph=a.mph,service_hours=a.service_hours)
        inst.fixed_log=fixed_log
        return inst
    return Instance(tasks,fleet,predictor,a.road,a.daily_miles,a.strict_day,median,allow_same_day=a.allow_same_day,cost_mode=a.cost)

def make_slots(fleet,fixed,start,end):
    """Conservative inclusive-day occupied intervals. Ambiguous anchors are not guessed."""
    groups={str(k):g for k,g in fixed.groupby('TRACTOR_NUMBER')}
    out=[]
    for v in fleet:
        g=groups.get(v.key)
        base=replace(v,available=max(v.available,start))
        if g is None or g.empty:out.append(base);continue
        if g.DISPATCH_START_DATE.isna().any() or g.DISPATCH_END_DATE.isna().any() or (g.DISPATCH_END_DATE<g.DISPATCH_START_DATE).any():continue
        blocks=[]
        for r in g.sort_values(['DISPATCH_START_DATE','DISPATCH_END_DATE','SOURCE_ROW']).itertuples(index=False):
            a,b=day(r.DISPATCH_START_DATE),day(r.DISPATCH_END_DATE)
            o=(text(r.O),coord(r.ORIGIN_LAT,r.ORIGIN_LON)); d=(text(r.D),coord(r.DESTINATION_LAT,r.DESTINATION_LON),'DH' if r.IS_DEADHEAD_ORDER else 'COM')
            if not blocks or a>blocks[-1][1]:blocks.append([a,b,o,d])
            else:
                z=blocks[-1]
                if a==z[0] and o[0]!=z[2][0]:z[2]=('',(np.nan,np.nan))
                if b>z[1]:z[1]=b;z[3]=d
                elif b==z[1] and d[0]!=z[3][0]:z[3]=('',(np.nan,np.nan),'NONE')
        slot=0
        for a,b,o,d in blocks:
            if base.available<a and base.loc and o[0]:
                out.append(replace(base,until=a,next_loc=o[0],next_xy=o[1],slot=slot));slot+=1
            base=replace(v,available=max(start,b+1),loc=d[0],xy=d[1],tipo=d[2])
        if base.available<end and base.loc:out.append(replace(base,slot=slot))
    return out

# ---------------- V3: estimated hours, in fractional calendar days ----------------
EPS=1e-9

def format_time(x,hourly=True):
    if x is None:return ''
    t=pd.Timestamp(round(x*86400),unit='s')
    return str(t) if hourly else str(t.date())

def travel_days(miles,daily_miles=450.,mph=45.):
    """Approximate travel duration with rest between full daily mileage blocks.
    Not a regulatory hours-of-service model; does not enforce rolling daily hours.
    """
    if not np.isfinite(miles) or miles<0:return np.inf
    if miles==0:return 0.
    block_hours=daily_miles/mph
    rests=max(0,math.ceil(miles/daily_miles-1e-10)-1)
    return (miles/mph+rests*max(0.,24-block_hours))/24

def physical_distance(loc,xy,dest,dc,median,road):
    if loc and loc==dest:return 0.
    d=float(hav(xy,dc))/1.609344
    m=median.get((loc,dest),np.nan)
    return max(d,m) if np.isfinite(d) and np.isfinite(m) else m if np.isfinite(m) else d*road

def fit_window(arrival, start, end, duration):
    """Earliest finish within recorded start/end dates. Dates are not appointment hours."""
    if not np.isfinite(arrival+duration):return None
    begin=max(float(start),arrival)
    finish=max(float(end),begin+duration)
    if begin>=start+1-EPS or finish>=end+1-EPS:return None
    return begin,finish

def make_hourly_slots(fleet,fixed,start,end,median=None,road=1.2,daily_miles=450.,mph=45.,service_hours=.5,fixed_hour=6.,reference=None):
    """Pack non-selected fixed movements in estimated chronological order.
    Fixed movement start/finish are imputed, not actual. No missing date or anchor invented.
    Unknown or inconsistent fixed schedules exclude that tractor and are exported.
    A fixed commitment spanning the start of the horizon retains its original start day.
    """
    median=median or {}; groups={str(k):g for k,g in fixed.groupby('TRACTOR_NUMBER')}; out=[]; log=[]
    replay_groups={} if reference is None else {str(k):g for k,g in reference.groupby('TRACTOR_NUMBER')}
    for v in fleet:
        g=groups.get(v.key); base=replace(v,available=max(v.available+1,start),until=None,slot=0)
        if g is None or g.empty:
            if base.available<end:out.append(base)
            continue
        if g.DISPATCH_START_DATE.isna().any() or g.DISPATCH_END_DATE.isna().any() or (g.DISPATCH_END_DATE<g.DISPATCH_START_DATE).any():
            log.append(dict(TRACTOR_NUMBER=v.key,STATUS='UNKNOWN_FIXED_DATE'));continue
        fixed_keys=set(g.SOURCE_ROW)
        def pack(records):
            packed=[]; previous_finish=-np.inf
            for r in records.sort_values(['DISPATCH_START_DATE','DISPATCH_END_DATE','SOURCE_ROW']).itertuples(index=False):
                a,b=day(r.DISPATCH_START_DATE),day(r.DISPATCH_END_DATE)
                o=(text(r.O),coord(r.ORIGIN_LAT,r.ORIGIN_LON)); d=(text(r.D),coord(r.DESTINATION_LAT,r.DESTINATION_LON),'DH' if r.IS_DEADHEAD_ORDER else 'COM')
                if r.SOURCE_ROW in fixed_keys and (not o[0] or not d[0]):return [],'UNKNOWN_FIXED_LOCATION'
                miles=float(r.TOTAL_MILES)
                duration=travel_days(miles,daily_miles,mph)+service_hours/24
                earliest=max(float(a),previous_finish)
                times=fit_window(max(earliest,a+fixed_hour/24),a,b,duration)
                if times is None:times=fit_window(earliest,a,b,duration)
                if times is None:return [],'FIXED_SCHEDULE_INCONSISTENT'
                x,y=times;previous_finish=y
                if r.SOURCE_ROW in fixed_keys:packed.append((x,y,o,d,r.SOURCE_ROW,miles))
            return packed,''
        ref=replay_groups.get(v.key); mode='fixed-only'
        if ref is not None and len(ref):
            packed,reason=pack(pd.concat([g,ref],ignore_index=True)); mode='replay'
            if reason:
                log.append(dict(TRACTOR_NUMBER=v.key,STATUS='REPLAY_FALLBACK',DETAIL=reason))
                packed,reason=pack(g);mode='fixed-only-fallback'
        else:packed,reason=pack(g)
        if reason:
            log.append(dict(TRACTOR_NUMBER=v.key,STATUS=reason));continue
        slot=0
        for x,y,o,d,key,miles in packed:
            log.append(dict(TRACTOR_NUMBER=v.key,TASK_ID=key,STATUS='ESTIMATED_FIXED',ANCHOR_MODE=mode,START_EST=format_time(x),END_EST=format_time(y),TOTAL_MILES=miles))
            # Diagnostic for the direct link between fixed anchors, not a claim that this
            # is the actual movement. Selected tasks may replace this connection.
            if x>=start-EPS:
                dist=physical_distance(base.loc,base.xy,o[0],o[1],median,road)
                gap=(x-base.available)*24
                need=travel_days(dist,daily_miles,mph)*24
                if not np.isfinite(need) or need>gap+1e-6:
                    log.append(dict(TRACTOR_NUMBER=v.key,TASK_ID=key,STATUS='ANCHOR_LINK_UNVERIFIED',GAP_HOURS=gap,NEEDED_HOURS=need if np.isfinite(need) else np.nan))
            if base.available<x-EPS and base.loc and x>start:
                out.append(replace(base,until=x,next_loc=o[0],next_xy=o[1],slot=slot));slot+=1
            base=replace(v,available=max(start,y),loc=d[0],xy=d[1],tipo=d[2],until=None,slot=slot)
        if base.available<end and base.loc:out.append(base)
    return out,log

class HourlyInstance(Instance):
    """Earliest-feasible route scheduling with fixed estimated anchors and day windows.
    Chromosome = insertion priority; try every route position. Costs retain the V2
    accounting convention (used slots and return only). No claim of actual hours.
    """
    def __init__(self,*args,mph=45.,service_hours=.5,**kwargs):
        self.mph=mph; self.service_hours=service_hours; self.fixed_log=[]
        super().__init__(*args,**kwargs)
        self.duration=np.array([self.move_time(max(0.,t.loaded))+service_hours/24 for t in self.tasks])*np.array([t.duration_factor for t in self.tasks])
        self.move=np.array([[self.move_time(x) for x in row] for row in self.travel])
        self.ret=np.array([[self.move_time(x) for x in row] for row in self.return_cost])
        self.schedule=lru_cache(maxsize=100000)(self._schedule)
        self.compatible=[[h for h,v in enumerate(self.fleet) if v.division and v.division==t.division and v.available<t.start+1 and (v.until is None or t.end<v.until)] for t in self.tasks]
    def move_time(self,miles):return travel_days(miles,self.speed,self.mph)
    def return_possible(self,t,v,dist):
        return t.end+self.move_time(dist)<=v.until+EPS
    def time_ok(self,p,j,h):
        # Necessary pairwise condition only: entire route scheduled in _schedule.
        t=self.tasks[j];v=self.fleet[h]
        if p==j or (v.until is not None and t.end>=v.until):return False
        earliest=self.tasks[p].end if p<self.n else v.available
        if p<self.n and self.tasks[p].start>t.start:return False
        return earliest+self.move_time(self.travel[p,j])<t.start+1-EPS
    def _schedule(self,h,route):
        v=self.fleet[h]; previous=self.n+h; clock=v.available; cost=0.; times=[]
        for j in route:
            edge=self.edge(h,previous,j)
            if not np.isfinite(edge):return None
            t=self.tasks[j]; ts=fit_window(clock+self.move[previous,j],t.start,t.end,self.duration[j])
            if ts is None:return None
            begin,clock=ts; times.append(ts);cost+=edge;previous=j
        if route:
            last=route[-1]; back=self.return_cost[h,last]
            if not np.isfinite(back) or (v.until is not None and clock+self.ret[h,last]>v.until+EPS):return None
            cost+=back
        return float(cost),tuple(times)
    def _insert(self,j,routes,allowed):
        best=None
        for h in allowed:
            r=routes[h]; old=self.schedule(h,tuple(r))
            if old is None:continue
            for pos in range(len(r)+1):
                p=r[pos-1] if pos else self.n+h
                if not np.isfinite(self.edge(h,p,j)) or (pos<len(r) and not np.isfinite(self.edge(h,j,r[pos]))):continue
                new=tuple(r[:pos]+[j]+r[pos:]); val=self.schedule(h,new)
                if val is None:continue
                cand=(val[0]-old[0],h,pos)
                if best is None or cand<best:best=cand
        return best
    def decode(self,perm):
        routes=[[] for v in self.fleet]; un=[]
        for j in perm:
            j=int(j);best=self._insert(j,routes,self.compatible[j])
            if best is None:un.append(j)
            else:_,h,pos=best;routes[h].insert(pos,j)
        # Retry unassigned after routes change (insertion may become feasible).
        remaining=[]
        for j in un:
            best=self._insert(j,routes,self.compatible[j])
            if best is None:remaining.append(j)
            else:_,h,pos=best;routes[h].insert(pos,j)
        total=sum(self.schedule(h,tuple(r))[0] for h,r in enumerate(routes))
        return (len(remaining),total),routes,remaining
    def historical(self):
        # Reconstruct using original tractor identities and the same imputed time model.
        # Heuristic: failure is not proof of historical impossibility.
        routes=[[] for v in self.fleet];un=[]
        for j in self.chrono:
            allowed=[h for h in self.compatible[j] if self.fleet[h].key==self.tasks[j].tractor]
            best=self._insert(j,routes,allowed)
            if best is None:un.append(j)
            else:_,h,pos=best;routes[h].insert(pos,j)
        total=sum(self.schedule(h,tuple(r))[0] for h,r in enumerate(routes))
        result=(len(un),total),routes,un;self.audit(result);return result
    def historical_diagnostics(self,result):
        return pd.DataFrame([dict(TASK_ID=self.tasks[j].key,REASON='SIN_INSERCION_TRACTOR_HISTORICO_HORARIO_ESTIMADO') for j in result[2]],columns=['TASK_ID','REASON'])
    def diagnostics(self,result):
        _,routes,un=result;out=[]
        for j in un:
            allowed=self.compatible[j]; direct=sum(self.schedule(h,(j,)) is not None for h in allowed)
            insertion=self._insert(j,routes,allowed)
            out.append(dict(TASK_ID=self.tasks[j].key,REASON='SIN_INTERVALO_COMPATIBLE' if not allowed else 'SIN_INSERCION_HORARIA' if insertion is None else 'INSERCION_POSIBLE',TIME_SLOTS=len(allowed),DIRECT_FEASIBLE_SLOTS=direct))
        return pd.DataFrame(out,columns=['TASK_ID','REASON','TIME_SLOTS','DIRECT_FEASIBLE_SLOTS'])
    def audit(self,result):
        score,routes,un=result;seen=[];total=0.; groups={}
        for v in self.fleet:groups.setdefault(v.key,[]).append(v)
        for slots in groups.values():
            slots=sorted(slots,key=lambda v:v.available)
            assert all(a.until is not None and a.until<=b.available+EPS for a,b in zip(slots,slots[1:])), 'Intervalos superpuestos'
        for h,r in enumerate(routes):
            val=self.schedule(h,tuple(r));assert val is not None,'Ruta horaria infactible'
            assert all(self.fleet[h].division==self.tasks[j].division for j in r),'División incompatible'
            seen.extend(r);total+=val[0]
        assert sorted(seen+list(un))==list(range(self.n)),'Tareas duplicadas o ausentes'
        assert len(un)==score[0] and np.isclose(total,score[1]),'Costo inconsistente'
        return True
    def window_diagnostics(self,result):
        out=[]; assigned={j:(a,b) for h,r in enumerate(result[1]) for j,(a,b) in zip(r,self.schedule(h,tuple(r))[1])}
        for j,t in enumerate(self.tasks):
            if t.order_legs!=1:continue
            w=pd.to_datetime(list(t.windows),errors='coerce')
            valid=len(w)==4 and not w.isna().any() and all(2023<=x.year<=2026 for x in w) and w[0]<=w[1] and w[2]<=w[3] and w[0]<=w[3]
            row=dict(TASK_ID=t.key,ORDER_NUMBER=t.order,WINDOW_VALID=bool(valid),ASSIGNED=j in assigned,STATUS='NOT_EVALUATED')
            if valid:
                row.update({c:str(x) for c,x in zip(WINDOW_COLS,w)})
                if j in assigned:
                    a,b=[pd.Timestamp(round(x*86400),unit='s') for x in assigned[j]]
                    # A dispatch start/end need not equal actual pickup/delivery.
                    row.update(STATUS='AUXILIARY_ONLY',START_ESTIMATED=str(a),END_ESTIMATED=str(b),PICKUP_WINDOW_MATCH=bool(w[0]<=a<=w[1]),DELIVERY_WINDOW_MATCH=bool(w[2]<=b<=w[3]),LATE_DELIVERY_HOURS=max(0.,(b-w[3]).total_seconds()/3600))
            out.append(row)
        return pd.DataFrame(out,columns=['TASK_ID','ORDER_NUMBER','WINDOW_VALID','ASSIGNED','STATUS']+WINDOW_COLS+['START_ESTIMATED','END_ESTIMATED','PICKUP_WINDOW_MATCH','DELIVERY_WINDOW_MATCH','LATE_DELIVERY_HOURS'])
    def rows(self,result):
        df=super().rows(result); starts={};ends={}
        for h,r in enumerate(result[1]):
            for j,(a,b) in zip(r,self.schedule(h,tuple(r))[1]):starts[self.tasks[j].key]=format_time(a);ends[self.tasks[j].key]=format_time(b)
        df['START_ESTIMATED']=df.TASK_ID.map(starts);df['END_ESTIMATED']=df.TASK_ID.map(ends);df['TIME_MODEL']='estimated_not_observed'
        return df

def demo():
    v=[Tractor('T1','A|X',(20,-100),0,'D','T','COM'),Tractor('T2','B|X',(20,-100.1),0,'D','T','COM')]
    t=[Task(str(i),str(i),'T1' if i!=1 else 'T2',o+'|X',d+'|X',xy,dy,s,e,'D','T',10,100,{}) for i,(o,d,xy,dy,s,e) in enumerate([('A','B',(20,-100),(20,-100.1),1,1),('B','A',(20,-100.1),(20,-100),2,2),('B','A',(20,-100.1),(20,-100),3,3)])]
    return Instance(t,v)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--demo',action='store_true');p.add_argument('--availability',choices=['hourly','intervals','block'],default='hourly');p.add_argument('--original-csv',type=Path);p.add_argument('--locations',type=Path);p.add_argument('--split',choices=['validation','test'],default='test');p.add_argument('--scope-only',action='store_true',help='Escenario exploratorio que ignora compromisos externos');p.add_argument('--allow-same-day',action='store_true',help='Escenario exploratorio permite secuencias mismo día con distancia cero'); p.add_argument('--clean',type=Path,default=HERE/'base_fusionada_limpia.parquet');p.add_argument('--full',type=Path,default=HERE/'base_fusionada.parquet');p.add_argument('--features',type=Path,default=HERE/'entrenamiento_nn/dataset_nn.parquet');p.add_argument('--model',type=Path,default=HERE/'F_COM_LOG_L_s42');p.add_argument('--cost',choices=['mlp','distance','hybrid'],default='hybrid');p.add_argument('--backend',choices=['keras','numpy'],default='numpy');p.add_argument('--terminal',default='TERMINAL_A');p.add_argument('--start',default='2026-08-03');p.add_argument('--days',type=int,default=3);p.add_argument('--instances',type=int,default=1);p.add_argument('--active-days',type=int,default=7);p.add_argument('--max-tasks',type=int,default=150);p.add_argument('--single-leg',action='store_true');p.add_argument('--strict-day',action='store_true');p.add_argument('--daily-miles',type=float,default=450);p.add_argument('--road',type=float,default=1.2);p.add_argument('--population',type=int,default=40);p.add_argument('--generations',type=int,default=60);p.add_argument('--cross',type=float,default=.8);p.add_argument('--mutation',type=float,default=1.);p.add_argument('--elite',type=int,default=2);p.add_argument('--tournament',type=int,default=3);p.add_argument('--sa-steps',type=int,default=200);p.add_argument('--alpha',type=float,default=.98);p.add_argument('--seeds',default='42,7,123,1,2');p.add_argument('--sensitivity',action='store_true');p.add_argument('--mc',type=int,default=0,help='Escenarios de estrés Monte Carlo por instancia (opcional)');p.add_argument('--out',type=Path,default=HERE/'resultados_ga');p.add_argument('--mph',type=float,default=45.);p.add_argument('--service-hours',type=float,default=.5);p.add_argument('--anchor-mode',choices=['replay','fixed-only'],default='replay',help='Imputa compromisos usando la secuencia histórica completa o solo los fijos');p.add_argument('--fixed-hour',type=float,default=6.,help='Hora preferida de inicio de compromisos simulados');p.add_argument('--time-uncertainty',type=float,default=2.,help='Horas de estrés temporal Monte Carlo');p.add_argument('--replace-dh',action='store_true',help='Escenario opcional: libera DH internos de la terminal, sin demostrar que sean prescindibles');a=p.parse_args()
    if a.instances<1 or a.mc<0 or a.days<1 or a.daily_miles<=0 or a.road<1 or not 0<a.alpha<=1 or not 0<=a.cross<=1 or a.population<2 or not 1<=a.elite<a.population or a.tournament<1 or a.mutation<0 or a.generations<0 or a.sa_steps<0: p.error('Parámetros inválidos')
    if a.mph<=0 or a.service_hours<0 or not 0<=a.fixed_hour<24 or a.time_uncertainty<0:p.error('Parámetros horarios inválidos')
    if a.availability=='hourly' and a.strict_day and not a.scope_only:p.error('--strict-day corresponde al escenario diario, no hourly')
    if a.sensitivity and a.mc:p.error('Ejecuta sensibilidad primero y Monte Carlo después con parámetros congelados.')
    if a.sensitivity and a.split=='test' and not a.demo:p.error('Calibra parámetros con --split validation --start 2026-04-01; reserva test para evaluación.')
    a.out.mkdir(parents=True,exist_ok=True); (a.out/'config.json').write_text(json.dumps(vars(a),default=str,indent=2))
    if not a.demo:
        data=read_data(a); predictor=Predictor(a.model,a.backend) if a.cost in ('mlp','hybrid') else None
        if predictor is not None:
            train=data[0]; eligible=train.SPLIT.eq('train')&~train.IS_DEADHEAD_ORDER&train.DISPATCH_END_DATE.lt(pd.Timestamp('2025-12-26'))
            predictor.max_empty=float(train.loc[eligible,'EMPTY_MILES'].max())
            if not np.isfinite(predictor.max_empty):raise ValueError('Sin máximo de referencia de entrenamiento')
            print('Límite de extrapolación MLP (máximo histórico de entrenamiento):',predictor.max_empty)
    results=[]; mc_results=[]; failures=[]
    for q in range(a.instances):
        date=pd.Timestamp(a.start)+pd.Timedelta(days=q*a.days); label=f'inst_{q:02d}'
        try:
            inst=demo() if a.demo else build_instance(a,*data,date,predictor)
            if a.demo and a.availability=='hourly' and not a.scope_only:
                inst=HourlyInstance(inst.tasks,inst.fleet,road=a.road,speed=a.daily_miles,cost_mode='distance',mph=a.mph,service_hours=a.service_hours)
        except (ValueError,MemoryError) as exc:
            failures.append(dict(instance=label,date=str(date.date()),reason=str(exc)));pd.DataFrame(failures).to_csv(a.out/'instancias_no_evaluadas.csv',index=False)
            print('Instancia no evaluada:',label,exc,flush=True);continue
        pd.DataFrame([dict(TRACTOR_NUMBER=v.key,SLOT=v.slot,AVAILABLE=format_time(v.available,isinstance(inst,HourlyInstance)),NEXT_FIXED_START=format_time(v.until,isinstance(inst,HourlyInstance)) if v.until is not None else '',LOCATION=v.loc,NEXT_LOCATION=v.next_loc) for v in inst.fleet]).to_csv(a.out/f'{label}_intervalos.csv',index=False)
        if isinstance(inst,HourlyInstance):pd.DataFrame(inst.fixed_log,columns=['TRACTOR_NUMBER','TASK_ID','STATUS','DETAIL','ANCHOR_MODE','START_EST','END_EST','TOTAL_MILES','GAP_HOURS','NEEDED_HOURS']).to_csv(a.out/f'{label}_compromisos_estimados.csv',index=False)
        anchor_unverified=sum(x.get('STATUS')=='ANCHOR_LINK_UNVERIFIED' for x in getattr(inst,'fixed_log',[]))
        anchor_excluded=sum(x.get('STATUS') in ('UNKNOWN_FIXED_DATE','UNKNOWN_FIXED_LOCATION','FIXED_SCHEDULE_INCONSISTENT') for x in getattr(inst,'fixed_log',[]))
        baseline=inst.historical(); greedy=inst.decode(inst.chrono); inst.audit(greedy); recorded=sum(t.empty for t in inst.tasks); loaded=sum(t.loaded for t in inst.tasks)
        best=None; params=[('base',a.population,a.generations,a.cross,a.mutation,a.alpha)]
        if a.sensitivity:params += [('pop_baja',max(10,a.population//2),a.generations,a.cross,a.mutation,a.alpha),('pop_alta',a.population*2,a.generations,a.cross,a.mutation,a.alpha),('mut_baja',a.population,a.generations,a.cross,.5,a.alpha),('mut_alta',a.population,a.generations,a.cross,2.,a.alpha),('cruce_bajo',a.population,a.generations,.6,a.mutation,a.alpha),('enfriamiento',a.population,a.generations,a.cross,a.mutation,.95),('gen_bajas',a.population,max(1,a.generations//2),a.cross,a.mutation,a.alpha),('gen_altas',a.population,a.generations*2,a.cross,a.mutation,a.alpha),('cruce_alto',a.population,a.generations,.9,a.mutation,a.alpha)]
        for name,pop,gen,cross,mut,alpha in params:
            for seed in map(int,a.seeds.split(',')):
                t0=time.perf_counter(); g,s,tr,meta=ga(inst,seed,pop,gen,cross,mut,min(a.elite,pop-1),a.tournament,a.sa_steps,alpha)
                tr.to_csv(a.out/f'{label}_{name}_{seed}_convergencia.csv',index=False)
                for method,r in [('GA',g),('GA-SA',s)]:
                    un,miles=r[0]; valid=un==0 and baseline[0][0]==0; base=baseline[0][1]
                    results.append(dict(instance=label,date=str(date.date()),config=name,population=pop,generations=gen,cross=cross,mutation=mut,alpha=alpha,sa_steps=a.sa_steps,seed=seed,method=method,scope_only=a.scope_only,single_leg=a.single_leg,allow_same_day=a.allow_same_day,strict_day=a.strict_day,tasks=inst.n,fleet=len({v.key for v in inst.fleet}),slots=inst.k,cost_mode=a.cost,availability="scope-only" if a.scope_only else a.availability,unassigned=un,miles=miles if un==0 else np.nan,partial_miles=miles,coverage=1-un/inst.n,travel_total=sum(inst.travel[(route[i-1] if i else inst.n+h),j] for h,route in enumerate(r[1]) for i,j in enumerate(route))+sum(inst.return_cost[h,route[-1]] for h,route in enumerate(r[1]) if route),greedy_unassigned=greedy[0][0],greedy_est=greedy[0][1] if greedy[0][0]==0 else np.nan,reduction_vs_greedy_pct=100*(greedy[0][1]-miles)/greedy[0][1] if greedy[0][0]==0 and un==0 and greedy[0][1]>0 else np.nan,historical_infeasible=baseline[0][0],anchor_unverified=anchor_unverified,anchor_excluded_tractors=anchor_excluded,historical_est=base if baseline[0][0]==0 else np.nan,historical_recorded=recorded,loaded=loaded,reduction_pct=100*(base-miles)/base if valid and base>0 else np.nan,comparison_scope="conditional_used_intervals_not_fleet",miles_avoided=base-miles if valid else np.nan,miles_avoided_per_order=(base-miles)/len({t.order for t in inst.tasks}) if valid else np.nan,historical_ratio_est=base/(base+loaded) if baseline[0][0]==0 and base+loaded>0 else np.nan,historical_ratio_recorded=recorded/(recorded+loaded) if recorded+loaded>0 else np.nan,empty_ratio=miles/(miles+loaded) if un==0 and miles+loaded>0 else np.nan,tractors_used=len({inst.fleet[h].key for h,x in enumerate(r[1]) if x}),seconds=time.perf_counter()-t0,**meta))
                if best is None or s[0]<best[0]:best=s; best_meta=dict(config=name,seed=seed,unassigned=s[0][0],miles=s[0][1])
                print(label,name,seed,'GA',g[0],'GA-SA',s[0],flush=True)
        (a.out/f'{label}_mejor.json').write_text(json.dumps(best_meta,indent=2))
        inst.rows(best).to_csv(a.out/f'{label}_asignacion.csv',index=False)
        inst.diagnostics(best).to_csv(a.out/f'{label}_sin_asignar.csv',index=False)
        if isinstance(inst,HourlyInstance):inst.window_diagnostics(best).to_csv(a.out/f'{label}_ventanas_comerciales.csv',index=False)
        # baseline rows only if valid; otherwise output violations separately.
        if baseline[0][0]==0 or isinstance(inst,HourlyInstance):inst.rows(baseline).to_csv(a.out/f'{label}_historico.csv',index=False)
        if baseline[0][0]!=0:inst.historical_diagnostics(baseline).to_csv(a.out/f'{label}_historico_violaciones.csv',index=False)
        pd.DataFrame(results).to_csv(a.out/'corridas.csv',index=False)
        if a.mc:
            for i in range(a.mc):
                rng=np.random.default_rng(90000+q*10000+i)
                frac=float(rng.uniform(.1,.2)); mode='remove' if i%2==0 else 'add'
                count=min(max(1,round(inst.n*frac)),max(0,inst.n-1))
                if mode=='remove':
                    remove=set(rng.choice(inst.n,count,replace=False)); tt=[t for j,t in enumerate(inst.tasks) if j not in remove]
                else:
                    tt=list(inst.tasks)+[replace(inst.tasks[j],key=f'MC{i}_{k}',order=f'MC{i}_{k}',tractor='',windows=(),order_legs=0) for k,j in enumerate(rng.choice(inst.n,count,replace=True))]
                delayed={key for key in sorted({v.key for v in inst.fleet}) if rng.random()<.15}; delay=np.array([v.key in delayed for v in inst.fleet]); vv=[replace(v,available=v.available+int(delay[j])) for j,v in enumerate(inst.fleet)]
                if isinstance(inst,HourlyInstance):
                    # Independently lengthen/shorten service duration and stress fixed-gap boundaries.
                    # Shrinking free slots preserves non-overlap and does not move fixed jobs independently.
                    tt=[replace(t,duration_factor=float(rng.uniform(.8,1.2))) for t in tt]
                    vv=[]
                    for v in inst.fleet:
                        lo=v.available+(float(rng.uniform(0,a.time_uncertainty))+(24. if v.key in delayed else 0.))/24
                        hi=None if v.until is None else v.until-float(rng.uniform(0,a.time_uncertainty))/24
                        if hi is None or lo<hi:vv.append(replace(v,available=lo,until=hi))
                    pert=HourlyInstance(tt,vv,None if a.demo else predictor,a.road,a.daily_miles,False,{} if a.demo else data[3],cost_mode=a.cost,mph=a.mph,service_hours=a.service_hours)
                else:
                    vv=[v for v in vv if v.until is None or v.available<v.until]
                    pert=Instance(tt,vv,None if a.demo else predictor,a.road,a.daily_miles,a.strict_day,{} if a.demo else data[3],allow_same_day=a.allow_same_day,cost_mode=a.cost)
                ref=pert.decode(pert.chrono); _,sol,_,_=ga(pert,90000+i,a.population,a.generations,a.cross,a.mutation,a.elite,a.tournament,a.sa_steps,a.alpha)
                ok=ref[0][0]==0 and sol[0][0]==0
                mc_results.append(dict(instance=label,scenario=i,mode=mode,fraction=frac,tasks=pert.n,delayed_tractors=len(delayed),temporal_stress_hours=a.time_uncertainty if isinstance(inst,HourlyInstance) else 0,optimized_coverage=1-sol[0][0]/pert.n,greedy_coverage=1-ref[0][0]/pert.n,greedy_unassigned=ref[0][0],optimized_unassigned=sol[0][0],greedy_miles=ref[0][1] if ref[0][0]==0 else np.nan,optimized_miles=sol[0][1] if sol[0][0]==0 else np.nan,reduction_vs_greedy=100*(ref[0][1]-sol[0][1])/ref[0][1] if ok and ref[0][1]>0 else np.nan))
                pd.DataFrame(mc_results).to_csv(a.out/'monte_carlo.csv',index=False)
                print('Monte Carlo',label,i,sol[0],flush=True)
    if not results:raise SystemExit('Ninguna instancia evaluada; revisa instancias_no_evaluadas.csv')
    r=pd.DataFrame(results); r.groupby(['instance','config','method']).agg(n=('seed','size'),factibilidad=('unassigned',lambda x:(x==0).mean()),cobertura_media=('coverage','mean'),sin_asignar_media=('unassigned','mean'),costo_parcial_media=('partial_miles','mean'),millas_media=('miles','mean'),millas_sd=('miles','std'),reduccion_media=('reduction_pct','mean'),reduccion_sd=('reduction_pct','std')).to_csv(a.out/'resumen.csv')
    if mc_results:
        mc=pd.DataFrame(mc_results)
        mc.groupby(['instance','mode']).agg(n=('scenario','size'),p_factible=('optimized_unassigned',lambda x:(x==0).mean()),cobertura_media=('optimized_coverage','mean'),sin_asignar_media=('optimized_unassigned','mean'),n_comparables=('reduction_vs_greedy','count'),reduccion_media=('reduction_vs_greedy','mean'),reduccion_sd=('reduction_vs_greedy','std'),p025=('reduction_vs_greedy',lambda x:x.quantile(.025)),p975=('reduction_vs_greedy',lambda x:x.quantile(.975))).to_csv(a.out/'monte_carlo_resumen.csv')
    # Gráficas reproducibles (no nombres reales de ciudades/clientes).
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4));
    for (name,method),d in r.groupby(['config','method']):
        vals=d.miles.dropna()
        if len(vals): ax.scatter([name+' / '+method]*len(vals),vals,label=None,alpha=.65)
    ax.set_ylabel('Millas estimadas (solo soluciones completas)');ax.tick_params(axis='x',rotation=45);fig.tight_layout();fig.savefig(a.out/'sensibilidad.png',dpi=160);plt.close(fig)
    print('Resultados:',a.out)

if __name__=='__main__':main()
