"""Observed-history context and causal error-state descriptors."""
import numpy as np

def compact_history(ds,x):
    dynamic=[i for i,c in enumerate(ds.input_columns) if c not in ['Year','Month','Day','Hour','Minute']];load=x[:,:,ds.target_index];parts=[load[:,-24:],load[:,[-48,-72,-96]],x[:,-1,dynamic]]
    for window in [6,24,96]:
        a=x[:,-window:,dynamic];t=np.arange(window,dtype='float32');t=(t-t.mean())/(t.std()+1e-8)
        parts.extend([a.mean(1),a.std(1),a.min(1),a.max(1),(a*t[None,:,None]).mean(1)])
    for col in ['Year','Month','Day','Hour']:
        if col in ds.column_map:parts.append(x[:,-1,ds.column_map[col]:ds.column_map[col]+1])
    for col,period,offset in [('Hour',24,0),('Month',12,1)]:
        idx=ds.column_map[col];raw=x[:,-1,idx]*ds.metadata['normalization']['std_used'][col]+ds.metadata['normalization']['mean'][col];angle=2*np.pi*(raw-offset)/period;parts.extend([np.sin(angle)[:,None],np.cos(angle)[:,None]])
    return np.concatenate(parts,axis=1).astype('float32')
