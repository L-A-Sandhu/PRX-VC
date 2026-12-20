"""Chapter 5 metrics, comparison tables, paired tests and figures."""
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import plot_style as plots
from . import statistics_style as statistics
REGIONS=('TEN','CENT','SE')
METRICS=['RMSE','MAE','MAPE_percent','R2','NRMSE_percent','NMAE_percent']
SOTA=['iTransformer','PatchTST','edRVFL','LSTM','TCN','PRX-Net','PRX-VC']
ABL=['PRX-Net','DCRC + exponential gate','PRX-VC']

def metrics(y,p,mean):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    e=p-y;rmse=float(np.sqrt(np.mean(e**2)));mae=float(np.mean(abs(e)))
    return dict(RMSE=rmse,MAE=mae,MAPE_percent=float(100*np.mean(abs(e/y))),
                R2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),
                NRMSE_percent=100*rmse/mean,NMAE_percent=100*mae/mean)

def simple_table(path,caption,headers,rows):
    lines=[r'\begin{table}[htbp]',r'\centering',r'\caption{'+caption+'}',r'\small',
           r'\begin{adjustbox}{max width=\linewidth}',r'\begin{tabular}{l'+'r'*(len(headers)-1)+'}',
           r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
    for row in rows:
        lines.append(r'\midrule' if row is None else ' & '.join(map(str,row))+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{adjustbox}',r'\end{table}']
    path.write_text('\n'.join(lines)+'\n')

def metric_table(frame,models,path,caption,comparison=False):
    proposed=frame[frame.Model=='PRX-VC'].iloc[0]
    competitors=frame[frame.Model!='PRX-VC']
    precision={}
    for metric in METRICS:
        best=competitors[metric].max() if metric=='R2' else competitors[metric].min()
        digits=2
        while digits<4 and round(float(proposed[metric]),digits)==round(float(best),digits):digits+=1
        precision[metric]=digits
    citations={'iTransformer':r'\cite{Liu2024iTransformer}','PatchTST':r'\cite{Nie2023PatchTST}',
               'edRVFL':r'\cite{shi2021edrvfl}','LSTM':r'\cite{hochreiter1997lstm}','TCN':r'\cite{bai2018tcn}'}
    rows=[]
    for model in models:
        row=frame[frame.Model==model].iloc[0]
        label=r'\textbf{PRX-VC}' if model=='PRX-VC' else model+(' '+citations[model] if comparison and model in citations else '')
        values=[]
        for metric in METRICS:
            best=frame[metric].max() if metric=='R2' else frame[metric].min()
            text=f'{row[metric]:.{precision[metric]}f}'
            if model=='PRX-VC' and np.isclose(row[metric],best,atol=1e-10,rtol=0):text=r'\textbf{'+text+'}'
            values.append(text)
        rows.append([label,*values])
    if comparison:
        names=[];gains=[]
        for metric in METRICS:
            best=competitors.loc[competitors[metric].idxmax() if metric=='R2' else competitors[metric].idxmin()]
            names.append(best.Model)
            gain=100*(float(proposed[metric])-best[metric])/abs(best[metric])
            gains.append(f'{gain if metric=="R2" else -gain:.2f}')
        rows += [None,['Best competitor',*names],None,[r'\% improvement',*gains]]
    simple_table(path,caption,['Model',r'RMSE (MW) $\downarrow$',r'MAE (MW) $\downarrow$',
                 r'MAPE (\%) $\downarrow$',r'$R^2\uparrow$',r'NRMSE (\%) $\downarrow$',r'NMAE (\%) $\downarrow$'],rows)

def probability(p):
    if p<.001:
        mantissa,exponent=f'{p:.2e}'.split('e')
        return r'\('+mantissa+r'\times10^{'+str(int(exponent))+r'}\)'
    return f'{p:.4f}'

def trace_plot(y,p,path):
    fig,axes=plt.subplots(3,2,figsize=(8,7))
    for h,ax in enumerate(axes.flat):
        ax.plot(np.arange(28),y[:28,h]/1000,color='#0072B2',lw=1.1,label='Observed')
        ax.plot(np.arange(28),p[:28,h]/1000,color='#D55E00',ls='--',lw=1.1,label='Forecast')
        ax.set_title(f'Horizon {h+1} h');ax.set_xlabel('Forecast origin (6-hour intervals)')
        ax.set_ylabel('Load (GW)');ax.grid(axis='y',ls='--',lw=.4,alpha=.4)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.96));fig.savefig(path,bbox_inches='tight');plt.close(fig)

def build(root,output,predictions):
    output=Path(output);tables=output/'Tables';figures=output/'Figures'
    tables.mkdir(parents=True,exist_ok=True);figures.mkdir(parents=True,exist_ok=True)
    frozen_o=pd.read_csv(root/'benchmark_reference/complete_regional_metrics.csv')
    frozen_h=pd.read_csv(root/'benchmark_reference/complete_horizon_metrics.csv')
    current=('PRX-VC','DCRC + exponential gate','PRX-Net','Deterministic context')
    overall=frozen_o[~frozen_o.Model.isin(current)].to_dict('records')
    horizons=frozen_h[~frozen_h.Model.isin(current)].to_dict('records');verified={}
    for region,result in predictions.items():
        truth=result['truth'];mean=json.loads((root/'data'/region/'metadata.json').read_text())['normalization']['target_mean']
        arrays={'PRX-VC':result['prediction'],'DCRC + exponential gate':result['dcrc_prediction'],
                'PRX-Net':np.load(root/'benchmark_reference'/region/'PRX-Net.npy'),
                'Deterministic context':np.load(root/'benchmark_reference'/region/'deterministic_context.npy')}
        expected=np.load(root/'benchmark_reference'/region/'expected_prx_vc.npy')
        deviation=float(np.max(abs(arrays['PRX-VC']-expected)))
        cpu = result.get('device') == 'cpu'
        if not np.allclose(arrays['PRX-VC'],expected,rtol=1e-4 if cpu else 0,atol=.05):
            raise AssertionError(f'{region}: forecast verification failed ({deviation} MW maximum difference)')
        for model,prediction in arrays.items():
            scores=metrics(truth,prediction,mean)
            overall.append(dict(Dataset=region,Model=model,**scores))
            reference=frozen_o[(frozen_o.Dataset==region)&(frozen_o.Model==model)].iloc[0]
            for metric in METRICS:
                tolerance=(.02 if cpu else .002) if metric in ('RMSE','MAE') else (.0001 if cpu else .00002)
                if abs(scores[metric]-float(reference[metric]))>tolerance:
                    raise AssertionError(f'{region}/{model}/{metric}: metric verification failed')
            for h in range(6):horizons.append(dict(Dataset=region,Model=model,Horizon=h+1,**metrics(truth[:,h],prediction[:,h],mean)))
        verified[region]={'device':result.get('device'),'forecast_atol_MW':.05,'forecast_rtol':1e-4 if cpu else 0,'absolute_metric_tolerance_MW':.02 if cpu else .002,'percentage_metric_tolerance':.0001 if cpu else .00002,'max_forecast_difference_MW':deviation,'metrics':metrics(truth,result['prediction'],mean)}
        trace_plot(truth,result['prediction'],figures/f'{region}_test_forecast_traces.pdf')
    overall=pd.DataFrame(overall);horizons=pd.DataFrame(horizons)
    overall.to_csv(tables/'complete_regional_metrics.csv',index=False)
    horizons.to_csv(tables/'complete_horizon_metrics.csv',index=False)
    for module in (plots,statistics):module.MODEL_COLOR.update({'PRX-VC':'#6A3D9A','DCRC + exponential gate':'#0072B2'})
    plots.MODEL_MARKER.update({'PRX-VC':'*','DCRC + exponential gate':'s'})
    plots.MODEL_LINESTYLE.update({'PRX-VC':'-','DCRC + exponential gate':'--'})
    plots.MODEL_LABEL.update({'PRX-VC':'PRX-VC','DCRC + exponential gate':'DCRC + gate'})
    statistics.MODEL_SHORT.update({'PRX-Net':'PRX-Net'})
    statistics.MODEL_HATCH.update({'PRX-Net':'..'})
    for group,models in [('ablation',ABL),('sota',SOTA)]:
        for region in REGIONS:
            part=overall[(overall.Dataset==region)&overall.Model.isin(models)]
            metric_table(part,models,tables/f'{region}_{group}_complete.tex',f'{group.capitalize()} results on {region}.',group=='sota')
        average=overall[overall.Model.isin(models)].groupby('Model',as_index=False)[METRICS].mean()
        average.to_csv(tables/f'{group}_average_complete.csv',index=False)
        metric_table(average,models,tables/f'{group}_average_complete.tex','Arithmetic mean of the three regional metrics.',group=='sota')
        chart_models=models if group=='ablation' else ['PRX-VC','PRX-Net','iTransformer']
        for region in REGIONS:
            plots.plot_top3_horizon(horizons[(horizons.Dataset==region)&horizons.Model.isin(chart_models)],chart_models,figures/f'{region}_{group}_horizons.pdf')
        plots.plot_top3_horizon(plots.aggregate_cross_dataset(horizons[horizons.Model.isin(chart_models)]),chart_models,figures/f'{group}_average_horizons.pdf')
    statistics.METRICS=METRICS
    sig=statistics.compute_group_significance(horizons[horizons.Model.isin(SOTA)],'PRX-VC')
    if not (sig.Pairs==18).all():raise AssertionError('Expected 18 paired region-horizon units')
    expected_sig=pd.read_csv(root/'benchmark_reference/sota_wilcoxon_holm_complete.csv').set_index('Model')
    for _,row in sig.iterrows():
        for metric in METRICS:
            if not np.isclose(row['p_Holm_'+metric],expected_sig.loc[row.Model,'p_Holm_'+metric],atol=1e-12):
                raise AssertionError('Statistical test verification failed')
    sig.to_csv(tables/'sota_wilcoxon_holm_complete.csv',index=False)
    statistics.plot_significance(sig,figures/'sota_wilcoxon_holm_rmse.pdf','')
    simple_table(tables/'sota_significance_complete.tex','Holm-adjusted two-sided Wilcoxon tests over 18 paired regional-horizon units.',
                 ['Compared model',*[r'$p_{'+m.replace('_percent','')+r'}$' for m in METRICS]],
                 [[r.Model,*[probability(r['p_Holm_'+m]) for m in METRICS]] for _,r in sig.iterrows()])
    simple_table(tables/'statistical_effects.tex','Mean paired differences. Positive values favor PRX-VC.',
                 ['Compared model',*METRICS],
                 [[r.Model,*[f'{(-1 if m=="R2" else 1)*r["Mean_"+m+"_diff"]:.4f}' for m in METRICS]] for _,r in sig.iterrows()])
    for name in ('training.tex','validation.tex'):shutil.copy2(root/'benchmark_reference/tables'/name,tables/name)
    shutil.copy2(root/'figures/architecture.pdf',figures/'architecture.pdf')
    (output/'verification.json').write_text(json.dumps({'status':'pass','regions':verified,
         'comparison_implementation':'PRX-VC inferred from checkpoints; benchmark scores and reference forecasts supplied separately.',
         'statistics':'Two-sided Wilcoxon; Holm within metric; 18 regional-horizon pairs'},indent=2))
    return verified
