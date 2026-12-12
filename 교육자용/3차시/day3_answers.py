"""Instructor-only analysis examples; not included in the shared student assets."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def summarize_cluster_results(comparison):
    scores=comparison.copy().sort_values('k').reset_index(drop=True)
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),constrained_layout=True)
    for ax,field,title in zip(axes,['silhouette','normalized_entropy','bss'],['Silhouette','Normalized entropy','BSS']):
        ax.plot(scores.k,scores[field],marker='o',color='#315f80')
        for _,row in scores.iterrows():
            if pd.notna(row[field]):ax.annotate(f'{row[field]:.4f}',(row.k,row[field]),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
            if not bool(row.feasible):ax.plot(row.k,row[field],'x',color='#a23333',markersize=10)
        eligible=scores[scores.feasible & scores[field].notna()]
        if len(eligible):
            row=eligible.loc[eligible[field].idxmax()];ax.plot(row.k,row[field],'*',color='black',markersize=14)
        ax.set_title(title);ax.set_xlabel('Number of clusters (k)');ax.set_xticks([4,5,6]);ax.grid(alpha=.2)
    return scores,fig

def cluster_composition(labels,is_generated,k):
    labels=np.asarray(labels);generated=np.asarray(is_generated,bool)
    original=np.bincount(labels[~generated],minlength=k)
    synth=np.bincount(labels[generated],minlength=k);total=original+synth
    ratio=np.divide(synth,total,out=np.zeros(k,dtype=float),where=total>0)
    return pd.DataFrame(dict(cluster=np.arange(1,k+1),original=original,generated=synth,total=total,generated_fraction=ratio))

def plot_cluster_composition(table):
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    x=table.cluster
    axes[0].bar(x,table.original,color='#777777',label='Original')
    axes[0].bar(x,table.generated,bottom=table.original,color='#356a88',label='TimeVAE')
    for _,row in table.iterrows():axes[0].text(row.cluster,row.total,str(int(row.total)),ha='center',va='bottom')
    axes[0].set_ylabel('Sequences');axes[0].legend()
    axes[1].bar(x,table.generated_fraction,color='#356a88')
    axes[1].axhline(.75,color='#555555',ls='--',label='Overall generated fraction (90/120)')
    axes[1].set_ylim(0,1.12);axes[1].set_ylabel('Generated fraction');axes[1].legend(fontsize=8)
    for ax in axes:ax.set_xlabel('Cluster');ax.set_xticks(x);ax.grid(axis='y',alpha=.2)
    return fig

def make_latent_projections(latents,seed=42):
    import inspect
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    coords,settings={},{}
    for k,z in sorted(latents.items()):
        z=np.asarray(z,float)
        pca=PCA(n_components=2,svd_solver='full');pca_coords=pca.fit_transform(z)
        features=PCA(n_components=min(30,z.shape[1],len(z)-1),svd_solver='full').fit_transform(z)
        args=dict(n_components=2,perplexity=20,init='pca',learning_rate='auto',random_state=seed)
        iteration_arg='max_iter' if 'max_iter' in inspect.signature(TSNE).parameters else 'n_iter'
        args[iteration_arg]=1000
        coords[k]=dict(pca=pca_coords,tsne=TSNE(**args).fit_transform(features))
        settings[str(k)]=dict(seed=seed,pca_components=2,pca_explained_variance_ratio=pca.explained_variance_ratio_.tolist(),
            tsne_pre_pca_components=features.shape[1],tsne_perplexity=20,tsne_iterations=1000,
            tsne_init='pca',tsne_learning_rate='auto',iteration_argument=iteration_arg,
            separate_model_space_per_k=True)
    return coords,settings

def plot_latent_projections(coords,labels,is_generated):
    from matplotlib.lines import Line2D
    generated=np.asarray(is_generated,bool)
    fig,axes=plt.subplots(3,2,figsize=(11,12),constrained_layout=True)
    colors=plt.get_cmap('tab10')
    for row,k in enumerate([4,5,6]):
        for col,method in enumerate(['pca','tsne']):
            ax=axes[row,col];xy=coords[k][method]
            for cluster in range(k):
                for flag,marker,size in [(True,'x',25),(False,'o',38)]:
                    mask=(labels[k]==cluster)&(generated==flag)
                    ax.scatter(xy[mask,0],xy[mask,1],color=colors(cluster),marker=marker,s=size,alpha=.65 if flag else .9)
            handles=[Line2D([],[],color=colors(c),marker='o',ls='',label=f'Group {c+1}') for c in range(k)]
            ax.legend(handles=handles,fontsize=7,ncol=2)
            ax.set_title(f'k={k} | {method.upper()}');ax.set_xlabel('Component 1');ax.set_ylabel('Component 2');ax.grid(alpha=.15)
    fig.suptitle('DTC latent spaces | circle: Original, cross: TimeVAE\nEach k has its own learned coordinate space')
    return fig

def compute_cluster_curves(filtered,labels,k,is_generated):
    angles=np.asarray(filtered,float)
    sequence_curves=angles.reshape(120,3,200,6).mean(axis=1)
    generated=np.asarray(is_generated,bool)
    result=dict(sequence_curves=sequence_curves)
    for source,mask in [('all',np.ones(120,bool)),('original',~generated),('generated',generated)]:
        means=np.full((k,200,6),np.nan);counts=np.zeros(k,int)
        for cluster in range(k):
            selected=(labels==cluster)&mask;counts[cluster]=selected.sum()
            if counts[cluster]:means[cluster]=sequence_curves[selected].mean(0)
        result[source]=means;result[source+'_counts']=counts
    return result

def plot_cluster_curves(curves,channel_names,reference=None,source='all'):
    means=curves[source];counts=curves[source+'_counts']
    titles=['Paretic Hip','Paretic Knee','Paretic Ankle','Non-paretic Hip','Non-paretic Knee','Non-paretic Ankle']
    fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
    phase=np.linspace(0,100,200)
    colors=plt.get_cmap('tab10')
    for ch,ax in enumerate(axes.flat):
        for cluster in range(len(means)):
            if counts[cluster]:ax.plot(phase,means[cluster,:,ch],color=colors(cluster),lw=1.3,label=f'Group {cluster+1} (n={counts[cluster]})')
        if reference is not None:ax.plot(phase,reference[:,ch],'--',color='black',lw=2,label='Healthy reference')
        ax.set_title(titles[ch]);ax.set_xlabel('Gait cycle (%)');ax.set_ylabel('Angle (deg)');ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=9)
    fig.suptitle(f'k={len(means)} | {source} sequences | three-cycle mean per sequence')
    return fig

def compute_reference_rmse(curves,reference,channel_names,k):
    rows=[]
    for source in ['all','original','generated']:
        for cluster in range(k):
            count=int(curves[source+'_counts'][cluster])
            error=np.sqrt(np.mean((curves[source][cluster]-reference)**2,axis=0)) if count else np.full(6,np.nan)
            for channel,value in zip(channel_names,error):
                rows.append(dict(k=k,cluster=cluster+1,source=source,count=count,channel=str(channel),rmse_deg=float(value)))
    details=pd.DataFrame(rows)
    summary=details.groupby(['k','cluster','source','count'],sort=True,dropna=False).rmse_deg.mean().reset_index(name='mean_channel_rmse_deg')
    return details,summary
