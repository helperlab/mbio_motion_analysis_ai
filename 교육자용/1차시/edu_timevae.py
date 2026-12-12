"""Day1 reference helpers. Original TimeVAE is supplied in timevae_src/ unchanged."""
import hashlib
import json
import os
import pickle
import random
import shutil
import sqlite3
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import euclidean_distances


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def load_teaching_mat(path):
    """Instructor extracted 43patients/5valid cycles/18 lower-limb channels."""
    data = loadmat(path)
    cycles = data['gait_cycles'].astype(np.float32)
    patients = np.char.strip(data['patient_ids'].astype(str).ravel())
    channels = np.char.strip(data['channel_names'].astype(str).ravel())
    strides = data['original_stride_ids'].astype(int)
    assert cycles.shape == (43, 5, 1001, 18), cycles.shape
    assert patients.shape == (43,) and channels.shape == (18,)
    assert strides.shape == (43, 5) and np.isfinite(cycles).all()
    return cycles, patients, channels, strides


def preprocess(cycles, patients, channels, strides, out):
    """First30patients, first3provided valid cycles, six sagittal channels."""
    wanted = [f'{side}/{joint}Angles/x'
              for side in ['PsideSegm_PsideData', 'PsideSegm_NsideData']
              for joint in ['Hip', 'Knee', 'Ankle']]
    indices = [list(channels).index(name) for name in wanted]
    before = cycles[:30, :3, :, :][:, :, :, indices].copy()
    old_phase, new_phase = np.linspace(0,100,1001), np.linspace(0,100,200)
    after = np.empty((30,3,200,6), np.float32)
    for subject in range(30):
        for cycle in range(3):
            for channel in range(6):
                after[subject,cycle,:,channel] = np.interp(
                    new_phase, old_phase, before[subject,cycle,:,channel])
    original = after.reshape(30,600,6)
    rng = np.random.default_rng(123)
    order = rng.permutation(30)
    train_idx, valid_idx = np.sort(order[:24]), np.sort(order[24:])
    assert not set(train_idx) & set(valid_idx)
    assert original.shape == (30,600,6) and np.isfinite(original).all()
    np.testing.assert_allclose(after[:,:,0,:], before[:,:,0,:])
    np.testing.assert_allclose(after[:,:,-1,:], before[:,:,-1,:])
    np.testing.assert_array_equal(original.reshape(30,3,200,6), after)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    target = out/'preprocessed_30x600x6.npz'
    temp = target.with_name(target.stem+'.tmp.npz')
    np.savez_compressed(temp, data=original, channel_names=np.asarray(wanted),
        patient_ids=patients[:30], train_indices=train_idx, validation_indices=valid_idx,
        original_stride_ids=strides[:30,:3], phase_percent=new_phase,
        points_per_cycle=np.array(200), cycles_per_sequence=np.array(3))
    temp.replace(target)
    save_json(out/'preprocessing.json', dict(shape=list(original.shape), channels=wanted,
        train_patients=patients[:30][train_idx].tolist(),
        validation_patients=patients[:30][valid_idx].tolist(),
        selection='First30of43, first3of5instructor-verified valid cycles; educational subset',
        resampling='Per-cycle linear interpolation, endpoints0and100 retained; no lowpass yet',
        caveat='Illustration of interpolation, not a guarantee of anti-aliasing; inspect raw-waveform differences',
        source_stride_indices_are_zero_based=False, data_sha256=sha(target)))
    return original, before, after, train_idx, valid_idx, np.asarray(wanted)


def metric_setup(train):
    mean, std = train.astype(float).mean((0,1)), train.astype(float).std((0,1))
    std = np.where(std < 1e-8, 1., std)
    def transform(values):
        return ((np.asarray(values,dtype=float)-mean)/std).reshape(len(values),-1)/np.sqrt(600*6)
    features = transform(train)
    d2 = euclidean_distances(features,squared=True)
    distances = d2[np.triu_indices(len(features),1)]
    positive = distances[distances>0]
    if not len(positive):
        raise ValueError('All training waveforms identical.')
    return transform, float(np.sqrt(np.median(positive))), mean, std


def mmd2(x,y,sigma):
    def kernel(a,b):
        return np.exp(-euclidean_distances(a,b,squared=True)/(2*sigma*sigma))
    xx,yy,xy = kernel(x,x),kernel(y,y),kernel(x,y)
    np.fill_diagonal(xx,0)
    np.fill_diagonal(yy,0)
    return float(xx.sum()/(len(x)*(len(x)-1)) + yy.sum()/(len(y)*(len(y)-1)) - 2*xy.mean())


class DriveFolder:
    """Colab auth/service is passed in. Access only the explicitly selected folder."""
    def __init__(self, service, folder_id):
        self.service, self.folder_id = service, folder_id

    def entries(self):
        result, token = [], None
        while True:
            response = self.service.files().list(q=f"'{self.folder_id}' in parents and trashed=false",
                fields='nextPageToken,files(id,name,mimeType)',pageSize=1000,pageToken=token,
                supportsAllDrives=True,includeItemsFromAllDrives=True).execute()
            result.extend(response.get('files',[]))
            token = response.get('nextPageToken')
            if not token:
                return result

    def unique(self,name):
        matches = [f for f in self.entries() if f['name']==name]
        if len(matches)>1:
            raise RuntimeError('Duplicate Drive filenames; choose unique names: '+name)
        return matches[0] if matches else None

    def subfolder(self,name):
        found = self.unique(name)
        if found:
            if found['mimeType']!='application/vnd.google-apps.folder':
                raise ValueError('Expected folder: '+name)
            return DriveFolder(self.service,found['id'])
        record = self.service.files().create(body={'name':name,'mimeType':'application/vnd.google-apps.folder',
            'parents':[self.folder_id]},fields='id',supportsAllDrives=True).execute()
        return DriveFolder(self.service,record['id'])

    def download(self,record,target):
        from googleapiclient.http import MediaIoBaseDownload
        with Path(target).open('wb') as f:
            stream = MediaIoBaseDownload(f,self.service.files().get_media(
                fileId=record['id'],supportsAllDrives=True))
            done = False
            while not done:
                _,done = stream.next_chunk()

    def upload(self,path):
        from googleapiclient.http import MediaFileUpload
        path = Path(path)
        found = self.unique(path.name)
        media = MediaFileUpload(str(path),resumable=True)
        if found:
            request = self.service.files().update(fileId=found['id'],media_body=media,
                fields='id',supportsAllDrives=True)
        else:
            request = self.service.files().create(body={'name':path.name,'parents':[self.folder_id]},
                media_body=media,fields='id',supportsAllDrives=True)
        return request.execute()['id']


def safe_extract(archive,destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            target = (destination/name).resolve()
            if destination not in target.parents:
                raise ValueError('Unexpected zip path: '+name)
        z.extractall(destination)


def sync_checkpoint(out,drive,trial_number=None):
    """Trial packet first, coordinator state last; SQLite backup includes committed data."""
    out = Path(out)
    if trial_number is not None:
        folder = out/f'trials/trial_{trial_number:03d}'
        archive = out/f'trial_{trial_number:03d}.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for path in folder.rglob('*'):
                if path.is_file(): z.write(path,path.relative_to(out))
        drive.upload(archive)
    with tempfile.TemporaryDirectory() as tmp:
        snapshot = Path(tmp)/'study.sqlite3'
        with sqlite3.connect(out/'study.sqlite3') as src, sqlite3.connect(snapshot) as dst:
            src.backup(dst)
        packet = out/'coordinator_state.zip'
        with zipfile.ZipFile(packet,'w',zipfile.ZIP_DEFLATED) as z:
            z.write(snapshot,'study.sqlite3')
            for name in ['run_config.json','sampler.pkl','trial_scores.csv']:
                if (out/name).exists(): z.write(out/name,name)
        drive.upload(packet)


def restore_checkpoint(out,drive):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    # A live local study is authoritative; never replace it by an older cloud checkpoint.
    if (out/'study.sqlite3').exists():
        return
    entries = drive.entries()
    states = [v for v in entries if v['name']=='coordinator_state.zip']
    if len(states)>1: raise ValueError('Duplicate coordinator checkpoints.')
    if not states: return
    for record in entries:
        if record['name'].startswith('trial_') and record['name'].endswith('.zip'):
            target=out/record['name'];drive.download(record,target);safe_extract(target,out)
    target=out/'coordinator_state.zip'
    drive.download(states[0],target);safe_extract(target,out)


def tune(data,train_idx,valid_idx,channels,out,drive=None,max_trials=30,timeout=600,epochs=20,require_gpu=True):
    import optuna
    import tensorflow as tf
    from vae.timevae import TimeVAE
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if require_gpu and not tf.config.list_physical_devices('GPU'):
        raise RuntimeError('GPU를 찾지 못했습니다. Colab의 런타임 유형을 GPU로 변경하세요.')
    train, valid=data[train_idx],data[valid_idx]
    transform,bandwidth,mean,std=metric_setup(train)
    reference_features=transform(valid)
    scaler=MinMaxScaler().fit(train.reshape(-1,6))
    train_scaled=scaler.transform(train.reshape(-1,6)).reshape(train.shape).astype(np.float32)
    fingerprint=dict(data_sha256=hashlib.sha256(np.asarray(data,np.float32).tobytes()).hexdigest(),
        channels=list(map(str,channels)),train_indices=train_idx.tolist(),valid_indices=valid_idx.tolist(),
        seed=123,generation_seed=20261126,generated_count=90,epochs=epochs,batch_size=16,
        hidden_layer_sizes=[50,100,200],latent_range=[3,4],weight_range=[3.,15.],lr_range=[1e-4,1e-3],
        generation='standard normal z -> original TimeVAE decoder',
        score='unfiltered validation MMD2; training-only scaling and bandwidth; unbiased',
        tensorflow=tf.__version__,optuna=optuna.__version__)
    config=out/'run_config.json'
    if config.exists() and json.loads(config.read_text())!=fingerprint:
        raise ValueError('데이터 또는 설정이 달라졌습니다. 새 RUN_NAME을 사용하세요.')
    save_json(config,fingerprint)
    sampler_path=out/'sampler.pkl'
    if sampler_path.exists():
        with sampler_path.open('rb') as f: sampler=pickle.load(f)
    else: sampler=optuna.samplers.TPESampler(seed=123,n_startup_trials=10)
    study=optuna.create_study(study_name='education_timevae_v1',direction='minimize',
        storage='sqlite:///'+str(out/'study.sqlite3'),load_if_exists=True,sampler=sampler)
    for trial in study.trials:
        if trial.state==optuna.trial.TrialState.RUNNING:
            study.tell(trial.number,state=optuna.trial.TrialState.FAIL)
    def objective(trial):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(123)
        random.seed(123);np.random.seed(123)
        params=dict(latent_dim=trial.suggest_int('latent_dim',3,4),
                    reconstruction_wt=trial.suggest_float('reconstruction_wt',3.,15.),
                    learning_rate=trial.suggest_float('learning_rate',1e-4,1e-3,log=True))
        folder=out/f'trials/trial_{trial.number:03d}'
        if folder.exists():
            folder.rename(folder.with_name(folder.name+f'_interrupted_{time.time_ns()}'))
        folder.mkdir(parents=True)
        started=time.perf_counter()
        model=TimeVAE(seq_len=600,feat_dim=6,latent_dim=params['latent_dim'],
            reconstruction_wt=params['reconstruction_wt'],batch_size=16,
            hidden_layer_sizes=[50,100,200],trend_poly=0,custom_seas=None,use_residual_conn=True)
        model.compile(optimizer=tf.keras.optimizers.Adam(params['learning_rate']))
        # Keep original model/train_step; use an explicit20-epoch educational budget.
        history=model.fit(train_scaled,epochs=epochs,batch_size=16,verbose=2)
        if not all(np.isfinite(values).all() for values in history.history.values()):
            raise FloatingPointError('Nonfinite model training loss.')
        latent=np.random.default_rng(20261126).standard_normal((90,params['latent_dim'])).astype(np.float32)
        normalized=model.decoder.predict(latent,verbose=0)
        generated=scaler.inverse_transform(normalized.reshape(-1,6)).reshape(90,600,6).astype(np.float32)
        assert generated.shape==(90,600,6) and np.isfinite(generated).all()
        score=mmd2(reference_features,transform(generated),bandwidth)
        model.encoder.save_weights(folder/'encoder.weights.h5')
        model.decoder.save_weights(folder/'decoder.weights.h5')
        with (folder/'scaler.pkl').open('wb') as f:pickle.dump(scaler,f)
        np.savez_compressed(folder/'generated_90.npz',data=generated,channel_names=channels,
            sequence_ids=np.array([f'TimeVAE_{i+1:03d}' for i in range(90)]),
            source_patient_ids=np.full(90,''),trial=np.asarray(trial.number),
            lowpass_applied=np.asarray(False))
        np.savez_compressed(folder/'metric_transform.npz',mean=mean,scale=std,bandwidth=bandwidth)
        save_json(folder/'history.json',{k:list(map(float,v)) for k,v in history.history.items()})
        save_json(folder/'result.json',dict(trial=trial.number,**params,validation_mmd2=score,
            elapsed_s=time.perf_counter()-started,generation_count=90,epochs=epochs))
        trial.set_user_attr('elapsed_s',time.perf_counter()-started)
        print(f'Trial {trial.number}: validation MMD²={score:.8f}',flush=True)
        return score
    def callback(study,trial):
        tmp=sampler_path.with_suffix('.tmp')
        with tmp.open('wb') as f:pickle.dump(study.sampler,f)
        tmp.replace(sampler_path)
        study.trials_dataframe().to_csv(out/'trial_scores.csv',index=False,encoding='utf-8-sig')
        if drive:sync_checkpoint(out,drive,trial.number)
        print('Saved trial',trial.number,'| completed',len([t for t in study.trials if t.state.name=='COMPLETE']),flush=True)
    complete=len([t for t in study.trials if t.state.name=='COMPLETE'])
    if drive:
        remote_names={record['name'] for record in drive.entries()}
        for trial in study.trials:
            if trial.state.name=='COMPLETE' and f'trial_{trial.number:03d}.zip' not in remote_names:
                sync_checkpoint(out,drive,trial.number)
    if complete<max_trials:
        study.optimize(objective,n_trials=max_trials-complete,timeout=timeout,callbacks=[callback],gc_after_trial=True)
    if not any(t.state.name=='COMPLETE' for t in study.trials):
        raise RuntimeError('No completed trial.')
    best=study.best_trial
    result=json.loads((out/f'trials/trial_{best.number:03d}/result.json').read_text())
    save_json(out/'best_trial.json',result)
    print('BEST',json.dumps(result,ensure_ascii=False),flush=True)
    return study,result
