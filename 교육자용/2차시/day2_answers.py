"""Instructor answers extracted from the user-verified Day2 revision."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import inspect
import time

def plot_timevae_selection(scores, summary):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    table = pd.DataFrame(scores).copy().sort_values('trial')
    assert not table.empty, '완료된 trial 결과가 없습니다.'

    selected_trial = int(summary['selected_trial'])
    selected_mmd = float(summary['validation_mmd2'])
    selected = table.loc[table['trial'] == selected_trial]

    assert len(selected) == 1, '선정 trial을 표에서 찾을 수 없습니다.'
    np.testing.assert_allclose(
        float(selected.iloc[0]['validation_mmd2']),
        selected_mmd,
        rtol=1e-6,
        atol=1e-8,
    )

    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.plot(
        table['trial'],
        table['validation_mmd2'],
        marker='o',
        markersize=4,
        linewidth=1.2,
        color='steelblue',
        label='Validation MMD²',
    )

    ax.scatter(
        selected_trial,
        selected_mmd,
        marker='*',
        s=260,
        color='crimson',
        zorder=5,
        label=f'Selected trial {selected_trial}',
    )

    ax.annotate(
        f'Trial {selected_trial}\nMMD² = {selected_mmd:.6f}',
        xy=(selected_trial, selected_mmd),
        xytext=(12, 18),
        textcoords='offset points',
        fontsize=10,
    )

    ax.set(
        title=f'TimeVAE tuning results ({len(table)} completed trials)',
        xlabel='Trial',
        ylabel='Validation MMD²',
    )
    ax.grid(alpha=0.25)
    ax.legend()
    ax.margins(x=0.08, y=0.2)
    fig.tight_layout()

    params = summary['params']
    print('실제 완료 trial 수:', len(table))
    print('선정 trial:', selected_trial)
    print('잠재차원:', params['latent_dim'])
    print('복원 가중치:', params['reconstruction_wt'])
    print('학습률:', params['learning_rate'])
    print(f'검증 MMD²: {selected_mmd:.8f}')
    print('선정 이유: 완료된 trial 중 검증 MMD²가 가장 낮은 설정입니다.')

    return fig

def lowpass_gait(data, cutoff=10., order=4):
    import numpy as np
    from scipy.signal import butter, sosfiltfilt

    # 입력 확인: 원본 배열은 수정하지 않습니다.
    values = np.asarray(data)
    assert values.shape == (120, 600, 6), \
        f'입력 크기가 다릅니다: {values.shape}'
    assert np.isfinite(values).all(), 'NaN 또는 Inf가 있습니다.'
    assert isinstance(order, (int, np.integer)) and order >= 1, \
        'order는 양의 정수여야 합니다.'

    points_per_cycle = 200
    cycles_per_sequence = 3
    phase_sample_rate = points_per_cycle - 1  # 199 samples/gait-cycle

    assert np.isfinite(cutoff) and 0 < cutoff < phase_sample_rate / 2, \
        'cutoff는 0보다 크고 99.5보다 작아야 합니다.'

    # 차단 주파수 단위: cycles/gait-cycle (Hz가 아님)
    sos = butter(
        order,
        cutoff,
        btype='lowpass',
        fs=phase_sample_rate,
        output='sos',
    )

    # SciPy sosfiltfilt의 기본 패딩 길이 계산식
    padlen = 3 * (
        2 * len(sos) + 1
        - min(
            int((sos[:, 2] == 0).sum()),
            int((sos[:, 5] == 0).sum()),
        )
    )
    assert padlen < points_per_cycle

    # (시퀀스, 주기, 시점, 채널)로 분리
    cycles = values.astype(np.float64, copy=True).reshape(
        120, cycles_per_sequence, points_per_cycle, 6
    )

    # 각 주기의 시간축만 독립적으로 필터링
    filtered_cycles = sosfiltfilt(
        sos,
        cycles,
        axis=2,
        padlen=padlen,
    )
    filtered = filtered_cycles.reshape(120, 600, 6).astype(np.float32)
    assert np.isfinite(filtered).all()

    info = {
        'order': int(order),
        'cutoff_cycles_per_gait_cycle': float(cutoff),
        'phase_sample_rate': float(phase_sample_rate),
        'physical_cutoff_hz': None,
        'per_cycle': True,
        'zero_phase': True,
        'points_per_cycle': points_per_cycle,
        'cycles_per_sequence': cycles_per_sequence,
        'padlen': int(padlen),
        'sos': sos.tolist(),
        'applications': 1,
    }

    return filtered, info

def plot_filter_comparison(raw, filtered, sequence_index=30, cycle_index=0):
    import numpy as np
    import matplotlib.pyplot as plt

    assert raw.shape == filtered.shape == (120, 600, 6)
    assert 0 <= sequence_index < 120
    assert 0 <= cycle_index < 3

    start = cycle_index * 200
    phase = np.linspace(0, 100, 200)

    titles = [
        'Paretic Hip', 'Paretic Knee', 'Paretic Ankle',
        'Non-paretic Hip', 'Non-paretic Knee', 'Non-paretic Ankle',
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))

    for channel, ax in enumerate(axes.flat):
        ax.plot(
            phase,
            raw[sequence_index, start:start + 200, channel],
            color='gray',
            linewidth=1.2,
            label='Before LPF',
        )
        ax.plot(
            phase,
            filtered[sequence_index, start:start + 200, channel],
            color='steelblue',
            linestyle='--',
            linewidth=1.6,
            label='After LPF',
        )
        ax.set(
            title=titles[channel],
            xlabel='Gait cycle (%)',
            ylabel='Angle (deg)',
            xlim=(0, 100),
        )
        ax.legend()
        ax.grid(alpha=0.25)

    fig.tight_layout()
    return fig

def compare_mmd(raw, filtered, train_idx, valid_idx):
    import numpy as np
    import pandas as pd

    assert raw.shape == filtered.shape == (120, 600, 6)
    assert np.isfinite(raw).all() and np.isfinite(filtered).all()

    # 미필터 학습 24명으로 평가 기준을 한 번만 설정합니다.
    evaluate_mmd2, _ = support.make_mmd_evaluator(raw[train_idx])

    # 적용 전: 미필터 검증 6개와 생성 90개
    before = evaluate_mmd2(
        raw[valid_idx],
        raw[30:],
    )

    # 적용 후: 같은 평가 기준으로 필터된 자료를 비교합니다.
    after = evaluate_mmd2(
        filtered[valid_idx],
        filtered[30:],
    )

    return pd.DataFrame({
        'condition': ['Before LPF', 'After LPF'],
        'mmd2': [float(before), float(after)],
    })

def make_embeddings(filtered, train_idx):
    import inspect
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from umap import UMAP

    values = np.asarray(filtered, dtype=np.float64)
    train_idx = np.asarray(train_idx, dtype=int)

    assert values.shape == (120, 600, 6)
    assert np.isfinite(values).all()
    assert train_idx.shape == (24,)

    # 필터된 학습 24명에서만 채널별 표준화 기준 계산
    train_data = values[train_idx]
    mean = train_data.mean(axis=(0, 1))
    scale = train_data.std(axis=(0, 1))
    scale = np.where(scale < 1e-8, 1.0, scale)

    # 시퀀스 하나를 특징 벡터 하나로 변환: 120 × 3600
    features = ((values - mean) / scale).reshape(120, 3600)

    # 탐색적 시각화를 위해 전체 120개에 공통 PCA 적용
    pca = PCA(
        n_components=30,
        svd_solver='full',
        random_state=42,
    )
    reduced = pca.fit_transform(features)

    # UMAP 설정
    umap_settings = {
        'n_components': 2,
        'n_neighbors': 15,
        'min_dist': 0.1,
        'metric': 'euclidean',
        'random_state': 42,
        'n_jobs': 1,
    }

    if 'compatibility_layout' in inspect.signature(UMAP).parameters:
        umap_settings['compatibility_layout'] = True

    # t-SNE 설정: 설치된 버전에 맞는 반복 수 인수 사용
    tsne_settings = {
        'n_components': 2,
        'perplexity': 20.0,
        'init': 'pca',
        'learning_rate': 'auto',
        'random_state': 42,
        'n_jobs': 1,
    }

    iteration_key = (
        'max_iter'
        if 'max_iter' in inspect.signature(TSNE).parameters
        else 'n_iter'
    )
    tsne_settings[iteration_key] = 1000

    # 두 방법에 동일한 PCA 특징 입력
    coords = {
        'umap': UMAP(**umap_settings).fit_transform(reduced),
        'tsne': TSNE(**tsne_settings).fit_transform(reduced),
    }

    config = {
        'seed': 42,
        'scaling': 'channel-global mean/std from filtered training24 only',
        'mean': mean.tolist(),
        'scale': scale.tolist(),
        'pca_components': 30,
        'pca_fit': 'all120, exploratory visualization only',
        'pca_explained_variance_ratio':
            pca.explained_variance_ratio_.tolist(),
        'umap': umap_settings,
        'tsne': tsne_settings,
    }

    return coords, config

def plot_embeddings(coords, is_generated):
    import numpy as np
    import matplotlib.pyplot as plt

    is_generated = np.asarray(is_generated, dtype=bool)
    assert is_generated.shape == (120,)
    assert is_generated.sum() == 90

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, method, title in zip(
        axes,
        ['umap', 'tsne'],
        ['UMAP', 't-SNE'],
    ):
        xy = np.asarray(coords[method])
        assert xy.shape == (120, 2)
        assert np.isfinite(xy).all()

        # 원본: 학습·검증을 구분하지 않고 함께 표시
        ax.scatter(
            xy[~is_generated, 0],
            xy[~is_generated, 1],
            marker='x',
            color='dimgray',
            s=50,
            linewidths=1.5,
            zorder=3,
            label='Original (n=30)',
        )

        # 선정 TimeVAE trial의 생성본
        ax.scatter(
            xy[is_generated, 0],
            xy[is_generated, 1],
            color='steelblue',
            s=25,
            alpha=0.65,
            zorder=2,
            label='TimeVAE (n=90)',
        )

        ax.set(
            title=title,
            xlabel=f'{title} 1',
            ylabel=f'{title} 2',
        )
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)

    fig.tight_layout()
    return fig

def prepare_dtc_input(filtered):
    import numpy as np

    values = np.array(filtered, dtype=np.float64, copy=True)
    assert values.shape == (120, 600, 6)
    assert np.isfinite(values).all()

    mean = values.mean(axis=1, keepdims=True)
    std = values.std(axis=1, keepdims=True)
    scale = np.where(std < 1e-8, 1.0, std)

    normalized = (values - mean) / scale
    x_nct = np.ascontiguousarray(
        normalized.transpose(0, 2, 1),
        dtype=np.float32
    )

    return x_nct, mean, scale

def run_dtc_comparison(x_nct, settings, out, drive):
    import time

    results = []

    for k in [4, 5, 6]:
        print(f'\n===== DTC k={k} 실행·재개 =====')
        started = time.perf_counter()

        try:
            result = support.fit_dtc_case(
                x_nct,
                k,
                settings,
                out,
                drive=drive,
            )
        except Exception as error:
            elapsed = time.perf_counter() - started
            print(
                f'k={k} 실행 중 오류 '
                f'({elapsed:.1f}초): {type(error).__name__}: {error}'
            )
            raise

        results.append(result)

        elapsed = time.perf_counter() - started
        print(f'k={k} 완료 | 이번 호출 소요 시간: {elapsed:.1f}초')

    return results

def plot_dtc_metrics(results):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    table = pd.DataFrame(results).copy().sort_values('k')
    assert table['k'].tolist() == [4, 5, 6]

    columns = ['silhouette', 'normalized_entropy', 'bss']
    titles = ['Silhouette', 'Normalized entropy', 'BSS']

    for column in columns:
        table[column] = pd.to_numeric(table[column], errors='coerce')

    # 유효한 결과 중에서만 잠정 BSS 후보 선택
    eligible = table.loc[
        table['feasible'].eq(True)
        & np.isfinite(table['bss'])
    ]
    best = (
        eligible.loc[eligible['bss'].idxmax()]
        if not eligible.empty else None
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    for ax, column, title in zip(axes, columns, titles):
        values = table[column].to_numpy(dtype=float)

        # 선정 제외 결과도 삭제하지 않고 모두 표시
        ax.plot(
            table['k'], values,
            'o-', color='steelblue', linewidth=1.4,
        )

        for _, row in table.iterrows():
            k = int(row['k'])
            value = float(row[column])

            if np.isfinite(value):
                ax.annotate(
                    f'{value:.4f}',
                    xy=(k, value),
                    xytext=(0, 10),
                    textcoords='offset points',
                    ha='center',
                    fontsize=9,
                )
            else:
                ax.text(
                    k, 0.08, 'N/A',
                    transform=ax.get_xaxis_transform(),
                    ha='center', color='crimson',
                )

        # 빈 군집·1개짜리 군집 등의 선정 제외 결과
        excluded = table.loc[
            ~table['feasible'].eq(True)
            & np.isfinite(table[column])
        ]
        if not excluded.empty:
            ax.scatter(
                excluded['k'], excluded[column],
                marker='x', color='crimson',
                s=100, linewidths=2, zorder=4,
                label='Excluded from selection',
            )

        # BSS 그래프에만 잠정 후보 별표 표시
        if column == 'bss' and best is not None:
            ax.scatter(
                int(best['k']), float(best['bss']),
                marker='*', color='crimson',
                s=240, zorder=5,
                label=f"Provisional choice: k={int(best['k'])}",
            )

        ax.set(
            title=f'{title} ↑',
            xlabel='Number of clusters (k)',
            xticks=[4, 5, 6],
        )
        ax.grid(alpha=0.25)
        ax.margins(x=0.2, y=0.3)

        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8)

    if best is None:
        fig.suptitle('DTC comparison: no eligible candidate')
        print('유효한 후보가 없어 잠정 군집 수를 선정하지 않습니다.')
    else:
        fig.suptitle('DTC comparison: k = 4, 5, 6')
        print(
            f"잠정 BSS 후보: k={int(best['k'])}, "
            f"BSS={float(best['bss']):.6f}"
        )
        print('최종 군집 수 선택은 3차시에서 진행합니다.')

    fig.tight_layout()
    return fig
