"""Dashboard Analitik Pola Tidur & Gaya Hidup - Dash. Jalankan: python app.py"""
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State
import predictor as pr
from services.data_loader import load_dashboard_data
B = Path(__file__).parent
DF, MET = load_dashboard_data()
with (B / 'data' / 'profile_names.json').open(encoding='utf-8') as file:
    NAMES = {a: {int(k): v for k, v in d.items()} for a, d in json.load(file).items()}
ALGO = {'K-Prototypes': 'kproto', 'FCM': 'fcm', 'GMM': 'gmm', 'HDBSCAN': 'hdbscan'}
CCOL = {0: '#f87171', 1: '#fbbf24', 2: '#34d399', -1: '#94a3b8'}
VAR = {'sleep_duration_hrs': 'Durasi Tidur (jam)', 'sleep_quality_score': 'Kualitas Tidur', 'stress_score': 'Tingkat Stres', 'steps_that_day': 'Langkah per Hari', 'cognitive_performance_score': 'Performa Kognitif', 'work_hours_that_day': 'Jam Kerja', 'rem_percentage': 'Tidur REM (%)', 'deep_sleep_percentage': 'Tidur Dalam (%)', 'sleep_latency_mins': 'Latensi Tidur (menit)', 'caffeine_mg_before_bed': 'Kafein (mg)', 'screen_time_before_bed_mins': 'Layar sebelum Tidur (menit)', 'heart_rate_resting_bpm': 'Detak Jantung Istirahat'}
HEAT = ['sleep_duration_hrs', 'stress_score', 'steps_that_day', 'sleep_quality_score', 'cognitive_performance_score', 'work_hours_that_day']
PAGES = {'/': 'Overview & Data Explorer', '/explorer': 'Sleep & Lifestyle Explorer', '/cluster': 'Cluster Profile Explorer', '/model': 'Model Comparison & Simulator'}

def opts(d):
    """Ubah kamus menjadi pilihan dropdown."""
    return [{'label': v, 'value': k} for k, v in d.items()]

def clab(c):
    """Beri nama label cluster atau noise."""
    return 'Noise' if c == -1 else f'Cluster {c}'
LAY = dict(margin=dict(l=40, r=10, t=10, b=40), paper_bgcolor='white', plot_bgcolor='white', font=dict(size=12), legend_title_text='')

def fig_(f, h=250):
    """Atur ukuran dan tampilan grafik secara konsisten."""
    f.update_layout(**LAY)
    f.update_layout(height=h, autosize=False)
    f.update_xaxes(gridcolor='#eef1f8')
    f.update_yaxes(gridcolor='#eef1f8')
    return f

def graph(height, **kwargs):
    """Buat grafik dengan tinggi tetap agar kartu tidak memanjang."""
    return dcc.Graph(
        responsive=True,
        config={'displayModeBar': False, 'responsive': True},
        style={'height': f'{height}px', 'width': '100%'},
        **kwargs
    )


def table(df):
    """Ubah DataFrame menjadi tabel dashboard."""
    return html.Div(html.Table([html.Thead(html.Tr([html.Th(c) for c in df.columns])), html.Tbody([html.Tr([html.Td(v) for v in r]) for r in df.itertuples(index=False)])], className='t'), className='scroll')

def head(t, s, *right):
    """Buat judul dan kontrol halaman."""
    return html.Div([html.Div([html.H1(t), html.Div(s, className='sub')]), *right], className='top')

def kpi(a, b, c):
    """Buat kartu ringkasan indikator."""
    return html.Div([html.Small(a), html.H2(b), html.Span(c)], className='kpi')

def card(t, *ch):
    """Bungkus konten dalam kartu."""
    return html.Div([html.H3(t), *ch], className='card')

def dd(id_, o, v, **k):
    """Buat dropdown pilihan."""
    return dcc.Dropdown(id=id_, options=o, value=v, clearable=False, **k)

def p_overview():
    """Susun halaman ringkasan dan filter data."""

    # Pilihan filter cluster dan gender
    cl = [{'label': 'Semua Cluster', 'value': 'all'}] + [
        {'label': f'Cluster {c} (K-Prototypes)', 'value': c}
        for c in range(3)
    ]

    ge = [{'label': 'Semua Gender', 'value': 'all'}] + [
        {'label': g, 'value': g}
        for g in sorted(DF.gender.unique())
    ]

    return html.Div([

        # Judul halaman dan filter
        head(
            'Overview & Data Explorer',
            'Ringkasan data, distribusi variabel, dan eksplorasi awal.',
            html.Div([
                html.Div(dd('f-cl', cl, 'all')),
                html.Div(dd('f-ge', ge, 'all'))
            ], className='filters')
        ),

        # Ringkasan indikator
        html.Div(id='ov-kpi', className='kpis'),

        # Grafik distribusi
        html.Div([

            card(
                'Distribusi Cluster K-Prototypes',
                graph(height=245, id='ov-donut')
            ),

            card(
                'Distribusi Variabel',
                dd('ov-var', opts(VAR), 'sleep_duration_hrs'),
                graph(height=210, id='ov-hist')
            )

        ], className='row r2 overview-charts'),

        # Tabel sampel data
        card(
            'Data Acak dari Filter Terpilih',
            html.Div(id='ov-tab')
        )

    ], className='overview-page')

def p_explorer():
    """Susun halaman eksplorasi hubungan variabel."""
    return html.Div([head('Sleep & Lifestyle Explorer', 'Jelajahi pola hubungan antar variabel tidur dan gaya hidup.', html.Div([html.Div([html.Small('Variabel X'), dd('ex-x', opts(VAR), 'sleep_duration_hrs')]), html.Div([html.Small('Variabel Y'), dd('ex-y', opts(VAR), 'stress_score')])], className='filters')), html.Div([card('Scatter Plot K-Prototypes (sampel 3.000 titik)', graph(height=205, id='ex-sc')), card('Heatmap Korelasi', graph(height=225, id='ex-hm', figure=heat()))], className='row r11'), html.Div([card('Distribusi Variabel per Cluster K-Prototypes', dd('ex-v', opts(VAR), 'sleep_quality_score'), graph(height=180, id='ex-hist')), card('Insight', html.Ul(id='ex-ins', className='insight'))], className='row r11')], className='explorer-page')

def heat():
    """Hitung dan tampilkan korelasi Pearson."""
    c = DF[HEAT].corr().round(2)
    lab = ['Durasi tidur', 'Stres', 'Langkah', 'Kualitas tidur', 'Kognitif', 'Jam kerja']
    f = go.Figure(go.Heatmap(z=c.values, x=lab, y=lab, zmin=-1, zmax=1, colorscale='RdBu_r', text=c.values, texttemplate='%{text}', textfont=dict(size=10), showscale=False))
    return fig_(f, 225).update_layout(margin=dict(l=85, r=12, t=8, b=70), xaxis=dict(tickangle=-35, tickfont=dict(size=9), automargin=True), yaxis=dict(tickfont=dict(size=10), automargin=True))

def p_cluster():
    """Susun halaman profil cluster."""
    return html.Div([head('Cluster Profile Explorer', 'Lihat karakteristik setiap cluster dan bandingkan profilnya.', html.Div([html.Div([html.Small('Pilih Algoritma'), dd('cl-al', opts({k: k for k in ALGO}), 'K-Prototypes')]), html.Div([html.Small('Pilih Cluster'), dd('cl-cl', [{'label': 'Semua Cluster', 'value': 'all'}], 'all')])], className='filters')), html.Div(id='cl-kpi', className='kpis'), html.Div([card('Profil Rata-rata Tiap Cluster (z-score, 0 = rata-rata populasi)', graph(height=250, id='cl-bar')), card('Karakteristik Cluster (nilai rata-rata asli)', html.Div(id='cl-tab'))], className='row r11'), card('Nama Profil', html.Div(id='cl-names'))], className='cluster-page')

def p_model():
    """Susun halaman evaluasi dan simulator."""
    return html.Div([head('Model Comparison & Simulator', 'Bandingkan performa model dan coba simulasi profil K-Prototypes.'), dcc.RadioItems(id='m-tab', options=[{'label': 'Perbandingan Model', 'value': 'cmp'}, {'label': 'Simulator Profil', 'value': 'sim'}], value='cmp', className='seg', inline=True), html.Div(id='m-body')], className='model-page')

def v_cmp():
    """Tampilkan metrik dan radar relatif model sebanding."""
    t = MET[['algoritma', 'silhouette', 'davies_bouldin', 'calinski_harabasz', 'stabilitas_ari_rata2', 'noise_persen_data']].copy()
    t.columns = ['Model', 'Silhouette ↑', 'Davies-Bouldin ↓', 'Calinski-Harabasz ↑', 'Stabilitas ARI ↑', 'Noise (%)']
    c = MET[MET.dapat_dibandingkan]
    ax = ['Silhouette', 'Davies-Bouldin<br>(dibalik)', 'Calinski-Harabasz', 'Stabilitas']

    def n(s, inv=False):
        """Normalisasi metrik ke skala relatif 0–1."""
        z = (s - s.min()) / (s.max() - s.min() + 1e-09)
        return 1 - z if inv else z
    M = pd.DataFrame({ax[0]: n(c.silhouette), ax[1]: n(c.davies_bouldin, True), ax[2]: n(c.calinski_harabasz), ax[3]: n(c.stabilitas_ari_rata2)})
    f = go.Figure([go.Scatterpolar(r=list(M.loc[i]) + [M.loc[i].iloc[0]], theta=ax + [ax[0]], name=c.loc[i, 'algoritma'], fill='toself', opacity=0.45, line=dict(color=['#636efa', '#ef553b', '#00cc96'][j])) for j, i in enumerate(M.index)])
    # Sisakan ruang untuk label sumbu dan legenda radar.
    f.update_layout(
        height=245, autosize=False,
        margin=dict(l=12, r=12, t=24, b=24),
        font=dict(size=10), showlegend=False,
        polar=dict(domain=dict(x=[0.20, 0.80], y=[0.12, 0.88]),
                   radialaxis=dict(range=[0, 1], showticklabels=False),
                   angularaxis=dict(tickfont=dict(size=10)))
    )
    return html.Div([html.Div([card('Perbandingan Performa Model', table(t.fillna('-')), html.P('HDBSCAN tidak dibandingkan langsung: metriknya dihitung tanpa titik noise (38,6% data). Silhouette K-Prototypes di ruang 7 fitur yang sama dengan GMM & FCM.', className='note')), card('Perbandingan Metode (3 model sebanding, skala relatif 0-1)', html.Div([html.Div(graph(height=245, figure=f), className='radar-plot'), html.Div([html.Div([html.Span(style={'backgroundColor': color}, className='radar-swatch'), name], className='radar-key') for name, color in zip(c.algoritma, ['#636efa', '#ef553b', '#00cc96'])], className='radar-legend')], className='radar-layout'))], className='row r11'), card('Metrik Khas & Catatan', table(MET[['algoritma', 'metrik_khas', 'catatan']].rename(columns={'algoritma': 'Algoritma', 'metrik_khas': 'Metrik Khas', 'catatan': 'Catatan'})))], className='comparison-page')

def centroid_table():
    """Tampilkan centroid tetap sebagai referensi simulator."""
    ce = pr.cluster_centroids().reset_index()
    ce['cluster'] = ce.cluster.map(clab)
    ce = ce.rename(columns={**VAR, **{k: m['label'] for k, m in pr.FEATURE_META.items()}})
    return table(ce.drop(columns=['profil', 'cluster']).set_axis(ce.cluster, axis=0).T.reset_index().rename(columns={'index': 'Variabel'}))

def empty_sim_graph():
    """Tampilkan pesan sebelum simulasi, tanpa sumbu kosong."""
    f = fig_(go.Figure(), 150)
    f.update_layout(xaxis_visible=False, yaxis_visible=False,
                    annotations=[dict(text='Hasil muncul setelah analisis', x=.5, y=.5,
                                      xref='paper', yref='paper', showarrow=False)])
    return f

def v_sim():
    """Buat formulir input simulator K-Prototypes."""
    ins = []
    for k, m in pr.FEATURE_META.items():
        if 'options' in m:
            w = dcc.RadioItems(id=f's-{k}', options=[{'label': f' {v}  ', 'value': c} for c, v in m['options'].items()], value=m['default'], inline=True)
        else:
            w = dcc.Input(id=f's-{k}', type='number', value=m['default'], min=m['min'], max=m['max'], step=m['step'])
        ins.append(html.Div([html.Label(f"{m['label']} ({m['unit']})"), w], className='field'))
    return html.Div([
        html.Div([
            card('Input Karakteristik',
                 html.Div(ins, className='sim-fields'),
                 html.Button('Analisis Profil', id='s-go', className='btn')),
        ], className='sim-inputs'),
        html.Div([
            card('Hasil Analisis Profil',
                 html.Div(html.P('Isi karakteristik di kiri, lalu tekan Analisis Profil.',
                                 className='note'), id='s-res')),
            card('Indeks Kedekatan ke Tiap Cluster',
                 graph(height=150, id='s-bar', figure=empty_sim_graph()),
                 html.P('Indeks kedekatan bukan probabilitas: ini ukuran relatif jarak ke centroid K-Prototypes (jumlah = 1).', className='note'))
        ], className='sim-results'),
        html.Div(card('Karakteristik Cluster (centroid)', centroid_table()), className='sim-reference')
    ], className='row r11 simulator-page')

app = Dash(__name__, assets_folder=str(B / 'assets'), suppress_callback_exceptions=True, title='Sleep & Lifestyle Clustering')
app.layout = html.Div([dcc.Location(id='url'), html.Div([html.Div([html.Div([html.Img(src='/assets/logo.png'), html.B(['Sleep & Lifestyle', html.Br(), 'Clustering'])], className='brand'), html.Div(id='nav', className='nav'), html.Div(['Proyek Sains Data', html.Br(), '2023 E · Kelompok 10'], className='src')], className='side'), html.Div(id='page', className='main')], className='app')])

@app.callback(Output('page', 'children'), Output('nav', 'children'), Input('url', 'pathname'))
def route(p):
    """Pilih halaman berdasarkan alamat URL."""
    p = p if p in PAGES else '/'
    pg = {'/': p_overview, '/explorer': p_explorer, '/cluster': p_cluster, '/model': p_model}[p]()
    return (pg, [dcc.Link(t, href=h, className='on' if h == p else '') for h, t in PAGES.items()])

def filt(cl, ge):
    """Filter data berdasarkan cluster dan gender."""
    d = DF
    if cl != 'all':
        d = d[d.cluster_kproto == cl]
    return d if ge == 'all' else d[d.gender == ge]

@app.callback(Output('ov-kpi', 'children'), Output('ov-donut', 'figure'), Output('ov-hist', 'figure'), Output('ov-tab', 'children'), Input('f-cl', 'value'), Input('f-ge', 'value'), Input('ov-var', 'value'))
def overview(cl, ge, v):
    """Perbarui ringkasan, grafik, dan tabel sesuai filter."""
    d = filt(cl, ge)
    if d.empty:
        return ([], fig_(go.Figure(), 245), fig_(go.Figure(), 210), html.P('Tidak ada data untuk filter ini.', className='note'))
    k = [kpi('Total Data', f'{len(d):,}'.replace(',', '.'), 'responden'), kpi('Rata-rata Durasi Tidur', f'{d.sleep_duration_hrs.mean():.1f} jam'.replace('.', ','), 'per hari'), kpi('Rata-rata Tingkat Stres', f'{d.stress_score.mean():.1f}'.replace('.', ','), '(skala 1-10)'), kpi('Rata-rata Langkah', f'{d.steps_that_day.mean():,.0f}'.replace(',', '.'), 'langkah per hari')]
    s = d.cluster_kproto.value_counts().sort_index()
    dn = go.Figure(go.Pie(labels=[clab(c) for c in s.index], values=s.values, hole=0.62, marker=dict(colors=[CCOL[c] for c in s.index]), sort=False))
    # Pengaturan diagram donat
    dn.update_layout(
        height=245,
        autosize=False,
        margin=dict(l=8, r=8, t=5, b=5),
        annotations=[
            dict(
                text=f'{len(d):,}<br>responden'.replace(',', '.'),
                showarrow=False
            )
        ]
    )
    # Pengaturan histogram
    h = fig_(
        px.histogram(
            d,
            x=v,
            nbins=30,
            color_discrete_sequence=['#6b8bf5']
        ),
        210
    ).update_layout(
        xaxis_title=VAR[v],
        yaxis_title='Jumlah'
    )
    t = d.sample(min(5, len(d)), random_state=42)[['person_id', 'sleep_duration_hrs', 'stress_score', 'steps_that_day', 'sleep_quality_score', 'cluster_kproto']]
    t.columns = ['ID', 'Durasi Tidur (jam)', 'Tingkat Stres', 'Langkah', 'Kualitas Tidur', 'Cluster']
    t['Cluster'] = t['Cluster'].map(clab)
    return (k, dn, h, table(t))

@app.callback(Output('ex-sc', 'figure'), Output('ex-hist', 'figure'), Output('ex-ins', 'children'), Input('ex-x', 'value'), Input('ex-y', 'value'), Input('ex-v', 'value'))
def explorer(x, y, v):
    """Perbarui grafik dan ringkasan hubungan variabel."""
    s = DF.sample(min(3000, len(DF)), random_state=1).assign(Cluster=lambda t: t.cluster_kproto.map(clab))
    cm = {clab(c): CCOL[c] for c in CCOL}
    sc = fig_(px.scatter(s, x=x, y=y, color='Cluster', color_discrete_map=cm, opacity=0.55, labels=VAR, category_orders={'Cluster': ['Cluster 0', 'Cluster 1', 'Cluster 2']}), 205)
    h = fig_(px.histogram(DF.assign(Cluster=DF.cluster_kproto.map(clab)), x=v, color='Cluster', color_discrete_map=cm, histnorm='probability density', barmode='overlay', opacity=0.55, nbins=40, labels=VAR), 180)
    r = DF[x].corr(DF[y])
    m = DF.groupby('cluster_kproto')[list(dict.fromkeys([x, y]))].mean()
    ins = [html.Li(f'Korelasi {VAR[x]} dan {VAR[y]} = {r:.2f}' + (' (hampir tidak ada hubungan linear).' if abs(r) < 0.1 else ' (negatif).' if r < 0 else ' (positif).')), html.Li(f'{clab(m[x].idxmax())} punya rata-rata {VAR[x]} tertinggi ({m[x].max():.1f}); {clab(m[x].idxmin())} terendah ({m[x].min():.1f}).'), html.Li(f'{clab(m[y].idxmax())} punya rata-rata {VAR[y]} tertinggi ({m[y].max():.1f}); {clab(m[y].idxmin())} terendah ({m[y].min():.1f}).')]
    if x == y:
        ins = [html.Li('Variabel X dan Y sama; korelasi dengan diri sendiri tidak memberi informasi hubungan antarvariabel.'), ins[1]]
    return (sc, h, ins)

@app.callback(Output('cl-cl', 'options'), Output('cl-cl', 'value'), Input('cl-al', 'value'))
def cl_opts(a):
    """Sesuaikan pilihan cluster dengan algoritma."""
    cs = sorted(DF[f'cluster_{ALGO[a]}'].unique())
    return ([{'label': 'Semua Cluster', 'value': 'all'}] + [{'label': clab(c), 'value': int(c)} for c in cs], 'all')

@app.callback(Output('cl-kpi', 'children'), Output('cl-bar', 'figure'), Output('cl-tab', 'children'), Output('cl-names', 'children'), Input('cl-al', 'value'), Input('cl-cl', 'value'))
def cluster(a, sel):
    """Tampilkan ukuran dan profil tujuh fitur inti."""
    k = ALGO[a]
    col = f'cluster_{k}'
    F = ['sleep_duration_hrs', 'sleep_quality_score', 'rem_percentage', 'deep_sleep_percentage', 'stress_score', 'cognitive_performance_score', 'work_hours_that_day']
    cs = sorted(DF[col].unique()) if sel == 'all' else [sel]
    if sel != 'all' and sel not in DF[col].unique():
        cs = sorted(DF[col].unique())
    z = (DF[F] - DF[F].mean()) / DF[F].std()
    g = z.groupby(DF[col]).mean().loc[cs]
    raw = DF.groupby(col)[F].mean().loc[cs]
    kp = [kpi(clab(c), f'{(DF[col] == c).mean() * 100:.1f}%'.replace('.', ','), f'({(DF[col] == c).sum():,} orang)'.replace(',', '.')) for c in cs]
    f = go.Figure([go.Bar(name=VAR[v], x=[clab(c) for c in cs], y=g[v]) for v in F])
    fig_(f, 250).update_layout(barmode='group', yaxis_title='z-score')
    t = raw.T.round(2)
    t.columns = [clab(c) for c in cs]
    t.insert(0, 'Variabel', [VAR[v] for v in t.index])
    nm = table(pd.DataFrame({'Cluster': [clab(c) for c in cs], 'Profil': [NAMES[k].get(int(c), '-') for c in cs]}))
    return (kp, f, table(t), nm)

@app.callback(Output('m-body', 'children'), Input('m-tab', 'value'))
def mtab(v):
    """Pilih tampilan evaluasi atau simulator."""
    return v_cmp() if v == 'cmp' else v_sim()

@app.callback(Output('s-res', 'children'), Output('s-bar', 'figure'), Input('s-go', 'n_clicks'), [State(f's-{k}', 'value') for k in pr.FEATURE_META], prevent_initial_call=True)
def simulate(n, *vals):
    """Validasi input dan tampilkan hasil simulasi."""
    if not n:
        return (html.P('Isi karakteristik lalu tekan Analisis Profil.'), empty_sim_graph())
    try:
        r = pr.predict_profile(**dict(zip(pr.FEATURE_META, vals)))
    except ValueError as e:
        return (html.Div(f'Input belum valid: {e}', className='warn'), empty_sim_graph())
    c = r['cluster']
    out = [html.Div(f'CLUSTER {c}', className='result', style={'background': CCOL[c] + '55'}), html.P(r['profil'], className='note', style={'textAlign': 'center'})]
    if r['ambiguity'] > 0.75:
        out.append(html.Div('Profil ini berada di perbatasan dua cluster, jadi hasilnya kurang tegas.', className='warn'))
    out += [html.Div(w, className='warn') for w in r['peringatan']]
    f = fig_(go.Figure(go.Bar(x=[r['kedekatan'][i] for i in range(3)][::-1], y=[f'Cluster {i}' for i in range(3)][::-1], orientation='h', marker_color=[CCOL[i] for i in range(3)][::-1], text=[f"{r['kedekatan'][i]:.2f}" for i in range(3)][::-1])), 150)
    f.update_layout(xaxis=dict(range=[0, 1], tickformat='.1f'), margin=dict(l=65, r=18, t=8, b=25))
    f.update_traces(textposition='inside')
    return (out, f)
if __name__ == '__main__':
    app.run(debug=False, port=8050)
