import React, { useMemo, useState } from 'react';

const EFFECTS = [
  { key: 'baseline', label: 'Baseline', color: '#94a3b8' },
  { key: 'diversity', label: 'Diversity only', color: '#38bdf8' },
  { key: 'runtime', label: 'Runtime only', color: '#fbbf24' },
  { key: 'both', label: 'Both', color: '#34d399' },
];
const METRICS = [
  { key: 'precision', label: 'Precision', desc: 'Fraction of the top-K recommendations that match the held-out target. Higher is better.' },
  { key: 'ndcg', label: 'NDCG', desc: 'Ranking relevance: rewards placing held-out relevant movies higher. Higher is better.' },
  { key: 'recall', label: 'Recall', desc: 'Share of held-out relevant movies retrieved in the top 10. Higher is better.' },
  { key: 'genre_ild', label: 'Genre ILD', desc: 'Average dissimilarity between recommended movies by genre. Higher means more variety.' },
  { key: 'tag_ild', label: 'Tag ILD', desc: 'Average dissimilarity by knowledge-graph tags. Higher means more variety.' },
  { key: 'decade_ild', label: 'Decade ILD', desc: 'Average dissimilarity by release decade. Higher means more variety.' },
  { key: 'runtime_compatibility', label: 'Runtime compatibility', desc: 'Average Gaussian compatibility with users’ learned movie-length preferences. Higher means closer runtime matching.' },
  { key: 'total_ms', label: 'Total time (ms)', desc: 'Offline retrieval plus reranking time per user. Lower is faster; excludes TMDB and browser rendering.' },
];
const finite = (x) => x !== null && x !== undefined && x !== '' && Number.isFinite(Number(x));
const fmt = (x, digits = 4) => finite(x) ? Number(x).toFixed(digits) : 'N/A';
const pct = (base, next) => finite(base) && finite(next) && Number(base) !== 0
  ? ((Number(next) - Number(base)) / Math.abs(Number(base))) * 100 : null;
const change = (v) => v === null ? 'N/A' : `${v > 0 ? '+' : ''}${v.toFixed(2)}%`;

function GroupedBarChart({ rows, metric }) {
  const values = rows.filter(Boolean).map(r => r[metric.key]).filter(finite).map(Number);
  if (!values.length) return <p className="text-neutral-400 py-10">No data available for this metric.</p>;
  const max = Math.max(...values, 0.000001);
  return (
    <div role="img" aria-label={`${metric.label} comparison for four preference effects`} className="space-y-4">
      {EFFECTS.map(effect => {
        const row = rows.find(r => r.effect === effect.key);
        const val = row && row[metric.key];
        const width = finite(val) ? Math.max(0, (Number(val) / max) * 100) : 0;
        return <div key={effect.key}>
          <div className="flex justify-between gap-3 text-sm mb-1">
            <span className="text-neutral-200">{effect.label}</span>
            <span className="font-mono text-neutral-100">{fmt(val, metric.key === 'total_ms' ? 2 : 5)}</span>
          </div>
          <div className="h-5 bg-neutral-700/70 rounded-md overflow-hidden">
            <div className="h-full rounded-md transition-all duration-300" style={{ width: `${width}%`, backgroundColor: effect.color }} />
          </div>
        </div>;
      })}
      <p className="text-xs text-neutral-400">Bars are scaled to the largest value in the selected model; numeric labels show the actual measurements.</p>
    </div>
  );
}

function DeltaCard({ label, baseline, current, note, reverse = false }) {
  const delta = pct(baseline, current);
  const improved = delta !== null && (reverse ? delta < 0 : delta > 0);
  return <div className="bg-neutral-900 rounded-xl p-4 border border-neutral-700">
    <p className="text-sm text-neutral-400">{label}</p>
    <p className={`text-2xl font-bold mt-2 ${delta === null ? 'text-neutral-300' : improved ? 'text-emerald-400' : delta === 0 ? 'text-neutral-200' : 'text-amber-300'}`}>{change(delta)}</p>
    <p className="text-xs text-neutral-400 mt-1">{note}</p>
  </div>;
}

export default function EvaluationDashboard({ evaluation, loading, error, onRefresh }) {
  const results = Array.isArray(evaluation?.results) ? evaluation.results : [];
  const significance = Array.isArray(evaluation?.significance?.results) ? evaluation.significance.results : [];
  const models = useMemo(() => [...new Set(results.map(r => r.model))], [results]);
  const [requestedModel, setRequestedModel] = useState('ItemKNN + GraphRAG');
  const [metricKey, setMetricKey] = useState('runtime_compatibility');
  const [requestedK, setRequestedK] = useState(10);
  const model = models.includes(requestedModel) ? requestedModel : (models[0] || '');
  const availableKs = useMemo(
    () => [...new Set(results.filter(r => r.model === model).map(r => Number(r.k ?? 10)))].sort((a, b) => a - b),
    [results, model]
  );
  const k = availableKs.includes(requestedK)
    ? requestedK
    : (availableKs.includes(10) ? 10 : availableKs[0] ?? 10);
  const rows = EFFECTS.map(e => results.find(
    r => r.model === model && Number(r.k ?? 10) === k && r.effect === e.key
  )).filter(Boolean);
  const base = rows.find(r => r.effect === 'baseline');
  const both = rows.find(r => r.effect === 'both');
  const diversity = rows.find(r => r.effect === 'diversity');
  const runtime = rows.find(r => r.effect === 'runtime');
  const selectedMetric = METRICS.find(m => m.key === metricKey) || METRICS[0];
  const metric = { ...selectedMetric, label: ['precision', 'ndcg', 'recall'].includes(metricKey) ? `${selectedMetric.label}@${k}` : selectedMetric.label,
    desc: selectedMetric.desc.replace(/top 10/g, `top ${k}`) };
  const count = base?.users ?? rows[0]?.users;
  const runtimeGain = pct(base?.runtime_compatibility, both?.runtime_compatibility);
  const genreGain = pct(base?.genre_ild, both?.genre_ild);
  const ndcgGain = pct(base?.ndcg, both?.ndcg);
  const sigRows = significance.filter(r => r.model === model && Number(r.k) === k);
  const sigFor = (effect, metricName) => sigRows.find(r => r.effect === effect && r.metric === metricName);
  const sigMetrics = METRICS.filter(m => !['total_ms'].includes(m.key));
  const pFormat = x => finite(x) ? Number(x).toFixed(4) : 'N/A';

  return <section className="bg-neutral-800 rounded-xl p-5 md:p-7 mt-8 mb-8" aria-label="Offline ablation evaluation">
    <div className="flex flex-wrap justify-between items-start gap-4 mb-6">
      <div>
        <p className="text-emerald-400 text-xs font-semibold uppercase tracking-wider mb-2">Offline temporal evaluation</p>
        <h2 className="text-2xl font-bold">Personalization: Measured Results</h2>
        <p className="text-sm text-neutral-400 mt-2">Same held-out users and candidate pool across four reranking effects. These are aggregate results, not scores for the selected demo user.</p>
      </div>
      <button type="button" onClick={onRefresh} disabled={loading} className="bg-neutral-700 hover:bg-neutral-600 disabled:opacity-50 px-4 py-2 rounded-lg text-sm">{loading ? 'Loading…' : 'Refresh results'}</button>
    </div>
    {error && <p className="text-red-300 mb-4">{error}</p>}
    {!evaluation?.available && <p className="text-neutral-300">{evaluation?.message || (loading ? 'Loading evaluation…' : 'No saved evaluation results yet. Run the temporal evaluator first.')}</p>}
    {evaluation?.available && <>
      <div className="flex flex-wrap gap-4 items-end mb-6">
        <label className="flex-1 min-w-[240px] text-sm text-neutral-300">Recommendation Model
          <select className="block w-full mt-2 bg-neutral-900 border border-neutral-600 rounded-lg p-3 text-white" value={model} onChange={e => setRequestedModel(e.target.value)}>
            {models.map(name => <option key={name} value={name}>{name}</option>)}
          </select>
        </label>
        <label className="text-sm text-neutral-300">Recommendation Cutoff
          <select aria-label="Recommendation cutoff K" className="block w-full mt-2 bg-neutral-900 border border-neutral-600 rounded-lg p-3 text-white" value={k} onChange={e => setRequestedK(Number(e.target.value))}>
            {availableKs.map(value => <option key={value} value={value}>K = {value}</option>)}
          </select>
        </label>
        <div className="bg-neutral-900 border border-neutral-700 rounded-lg px-4 py-3 text-sm"><span className="text-neutral-400">Evaluated Users</span><strong className="ml-3">{count?.toLocaleString() || 'N/A'}</strong></div>
      </div>
      <p className="text-xs text-neutral-400 mb-4">Showing results at K={k} for {model}. Available K values depend on which models have been evaluated.</p>
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mb-7">
        <DeltaCard label="Genre variety" baseline={base?.genre_ild} current={both?.genre_ild} note="Both vs. baseline · Genre ILD" />
        <DeltaCard label="Movie-length matching" baseline={base?.runtime_compatibility} current={both?.runtime_compatibility} note="Both vs. baseline · Runtime fit" />
        <DeltaCard label="Ranking relevance" baseline={base?.ndcg} current={both?.ndcg} note={`Both vs. baseline · NDCG@${k}`} />
      </div>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 mb-6">
        <div className="bg-neutral-900 rounded-xl p-5 border border-neutral-700">
          <h3 className="font-semibold text-lg mb-1">Compare All Four Modes</h3>
          <label className="block text-sm text-neutral-400 mb-5">Metric
            <select className="block w-full mt-2 bg-neutral-800 border border-neutral-600 rounded-lg p-2 text-white" value={metricKey} onChange={e => setMetricKey(e.target.value)}>
              {METRICS.map(m => <option key={m.key} value={m.key}>{m.label}</option>)}
            </select>
          </label>
          <GroupedBarChart rows={rows} metric={metric} />
          <p className="text-sm text-neutral-400 mt-5">{metric.desc}</p>
        </div>
        <div className="bg-neutral-900 rounded-xl p-5 border border-neutral-700 space-y-4">
          <h3 className="font-semibold text-lg">How to interpret these results:</h3>
          <div><p className="text-sky-300 font-medium">Diversity Only</p><p className="text-sm text-neutral-300 mt-1">Genre ILD changes from {fmt(base?.genre_ild)} to {fmt(diversity?.genre_ild)}. This measures variety among recommended movies, not whether every user wants more variety.</p></div>
          <div><p className="text-amber-300 font-medium">Runtime Only</p><p className="text-sm text-neutral-300 mt-1">Runtime compatibility changes from {fmt(base?.runtime_compatibility)} to {fmt(runtime?.runtime_compatibility)}. This measures alignment with learned preferred movie length, not inference speed.</p></div>
          <div><p className="text-emerald-300 font-medium">Both Enabled</p><p className="text-sm text-neutral-300 mt-1">Genre ILD {change(genreGain)}, runtime fit {change(runtimeGain)}, and NDCG@{k} {change(ndcgGain)} relative to baseline for this model.</p></div>
          <p className="text-xs text-neutral-400 border-t border-neutral-700 pt-3">About these results: Evaluated on 2,912 MovieLens users using a temporal train/test split, with approximately 99% movie-runtime coverage in the reported runs. Personalization improved recommendation diversity and runtime compatibility, while recommendation accuracy showed mixed results. These findings reflect offline evaluation rather than direct user feedback.</p>
        </div>
      </div>
      <div className="bg-neutral-900 rounded-xl p-5 border border-neutral-700 mb-6">
        <h3 className="font-semibold text-lg mb-2">Statistical Significance vs. Baseline</h3>
        <p className="text-sm text-neutral-400 mb-4">Paired user-level tests for {model} at K={k}. Differences are effect minus baseline. Holm-adjusted p-values control multiple testing within each model and K; 95% paired-bootstrap confidence intervals are unadjusted.</p>
        {sigRows.length ? <div className="overflow-x-auto">
          <table className="w-full text-sm text-left whitespace-nowrap">
            <thead className="text-neutral-300 border-b border-neutral-700"><tr>
              {['Metric', 'Comparison', 'Paired Users', 'Mean difference', '95% CI', 'Adjusted p', 'Result'].map(h => <th key={h} className="px-3 py-3">{h}</th>)}
            </tr></thead>
            <tbody>{sigMetrics.flatMap(m => EFFECTS.filter(e => e.key !== 'baseline').map(e => {
              const r = sigFor(e.key, m.key);
              return <tr key={`${m.key}-${e.key}`} className="border-t border-neutral-800">
                <td className="px-3 py-2">{['precision','recall','ndcg'].includes(m.key) ? `${m.label}@${k}` : m.label}</td>
                <td className="px-3 py-2">{e.label}</td>
                <td className="px-3 py-2 font-mono">{r?.paired_users ?? 'N/A'}</td>
                <td className="px-3 py-2 font-mono">{fmt(r?.mean_difference, 6)}</td>
                <td className="px-3 py-2 font-mono">{r ? `[${fmt(r.ci95_low, 6)}, ${fmt(r.ci95_high, 6)}]` : 'N/A'}</td>
                <td className="px-3 py-2 font-mono">{pFormat(r?.holm_p_value)}</td>
                <td className={`px-3 py-2 ${r?.significant_holm_0_05 ? 'text-emerald-300' : 'text-neutral-400'}`}>{!r ? 'Not tested' : r.significant_holm_0_05 ? 'Significant' : 'Not significant'}</td>
              </tr>;
            }))}</tbody>
          </table>
        </div> : <p className="text-neutral-400 text-sm">No significance results for this model and K. Run the paired significance script for this model, then refresh. Other models' K=10 results do not automatically have significance tests.</p>}
        <p className="text-xs text-neutral-400 mt-4">Significance does not establish practical importance. A non-significant result does not prove equivalence. Unadjusted confidence intervals can exclude zero even when the Holm-adjusted p-value is not significant.</p>
      </div>
      <div className="overflow-x-auto rounded-lg border border-neutral-700">
        <table className="w-full text-sm text-left whitespace-nowrap">
          <thead className="bg-neutral-900 text-neutral-300"><tr>{['Effect',`Precision@${k}`,`Recall@${k}`,`NDCG@${k}`,'Genre ILD','Tag ILD','Decade ILD','Runtime Fit','Coverage','Total ms'].map(h => <th key={h} className="px-3 py-3">{h}</th>)}</tr></thead>
          <tbody>{EFFECTS.map(effect => {
            const r = rows.find(x => x.effect === effect.key);
            return <tr key={effect.key} className={`border-t border-neutral-700 ${effect.key === 'both' ? 'bg-emerald-900/20' : ''}`}>
              <td className="px-3 py-3 font-semibold"><span className="inline-block w-2 h-2 rounded-full mr-2" style={{backgroundColor:effect.color}} />{effect.label}</td>
              {['precision','recall','ndcg','genre_ild','tag_ild','decade_ild','runtime_compatibility'].map(k => <td key={k} className="px-3 py-3 font-mono">{fmt(r?.[k], 5)}</td>)}
              <td className="px-3 py-3 font-mono">{finite(r?.runtime_coverage) ? `${(Number(r.runtime_coverage)*100).toFixed(1)}%` : 'N/A'}</td>
              <td className="px-3 py-3 font-mono">{fmt(r?.total_ms, 2)}</td>
            </tr>;
          })}</tbody>
        </table>
      </div>
      <p className="text-xs text-neutral-400 mt-3">Times measure offline retrieval + reranking only. Larger ILD indicates more diversity; higher runtime fit indicates closer matching. Neither is equivalent to higher relevance.</p>
    </>}
  </section>;
}
