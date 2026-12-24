#!/usr/bin/env bb
(ns generate-policy-tree-report
  "Babashka generator for the Policy, Decision Tree & Rubric Answer HTML report.
   Enriches every active tree-path node and every rubric child score with its
   full question and criteria (+ / - choices, pos/neg labels, child_agg, formula)."
  (:require [babashka.fs :as fs]
            [cheshire.core :as json]
            [clojure.string :as str]))

(def default-datasets
  ["thruvislies_covid19" "crisismmd" "shopify_product_catalogue"])

(defn topo-rubrics
  "Returns rubric node IDs in bottom-up topological order."
  [judgments]
  (let [seen (atom #{})
        order (atom [])]
    (letfn [(visit [nid]
              (when (and (contains? judgments nid) (not (@seen nid)))
                (swap! seen conj nid)
                (doseq [cid (get-in judgments [nid :children])]
                  (visit cid))
                (when (= "rubric" (get-in judgments [nid :kind]))
                  (swap! order conj nid))))]
      (doseq [nid (sort (keys judgments))]
        (visit nid))
      @order)))

(defn node-criteria
  "Extracts full human-readable question and criteria map for any policy node."
  [nid node]
  (let [kind (or (:kind node) "leaf")
        agg (:child_agg node)]
    {:node_id nid
     :kind kind
     :modality (or (:modality node) "dag")
     :question (or (:question node) nid)
     :semantic_label (or (:semantic_label node) "")
     :formula (or (:formula node) (some-> agg :op (str "(children)")) "—")
     :temperature (:temperature node)
     :pos (vec (:pos node))
     :neg (vec (:neg node))
     :pos_label (:pos_label node)
     :neg_label (:neg_label node)
     :children (vec (:children node))
     :child_agg agg
     :training_evidence (:training_evidence node)}))

(defn winning-pole
  "Resolves {:side \"pos\"|\"neg\" :text ...} for a node given score & median."
  [node score train-med]
  (let [side (if (>= (double score) (double train-med)) "pos" "neg")
        kind (:kind node)]
    {:side side
     :text (cond
             (= kind "positive_description")
             (or (first (get node (keyword side))) side)
             (= kind "contrastive_head")
             (or (get node (if (= side "pos") :pos_label :neg_label)) side)
             :else
             (format "Rubric %.4f (%s median %.4f)"
                     (double score)
                     (if (= side "pos") "above" "below")
                     (double train-med)))}))

(defn format-plugged-formula
  "Formats a rubric's aggregation formula with exact numeric child scores."
  [op params child-scores out-score]
  (let [vals-str (str/join ", " (map #(format "%.4f" (double %)) child-scores))]
    (case op
      "top_k_mean"
      (let [k (int (or (:k params) 2))
            top-v (->> child-scores (sort >) (take k)
                       (map #(format "%.4f" (double %)))
                       (str/join ", "))]
        (format "top_k_mean(k=%d; [%s]) = mean(%s) = %.4f"
                k vals-str top-v (double out-score)))
      "logsumexp"
      (format "logsumexp(tau=%s; [%s]) = %.4f"
              (or (:tau params) 0.25) vals-str (double out-score))
      "noisy_or"
      (format "noisy_or(alpha=%s; [%s]) = %.4f"
              (or (:alpha params) 1.0) vals-str (double out-score))
      (format "%s(%s) = %.4f" (or op "mean") vals-str (double out-score)))))

(defn enrich-rubric-child
  "Enriches one child score inside a rubric with its full question & criteria."
  [cid judgments by-id]
  (let [nd (get judgments cid {})
        row (get by-id cid {})
        sc (double (or (:score row) 0.0))
        med (double (or (:train_median row) 0.5))
        pole (winning-pole nd sc med)]
    (merge (node-criteria cid nd)
           {:score (Double/parseDouble (format "%.4f" sc))
            :train_median (Double/parseDouble (format "%.4f" med))
            :pole_side (:side pole)
            :winning_pole (:text pole)
            :ablation_delta_logit (:ablation_delta_logit row)})))

(defn build-rubric-answer
  "Builds a complete rubric answer entry with child criteria & plugged math."
  [rid top? judgments by-id cel-by-feat]
  (let [nd (get judgments rid {})
        agg (or (:child_agg nd) {:op "mean" :params {}})
        op (or (:op agg) "mean")
        kids (mapv #(enrich-rubric-child % judgments by-id) (:children nd))
        r-row (get by-id rid {})
        r-sc (double (or (:score r-row) 0.0))
        r-med (double (or (:train_median r-row) 0.5))]
    {:node_id rid :is_top top? :question (or (:question nd) rid)
     :agg_op op :agg_params (or (:params agg) {})
     :score (Double/parseDouble (format "%.4f" r-sc))
     :train_median (Double/parseDouble (format "%.4f" r-med))
     :above_median (>= r-sc r-med)
     :cel_clause (get cel-by-feat rid)
     :plugged_formula (format-plugged-formula op (:params agg) (map :score kids) r-sc)
     :children kids}))

(defn enrich-path-step
  "Attaches full node question & criteria to an active decision-tree path step."
  [step judgments by-id]
  (let [fid (:feature step)
        nd (get judgments fid {})
        row (get by-id fid {})
        sc (double (or (:score step) (:score row) 0.0))
        med (double (or (:train_median row) 0.5))
        pole (winning-pole nd sc med)]
    (merge step
           (node-criteria fid nd)
           {:train_median (Double/parseDouble (format "%.4f" med))
            :pole_side (:side pole)
            :winning_pole (:text pole)})))

(defn enrich-tree-trace
  "Enriches every split step in a residual tree trace with questions & criteria."
  [trace judgments by-id]
  (update trace :path #(mapv (fn [st] (enrich-path-step st judgments by-id)) %)))

(defn eval-cel-boolean
  "Evaluates aggregate-criteria CEL boolean from serialized cel_trace."
  [cel-trace]
  (let [by-role (into {} (map (juxt :role #(boolean (:fired %)))) cel-trace)]
    (if (contains? by-role "OR_top")
      (boolean (or (get by-role "OR_top")
                   (and (get by-role "AND_sub_0") (get by-role "AND_sub_1"))))
      (boolean (some :fired cel-trace)))))

(defn enrich-sample
  "Enriches one locked-test sample with rubric answers and active-path criteria."
  [ex judgments rubric-order]
  (let [by-id (into {} (map (juxt :node_id identity)) (:contributions ex))
        cel-by-feat (into {} (map (juxt :feature identity)) (:cel_trace ex))
        top-rid (last rubric-order)
        tree-sum (reduce + 0.0 (map #(double (or (:logit_delta %) 0.0))
                                    (:tree_traces ex)))]
    (assoc ex
           :tree_logit_sum (Double/parseDouble (format "%.4f" tree-sum))
           :base_logit (Double/parseDouble
                        (format "%.4f" (- (double (or (:logit ex) 0.0)) tree-sum)))
           :cel_decision (eval-cel-boolean (:cel_trace ex))
           :tree_traces (mapv #(enrich-tree-trace % judgments by-id)
                              (:tree_traces ex))
           :rubric_answers (mapv #(build-rubric-answer % (= % top-rid)
                                                       judgments by-id cel-by-feat)
                                 rubric-order))))

(defn build-dataset-view
  "Transforms a raw audit bundle map into the report view payload."
  [bundle]
  (let [pol (:final_policy bundle)
        judgments (into {} (map (fn [[k v]] [(name k) v])) (:judgments pol))
        r-order (topo-rubrics judgments)
        it-fin (get-in (last (:iterations bundle)) [:metrics :test])]
    {:meta (assoc (:meta bundle)
                  :test_auc (:roc_auc it-fin)
                  :test_pr_auc (:pr_auc it-fin)
                  :cel_diff (get-in bundle [:cel :verify_exact_diff]))
     :final_policy pol
     :residual_trees (vec (:residual_trees bundle))
     :cel (:cel bundle)
     :samples (mapv #(enrich-sample % judgments r-order)
                    (:sample_explanations bundle))}))

(def report-css
  (str
   ":root{color-scheme:dark;--bg:#111318;--surf:#191c20;--surf2:#1d2024;"
   "--surf3:#282a2f;--border:#44474f;--text:#e2e2e9;--muted:#b0b4be;"
   "--pri:#abc7ff;--pri-c:#294777;--on-pri-c:#d7e3ff;--ok:#81c995;"
   "--ok-c:#1b3d28;--bad:#f28b82;--bad-c:#5c1916;--warn:#fdd663;"
   "--warn-c:#423500;--info:#8ab4f8;--info-c:#1f3760;--purp:#c58af9;"
   "--purp-c:#3c2257;--sans:'Roboto',system-ui,sans-serif;"
   "--mono:'Roboto Mono',ui-monospace,monospace}"
   "[data-theme='light']{color-scheme:light;--bg:#f6f7fb;--surf:#fff;"
   "--surf2:#eef1f7;--surf3:#e3e7f0;--border:#c6cbd6;--text:#1a1c20;"
   "--muted:#4b5262;--pri:#1a56b0;--pri-c:#d7e3ff;--on-pri-c:#0b305f;"
   "--ok:#137333;--ok-c:#e6f4ea;--bad:#c5221f;--bad-c:#fce8e6;"
   "--warn:#8d6700;--warn-c:#fef7e0;--info:#1967d2;--info-c:#e8f0fe;"
   "--purp:#6a21b3;--purp-c:#f3e8fd}"
   "*{box-sizing:border-box}body{margin:0;font-family:var(--sans);"
   "background:var(--bg);color:var(--text);font-size:14px;line-height:1.45}"
   ".shell{max-width:1400px;margin:0 auto;padding:16px 20px 52px}"
   "header,.card{background:var(--surf);border:1px solid var(--border);"
   "border-radius:14px;padding:14px 16px;margin-bottom:14px}"
   "header{display:flex;flex-wrap:wrap;gap:10px;justify-content:space-between;"
   "align-items:center}h1{margin:0;font-size:1.2rem}"
   ".sub,.muted{color:var(--muted);font-size:.8rem}.row{display:flex;"
   "flex-wrap:wrap;gap:8px;align-items:center}.btn{border:1px solid var(--border);"
   "background:var(--surf2);color:var(--text);padding:6px 12px;border-radius:999px;"
   "cursor:pointer;font-size:.8rem}.btn.active{background:var(--pri-c);"
   "color:var(--on-pri-c);border-color:var(--pri)}.card-h{display:flex;"
   "flex-wrap:wrap;gap:8px;justify-content:space-between;align-items:center;"
   "margin-bottom:10px}.card-h h2{margin:0;font-size:1rem}.mono{font-family:var(--mono)}"
   ".badge{display:inline-flex;align-items:center;padding:2px 8px;border-radius:999px;"
   "font-size:.73rem;font-family:var(--mono);background:var(--surf3);border:1px solid var(--border)}"
   ".b-ok{background:var(--ok-c);color:var(--ok);border-color:var(--ok)}"
   ".b-bad{background:var(--bad-c);color:var(--bad);border-color:var(--bad)}"
   ".b-warn{background:var(--warn-c);color:var(--warn);border-color:var(--warn)}"
   ".b-info{background:var(--info-c);color:var(--info);border-color:var(--info)}"
   ".b-purp{background:var(--purp-c);color:var(--purp);border-color:var(--purp)}"
   ".box{background:var(--surf2);border:1px solid var(--border);border-radius:11px;"
   "padding:11px 13px;margin-bottom:10px}.box.top{border-color:var(--pri);"
   "box-shadow:0 0 0 1px var(--pri)}.formula{font-family:var(--mono);font-size:.78rem;"
   "color:var(--info);background:var(--bg);border:1px solid var(--border);"
   "border-radius:8px;padding:7px 10px;margin:7px 0;overflow-x:auto}"
   ".child-card,.step-card{background:var(--surf);border:1px solid var(--border);"
   "border-radius:9px;padding:9px 11px;margin-top:7px}.choice-pos{background:var(--ok-c);"
   "color:var(--ok);border-left:3px solid var(--ok);padding:4px 8px;border-radius:6px;"
   "font-size:.78rem;margin-top:4px}.choice-neg{background:var(--bad-c);color:var(--bad);"
   "border-left:3px solid var(--bad);padding:4px 8px;border-radius:6px;font-size:.78rem;"
   "margin-top:4px}.choice-win{outline:1.5px solid currentColor;font-weight:600}"
   ".svg-wrap{background:var(--bg);border:1px solid var(--border);border-radius:12px;"
   "overflow:auto;padding:10px}.pol-grid{display:grid;"
   "grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:10px}"
   "details pre{background:var(--bg);border:1px solid var(--border);border-radius:8px;"
   "padding:10px;overflow:auto;max-height:300px;font-family:var(--mono);font-size:.74rem}"))

(def report-js
  "const DATA=__DATA_JSON__;
const DS=Object.keys(DATA);
const S={ds:DS[0],filter:'ALL',sampleIdx:0,treeIdx:0};
const esc=s=>String(s??'').replace(/[&<>\"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'}[c]));
const fmt=(v,d=4)=>(typeof v==='number'&&!Number.isNaN(v))?v.toFixed(d):'—';
const bCls=s=>({TP:'b-ok',TN:'b-info',FP:'b-bad',FN:'b-warn',ACCEPT_POS:'b-ok',ACCEPT_NEG:'b-info',ABSTAIN_ESCALATE:'b-warn'}[s]||'');
const kCls=k=>k==='rubric'?'b-ok':(k==='positive_description'?'b-warn':'b-purp');
function selectDs(id){S.ds=id;S.filter='ALL';S.sampleIdx=0;S.treeIdx=0;render();}
function toggleTheme(){const c=document.documentElement.getAttribute('data-theme')||'dark';document.documentElement.setAttribute('data-theme',c==='dark'?'light':'dark');}
function renderCriteria(nd,winSide){
  let h=`<div class='formula'>Formula: ${esc(nd.formula||'—')}</div>`;
  if(nd.pos&&nd.pos.length){
    h+=nd.pos.map(p=>`<div class='choice-pos ${winSide==='pos'?'choice-win':''}'>+ ${esc(p)} ${winSide==='pos'?'(WINNER)':''}</div>`).join('');
    h+=(nd.neg||[]).map(n=>`<div class='choice-neg ${winSide==='neg'?'choice-win':''}'>- ${esc(n)} ${winSide==='neg'?'(WINNER)':''}</div>`).join('');
  } else if(nd.pos_label){
    h+=`<div class='choice-pos ${winSide==='pos'?'choice-win':''}'>+ ${esc(nd.pos_label)} ${winSide==='pos'?'(WINNER)':''}</div>`;
    h+=`<div class='choice-neg ${winSide==='neg'?'choice-win':''}'>- ${esc(nd.neg_label)} ${winSide==='neg'?'(WINNER)':''}</div>`;
  }
  if(nd.children&&nd.children.length){
    h+=`<div class='muted' style='margin-top:4px'>Aggregates children: <span class='mono'>${esc(nd.children.join(', '))}</span> (${esc(nd.child_agg?.op||'mean')})</div>`;
  }
  if(nd.training_evidence&&(nd.training_evidence.native_ids||nd.training_evidence.grounded_cues)){
    const ev=nd.training_evidence;
    h+=`<div class='muted' style='margin-top:5px'>Train-grounded provenance (${ev.n_cluster||0} ${esc(ev.error_kind||'')} train rows): <span class='mono'>${esc((ev.native_ids||[]).slice(0,4).join(', '))}</span>${(ev.grounded_cues&&ev.grounded_cues.length)?` · cues: <strong>${esc(ev.grounded_cues.join(', '))}</strong>`:''}</div>`;
  }
  return h;
}
function renderTreeSvg(tree,trace,judgments){
  const L=tree.children_left,R=tree.children_right,act=new Set(),sc={};
  if(trace){trace.path.forEach(p=>{act.add(p.node);sc[p.node]=p.score;});act.add(trace.leaf_id);}
  const pos={};let lx=0;
  function lay(n,d){if(L[n]<0){pos[n]={x:lx++,y:d};return pos[n].x;}const a=lay(L[n],d+1),b=lay(R[n],d+1);pos[n]={x:(a+b)/2,y:d};return pos[n].x;}
  lay(0,0);
  const md=Math.max(...Object.values(pos).map(p=>p.y),1),dx=150,dy=102,bw=138,bh=54,px=22,py=18;
  const W=Math.max(700,lx*dx+px*2),H=(md+1)*dy+py*2,cx=x=>px+x*dx+bw/2,cy=y=>py+y*dy+bh/2;
  let e='',nd='';
  for(let i=0;i<L.length;i++){
    if(!pos[i])continue;const p=pos[i],isA=act.has(i);
    if(L[i]>=0){for(const[c,lb]of[[L[i],'≤ τ'],[R[i],'> τ']]){
      const q=pos[c],ea=isA&&act.has(c);
      e+=`<line x1='${cx(p.x)}' y1='${cy(p.y)+bh/2}' x2='${cx(q.x)}' y2='${cy(q.y)-bh/2}' stroke='${ea?'#81c995':'#5f6368'}' stroke-width='${ea?3:1.4}' stroke-dasharray='${ea?'':'3,2'}'/>`;
      e+=`<text x='${(cx(p.x)+cx(q.x))/2}' y='${(cy(p.y)+cy(q.y))/2-2}' fill='${ea?'#81c995':'#9aa0a6'}' font-size='11' font-family='monospace' text-anchor='middle'>${lb}</text>`;
    }}
    const leaf=L[i]<0,x0=cx(p.x)-bw/2,y0=cy(p.y)-bh/2,dv=tree.eta*tree.deltas[i];
    const fill=leaf?(dv>=0?'#1b3d28':'#5c1916'):(isA?'#1f3760':'#1d2024');
    const st=isA?'#81c995':(leaf?(dv>=0?'#81c995':'#f28b82'):'#5f6368');
    const fn=tree.feature_names[i]||'';
    const l1=leaf?`Leaf #${i} (n=${tree.n_samples_node[i]})`:fn.slice(0,18);
    const l2=leaf?`Δlg ${dv>=0?'+':''}${fmt(dv,4)}`:`≤ ${fmt(tree.threshold[i],4)}`;
    const l3=(!leaf&&sc[i]!==undefined)?`s=${fmt(sc[i],3)}`:(leaf&&isA?'ACTIVE':'');
    nd+=`<g><title>${esc(leaf?l2:(judgments[fn]?.question||fn))}</title><rect x='${x0}' y='${y0}' width='${bw}' height='${bh}' rx='8' fill='${fill}' stroke='${st}' stroke-width='${isA?2.5:1.2}'/>`;
    nd+=`<text x='${cx(p.x)}' y='${y0+17}' fill='#e2e2e9' font-size='11' font-family='monospace' font-weight='600' text-anchor='middle'>${esc(l1)}</text>`;
    nd+=`<text x='${cx(p.x)}' y='${y0+32}' fill='#c4c6d0' font-size='10.5' font-family='monospace' text-anchor='middle'>${esc(l2)}</text>`;
    if(l3)nd+=`<text x='${cx(p.x)}' y='${y0+46}' fill='#81c995' font-size='10' font-family='monospace' font-weight='700' text-anchor='middle'>${esc(l3)}</text>`;
    nd+='</g>';
  }
  return `<svg width='${W}' height='${H}' viewBox='0 0 ${W} ${H}' style='display:block;margin:0 auto'>${e}${nd}</svg>`;
}
function render(){
  const b=DATA[S.ds],m=b.meta;
  const flt=b.samples.filter(s=>S.filter==='ALL'?true:(S.filter==='ABSTAIN'?s.verdict==='ABSTAIN_ESCALATE':s.status===S.filter));
  if(S.sampleIdx>=flt.length)S.sampleIdx=0;
  const ex=flt[S.sampleIdx]||null,trees=b.residual_trees||[];
  if(S.treeIdx>=trees.length)S.treeIdx=0;
  const tree=trees[S.treeIdx],trace=ex?.tree_traces?.[S.treeIdx]||null;
  document.getElementById('app').innerHTML=`
    <header>
      <div><h1>Policy, Decision Tree &amp; Rubric Answer Report (Babashka Clojure)</h1>
      <div class='sub'>${esc(m.title)} · ${esc(m.domain)} · ${m.n_iters} iters · Test AUC <strong>${fmt(m.test_auc,4)}</strong> · PR-AUC <strong>${fmt(m.test_pr_auc,4)}</strong> · CEL Diff <strong>${m.cel_diff}</strong></div></div>
      <div class='row'>${DS.map(id=>`<button class='btn ${S.ds===id?'active':''}' onclick=\"selectDs('${id}')\">${esc(DATA[id].meta.title)}</button>`).join('')}<button class='btn' onclick='toggleTheme()'>Light / Dark</button></div>
    </header>
    <section class='card'>
      <div class='card-h'><h2>Active Judgment Case (Locked Test)</h2>
      <div class='row'>${['ALL','TP','TN','FP','FN','ABSTAIN'].map(f=>`<button class='btn ${S.filter===f?'active':''}' onclick=\"S.filter='${f}';S.sampleIdx=0;render()\">${f}</button>`).join('')}</div></div>
      ${!ex?'<div class=\"muted\">No samples in this slice.</div>':`
      <div class='row'><select class='btn' onchange='S.sampleIdx=+this.value;render()'>${flt.map((s,i)=>`<option value='${i}' ${i===S.sampleIdx?'selected':''}>Row ${s.row_idx} · ${s.status} · p=${fmt(s.prob,3)} · ${s.verdict}</option>`).join('')}</select>
      <span class='badge ${bCls(ex.status)}'>${ex.status} (y=${ex.y_true}, pred=${ex.pred})</span><span class='badge ${bCls(ex.verdict)}'>${ex.verdict}</span>
      <span class='badge mono'>p=${fmt(ex.prob,4)} | τ=${fmt(ex.tau,4)} | logit=${fmt(ex.base_logit,3)}+${fmt(ex.tree_logit_sum,3)}=${fmt(ex.logit,3)}</span>
      ${ex.native_id?`<span class='badge mono b-info'>id=${esc(ex.native_id)}${ex.content_hash?` · #${esc(ex.content_hash.slice(0,8))}`:''}</span>`:''}
      <span class='badge'>${esc(ex.meta)}</span></div>
      ${ex.sample_text?`<div class='box' style='margin-top:9px;margin-bottom:0'><div class='muted' style='margin-bottom:3px'>Original Dataset Text Evidence (Unredacted)</div><div>${esc(ex.sample_text)}</div>${(ex.sublabels&&ex.sublabels.length)?`<div class='row' style='margin-top:6px'>${ex.sublabels.map(t=>`<span class='badge b-purp'>${esc(t)}</span>`).join('')}</div>`:''}</div>`:''}`}
    </section>
    ${ex?`<section class='card'>
      <div class='card-h'><h2>1. How Each Policy Rubric Is Answered (With Questions &amp; Criteria for Every Child Score)</h2><span class='badge b-ok'>${ex.rubric_answers.length} rubrics</span></div>
      ${ex.rubric_answers.map(r=>`<div class='box ${r.is_top?'top':''}'>
        <div class='card-h' style='margin-bottom:4px'>
          <div><span class='mono'><strong>${esc(r.node_id)}</strong></span> ${r.is_top?'<span class=\"badge b-ok\">TOP POLICY RUBRIC</span>':'<span class=\"badge b-info\">SUB-RUBRIC</span>'} <span class='badge'>agg: ${esc(r.agg_op)}</span></div>
          <div class='row'><span class='badge ${r.above_median?'b-ok':'b-info'}'>Answer = ${fmt(r.score,4)} (med ${fmt(r.train_median,4)})</span>${r.cel_clause?`<span class='badge ${r.cel_clause.fired?'b-ok':'b-bad'}'>CEL ${r.cel_clause.fired?'TRUE':'FALSE'} (≥ ${fmt(r.cel_clause.threshold,4)})</span>`:''}</div>
        </div>
        <div style='font-weight:600;margin-bottom:4px'>${esc(r.question)}</div>
        <div class='formula'>Computed: ${esc(r.plugged_formula)}</div>
        ${r.children.map(c=>`<div class='child-card'>
          <div class='card-h' style='margin-bottom:4px'>
            <div><span class='mono'><strong>${esc(c.node_id)}</strong></span> <span class='badge ${kCls(c.kind)}'>${esc(c.kind)}</span> <span class='badge b-info'>${esc(c.modality)}</span></div>
            <div class='row'><span class='badge ${c.pole_side==='pos'?'b-ok':'b-bad'}'>score=${fmt(c.score,4)} (med ${fmt(c.train_median,4)})</span></div>
          </div>
          <div style='font-weight:500'>${esc(c.question)}</div>
          ${renderCriteria(c,c.pole_side)}
        </div>`).join('')}
      </div>`).join('')}
      <div class='formula'>CEL Rule: <strong>${esc(b.cel.expression)}</strong> → ${ex.cel_trace.map(c=>`[${esc(c.feature)} ${fmt(c.score,3)} ≥ ${fmt(c.threshold,3)} = <strong>${c.fired?'TRUE':'FALSE'}</strong>]`).join(' · ')}</div>
    </section>`:''}
    <section class='card'>
      <div class='card-h'><h2>2. Fitted Decision Tree &amp; Active Path Node Questions/Criteria</h2>
      <div class='row'>${trees.map((t,i)=>{const td=ex?.tree_traces?.[i]?.logit_delta;return `<button class='btn ${S.treeIdx===i?'active':''}' onclick='S.treeIdx=${i};render()'>Tree #${i+1}${td!==undefined?` (${td>=0?'+':''}${fmt(td,3)})`:''}</button>`;}).join('')}</div></div>
      ${tree?`<div class='svg-wrap'>${renderTreeSvg(tree,trace,b.final_policy.judgments)}</div>`:''}
      ${trace?`<div style='margin-top:10px'><div class='card-h'><h2>Active Root-to-Leaf Path Breakdown (Tree #${S.treeIdx+1} → Leaf #${trace.leaf_id}, Δlogit ${trace.logit_delta>=0?'+':''}${fmt(trace.logit_delta,4)})</h2></div>
        ${trace.path.map((st,idx)=>`<div class='step-card'>
          <div class='card-h' style='margin-bottom:4px'>
            <div><span class='badge b-info'>Step ${idx+1} · Node #${st.node}</span> <span class='mono'><strong>${esc(st.feature)}</strong></span> <span class='badge ${kCls(st.kind)}'>${esc(st.kind)}</span> <span class='badge'>${esc(st.modality)}</span></div>
            <div class='row'><span class='badge b-ok'>score=${fmt(st.score,4)} ${esc(st.direction)} τ=${fmt(st.threshold,4)}</span></div>
          </div>
          <div style='font-weight:600'>${esc(st.question)}</div>
          ${renderCriteria(st,st.pole_side)}
        </div>`).join('')}</div>`:''}
    </section>
    <section class='card'>
      <div class='card-h'><h2>3. Full Policy Specification (${Object.keys(b.final_policy.judgments).length} Nodes)</h2><span class='badge b-ok'>Zero-negation verified</span></div>
      <div class='pol-grid'>${Object.entries(b.final_policy.judgments).map(([id,nd])=>`<div class='box' style='margin:0'><div class='card-h' style='margin-bottom:4px'><span class='mono'><strong>${esc(id)}</strong></span><span class='badge ${kCls(nd.kind)}'>${esc(nd.kind)}</span></div><div style='font-weight:500'>${esc(nd.question)}</div>${renderCriteria(nd,null)}</div>`).join('')}</div>
      <details style='margin-top:10px'><summary class='btn' style='display:inline-block'>Inspect Raw Final Policy JSON</summary><pre>${esc(JSON.stringify(b.final_policy,null,2))}</pre></details>
    </section>`;
}
selectDs(DS[0]);")

(defn wrap-html
  "Assembles self-contained HTML string from serialized JSON payload."
  [data-json]
  (let [safe-json (str/replace data-json "</" "<\\/")
        js (str/replace report-js "__DATA_JSON__" safe-json)
        icon "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Ccircle cx='16' cy='16' r='13' fill='%23111318' stroke='%238ab4f8' stroke-width='2.5'/%3E%3Ccircle cx='16' cy='16' r='5' fill='%2381c995'/%3E%3C/svg%3E"]
    (str "<!DOCTYPE html>\n<html lang='en' data-theme='dark'><head>"
         "<meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         "<link rel='icon' type='image/svg+xml' href=\"" icon "\">"
         "<title>APO Policy, Decision Tree &amp; Rubric Answer Report</title>"
         "<style>" report-css "</style></head><body><div class='shell' id='app'></div>"
         "<script>" js "</script></body></html>\n")))

(defn generate-report!
  "Reads audit bundles, enriches rubrics & active paths, and writes HTML."
  [{:keys [bundle-dir datasets output copy-to]}]
  (let [payload (into (sorted-map)
                      (for [ds datasets
                            :let [p (str (fs/path bundle-dir (str ds "_audit_bundle.json")))]]
                        [ds (build-dataset-view (json/parse-string (slurp p) true))]))
        html (wrap-html (json/generate-string payload))]
    (fs/create-dirs (fs/parent output))
    (spit output html)
    (println (format "Wrote %s (%d bytes, %d datasets)" output (count html) (count payload)))
    (when copy-to
      (fs/create-dirs (fs/parent copy-to))
      (spit copy-to html)
      (println (format "Copied to %s (%d bytes)" copy-to (count html))))))

(defn parse-args
  "Parses CLI flags (--bundle-dir, --output, --copy-to, --datasets)."
  [args]
  (loop [xs args
         opts {:bundle-dir "results/apo_3ds"
               :datasets default-datasets
               :output "docs/apo-policy-tree-report.html"
               :copy-to nil}]
    (if (empty? xs)
      opts
      (let [[k v & more] xs]
        (case k
          "--bundle-dir" (recur more (assoc opts :bundle-dir v))
          "--output" (recur more (assoc opts :output v))
          "--copy-to" (recur more (assoc opts :copy-to v))
          "--datasets" (recur more (assoc opts :datasets (str/split v #",")))
          (recur (rest xs) opts))))))

(when (= *file* (System/getProperty "babashka.file"))
  (generate-report! (parse-args *command-line-args*)))
