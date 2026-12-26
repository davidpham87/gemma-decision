(ns audit.diag-core
  "Shared pure CLJC diagnostic engine for decision models (Babashka/CLJ & CLJS).
   Handles policy inspection, v0-vs-final diffs, decision tree layout, rubric
   enrichment, per-node 2x2 + LOO diagnostics, and optional fp_fn_analysis."
  (:require [audit.diag-inputs :as di]
            [clojure.string :as str]))
(defn round-n
  "Rounds a number to `digits` decimal places across CLJ and CLJS."
  [x digits]
  (let [v (double (or x 0.0))
        f #?(:clj (Math/pow 10.0 digits)
             :cljs (js/Math.pow 10.0 digits))]
    (/ #?(:clj (Math/round (* v f))
          :cljs (js/Math.round (* v f)))
       f)))

(defn fmt-num
  "Formats numeric value `x` with `digits` decimals, or em-dash if nil/NaN."
  [x digits]
  (if (and (number? x)
           #?(:clj (not (Double/isNaN (double x)))
              :cljs (not (js/isNaN x))))
    #?(:clj (format (str "%." digits "f") (double x))
       :cljs (.toFixed (double x) digits))
    "—"))

(defn normalize-judgments
  "Normalizes judgment map keys to strings for consistent lookup."
  [policy]
  (into {} (map (fn [[k v]] [(name k) v])) (:judgments policy)))

(defn- topo-step
  [judgments {:keys [seen order] :as acc} nid]
  (if (or (seen nid) (not (contains? judgments nid)))
    acc
    (let [acc1 (reduce #(topo-step judgments %1 %2)
                       (update acc :seen conj nid)
                       (get-in judgments [nid :children]))]
      (if (= "rubric" (get-in judgments [nid :kind]))
        (update acc1 :order conj nid)
        acc1))))

(defn topo-rubrics
  "Returns rubric node IDs in bottom-up topological order (pure)."
  [judgments]
  (:order (reduce #(topo-step judgments %1 %2)
                  {:seen #{} :order []}
                  (sort (keys judgments)))))

(defn node-criteria
  "Extracts full human-readable question and criteria map for a policy node."
  [nid node]
  (let [agg (:child_agg node)]
    {:node_id nid
     :kind (or (:kind node) "leaf")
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
             (str "Rubric " (fmt-num score 4) " ("
                  (if (= side "pos") "above" "below")
                  " median " (fmt-num train-med 4) ")"))}))

(defn format-plugged-formula
  "Formats a rubric's aggregation formula with exact numeric child scores."
  [op params child-scores out-score]
  (let [vals-str (str/join ", " (map #(fmt-num % 4) child-scores))
        out-str (fmt-num out-score 4)]
    (case op
      "top_k_mean"
      (let [k (int (or (:k params) 2))
            top-v (->> child-scores (sort >) (take k)
                       (map #(fmt-num % 4)) (str/join ", "))]
        (str "top_k_mean(k=" k "; [" vals-str "]) = mean(" top-v ") = " out-str))
      "logsumexp"
      (str "logsumexp(tau=" (or (:tau params) 0.25) "; [" vals-str "]) = " out-str)
      "noisy_or"
      (str "noisy_or(alpha=" (or (:alpha params) 1.0) "; [" vals-str "]) = " out-str)
      (str (or op "mean") "(" vals-str ") = " out-str))))

(defn enrich-rubric-child
  "Enriches one child score inside a rubric with its full question & criteria."
  [cid judgments by-id]
  (let [nd (get judgments cid {})
        row (get by-id cid {})
        sc (double (or (:score row) 0.0))
        med (double (or (:train_median row) 0.5))
        pole (winning-pole nd sc med)]
    (merge (node-criteria cid nd)
           {:score (round-n sc 4)
            :train_median (round-n med 4)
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
     :score (round-n r-sc 4) :train_median (round-n r-med 4)
     :above_median (>= r-sc r-med)
     :cel_clause (get cel-by-feat rid)
     :plugged_formula (format-plugged-formula op (:params agg)
                                              (map :score kids) r-sc)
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
           {:train_median (round-n med 4)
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
  "Enriches one sample explanation with rubric answers and active-path criteria."
  [ex judgments rubric-order]
  (let [by-id (into {} (map (juxt :node_id identity)) (:contributions ex))
        cel-by-feat (into {} (map (juxt :feature identity)) (:cel_trace ex))
        top-rid (last rubric-order)
        tree-sum (reduce + 0.0 (map #(double (or (:logit_delta %) 0.0))
                                    (:tree_traces ex)))]
    (assoc ex
           :tree_logit_sum (round-n tree-sum 4)
           :base_logit (round-n (- (double (or (:logit ex) 0.0)) tree-sum) 4)
           :cel_decision (eval-cel-boolean (:cel_trace ex))
           :tree_traces (mapv #(enrich-tree-trace % judgments by-id)
                              (:tree_traces ex))
           :rubric_answers (mapv #(build-rubric-answer % (= % top-rid)
                                                       judgments by-id cel-by-feat)
                                 rubric-order))))

(defn policy-summary
  "Builds a human-readable structured summary of a policy."
  [policy]
  (let [judgments (normalize-judgments policy)
        nodes (->> (sort (keys judgments))
                   (mapv #(node-criteria % (get judgments %))))]
    {:policy_id (:policy_id policy)
     :version (:version policy)
     :description (:description policy)
     :n_nodes (count nodes)
     :counts_by_kind (frequencies (map :kind nodes))
     :rubric_order (topo-rubrics judgments)
     :nodes nodes}))

(defn- diff-fields
  [a b]
  (let [ks [:kind :modality :question :semantic_label :formula
            :pos :neg :pos_label :neg_label :children :child_agg]]
    (vec (filter #(not= (get a %) (get b %)) ks))))

(defn policy-diff
  "Computes structured diff between original (v0) and final policy."
  [v0-policy final-policy]
  (let [j0 (normalize-judgments v0-policy)
        j1 (normalize-judgments final-policy)
        k0 (set (keys j0))
        k1 (set (keys j1))
        shared (sort (filter k0 k1))
        mods (keep (fn [id]
                     (let [a (node-criteria id (get j0 id))
                           b (node-criteria id (get j1 id))
                           chg (diff-fields a b)]
                       (when (seq chg)
                         {:node_id id :changed_fields chg :before a :after b})))
                   shared)]
    {:added (mapv #(node-criteria % (get j1 %)) (sort (remove k0 k1)))
     :removed (mapv #(node-criteria % (get j0 %)) (sort (remove k1 k0)))
     :modified (vec mods)
     :unchanged_count (- (count shared) (count mods))}))

(defn- num-or
  [x default]
  (double (or x default)))

(def tree-layout-cfg
  {:min-width 700 :dx 150 :dy 102 :pad-x 44 :pad-y 36})

(defn- layout-rec
  [lefts rights idx depth {:keys [next-x pos] :as st}]
  (let [n (count lefts)
        l (if (and (>= idx 0) (< idx n)) (nth lefts idx -1) -1)
        r (if (and (>= idx 0) (< idx n)) (nth rights idx -1) -1)]
    (if (or (neg? l) (neg? r))
      {:next-x (inc next-x) :pos (assoc pos idx {:x next-x :y depth})}
      (let [st1 (layout-rec lefts rights l (inc depth) st)
            st2 (layout-rec lefts rights r (inc depth) st1)
            ax (get-in st2 [:pos l :x] 0.0)
            bx (get-in st2 [:pos r :x] 0.0)]
        (assoc-in st2 [:pos idx] {:x (/ (+ ax bx) 2.0) :y depth})))))

(defn- layout-node-entry
  [tree L R pos eta i]
  (let [p (get pos i {:x 0 :y 0})
        d (* eta (num-or (nth (:deltas tree) i nil) 0.0))]
    {:id i :x (:x p) :y (:y p) :leaf? (neg? (nth L i -1))
     :left (nth L i -1) :right (nth R i -1)
     :feature (nth (:feature_names tree) i "")
     :threshold (nth (:threshold tree) i 0.0)
     :n_samples (nth (:n_samples_node tree) i 0)
     :delta (round-n d 4)}))

(defn tree-layout
  "Computes pure deterministic coordinates & metadata for every tree node."
  [tree]
  (let [L (vec (:children_left tree))
        R (vec (:children_right tree))
        {:keys [next-x pos]} (if (seq L)
                               (layout-rec L R 0 0 {:next-x 0 :pos {}})
                               {:next-x 1 :pos {}})
        max-d (reduce max 1 (map :y (vals pos)))
        eta (num-or (:eta tree) 1.0)
        {:keys [min-width dx dy pad-x pad-y]} tree-layout-cfg]
    {:width (max min-width (+ (* next-x dx) pad-x))
     :height (+ (* (inc max-d) dy) pad-y)
     :max_depth max-d
     :nodes (mapv #(layout-node-entry tree L R pos eta %) (range (count L)))}))

(defn tree-summary
  "Returns enriched tree nodes (with question & criteria) for tree `idx`."
  [bundle tree-idx]
  (let [trees (vec (:residual_trees bundle))
        t (get trees tree-idx)
        judgments (normalize-judgments (:final_policy bundle))]
    (when t
      (let [lay (tree-layout t)
            enrich (fn [nd]
                     (if (:leaf? nd)
                       nd
                       (assoc nd :criteria
                              (node-criteria (:feature nd)
                                             (get judgments (:feature nd) {})))))]
        {:tree_idx tree-idx :n_trees (count trees)
         :eta (:eta t) :max_depth (:max_depth t)
         :width (:width lay) :height (:height lay)
         :nodes (mapv enrich (:nodes lay))}))))

(defn- trees-using-node
  [trees node-id]
  (->> (map-indexed vector trees)
       (keep (fn [[ti tr]]
               (when (some #(= node-id %) (:feature_names tr)) ti)))
       vec))

(defn node-diagnostics
  "Joins policy criteria, v0 diff status, 2x2 quadrants, LOO & tree usage."
  [bundle node-id]
  (when (and (string? node-id) (not (str/blank? node-id)))
    (let [j1 (normalize-judgments (:final_policy bundle))
          j0 (normalize-judgments (:v0_policy bundle))
          by-2x2 (into {} (map (juxt :node_id identity)) (:node_2x2 bundle))
          by-loo (into {} (map (juxt :node_id identity)) (:loo_audit bundle))]
      {:node_id node-id
       :in_v0? (contains? j0 node-id)
       :in_final? (contains? j1 node-id)
       :criteria (when (contains? j1 node-id)
                   (node-criteria node-id (get j1 node-id)))
       :v0_criteria (when (contains? j0 node-id)
                      (node-criteria node-id (get j0 node-id)))
       :node_2x2 (get by-2x2 node-id)
       :loo_audit (get by-loo node-id)
       :used_in_trees (trees-using-node (:residual_trees bundle) node-id)})))
(def node-input-spec di/node-input-spec)
(defn- filter-fp-fn-entry
  [it kind]
  (let [an (:fp_fn_analysis it)]
    {:iteration (:iteration it) :version (:version it) :op (:op it)
     :target (:target it) :accepted (:accepted it) :metrics (:metrics it)
     :judge_model (:judge_model an) :n_fp_train (:n_fp_train an)
     :n_fn_train (:n_fn_train an) :vibe_diagnosis (:vibe_diagnosis an)
     :round_reviews (vec (:round_reviews an)) :round_summary (:round_summary an)
     :fp_samples (if (= kind "fn") [] (vec (:fp_samples an)))
     :fn_samples (if (= kind "fp") [] (vec (:fn_samples an)))}))

(defn- match-error-kind?
  [kind ex]
  (case kind
    "fp" (= "FP" (:status ex))
    "fn" (= "FN" (:status ex))
    (boolean (#{"FP" "FN"} (:status ex)))))

(defn iteration-errors
  "Extracts per-iteration FP/FN & Vibe diagnosis; handles absent fp_fn_analysis."
  [bundle {:keys [iter kind]}]
  (let [k (or kind "all")
        with-an (filterv (comp seq :fp_fn_analysis) (:iterations bundle))
        sel (if (number? iter)
              (filterv #(and (number? (:iteration %))
                             (= (int iter) (int (:iteration %)))) with-an)
              with-an)]
    {:dataset_id (get-in bundle [:meta :dataset_id])
     :has_fp_fn_analysis? (boolean (seq with-an))
     :n_vibe_iters (count with-an)
     :iterations (mapv #(filter-fp-fn-entry % k) sel)
     :locked_test_errors (filterv #(match-error-kind? k %)
                                  (:sample_explanations bundle))}))

(defn find-sample
  "Finds and enriches a sample explanation by `row_idx` (or first if nil)."
  [bundle row-idx]
  (let [j1 (normalize-judgments (:final_policy bundle))
        r-ord (topo-rubrics j1)
        samples (:sample_explanations bundle)
        hit (if (number? row-idx)
              (some #(when (and (number? (:row_idx %))
                                (= (int row-idx) (int (:row_idx %)))) %)
                    samples)
              (first samples))]
    (when hit (enrich-sample hit j1 r-ord))))

(defn bundle-summary
  "Produces concise diagnostic summary for a single audit bundle."
  [bundle]
  (let [m (:meta bundle)
        iters (:iterations bundle)
        v0-t (get-in (first iters) [:metrics :test])
        fin-t (get-in (last iters) [:metrics :test])
        n-vibe (count (filter (comp seq :fp_fn_analysis) iters))]
    {:dataset_id (:dataset_id m) :title (:title m) :domain (:domain m)
     :n_iters (or (:n_iters m) (max 0 (dec (count iters))))
     :n_accepted (:n_accepted_iters m)
     :v0_nodes (count (:judgments (:v0_policy bundle)))
     :final_nodes (count (:judgments (:final_policy bundle)))
     :v0_test_auc (:roc_auc v0-t) :final_test_auc (:roc_auc fin-t)
     :final_test_pr_auc (:pr_auc fin-t) :final_test_f1 (:f1 fin-t)
     :cel_diff (get-in bundle [:cel :verify_exact_diff])
     :n_trees (count (:residual_trees bundle))
     :n_samples (count (:sample_explanations bundle))
     :has_fp_fn_analysis? (pos? n-vibe) :n_vibe_iters n-vibe}))

(defn- enrich-view-meta
  [bundle v0 judgments errs]
  (let [it0 (get-in (first (:iterations bundle)) [:metrics :test])
        it-fin (get-in (last (:iterations bundle)) [:metrics :test])]
    (assoc (:meta bundle)
           :v0_test_auc (:roc_auc it0) :test_auc (:roc_auc it-fin)
           :test_pr_auc (:pr_auc it-fin) :test_f1 (:f1 it-fin)
           :v0_nodes (count (:judgments v0)) :final_nodes (count judgments)
           :cel_diff (get-in bundle [:cel :verify_exact_diff])
           :has_fp_fn_analysis (:has_fp_fn_analysis? errs))))

(defn build-dataset-view
  "Transforms a raw audit bundle into the full report & UI view payload."
  [bundle]
  (let [v0 (:v0_policy bundle)
        pol (:final_policy bundle)
        judgments (normalize-judgments pol)
        r-order (topo-rubrics judgments)
        errs (iteration-errors bundle {:kind "all"})]
    {:meta (enrich-view-meta bundle v0 judgments errs)
     :v0_policy v0 :final_policy pol :policy_diff (policy-diff v0 pol)
     :node_2x2 (vec (:node_2x2 bundle)) :loo_audit (vec (:loo_audit bundle))
     :residual_trees (vec (:residual_trees bundle)) :cel (:cel bundle)
     :xgb_benchmarks (:xgb_benchmarks bundle) :fp_fn_timeline (:iterations errs)
     :samples (mapv #(enrich-sample % judgments r-order)
                    (:sample_explanations bundle))}))

(defn format-summary-md
  "Renders a list of bundle summaries as a Markdown table."
  [summaries]
  (let [hdr "| Dataset | Iters | Nodes (v0->fin) | Test AUC (v0->fin) | F1 | Trees | CEL Diff | Vibe FP/FN |"
        sep "|---|---:|---:|---:|---:|---:|---:|---:|"
        row (fn [s]
              (str "| " (:dataset_id s) " | " (:n_iters s)
                   " | " (:v0_nodes s) " -> " (:final_nodes s)
                   " | " (fmt-num (:v0_test_auc s) 4) " -> " (fmt-num (:final_test_auc s) 4)
                   " | " (fmt-num (:final_test_f1 s) 4)
                   " | " (:n_trees s) " | " (:cel_diff s)
                   " | " (if (:has_fp_fn_analysis? s) (:n_vibe_iters s) "none") " |"))]
    (str/join "\n" (concat [hdr sep] (map row summaries)))))

(defn format-policy-md
  "Renders original, final, or diff policy view as Markdown."
  [data which]
  (if (= which "diff")
    (str "## Policy Diff (v0 -> final)\n"
         "- Added (" (count (:added data)) "): "
         (str/join ", " (map :node_id (:added data))) "\n"
         "- Removed (" (count (:removed data)) "): "
         (str/join ", " (map :node_id (:removed data))) "\n"
         "- Modified (" (count (:modified data)) "): "
         (str/join ", " (map :node_id (:modified data))) "\n"
         "- Unchanged: " (:unchanged_count data))
    (let [lines (map (fn [n]
                       (str "- **" (:node_id n) "** (`" (:kind n) "` / `" (:modality n) "`): "
                            (:question n)))
                     (:nodes data))]
      (str/join "\n" (cons (str "## Policy (" which ", " (:n_nodes data) " nodes)") lines)))))

(defn format-tree-md
  "Renders an enriched decision tree summary as Markdown."
  [t]
  (let [lines (map (fn [nd]
                     (if (:leaf? nd)
                       (str "- Leaf #" (:id nd) " (n=" (:n_samples nd) "): Δlogit=" (:delta nd))
                       (str "- Node #" (:id nd) " `" (:feature nd) "` <= "
                            (fmt-num (:threshold nd) 4) " — " (get-in nd [:criteria :question]))))
                   (:nodes t))]
    (str/join "\n" (cons (str "## Tree #" (:tree_idx t) " (eta=" (:eta t) ")") lines))))

(defn format-node-md
  "Renders per-node criteria, 2x2 quadrants, and LOO diagnostics as Markdown."
  [d]
  (let [q (get-in d [:node_2x2 :quadrants])
        l (:loo_audit d)]
    (str/join "\n"
              [(str "## Node `" (:node_id d) "` (v0=" (:in_v0? d) ", final=" (:in_final? d) ")")
               (str "- Question: " (get-in d [:criteria :question] "—"))
               (str "- Kind/Modality: " (get-in d [:criteria :kind] "—")
                    " / " (get-in d [:criteria :modality] "—"))
               (str "- Used in trees: " (pr-str (:used_in_trees d)))
               (str "- LOO: rank=" (or (:rank l) "—")
                    " dAUC=" (fmt-num (:delta_test_roc_auc l) 5)
                    " dF1=" (fmt-num (:delta_test_f1 l) 4)
                    " flips=" (or (:n_flips_test l) "—")
                    " (+" (or (:rescued l) 0) "/-" (or (:hurt l) 0) ")")
               (str "- 2x2 pos_high=" (get-in q [:pos_high_conf :count] "—")
                    " pos_low=" (get-in q [:pos_low_conf :count] "—")
                    " neg_high=" (get-in q [:neg_high_conf :count] "—")
                    " neg_low=" (get-in q [:neg_low_conf :count] "—"))])))

(defn format-errors-md
  "Renders per-iteration FP/FN & Vibe diagnosis summary as Markdown."
  [e]
  (if (:has_fp_fn_analysis? e)
    (str/join "\n"
              (cons (str "## FP/FN Vibe Analysis (" (:dataset_id e) ", " (:n_vibe_iters e) " iters)")
                    (map (fn [it]
                           (str "- Iter " (:iteration it) " (" (:op it) " -> " (:target it)
                                "): FP=" (:n_fp_train it) " FN=" (:n_fn_train it)
                                " | rationale: " (get-in it [:vibe_diagnosis :refinement_rationale] "—")))
                         (:iterations e))))
    (str "## Locked-Test Errors (" (:dataset_id e) ", no fp_fn_analysis in bundle)\n"
         (str/join "\n" (map #(str "- Row " (:row_idx %) " [" (:status %) "] p="
                                   (fmt-num (:prob %) 4) " id=" (:native_id %))
                             (:locked_test_errors e))))))

(defn format-sample-md
  "Renders an enriched sample explanation as Markdown."
  [s]
  (str/join "\n"
            [(str "## Sample Row " (:row_idx s) " (" (:status s) ", " (:verdict s) ")")
             (str "- native_id: `" (:native_id s) "` · p=" (fmt-num (:prob s) 4)
                  " · tau=" (fmt-num (:tau s) 4) " · CEL=" (:cel_decision s))
             (str "- Rubrics (" (count (:rubric_answers s)) "): "
                  (str/join "; " (map #(str (:node_id %) "=" (:score %)) (:rubric_answers s))))
             (str "- Tree traces: " (count (:tree_traces s))
                  " (sum Δlogit=" (:tree_logit_sum s) ")")]))
