(ns audit.diag-inputs
  "Pure CLJC provenance helpers for decision-node inputs, prompt-criteria audit
   rows, locked-test example filtering, and human-readable policy outlines."
  (:require [clojure.string :as str]))

(def modality-channel-map
  {"img" "Image embedding channel (X_img)"
   "txt" "Text embedding channel (X_txt)"
   "mm" "Multimodal joint embedding channel (X_mm)"
   "img_minus_txt" "Cross-modal delta channel (X_img - X_txt)"
   "dag" "Upstream rubric children (DAG)"})

(defn modality-channel-desc
  "Returns a human-readable channel description for a modality string."
  [modality]
  (get modality-channel-map (or modality "dag")
       (str "Channel (" (or modality "unknown") ")")))

(defn- normalize-judgments
  [policy]
  (into {} (map (fn [[k v]] [(name k) v])) (:judgments policy)))

(defn- node-base-criteria
  [nid node]
  (let [agg (:child_agg node)]
    {:node_id nid
     :kind (or (:kind node) "leaf")
     :modality (or (:modality node) "dag")
     :channel_desc (modality-channel-desc (:modality node))
     :question (or (:question node) nid)
     :semantic_label (or (:semantic_label node) "")
     :formula (or (:formula node) (some-> agg :op (str "(children)")) "—")
     :temperature (:temperature node)
     :pos (vec (:pos node))
     :neg (vec (:neg node))
     :irrel (vec (:irrel node))
     :relevance_node (:relevance_node node)
     :pos_label (:pos_label node)
     :neg_label (:neg_label node)
     :children (vec (:children node))
     :child_agg agg
     :training_evidence (:training_evidence node)}))

(defn- clamp01
  [x]
  (-> (double x) (max 0.0) (min 1.0)))

(defn evidential-triplet
  "Computes evidential {:p :r :u :b :d} and long-key aliases from a row map,
   preserving b + d + u = 1 and r = 1 - u."
  [row]
  (when-let [raw-p (or (:score row) (:p row))]
    (when (number? raw-p)
      (let [p (clamp01 raw-p)
            raw-u (or (:uncertainty row) (:u row))
            r (clamp01 (or (:relevance row) (:r row)
                           (when (number? raw-u) (- 1.0 (double raw-u)))
                           1.0))
            u (- 1.0 r)
            b (if (number? (:belief row)) (clamp01 (:belief row)) (* r p))
            d (if (number? (:disbelief row))
                (clamp01 (:disbelief row))
                (* r (- 1.0 p)))]
        {:p p :r r :u u :b b :d d
         :relevance r :uncertainty u :belief b :disbelief d}))))

(defn- row-evidential-fields
  [row]
  (select-keys (evidential-triplet row)
               [:relevance :uncertainty :belief :disbelief]))

(defn- resolve-pole
  [node score med]
  (when (and (number? score) (number? med))
    (let [side (if (>= (double score) (double med)) "pos" "neg")
          kind (:kind node)]
      {:side side
       :text (cond
               (= kind "positive_description")
               (or (first (get node (keyword side))) side)
               (= kind "contrastive_head")
               (or (get node (if (= side "pos") :pos_label :neg_label)) side)
               :else (if (= side "pos") "Above median" "Below median"))})))

(defn upstream-child-inputs
  "Resolves direct upstream children of a rubric with criteria and sample scores."
  [node judgments sample-by-id]
  (mapv (fn [cid]
          (let [cnd (get judgments cid {})
                row (get sample-by-id cid)
                sc (:score row)
                pole (resolve-pole cnd sc (or (:train_median row) 0.5))]
            (merge (node-base-criteria cid cnd)
                   {:score sc :train_median (:train_median row)
                    :pole_side (:side pole) :winning_pole (:text pole)
                    :linear_logit_contrib (:linear_logit_contrib row)
                    :ablation_delta_logit (:ablation_delta_logit row)}
                   (row-evidential-fields row))))
        (:children node)))

(defn tree-node-path
  "Returns root-to-node split steps for any node id (split or leaf) in `tree`."
  [tree target-id]
  (let [L (vec (:children_left tree))
        R (vec (:children_right tree))
        feats (vec (:feature_names tree))
        thrs (vec (:threshold tree))]
    (letfn [(dfs [idx acc]
              (cond
                (or (neg? idx) (>= idx (count L))) nil
                (= idx target-id) acc
                :else
                (let [step {:node idx :feature (nth feats idx "")
                            :threshold (nth thrs idx 0.0)}]
                  (or (dfs (nth L idx -1) (conj acc (assoc step :direction "LEFT (<=)")))
                      (dfs (nth R idx -1) (conj acc (assoc step :direction "RIGHT (>)")))))))]
      (if (and (seq L) (number? target-id))
        (or (dfs 0 []) [])
        []))))

(defn split-usages-for-node
  "Lists all residual-tree split nodes that branch on `node-id`."
  [trees node-id]
  (vec
   (for [[ti tr] (map-indexed vector trees)
         [ni feat] (map-indexed vector (:feature_names tr))
         :when (and (= feat node-id)
                    (not (neg? (nth (:children_left tr) ni -1))))]
     {:tree_idx ti
      :tree_node_id ni
      :threshold (nth (:threshold tr) ni 0.0)
      :n_samples (nth (:n_samples_node tr) ni 0)})))

(defn- enrich-branch-inputs
  [path judgments sample-by-id]
  (mapv (fn [st]
          (let [fid (:feature st)
                nd (get judgments fid {})
                row (get sample-by-id fid)]
            (merge st
                   (select-keys (node-base-criteria fid nd)
                                [:kind :modality :channel_desc :question :formula])
                   {:score (:score row)
                    :train_median (:train_median row)})))
        path))

(defn- index-by-node-id
  [rows]
  (into {} (map (juxt :node_id identity)) rows))

(defn- judgment-input-spec
  [bundle node-id sample-by-id]
  (let [j1 (normalize-judgments (:final_policy bundle))
        j0 (normalize-judgments (:v0_policy bundle))
        nd (get j1 node-id (get j0 node-id {}))
        row (get sample-by-id node-id)
        pole (resolve-pole nd (:score row) (or (:train_median row) 0.5))]
    (merge (node-base-criteria node-id nd)
           {:target_type :judgment
            :in_v0? (contains? j0 node-id) :in_final? (contains? j1 node-id)
            :score (:score row) :train_median (:train_median row)
            :pole_side (:side pole) :winning_pole (:text pole)
            :linear_logit_contrib (:linear_logit_contrib row)
            :ablation_delta_logit (:ablation_delta_logit row)
            :upstream_children (upstream-child-inputs nd j1 sample-by-id)
            :split_usages (split-usages-for-node (:residual_trees bundle) node-id)
            :node_2x2 (get (index-by-node-id (:node_2x2 bundle)) node-id)
            :loo_audit (get (index-by-node-id (:loo_audit bundle)) node-id)}
           (row-evidential-fields row))))

(defn- tree-target-input-spec
  [bundle {:keys [tree_idx tree_node_id leaf? feature threshold n_samples delta]}
   sample-by-id]
  (let [tidx (or tree_idx 0)
        tr (get (vec (:residual_trees bundle)) tidx)
        j1 (normalize-judgments (:final_policy bundle))
        b-ins (enrich-branch-inputs (when tr (tree-node-path tr tree_node_id))
                                    j1 sample-by-id)
        common {:tree_idx tidx :tree_node_id tree_node_id
                :n_samples n_samples :delta delta :branch_inputs b-ins}]
    (if leaf?
      (assoc common
             :target_type :tree_leaf :eta (:eta tr)
             :node_id (str "tree#" (inc tidx) ":leaf#" tree_node_id)
             :channel_desc "Decision tree leaf (path of upstream splits)"
             :formula (str "eta * delta = " (:eta tr) " * leaf -> " delta))
      (merge (judgment-input-spec bundle feature sample-by-id)
             common {:target_type :tree_split :threshold threshold}))))

(defn node-input-spec
  "Returns exact input provenance, formula, upstream children, prompts/criteria,
   and diagnostics for a judgment node ID string or a tree node target map."
  ([bundle target] (node-input-spec bundle target nil))
  ([bundle target sample]
   (let [s-map (into {} (map (juxt :node_id identity)) (:contributions sample))]
     (cond
       (map? target)
       (tree-target-input-spec bundle target s-map)
       (and (string? target) (not (str/blank? target)))
       (judgment-input-spec bundle target s-map)
       :else nil))))

(defn sample-status-bucket
  "Normalizes a sample's status/verdict into TP/TN/FP/FN/ABSTAIN."
  [ex]
  (let [v (str/upper-case (str (or (:verdict ex) "")))
        s (str/upper-case (str (or (:status ex) "")))]
    (if (str/includes? v "ABSTAIN") "ABSTAIN" s)))

(defn filter-samples
  "Filters locked-test samples by status bucket (ALL/TP/TN/FP/FN/ABSTAIN) & query."
  [samples status-filter query]
  (let [sf (str/upper-case (str (or status-filter "ALL")))
        q (str/lower-case (str/trim (str (or query ""))))]
    (filterv
     (fn [ex]
       (and (or (= sf "ALL") (= sf (sample-status-bucket ex)))
            (or (str/blank? q)
                (str/includes? (str/lower-case (str (:native_id ex))) q)
                (str/includes? (str/lower-case (str (:sample_text ex))) q)
                (str/includes? (str/lower-case (str/join " " (:sublabels ex))) q))))
     samples)))

(defn policy-outline
  "Builds a human-readable grouped outline of a policy by judgment kind."
  [policy]
  (let [jm (normalize-judgments policy)
        rows (mapv (fn [id] (node-base-criteria id (get jm id))) (sort (keys jm)))]
    {:policy_id (:policy_id policy)
     :version (:version policy)
     :description (:description policy)
     :total (count rows)
     :rubrics (filterv #(= "rubric" (:kind %)) rows)
     :prompts (filterv #(= "positive_description" (:kind %)) rows)
     :heads (filterv #(= "contrastive_head" (:kind %)) rows)
     :other (filterv #(not (#{"rubric" "positive_description" "contrastive_head"}
                            (:kind %))) rows)}))

(def status-filter-options
  [["ALL" "ALL"] ["TP" "TP"] ["TN" "TN"]
   ["FP" "FP"] ["FN" "FN"] ["ABSTAIN" "ABSTAIN"]])

(def quadrant-specs
  [[:pos_high_conf "Pos High"] [:pos_low_conf "Pos Low"]
   [:neg_high_conf "Neg High"] [:neg_low_conf "Neg Low"]])

(defn- abs-val
  [x]
  (let [v (double (or x 0.0))]
    (if (neg? v) (- v) v)))

(defn sorted-contributions
  "Returns top `limit` contributions ordered by absolute linear_logit_contrib."
  [contribs limit]
  (->> contribs
       (sort-by #(abs-val (:linear_logit_contrib %)) >)
       (take limit)
       vec))

(defn format-top-drivers
  "Formats top error-driver nodes for an FP/FN sample into a concise string."
  [drivers]
  (str/join ", "
            (map (fn [d]
                   (str (:node_id d) "=" (or (:score d) "—")))
                 (take 3 drivers))))

(defn format-proposed-refinement
  "Formats a Vibe proposed_refinement map or string into readable text."
  [pr-ref]
  (if (map? pr-ref)
    (str (:action pr-ref) " -> " (:target_rubric pr-ref)
         (when (:question pr-ref) (str " (" (:question pr-ref) ")")))
    (str pr-ref)))

(defn active-sample-slice
  "Resolves filtered samples, clamped index, active sample, and active tree trace."
  [view {:keys [sample-status sample-query sample-idx tree-idx]}]
  (let [filtered (filter-samples (:samples view) sample-status sample-query)
        idx (min (or sample-idx 0) (max 0 (dec (count filtered))))
        ex (get filtered idx)
        trace (get (:tree_traces ex) (or tree-idx 0))]
    {:filtered filtered :idx idx :sample ex :trace trace}))

(defn sample-picker-options
  "Builds [[idx label] ...] options for the locked-test sample selector."
  [filtered fmt-fn]
  (mapv (fn [i]
          (let [s (nth filtered i)]
            [i (str "#" (:row_idx s) " [" (:status s) "] p="
                    (fmt-fn (:prob s) 3))]))
        (range (count filtered))))

(defn vibe-iter-options
  "Builds [[idx label] ...] options for the per-iteration Vibe timeline."
  [tv]
  (mapv (fn [i] [i (str "Iter " (:iteration (nth tv i)))]) (range (count tv))))


