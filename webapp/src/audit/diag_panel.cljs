(ns audit.diag-panel
  "Reagent diagnostic studio for 50-iter Vibe APO decision models & examples.
   Powered by pure CLJC audit.diag-core, audit.diag-inputs, audit.nav-select."
  (:require [audit.diag-core :as dc]
            [audit.diag-inputs :as di]
            [audit.diag-schema :as ds]
            [audit.evidential-view :as ev]
            [audit.nav-select :as nav]
            [clojure.string :as str]))

(defn- fetch-json!
  [url on-ok]
  (when (exists? js/fetch)
    (-> (js/fetch url)
        (.then (fn [^js r] (when (.-ok r) (.json r))))
        (.then (fn [raw]
                 (when raw (on-ok (js->clj raw :keywordize-keys true)))))
        (.catch (fn [_] nil)))))

(defn load-diag-manifest!
  "Loads 50-iter Vibe APO bundles from data/apo_50iter_vibe/manifest.json."
  [app-state]
  (fetch-json!
   "./data/apo_50iter_vibe/manifest.json"
   (fn [manifest]
     (let [models (vec (:models manifest))]
       (swap! app-state assoc :diag-manifest models)
       (doseq [{:keys [id url]} models :when (and id url)]
         (fetch-json!
          (str "./" url)
          (fn [bundle]
            (swap! app-state
                   #(-> %
                        (assoc-in [:diag-bundles id] bundle)
                        (update :diag-model-id (fn [cur] (or cur id))))))))))))

(defn- read-bundle-file!
  [file on-loaded]
  (when (and file (exists? js/FileReader))
    (let [reader (js/FileReader.)]
      (set! (.-onload reader)
            (fn [^js ev]
              (try
                (let [p (js->clj (js/JSON.parse (.. ev -target -result))
                                 :keywordize-keys true)
                      id (or (get-in p [:meta :dataset_id])
                             (str/replace (.-name file) #"\.json$" ""))]
                  (on-loaded id p))
                (catch :default _ nil))))
      (.readAsText reader file))))

(defn- clickable-attrs [f]
  {:role "button" :tab-index 0 :on-click f
   :on-key-down #(when (#{"Enter" " "} (.-key %)) (.preventDefault %) (f))})

(defn- metric-box [label val]
  [:div.metric-box [:div.metric-label label] [:div.metric-val val]])

(defn- choice-pill [cls prefix txt win?]
  [:div.badge.diag-choice-pill {:class cls}
   (str prefix txt (when win? " (WINNER)"))])

(defn- criteria-view [nd win-side]
  [:div.diag-criteria
   [:div.mono.diag-formula
    (str "Formula: " (or (:formula nd) "—")
         (when (:temperature nd) (str " · T=" (:temperature nd))))]
   (when (seq (:pos nd))
     [:div
      (map-indexed (fn [i p] ^{:key (str "p-" i)}
                     [choice-pill "badge-tp" "+ " p (= win-side "pos")])
                   (:pos nd))
      (map-indexed (fn [i n] ^{:key (str "n-" i)}
                     [choice-pill "badge-fp" "- " n (= win-side "neg")])
                   (:neg nd))])
   (when (and (empty? (:pos nd)) (:pos_label nd))
     [:div
      [choice-pill "badge-tp" "+ " (:pos_label nd) (= win-side "pos")]
      [choice-pill "badge-fp" "- " (:neg_label nd) (= win-side "neg")]])
   [ev/irrel-criteria-pills nd]])

(defn- bundle-upload-btn [on-upload]
  [:label.btn.diag-upload-btn "Load Bundle JSON"
   [:input.sr-only {:type "file" :accept ".json,application/json"
                    :aria-label "Load decision bundle JSON file"
                    :on-change #(when-let [f (aget (.. % -target -files) 0)]
                                  (read-bundle-file! f on-upload)
                                  (set! (.. % -target -value) ""))}]])

(defn- model-metrics-strip [m n-trees]
  [:div.metrics-strip
   [metric-box "Test ROC-AUC"
    (str (dc/fmt-num (:v0_test_auc m) 4) " -> " (dc/fmt-num (:test_auc m) 4))]
   [metric-box "Test PR-AUC" (dc/fmt-num (:test_pr_auc m) 4)]
   [metric-box "Test F1" (dc/fmt-num (:test_f1 m) 4)]
   [metric-box "Policy Nodes" (str (:v0_nodes m) " -> " (:final_nodes m))]
   [metric-box "Residual Trees" (str n-trees)]
   [metric-box "CEL Exact Diff" (str (or (:cel_diff m) 0))]])

(defn- model-banner
  [bundles active-id view on-select-model on-upload]
  (let [m (:meta view)
        opts (mapv (fn [[k b]] [k (or (get-in b [:meta :title]) (name k))])
                   (sort-by first bundles))]
    [:section.panel-card {:aria-label "Decision Model Diagnostics Summary"}
     [:div.panel-header
      [:h2.panel-title (str "Decision Model Diagnostics · " (or (:title m) active-id))]
      [:div.header-meta
       [nav/adaptive-choice {:id "diag-model-select" :label "Model"
                             :options opts :value active-id
                             :on-change on-select-model}]
       [bundle-upload-btn on-upload]]]
     [model-metrics-strip m (count (:residual_trees view))]]))

(defn- tree-edge-svg [p q ea lbl]
  (when (and p q)
    (let [cx #(+ 22 (* % 150) 69) cy #(+ 18 (* % 102) 27)]
      [:g
       [:line {:x1 (cx (:x p)) :y1 (+ (cy (:y p)) 27)
               :x2 (cx (:x q)) :y2 (- (cy (:y q)) 27)
               :stroke (if ea "#81c995" "#5f6368")
               :stroke-width (if ea 3 1.4)
               :stroke-dasharray (when-not ea "3,2")}]
       [:text {:x (/ (+ (cx (:x p)) (cx (:x q))) 2)
               :y (- (/ (+ (cy (:y p)) (cy (:y q))) 2) 2)
               :fill (if ea "#81c995" "#9aa0a6")
               :font-size 11 :font-family "monospace" :text-anchor "middle"} lbl]])))

(defn- node-colors [nd act? sel?]
  (let [leaf? (:leaf? nd) neg-d? (neg? (or (:delta nd) 0))]
    {:fill (cond sel? "#294777"
                 leaf? (if neg-d? "#5c1916" "#1b3d28")
                 act? "#1f3760" :else "#1d2024")
     :stroke (cond sel? "#abc7ff" act? "#81c995"
                   leaf? (if neg-d? "#f28b82" "#81c995") :else "#5f6368")}))

(defn- node-labels [nd]
  (if (:leaf? nd)
    [(str "Leaf #" (:id nd) " (n=" (:n_samples nd) ")")
     (str "Δlg " (dc/fmt-num (:delta nd) 4))]
    (let [f (str (or (:feature nd) ""))]
      [(subs f 0 (min 18 (count f))) (str "<= " (dc/fmt-num (:threshold nd) 4))])))

(defn- tree-node-selected? [nd tree-idx target]
  (if (map? target)
    (and (= tree-idx (:tree_idx target)) (= (:id nd) (:tree_node_id target)))
    (and (not (:leaf? nd)) (= target (:feature nd)))))

(defn- tree-node-svg [nd tree-idx act-set target judgments on-pick]
  (let [cx (+ 22 (* (:x nd) 150) 69) cy (+ 18 (* (:y nd) 102) 27)
        leaf? (:leaf? nd) f (str (or (:feature nd) ""))
        act? (contains? act-set (:id nd))
        sel? (tree-node-selected? nd tree-idx target)
        {:keys [fill stroke]} (node-colors nd act? sel?)
        [l1 l2] (node-labels nd)
        payload (assoc (select-keys nd [:leaf? :feature :threshold :n_samples :delta])
                       :tree_idx tree-idx :tree_node_id (:id nd))]
    [:g (assoc (clickable-attrs #(on-pick payload)) :style {:cursor "pointer"})
     [:title (if leaf? l2 (get-in judgments [f :question] f))]
     [:rect {:x (- cx 69) :y (- cy 27) :width 138 :height 54 :rx 8
             :fill fill :stroke stroke :stroke-width (if (or act? sel?) 2.5 1.2)}]
     [:text {:x cx :y (- cy 10) :fill "#e2e2e9" :font-size 11
             :font-family "monospace" :font-weight 600 :text-anchor "middle"} l1]
     [:text {:x cx :y (+ cy 6) :fill "#c4c6d0" :font-size 10.5
             :font-family "monospace" :text-anchor "middle"} l2]]))

(defn- tree-svg-body [lay tree-idx act-set target judgments on-pick]
  (let [by-id (into {} (map (juxt :id identity)) (:nodes lay))]
    [:div {:style {:overflow-x "auto"}}
     [:svg {:width (:width lay) :height (:height lay)
            :viewBox (str "0 0 " (:width lay) " " (:height lay))}
      (for [nd (:nodes lay) :when (not (:leaf? nd))]
        ^{:key (str "eg-" (:id nd))}
        [:g
         [tree-edge-svg nd (get by-id (:left nd))
          (and (act-set (:id nd)) (act-set (:left nd))) "<= t"]
         [tree-edge-svg nd (get by-id (:right nd))
          (and (act-set (:id nd)) (act-set (:right nd))) "> t"]])
      (for [nd (:nodes lay)]
        ^{:key (str "n-" (:id nd))}
        [tree-node-svg nd tree-idx act-set target judgments on-pick])]]))

(defn- decision-tree-section [view {:keys [tree-idx diag-node]} trace on-update]
  (let [trees (:residual_trees view)
        idx (min (or tree-idx 0) (max 0 (dec (count trees))))
        lay (some-> (get trees idx) dc/tree-layout)
        act-set (into (if trace #{(:leaf_id trace)} #{}) (map :node (:path trace)))
        judgments (dc/normalize-judgments (:final_policy view))]
    [:section.panel-card {:aria-label "Interactive SVG Decision Tree"}
     [:div.panel-header
      [:h2.panel-title "Decision Tree & Clickable Node Inspector"]
      [nav/adaptive-choice
       {:id "diag-tree-select" :label "Tree"
        :options (mapv (fn [i] [i (str "Tree #" (inc i))]) (range (count trees)))
        :value idx :on-change #(on-update :tree-idx %)}]]
     (when lay
       [tree-svg-body lay idx act-set diag-node judgments
        #(on-update :diag-node %)])]))

(defn- upstream-children-view [children on-select]
  (when (seq children)
    [:div.diag-subblock
     [:h3.diag-subhead (str "Upstream Child Inputs (" (count children) ")")]
     [:div.panels-grid
      (for [c children]
        ^{:key (:node_id c)}
        [:article.schema-card.diag-clickable
         (clickable-attrs #(on-select (:node_id c)))
         [:div.schema-card-head
          [:span.mono (:node_id c)]
          [:div.header-meta [:span.badge (:modality c)]
           (when (number? (:score c))
             [:span.badge.mono (str (dc/fmt-num (:score c) 3) " / med "
                                    (dc/fmt-num (:train_median c) 3))])
           [ev/relevance-badge c]]]
         [:div.diag-q (:question c)]
         [criteria-view c (:pole_side c)]])]]))

(defn- branch-inputs-view [branches on-select]
  (when (seq branches)
    [:div.diag-subblock
     [:h3.diag-subhead "Tree Branch Inputs (Root -> Selected Node)"]
     [:div.diag-branch-list
      (for [b branches]
        ^{:key (str (:node b) "-" (:feature b))}
        [:div.diag-branch-step.diag-clickable
         (clickable-attrs #(on-select (:feature b)))
         [:span.mono (str "#" (:node b) " " (:feature b) " " (:direction b)
                          " " (dc/fmt-num (:threshold b) 4))]
         [:span.badge (:modality b)]
         (when (number? (:score b))
           [:span.badge.mono (str "score=" (dc/fmt-num (:score b) 3))])
         [:div.diag-muted (:question b)]])]]))

(defn- quadrants-strip [quads]
  [:div.metrics-strip.diag-mt
   (for [[k lbl] di/quadrant-specs]
     ^{:key k}
     [metric-box lbl (str "n=" (get-in quads [k :count] 0) " · pos="
                          (dc/fmt-num (get-in quads [k :gold_pos_rate]) 2))])])

(defn- inspector-header-badges [spec]
  [:div.schema-card-head
   [:span.mono.diag-node-title (:node_id spec)]
   [:div.header-meta
    [:span.badge (name (or (:target_type spec) :judgment))]
    (when (:modality spec) [:span.badge (:modality spec)])
    (when (:channel_desc spec) [:span.badge (:channel_desc spec)])
    (when (number? (:threshold spec))
      [:span.badge.mono (str "thr <= " (dc/fmt-num (:threshold spec) 4))])
    (when (number? (:delta spec))
      [:span.badge.mono (str "Δlogit " (dc/fmt-num (:delta spec) 4))])]])

(defn- inspector-loo-and-splits [spec]
  [:div
   (when-let [l (:loo_audit spec)]
     [:div.header-meta.diag-mt
      [:span.badge.badge-tp (str "LOO Rank #" (:rank l))]
      [:span.badge.mono (str "ΔLL " (dc/fmt-num (:delta_test_log_loss l) 5))]
      [:span.badge.mono (str "ΔAUC " (dc/fmt-num (:delta_test_roc_auc l) 5))]
      [:span.badge.mono (str "Flips " (:n_flips_test l)
                             " (+" (:rescued l) "/-" (:hurt l) ")")]])
   (when (seq (:split_usages spec))
     [:div.header-meta.diag-mt
      [:span.diag-muted "Split usage:"]
      (for [u (take 8 (:split_usages spec))]
        ^{:key (str (:tree_idx u) "-" (:tree_node_id u))}
        [:span.badge.mono (str "T" (inc (:tree_idx u)) "#" (:tree_node_id u)
                               " <= " (dc/fmt-num (:threshold u) 3))])])])

(defn- node-input-inspector [spec on-select]
  (when spec
    [:div.diag-inspector
     [inspector-header-badges spec]
     (when (:question spec) [:div.diag-q (:question spec)])
     (when (number? (:score spec)) [ev/evidential-bar spec])
     [criteria-view spec (:pole_side spec)]
     [inspector-loo-and-splits spec]
     [branch-inputs-view (:branch_inputs spec) on-select]
     [upstream-children-view (:upstream_children spec) on-select]
     (when-let [ev (seq (:training_evidence spec))]
       [:div.diag-subblock [:h3.diag-subhead "Training Evidence"]
        [:pre.diag-pre (pr-str ev)]])
     (when-let [q (get-in spec [:node_2x2 :quadrants])] [quadrants-strip q])]))

(defn- loo-table-row [r nid on-select]
  [:tr (assoc (clickable-attrs #(on-select (:node_id r)))
              :class (when (= (:node_id r) nid) "row-selected"))
   [:td.mono (str "#" (:rank r))] [:td.mono (:node_id r)]
   [:td [:span.badge (:kind r)]]
   [:td.mono (dc/fmt-num (:delta_test_log_loss r) 5)]
   [:td.mono (dc/fmt-num (:delta_test_roc_auc r) 5)]
   [:td.mono (dc/fmt-num (:delta_test_f1 r) 4)]
   [:td.mono (str (:n_flips_test r) " (+" (:rescued r) "/-" (:hurt r) ")")]])

(defn- node-diag-drawer [bundle view sel-target sample on-select]
  (let [loo (:loo_audit view)
        target (or sel-target (:node_id (first loo)))
        spec (when target (dc/node-input-spec bundle target sample))
        active-nid (if (map? target) (:feature target) target)]
    [:section.panel-card {:aria-label "Node Input Inspector and LOO Diagnostics"}
     [:div.panel-header
      [:h2.panel-title "Node Input Inspector · 2x2 Quadrants & LOO Audit"]]
     [node-input-inspector spec on-select]
     [:div.table-container.diag-mt {:style {:max-height "220px"}}
      [:table.audit-table
       [:thead [:tr [:th "Rank"] [:th "Node"] [:th "Kind"] [:th "ΔLL"]
                [:th "ΔAUC"] [:th "ΔF1"] [:th "Flips"]]]
       (into [:tbody]
             (for [r (take 25 loo)]
               ^{:key (:node_id r)} [loo-table-row r active-nid on-select]))]]]))

(defn- sample-contribs-table [contribs on-select]
  (when (seq contribs)
    [:div.table-container.diag-mt {:style {:max-height "210px"}}
     [:table.audit-table
      [:thead [:tr [:th "Node"] [:th "Score"] [:th "Med"] [:th "Logit Δ"]
               [:th "Ablation Δ"] [:th "Question"]]]
      (into [:tbody]
            (for [c (di/sorted-contributions contribs 12)]
              ^{:key (:node_id c)}
              [:tr (clickable-attrs #(on-select (:node_id c)))
               [:td.mono (:node_id c) " " [ev/relevance-badge c]]
               [:td.mono (dc/fmt-num (:score c) 3)]
               [:td.mono (dc/fmt-num (:train_median c) 3)]
               [:td.mono (dc/fmt-num (:linear_logit_contrib c) 3)]
               [:td.mono (dc/fmt-num (:ablation_delta_logit c) 3)]
               [:td (:question c)]]))]]))

(defn- sample-rubrics-view [rubrics]
  (when (seq rubrics)
    [:div.diag-subblock
     [:h3.diag-subhead "Rubric Roll-ups & Plugged Formulas"]
     [:div.panels-grid
      (for [rb rubrics]
        ^{:key (:node_id rb)}
        [:article.schema-card
         [:div.schema-card-head
          [:span.mono (:node_id rb)]
          [:span.badge.mono (str (dc/fmt-num (:score rb) 3)
                                 " (med " (dc/fmt-num (:train_median rb) 3) ")")]]
         [:div.diag-q (:question rb)]
         [:div.mono.diag-formula (:plugged_formula rb)]])]]))

(defn- sample-detail-card [ex on-select-node]
  (when ex
    [:div.diag-example-body
     [:div.header-meta
      [:span.badge (str "Row #" (:row_idx ex))]
      [:span.badge.mono (str "id=" (:native_id ex))]
      (when (:content_hash ex) [:span.badge.mono (str "sha=" (:content_hash ex))])
      [:span.badge {:class (if (#{"TP" "TN"} (:status ex)) "badge-tp" "badge-fp")}
       (str (:status ex) " · " (:verdict ex))]
      [:span.badge.mono (str "p=" (dc/fmt-num (:prob ex) 4)
                             " · tau=" (dc/fmt-num (:tau ex) 3))]
      (for [sl (:sublabels ex)] ^{:key sl} [:span.badge.badge-fn sl])]
     [:blockquote.diag-sample-text (or (:sample_text ex) "(redacted)")]
     [sample-rubrics-view (:rubric_answers ex)]
     [sample-contribs-table (:contributions ex) on-select-node]]))

(defn- example-reader-section [slice {:keys [sample-status sample-query]} on-update]
  (let [{:keys [filtered idx sample]} slice
        opts (di/sample-picker-options filtered dc/fmt-num)]
    [:section.panel-card {:aria-label "Locked-Test Example Reader"}
     [:div.panel-header
      [:h2.panel-title (str "Locked-Test Example Reader (" (count filtered) ")")]
      [:div.header-meta
       [nav/adaptive-choice {:id "diag-sample-status" :options di/status-filter-options
                             :value (or sample-status "ALL")
                             :on-change #(do (on-update :sample-status %)
                                             (on-update :sample-idx 0))}]
       [:input.filter-select
        {:type "search" :aria-label "Search examples by id, text, or sublabel"
         :placeholder "Search id/text/sublabel..." :value (or sample-query "")
         :on-change #(do (on-update :sample-query (.. % -target -value))
                         (on-update :sample-idx 0))}]
       (when (seq opts)
         [nav/adaptive-choice {:id "diag-sample-pick" :label "Sample" :options opts
                               :value idx :on-change #(on-update :sample-idx %)}])]]
     [sample-detail-card sample #(on-update :diag-node %)]]))

(defn- fp-fn-sample-card [s]
  [:article.schema-card
   [:div.schema-card-head
    [:span.mono (str "Row " (:row_idx s) " · " (:native_id s))]
    [:span.badge.mono (str "p=" (dc/fmt-num (:prob s) 3))]]
   (when (seq (:sublabels s))
     [:div.header-meta
      (for [sl (:sublabels s)] ^{:key sl} [:span.badge.badge-fn sl])])
   [:div.diag-sample-snippet (or (:sample_text s) "(redacted)")]
   (when (seq (:top_drivers s))
     [:div.mono.diag-muted (str "Drivers: " (di/format-top-drivers (:top_drivers s)))])
   (when (seq (:active_tree_path s))
     [:div.mono.diag-muted (str "Path: " (pr-str (:active_tree_path s)))])])

(defn- vibe-diagnosis-box [vd]
  (when vd
    [:div.diag-subblock
     (when (:refinement_rationale vd) [:p (:refinement_rationale vd)])
     (when (seq (:fp_root_causes vd))
       [:div.diag-muted (str "FP causes: " (str/join " | " (:fp_root_causes vd)))])
     (when (seq (:fn_root_causes vd))
       [:div.diag-muted (str "FN causes: " (str/join " | " (:fn_root_causes vd)))])
     (when-let [pr-ref (:proposed_refinement vd)]
       [:div.mono.diag-formula
        (str "Proposed: " (di/format-proposed-refinement pr-ref))])]))

(defn- vibe-fp-fn-section [view {:keys [vibe-idx]} on-update]
  (when-let [tl (seq (:fp_fn_timeline view))]
    (let [tv (vec tl) idx (min (or vibe-idx 0) (dec (count tv))) it (nth tv idx)]
      [:section.panel-card {:aria-label "Per-Iteration FP/FN and Vibe Diagnosis"}
       [:div.panel-header
        [:h2.panel-title "Per-Iteration FP/FN Original-Datapoint Timeline"]
        [nav/adaptive-choice {:id "diag-vibe-iter" :label "Iter" :value idx
                              :options (di/vibe-iter-options tv)
                              :on-change #(on-update :vibe-idx %)}]]
       [:div.header-meta
        [:span.badge (str (:op it) " -> " (:target it))]
        [:span.badge (if (:accepted it) "ACCEPTED" "REJECTED")]
        [:span.badge.badge-fp (str "Train FP: " (:n_fp_train it))]
        [:span.badge.badge-fn (str "Train FN: " (:n_fn_train it))]
        [:span.badge (str "Judge: " (or (:judge_model it) "vibe"))]]
       [vibe-diagnosis-box (:vibe_diagnosis it)]
       [:div.panels-grid.diag-mt
        [:div [:h3.diag-subhead "FP Train Examples"] (for [s (:fp_samples it)] ^{:key (str "FP-" (:row_idx s))} [fp-fn-sample-card s])]
        [:div [:h3.diag-subhead "FN Train Examples"] (for [s (:fn_samples it)] ^{:key (str "FN-" (:row_idx s))} [fp-fn-sample-card s])]]])))

(defn- policy-card [id nd tag on-select]
  [:article.schema-card.diag-clickable (clickable-attrs #(on-select id))
   [:div.schema-card-head
    [:span.mono id]
    [:div.header-meta (when tag [:span.badge.badge-tp tag])
     [:span.badge (:kind nd)] [:span.badge (:modality nd)]]]
   [:div.diag-q (:question nd)]
   [criteria-view nd nil]])

(defn- policy-diff-grid [diff on-sel]
  [:div
   [:div.header-meta.diag-mb
    [:span.badge.badge-tp (str "+" (count (:added diff)) " Added")]
    [:span.badge.badge-fn (str "~" (count (:modified diff)) " Modified")]
    [:span.badge.badge-fp (str "-" (count (:removed diff)) " Removed")]]
   [:div.panels-grid
    (for [n (:added diff)] ^{:key (str "ADD-" (:node_id n))} [policy-card (:node_id n) n "ADDED" on-sel])
    (for [m (:modified diff)] ^{:key (str "MOD-" (:node_id m))} [policy-card (:node_id m) (:after m) "MOD" on-sel])]])

(defn- policy-section [view {:keys [pol-tab]} on-update]
  (let [tab (or pol-tab :final)
        v0 (dc/normalize-judgments (:v0_policy view))
        fin (dc/normalize-judgments (:final_policy view))
        on-sel #(on-update :diag-node %)]
    [:section.panel-card {:aria-label "Original vs Final Policy"}
     [:div.panel-header
      [:h2.panel-title (str "Policy Specification · v0 (" (count v0)
                            ") vs Final (" (count fin) ")")]
      [nav/adaptive-choice {:id "diag-pol-tab" :value tab :on-change #(on-update :pol-tab %)
                            :options [[:final "Final"] [:original "Original (v0)"] [:diff "Diff"]]}]]
     (if (= tab :diff)
       [policy-diff-grid (:policy_diff view) on-sel]
       [:div.panels-grid
        (let [jm (if (= tab :original) v0 fin)]
          (for [id (sort (keys jm))]
            ^{:key id} [policy-card id (dc/node-criteria id (get jm id)) nil on-sel]))])]))

(defn diag-studio
  "Top-level Reagent studio for inspecting decision model collections."
  [{:keys [bundles active-id state on-select-model on-update-state on-upload]}]
  (if-let [bundle (get bundles (or active-id (first (sort (keys bundles)))))]
    (let [bid (or active-id (first (sort (keys bundles))))
          view (dc/build-dataset-view bundle)
          slice (di/active-sample-slice view state)
          mres (ds/validate-bundle bundle)]
      [:div
       [model-banner bundles bid view on-select-model on-upload]
       [:div.header-meta {:style {:margin-bottom "8px"}}
        [:span.badge {:class (if (:ok? mres) "badge-tp" "badge-fp")}
         (str "Malli v" (:schema-version mres) ": " (if (:ok? mres) "VALID (0 errors)" (str (:error-count mres) " errors")))]]
       [decision-tree-section view state (:trace slice) on-update-state]
       [node-diag-drawer bundle view (:diag-node state) (:sample slice) #(on-update-state :diag-node %)]
       [example-reader-section slice state on-update-state]
       [vibe-fp-fn-section view state on-update-state]
       [policy-section view state on-update-state]])
    [:section.panel-card [:div.panel-header [:h2.panel-title "Decision Model Diagnostics"] [bundle-upload-btn on-upload]]
     [:p "Loading 50-iter Vibe APO bundles, or load any bundle JSON above."]]))

(defn diag-tab-view
  "Thin tab wrapper connecting app-state atom to diag-studio."
  [app-state sync-route-meta!]
  (let [s @app-state]
    [:main
     [diag-studio
      {:bundles (:diag-bundles s) :active-id (:diag-model-id s) :state (:diag-state s)
       :on-select-model #(do (swap! app-state assoc :diag-model-id % :diag-state {})
                             (sync-route-meta! true))
       :on-upload (fn [id bundle]
                    (swap! app-state #(-> % (assoc-in [:diag-bundles id] bundle)
                                          (assoc :diag-model-id id :diag-state {})))
                    (sync-route-meta! true))
       :on-update-state #(swap! app-state assoc-in [:diag-state %1] %2)}]]))
