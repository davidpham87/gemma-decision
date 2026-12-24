(ns audit.diag-panel
  "Reagent diagnostic panel for collections of decision models + examples.
   Powered by shared pure CLJC audit.diag-core and audit.nav-select."
  (:require [audit.diag-core :as dc]
            [audit.nav-select :as nav]))

(defn- metric-box
  [label val]
  [:div.metric-box [:div.metric-label label] [:div.metric-val val]])

(defn- choice-pill
  [cls prefix txt win?]
  [:div.badge {:class cls :style {:display "block" :margin-top "3px"}}
   (str prefix txt (when win? " (WINNER)"))])

(defn- criteria-view
  [nd win-side]
  [:div {:style {:margin-top "0.35rem"}}
   [:div.mono {:style {:font-size "0.75rem" :color "var(--text-muted)"}}
    (str "Formula: " (or (:formula nd) "—"))]
   (when (seq (:pos nd))
     [:div
      (for [p (:pos nd)] ^{:key (str "p-" p)}
        [choice-pill "badge-tp" "+ " p (= win-side "pos")])
      (for [n (:neg nd)] ^{:key (str "n-" n)}
        [choice-pill "badge-fp" "- " n (= win-side "neg")])])
   (when (and (empty? (:pos nd)) (:pos_label nd))
     [:div
      [choice-pill "badge-tp" "+ " (:pos_label nd) (= win-side "pos")]
      [choice-pill "badge-fp" "- " (:neg_label nd) (= win-side "neg")]])])

(defn- model-banner
  [bundles active-id view on-select-model]
  (let [m (:meta view)
        opts (mapv (fn [[k b]] [k (or (get-in b [:meta :title]) (name k))])
                   (sort-by first bundles))]
    [:section.panel-card {:aria-label "Decision Model Diagnostics Summary"}
     [:div.panel-header
      [:h2.panel-title (str "Decision Model Diagnostics · " (or (:title m) active-id))]
      [nav/adaptive-choice {:id "diag-model-select" :label "Model"
                            :options opts :value active-id
                            :on-change on-select-model}]]
     [:div.metrics-strip
      [metric-box "Test ROC-AUC"
       (str (dc/fmt-num (:v0_test_auc m) 4) " -> " (dc/fmt-num (:test_auc m) 4))]
      [metric-box "Test PR-AUC" (dc/fmt-num (:test_pr_auc m) 4)]
      [metric-box "Test F1" (dc/fmt-num (:test_f1 m) 4)]
      [metric-box "Policy Nodes" (str (:v0_nodes m) " -> " (:final_nodes m))]
      [metric-box "Residual Trees" (str (count (:residual_trees view)))]
      [metric-box "CEL Exact Diff" (str (or (:cel_diff m) 0))]]]))

(defn- tree-edge-svg
  [p q ea lbl]
  (let [cx #(+ 22 (* % 150) 69)
        cy #(+ 18 (* % 102) 27)]
    [:g {:key (str "e-" (:id p) "-" (:id q))}
     [:line {:x1 (cx (:x p)) :y1 (+ (cy (:y p)) 27)
             :x2 (cx (:x q)) :y2 (- (cy (:y q)) 27)
             :stroke (if ea "#81c995" "#5f6368")
             :stroke-width (if ea 3 1.4)
             :stroke-dasharray (when-not ea "3,2")}]
     [:text {:x (/ (+ (cx (:x p)) (cx (:x q))) 2)
             :y (- (/ (+ (cy (:y p)) (cy (:y q))) 2) 2)
             :fill (if ea "#81c995" "#9aa0a6")
             :font-size 11 :font-family "monospace" :text-anchor "middle"}
      lbl]]))

(defn- node-colors
  [nd act? sel?]
  (let [leaf? (:leaf? nd)
        neg-d? (neg? (:delta nd))]
    {:fill (cond leaf? (if neg-d? "#5c1916" "#1b3d28")
                 sel? "#294777" act? "#1f3760" :else "#1d2024")
     :stroke (cond sel? "#abc7ff" act? "#81c995"
                   leaf? (if neg-d? "#f28b82" "#81c995") :else "#5f6368")}))

(defn- node-labels
  [nd]
  (if (:leaf? nd)
    [(str "Leaf #" (:id nd) " (n=" (:n_samples nd) ")")
     (str "Δlg " (dc/fmt-num (:delta nd) 4))]
    (let [fn-name (:feature nd)]
      [(subs fn-name 0 (min 18 (count fn-name)))
       (str "<= " (dc/fmt-num (:threshold nd) 4))])))

(defn- tree-node-svg
  [nd act-set sel-node judgments on-select-node]
  (let [cx (+ 22 (* (:x nd) 150) 69) cy (+ 18 (* (:y nd) 102) 27)
        leaf? (:leaf? nd) fn-name (:feature nd)
        act? (contains? act-set (:id nd))
        sel? (and (not leaf?) (= sel-node fn-name))
        {:keys [fill stroke]} (node-colors nd act? sel?)
        [l1 l2] (node-labels nd)]
    [:g {:key (str "n-" (:id nd)) :style {:cursor (when-not leaf? "pointer")}
         :on-click (when-not leaf? #(on-select-node fn-name))}
     [:title (if leaf? l2 (get-in judgments [fn-name :question] fn-name))]
     [:rect {:x (- cx 69) :y (- cy 27) :width 138 :height 54 :rx 8
             :fill fill :stroke stroke :stroke-width (if (or act? sel?) 2.5 1.2)}]
     [:text {:x cx :y (- cy 10) :fill "#e2e2e9" :font-size 11
             :font-family "monospace" :font-weight 600 :text-anchor "middle"} l1]
     [:text {:x cx :y (+ cy 6) :fill "#c4c6d0" :font-size 10.5
             :font-family "monospace" :text-anchor "middle"} l2]]))

(defn- tree-svg-body
  [lay act-set diag-node judgments on-select-node]
  (let [by-id (into {} (map (juxt :id identity)) (:nodes lay))]
    [:div {:style {:overflow-x "auto"}}
     [:svg {:width (:width lay) :height (:height lay)
            :viewBox (str "0 0 " (:width lay) " " (:height lay))}
      (for [nd (:nodes lay) :when (not (:leaf? nd))]
        [:g {:key (str "eg-" (:id nd))}
         [tree-edge-svg nd (get by-id (:left nd))
          (and (act-set (:id nd)) (act-set (:left nd))) "<= t"]
         [tree-edge-svg nd (get by-id (:right nd))
          (and (act-set (:id nd)) (act-set (:right nd))) "> t"]])
      (for [nd (:nodes lay)]
        [tree-node-svg nd act-set diag-node judgments on-select-node])]]))

(defn- decision-tree-section
  [view {:keys [tree-idx diag-node]} trace on-update]
  (let [trees (:residual_trees view)
        idx (min (or tree-idx 0) (max 0 (dec (count trees))))
        tree (get trees idx)
        lay (when tree (dc/tree-layout tree))
        act-set (into (if trace #{(:leaf_id trace)} #{}) (map :node (:path trace)))
        judgments (dc/normalize-judgments (:final_policy view))]
    [:section.panel-card {:aria-label "Interactive SVG Decision Tree"}
     [:div.panel-header
      [:h2.panel-title "Decision Tree & Active Path Criteria"]
      [nav/adaptive-choice
       {:id "diag-tree-select" :label "Tree"
        :options (mapv (fn [i] [i (str "Tree #" (inc i))]) (range (count trees)))
        :value idx :on-change #(on-update :tree-idx %)}]]
     (when lay
       [tree-svg-body lay act-set diag-node judgments #(on-update :diag-node %)])]))

(defn- policy-card
  [id nd tag on-select]
  ^{:key (str tag "-" id)}
  [:article.schema-card {:style {:cursor "pointer"} :on-click #(on-select id)}
   [:div.schema-card-head
    [:span.mono id]
    [:div.header-meta
     (when tag [:span.badge.badge-tp tag])
     [:span.badge (:kind nd)] [:span.badge (:modality nd)]]]
   [:div {:style {:font-weight 500 :margin-top "4px"}} (:question nd)]
   [criteria-view nd nil]])

(defn- policy-diff-grid
  [diff on-select]
  [:div
   [:div.header-meta {:style {:margin-bottom "8px"}}
    [:span.badge.badge-tp (str "+" (count (:added diff)) " Added")]
    [:span.badge.badge-fn (str "~" (count (:modified diff)) " Modified")]
    [:span.badge.badge-fp (str "-" (count (:removed diff)) " Removed")]]
   [:div.panels-grid
    (map #(policy-card (:node_id %) % "ADDED" on-select) (:added diff))
    (map #(policy-card (:node_id %) (:after %) "MOD" on-select) (:modified diff))]])

(defn- policy-section
  [view {:keys [pol-tab]} on-update]
  (let [tab (or pol-tab :final)
        v0 (dc/normalize-judgments (:v0_policy view))
        fin (dc/normalize-judgments (:final_policy view))
        on-sel #(on-update :diag-node %)]
    [:section.panel-card {:aria-label "Original vs Final Policy"}
     [:div.panel-header
      [:h2.panel-title (str "Policy Specification · v0 (" (count v0)
                            ") vs Final (" (count fin) ")")]
      [nav/adaptive-choice
       {:id "diag-pol-tab" :options [[:final "Final"] [:original "Original (v0)"]
                                     [:diff "Diff"]]
        :value tab :on-change #(on-update :pol-tab %)}]]
     (if (= tab :diff)
       [policy-diff-grid (:policy_diff view) on-sel]
       [:div.panels-grid
        (let [jm (if (= tab :original) v0 fin)]
          (for [id (sort (keys jm))]
            [policy-card id (dc/node-criteria id (get jm id)) nil on-sel]))])]))

(defn- loo-table-row
  [r nid on-select]
  ^{:key (:node_id r)}
  [:tr {:class (when (= (:node_id r) nid) "row-selected")
        :on-click #(on-select (:node_id r))}
   [:td.mono (str "#" (:rank r))] [:td.mono (:node_id r)]
   [:td [:span.badge (:kind r)]]
   [:td.mono (dc/fmt-num (:delta_test_roc_auc r) 5)]
   [:td.mono (dc/fmt-num (:delta_test_f1 r) 4)]
   [:td.mono (str (:n_flips_test r) " (+" (:rescued r) "/-" (:hurt r) ")")]])

(defn- quadrants-strip
  [quads]
  [:div.metrics-strip {:style {:margin-top "8px"}}
   (for [[k lbl] [[:pos_high_conf "Pos High"] [:pos_low_conf "Pos Low"]
                  [:neg_high_conf "Neg High"] [:neg_low_conf "Neg Low"]]]
     ^{:key k}
     [metric-box lbl (str "n=" (get-in quads [k :count] 0)
                          " · pos=" (dc/fmt-num (get-in quads [k :gold_pos_rate]) 2))])])

(defn- node-diag-drawer
  [view sel-node on-select]
  (let [loo (:loo_audit view)
        nid (or sel-node (:node_id (first loo)))
        q-row (some #(when (= nid (:node_id %)) %) (:node_2x2 view))
        l-row (some #(when (= nid (:node_id %)) %) loo)]
    [:section.panel-card {:aria-label "Per-Node 2x2 and LOO Diagnostics"}
     [:div.panel-header
      [:h2.panel-title "Per-Node 2x2 Confidence & LOO Diagnostics"]
      (when l-row
        [:span.badge.badge-tp
         (str nid " · Rank #" (:rank l-row) " · dAUC "
              (dc/fmt-num (:delta_test_roc_auc l-row) 5))])]
     [:div.table-container {:style {:max-height "220px"}}
      [:table.audit-table
       [:thead [:tr [:th "Rank"] [:th "Node"] [:th "Kind"] [:th "dAUC"]
                [:th "dF1"] [:th "Flips"]]]
       (into [:tbody] (map #(loo-table-row % nid on-select) (take 20 loo)))]]
     (when-let [quads (:quadrants q-row)] [quadrants-strip quads])]))

(defn- fp-fn-sample-col
  [lbl rows]
  ^{:key lbl}
  [:div
   [:h3 {:style {:font-size "0.85rem"}} lbl]
   (for [s rows]
     ^{:key (str lbl "-" (:row_idx s))}
     [:article.schema-card
      [:div.schema-card-head
       [:span.mono (str "Row " (:row_idx s) " · " (:native_id s))]
       [:span.badge.mono (str "p=" (dc/fmt-num (:prob s) 3))]]
      [:div (or (:sample_text s) "(redacted)")]])])

(defn- vibe-iter-badges
  [it]
  [:div.header-meta {:style {:margin-bottom "8px"}}
   [:span.badge (str (:op it) " -> " (:target it))]
   [:span.badge.badge-fp (str "Train FP: " (:n_fp_train it))]
   [:span.badge.badge-fn (str "Train FN: " (:n_fn_train it))]
   [:span.badge (str "Judge: " (or (:judge_model it) "vibe"))]])

(defn- vibe-fp-fn-section
  [view {:keys [vibe-idx]} on-update]
  (when-let [tl (seq (:fp_fn_timeline view))]
    (let [tv (vec tl)
          idx (min (or vibe-idx 0) (dec (count tv)))
          it (nth tv idx)]
      [:section.panel-card {:aria-label "Per-Iteration FP/FN and Vibe Diagnosis"}
       [:div.panel-header
        [:h2.panel-title "Per-Iteration FP/FN Datapoint Analysis & Vibe Diagnosis"]
        [nav/adaptive-choice
         {:id "diag-vibe-iter" :label "Iter"
          :options (mapv (fn [i] [i (str "Iter " (:iteration (nth tv i)))])
                         (range (count tv)))
          :value idx :on-change #(on-update :vibe-idx %)}]]
       [vibe-iter-badges it]
       [:p (get-in it [:vibe_diagnosis :refinement_rationale])]
       [:div.panels-grid
        [fp-fn-sample-col "FP Train Samples" (:fp_samples it)]
        [fp-fn-sample-col "FN Train Samples" (:fn_samples it)]]])))

(defn diag-studio
  "Top-level Reagent studio for inspecting decision model collections."
  [{:keys [bundles active-id state on-select-model on-update-state]}]
  (let [bid (or active-id (first (sort (keys bundles))))
        bundle (get bundles bid)]
    (if-not bundle
      [:section.panel-card
       [:h2.panel-title "Decision Model Diagnostics"]
       [:p "No audit bundles loaded yet. Load a bundle JSON to inspect policies, trees, 2x2/LOO diagnostics, and FP/FN Vibe timelines."]]
      (let [view (dc/build-dataset-view bundle)
            ex (get (:samples view) (or (:sample-idx state) 0))
            trace (get (:tree_traces ex) (or (:tree-idx state) 0))]
        [:div
         [model-banner bundles bid view on-select-model]
         [decision-tree-section view state trace on-update-state]
         [node-diag-drawer view (:diag-node state) #(on-update-state :diag-node %)]
         [vibe-fp-fn-section view state on-update-state]
         [policy-section view state on-update-state]]))))

(defn diag-tab-view
  "Thin tab wrapper connecting app-state atom to diag-studio."
  [app-state sync-route-meta!]
  (let [s @app-state]
    [:main
     [diag-studio
      {:bundles (:diag-bundles s)
       :active-id (:diag-model-id s)
       :state (:diag-state s)
       :on-select-model #(do (swap! app-state assoc :diag-model-id %)
                             (sync-route-meta! true))
       :on-update-state #(swap! app-state assoc-in [:diag-state %1] %2)}]]))
