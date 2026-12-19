(ns audit.panels
  "Reagent UI panels for GoEmotions Anger APO & Radial Decision Tree auditing:
   1. Iteration Scrubber & Trajectory Strip (ROC-AUC, Log-Loss, Flip Matrix)
   2. Per-Input Decision Auditor (text, prob/loss trajectory, scores, tree trace)
   3. Iteration Schema Inspector (responsive @container table)
   4. Continuous-Loss (Unflippable) Explorer (filterable FPs & FNs)"
  (:require [audit.state :as st]))

(defn- fmt-num
  [v digits]
  (if (number? v) (.toFixed (double v) digits) "—"))

(defn- sparkline-points
  [vals w h]
  (let [n (count vals)
        lo (if (seq vals) (apply min vals) 0.0)
        hi (if (seq vals) (apply max vals) 1.0)
        span (max 1e-6 (- hi lo))]
    (map-indexed
     (fn [i v]
       (let [x (if (> n 1) (* (/ (double i) (dec n)) (- w 16.0)) (* 0.5 w))
             y (- h 8.0 (* (/ (- (double v) lo) span) (- h 16.0)))]
         [(+ x 8.0) y]))
     vals)))

(defn- svg-sparkline
  [label vals cur-idx stroke-color]
  (let [pts (sparkline-points vals 240.0 64.0)
        poly (apply str (interpose " " (map (fn [[x y]] (str x "," y)) pts)))
        [cx cy] (nth pts (min (max 0 cur-idx) (max 0 (dec (count pts)))) [8 32])
        cur-val (nth vals (min (max 0 cur-idx) (max 0 (dec (count vals)))) nil)]
    [:div.sparkline-card
     [:div.panel-header
      [:span.metric-label label]
      [:span.mono {:style {:color stroke-color :font-size "0.82rem"}}
       (fmt-num cur-val 4)]]
     [:svg.sparkline-svg {:viewBox "0 0 240 64" :aria-label label}
      [:polyline {:fill "none" :stroke stroke-color :stroke-width "2.2"
                  :points poly}]
      [:circle {:cx cx :cy cy :r "4.2" :fill stroke-color
                :stroke "#070b14" :stroke-width "1.5"}]]]))

(defn- flip-matrix-badges
  [flips]
  (let [{:keys [fp_to_tn fn_to_tp tp_to_fn tn_to_fp net_gain]} flips]
    [:div.header-meta
     [:span.badge.badge-tp (str "FP->TN: " (or fp_to_tn 0))]
     [:span.badge.badge-flip (str "FN->TP: " (or fn_to_tp 0))]
     [:span.badge.badge-fp (str "TP->FN: " (or tp_to_fn 0))]
     [:span.badge.badge-fn (str "TN->FP: " (or tn_to_fp 0))]
     [:span.badge (str "Net: " (if (pos? (or net_gain 0)) "+" "")
                       (or net_gain 0))]]))

(defn- iter-metrics-strip
  [iter-data]
  (let [tm (get-in iter-data [:metrics :test])
        tree (:tree iter-data)]
    [:div.metrics-strip
     [:div.metric-box [:div.metric-label "Test ROC-AUC"]
      [:div.metric-val (fmt-num (:roc_auc tm) 4)]]
     [:div.metric-box [:div.metric-label "Test Log-Loss"]
      [:div.metric-val (fmt-num (:log_loss tm) 4)]]
     [:div.metric-box [:div.metric-label "Test F1"]
      [:div.metric-val (fmt-num (:f1 tm) 4)]]
     [:div.metric-box [:div.metric-label "Tree ROC-AUC"]
      [:div.metric-val (fmt-num (:tree_test_roc_auc tree) 4)]]
     [:div.metric-box [:div.metric-label "Tree Nodes"]
      [:div.metric-val (or (:n_nodes tree) (count (:nodes tree)) 0)]]]))

(defn- scrubber-bar
  [r n on-change-iter]
  [:div.scrubber-controls
   [:button.btn {:disabled (<= r 0) :on-click #(on-change-iter (dec r))}
    "Prev"]
   [:input.scrubber-slider
    {:type "range" :min 0 :max (max 0 (dec n)) :value r
     :aria-label "Select APO iteration"
     :on-change #(on-change-iter (js/parseInt (.. % -target -value) 10))}]
   [:button.btn {:disabled (>= r (dec n)) :on-click #(on-change-iter (inc r))}
    "Next"]])

(defn iteration-scrubber-panel
  "Panel 1: Iteration scrubber, ROC-AUC / Log-Loss sparklines, Flip Matrix."
  [{:keys [data iter-idx on-change-iter]}]
  (let [iters (:iterations data)
        r (st/clamp-iter data iter-idx)
        cur (st/current-iteration data r)
        aucs (mapv #(get-in % [:metrics :test :roc_auc] 0.0) iters)
        losses (mapv #(get-in % [:metrics :test :log_loss] 0.0) iters)]
    [:section.panel-card {:aria-label "Iteration Scrubber and Trajectory"}
     [:div.panel-header
      [:h2.panel-title
       (str "Iteration " (or (:label cur) (str "R" r))
            " · +" (or (:added_feature cur) "seed"))]
      [flip-matrix-badges (:flips_from_prev cur)]]
     [scrubber-bar r (count iters) on-change-iter]
     [iter-metrics-strip cur]
     [:div.sparkline-row
      [svg-sparkline "Test ROC-AUC" aucs r "#8ab4f8"]
      [svg-sparkline "Test Log-Loss" losses r "#f28b82"]]]))

(defn- status-badge-class
  [status]
  (case status
    :tp "badge-tp" :tn "badge-tn" :fp "badge-fp" :fn "badge-fn" ""))

(defn- feature-score-row
  [{:keys [name dimension kind score]}]
  (let [pct (min 100.0 (* 100.0 (js/Math.abs (double score))))
        neg? (neg? (double score))]
    ^{:key name}
    [:div.score-bar-row
     [:span.mono {:title (str dimension " (" kind ")")}
      (or dimension name)]
     [:div.score-bar-track
      [:div.score-bar-fill {:class (when neg? "negative")
                            :style {:width (str (.toFixed pct 1) "%")}}]]
     [:span.mono (fmt-num score 3)]]))

(defn- tree-trace-row
  [on-select-tree-node idx {:keys [node score branch policy_question]}]
  (let [leaf? (:is_leaf node)
        head (if leaf?
               (str "Leaf #" (:id node) " (n=" (:n_samples node) ")")
               (str "Node #" (:id node) " · "
                    (or (:dimension node) (:feature node))
                    " <= " (fmt-num (:threshold node) 3)))
        tail (if leaf?
               (str "p_anger=" (fmt-num (:p_anger node) 3))
               (str "score=" (fmt-num score 3) " -> "
                    (if (= branch :left) "LEFT" "RIGHT")))]
    ^{:key (str idx "-" (:id node))}
    [:button.path-step.path-step-btn
     {:type "button"
      :on-click #(when on-select-tree-node (on-select-tree-node node))}
     [:div.path-step-row [:span head] [:span tail]]
     (when (and (not leaf?) policy_question)
       [:div.ds-sub-text policy_question])]))

(defn- auditor-header
  [point status flip]
  [:div.panel-header
   [:h2.panel-title (str "Input #" (:test_idx point) " Auditor")]
   [:div.header-meta
    [:span.badge {:class (status-badge-class status)} (name status)]
    (when (not= flip :steady) [:span.badge.badge-flip (name flip)])
    (when (:continuous_loss point) [:span.badge.badge-closs "Unflippable"])]])

(defn- auditor-body
  [{:keys [point status flip prob loss features tree-trace iter-idx]}
   on-select-tree-node]
  [:section.panel-card {:aria-label "Per-Input Decision Auditor"}
   [auditor-header point status flip]
   [:blockquote.input-quote (:text point)]
   [:div.legend-row
    [:span (str "y_true=" (:y_true point)
                " · emotions=" (apply str (interpose ", " (:emotions point)))
                " · p=" (fmt-num prob 4) " · loss=" (fmt-num loss 4))]]
   [:div.sparkline-row
    [svg-sparkline "Prob Trajectory" (:probs_by_iter point) iter-idx "#81c995"]
    [svg-sparkline "Loss Trajectory" (:losses_by_iter point) iter-idx "#fdd663"]]
   [:div.panel-title "Active Feature Scores"]
   (into [:div] (map feature-score-row features))
   [:div.panel-title "Radial Tree Path Trace (click step to audit)"]
   (into [:div.ancestor-chain-list]
         (map-indexed #(tree-trace-row on-select-tree-node %1 %2) tree-trace))])

(defn per-input-auditor-panel
  "Panel 2: Per-input Reddit text, prob/loss trajectory, scores & tree trace."
  [{:keys [audit on-select-tree-node]}]
  (if-not audit
    [:section.panel-card [:h2.panel-title "Per-Input Decision Auditor"]
     [:p "Select a point in Cosmograph or Continuous-Loss Explorer."]]
    [auditor-body audit on-select-tree-node]))

(defn- choice-list
  [prefix css-cls choices]
  (when (seq choices)
    [:div.schema-choices
     (for [[idx txt] (map-indexed vector choices)]
       ^{:key idx}
       [:div.schema-choice {:class css-cls}
        [:span.choice-tag prefix]
        [:span txt]])]))

(defn- contrastive-boundary
  [{:keys [pos_label neg_label]}]
  [:div.schema-choices
   [:div.schema-choice.choice-pos
    [:span.choice-tag "+"] [:span (str "Positive class: " (or pos_label "anger"))]]
   [:div.schema-choice.choice-neg
    [:span.choice-tag "-"] [:span (str "Contrastive boundary: " (or neg_label "other"))]]])

(defn- schema-card
  [show-choices? item]
  (let [pd? (= (:kind item) "positive_description")
        temp (:temperature item)]
    ^{:key (:name item)}
    [:article.schema-card
     [:div.schema-card-head
      [:span.mono.schema-dim (or (:dimension item) (:name item))]
      [:div.header-meta
       [:span.badge {:class (if pd? "badge-flip" "badge-fp")}
        (if pd? "positive_description" "contrastive_head")]
       (when temp [:span.badge (str "T=" (fmt-num temp 2))])
       [:span.badge.mono (str "w=" (fmt-num (:linear_weight item) 3))]]]
     [:div.schema-question (:policy_question item)]
     (when show-choices?
       (if pd?
         [:div.schema-details
          [choice-list "+" "choice-pos" (:pos_choices item)]
          [choice-list "-" "choice-neg" (:neg_choices item)]]
         [contrastive-boundary item]))]))

(defn schema-inspector-panel
  "Panel 3: Full Question & Schema Inspector for active iteration features."
  [{:keys [iter-data show-choices? on-toggle-choices]}]
  (let [schema (:schema iter-data)
        n-pd (count (filter #(= (:kind %) "positive_description") schema))
        n-ch (- (count schema) n-pd)]
    [:section.panel-card {:aria-label "Question and Schema Inspector"}
     [:div.panel-header
      [:h2.panel-title "Questions & Iteration Schema"]
      [:div.header-meta
       [:span.badge (str n-pd " pos-desc · " n-ch " contrastive")]
       [:button.btn {:class (when show-choices? "btn-active")
                     :aria-pressed (boolean show-choices?)
                     :on-click on-toggle-choices}
        (if show-choices? "Hide Choices" "Show Choices")]]]
     (into [:div.schema-list]
           (map #(schema-card show-choices? %) schema))]))

(defn- closs-row
  [data selected-id on-select-point ex]
  (let [pid (st/find-point-id-by-test-idx data (:idx ex))
        sel? (and (some? pid) (= pid selected-id))
        fp? (zero? (int (:y_true ex 0)))]
    ^{:key (:idx ex)}
    [:tr {:class (when sel? "row-selected")
          :on-click #(when pid (on-select-point pid))}
     [:td [:span.badge {:class (if fp? "badge-fp" "badge-fn")}
           (if fp? "FP" "FN")]]
     [:td (:text ex)]
     [:td.mono.col-hide-narrow (fmt-num (:mean_log_loss ex) 3)]
     [:td.mono (fmt-num (:final_prob ex) 3)]]))

(defn- closs-filter-bar
  [kind-filter query on-kind-filter on-query]
  [:div.header-meta
   [:div.header-meta {:role "group" :aria-label "Continuous-loss filter"}
    (for [[k lbl] [[:all "All"] [:fp "Persistent FP"] [:fn "Persistent FN"]]]
      ^{:key k}
      [:button.btn {:type "button"
                    :class (when (= kind-filter k) "btn-active")
                    :aria-pressed (= kind-filter k)
                    :on-click #(on-kind-filter k)}
       lbl])]
   [:input.filter-input
    {:type "search" :placeholder "Filter Reddit text..."
     :value query :aria-label "Filter continuous-loss examples"
     :on-change #(on-query (.. % -target -value))}]])

(defn continuous-loss-panel
  "Panel 4: Filterable list of unflippable continuous-loss examples."
  [{:keys [data selected-id kind-filter query on-kind-filter
           on-query on-select-point]}]
  (let [rows (st/filter-continuous-loss
              (:continuous_loss_examples data)
              {:kind-filter kind-filter :query query})]
    [:section.panel-card {:aria-label "Continuous-Loss Explorer"}
     [:div.panel-header
      [:h2.panel-title "Continuous-Loss (Unflippable) Explorer"]
      [closs-filter-bar kind-filter query on-kind-filter on-query]]
     [:div.table-container
      [:table.audit-table
       [:thead [:tr [:th "Type"] [:th "Text"]
                [:th.col-hide-narrow "Mean Loss"] [:th "Final Prob"]]]
       (into [:tbody]
             (map #(closs-row data selected-id on-select-point %) rows))]]]))
