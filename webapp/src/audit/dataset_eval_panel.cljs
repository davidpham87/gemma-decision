(ns audit.dataset-eval-panel
  "Reagent UI studio for the 6-Dataset Best Model Evaluator:
   1. Cross-Dataset Champion Selector Grid
   2. Model Comparison Table & Live Threshold (tau) + 2x2 Confusion Matrix
   3. Multi-Model SVG ROC, PR, Calibration & Milestone Trajectory Curves
   4. Per-Input Evaluator, 2D Embedding Scatter & Filterable Examples Table
   5. Interactive What-If Judgment Ablation Evaluator."
  (:require [audit.dataset-eval-charts :as charts]
            [audit.dataset-eval-state :as st]
            [audit.datasets-state :as ds]
            [audit.nav-select :as nav]))

(defn- fmt
  [v digits]
  (if (and (number? v) (not (js/isNaN v)))
    (.toFixed (double v) digits)
    "—"))

(defn- status-cls
  [st-kw]
  (case st-kw
    :tp "badge-tp" :tn "badge-tn" :fp "badge-fp" :fn "badge-fn" ""))

(defn- dataset-champion-card
  [ds active-id on-select]
  (let [did (:id ds)
        bm (st/lookup-by-id (:models ds) (:best_model_id ds))
        sel? (= did active-id)]
    ^{:key did}
    [:button.dataset-card {:type "button" :aria-pressed sel?
                           :class (when sel? "dataset-card-active")
                           :on-click #(on-select did)}
     [:div.dataset-card-head
      [:span.dataset-card-name (:name ds)]
      [:span.badge (:modality ds)]]
     [:div.dataset-card-target (:target_name ds)]
     [:div.dataset-card-champ
      [:span.badge.badge-tp (or (:best_model_label ds) (:best_model_id ds))]
      [:span.mono.muted-xs (str "n=" (get-in ds [:splits :test] 0))]]
     [:div.dataset-card-kpis
      [:span (str "AUC " (fmt (:roc_auc bm) 4))] [:span (str "PR " (fmt (:pr_auc bm) 4))]
      [:span (str "LL " (fmt (:log_loss bm) 4))] [:span (str "F1 " (fmt (:f1 bm) 4))]]]))

(defn- eval-benchmark-picker
  [datasets active-id on-select]
  (let [step (ds/prev-next-id (mapv :id datasets) active-id)
        opts (mapv #(vector (:id %) (str (:name %) " · " (:modality %)))
                   datasets)]
    [:div.header-meta
     [nav/adaptive-choice
      {:id "eval-dataset-select" :label "Benchmark"
       :aria-label "Select benchmark dataset"
       :hint (str (count datasets) " trained benchmarks")
       :always-select? true :options opts
       :value active-id :on-change on-select}]
     [:button.btn {:type "button" :disabled (nil? (:prev step))
                   :on-click #(on-select (:prev step))} "< Prev"]
     [:button.btn {:type "button" :disabled (nil? (:next step))
                   :on-click #(on-select (:next step))} "Next >"]]))

(defn- eval-cross-links
  [active-id on-view-catalog on-jump-examples]
  (when active-id
    [:div.header-meta
     (when on-view-catalog
       [:button.btn {:type "button" :on-click #(on-view-catalog active-id)}
        "Open in Catalog"])
     (when on-jump-examples
       [:button.btn {:type "button" :on-click #(on-jump-examples active-id)}
        "View Examples"])]))

(defn- eval-dataset-subnav
  [manifest active-id on-select on-view-catalog on-jump-examples]
  [:div.subnav-bar {:role "region" :aria-label "Benchmark navigation"}
   [eval-benchmark-picker (:datasets manifest) active-id on-select]
   [eval-cross-links active-id on-view-catalog on-jump-examples]])

(defn- champion-selector-section
  [manifest active-id on-select on-view-catalog on-jump-examples]
  [:section.panel-card {:aria-label "Cross-Dataset Champion Selector"}
   [:div.panel-header
    [:h2.panel-title "6-Dataset Champion Selector"]
    [:span.badge.mono (str (count (:datasets manifest)) " benchmarks · "
                           (or (:generated_at manifest) "live"))]]
   [eval-dataset-subnav manifest active-id on-select
    on-view-catalog on-jump-examples]
   [:div.dataset-grid
    (for [ds (:datasets manifest)]
      [dataset-champion-card ds active-id on-select])]])

(defn- model-selector-pills
  [dataset active-model on-select-model]
  (let [ids (st/ordered-model-ids dataset)
        best-id (st/id-str (get-in dataset [:meta :best_model_id]))]
    [:div.header-meta {:role "group" :aria-label "Select model"}
     (for [[idx mid] (map-indexed vector ids)
           :let [m (st/lookup-by-id (:models dataset) mid)
                 act? (= mid active-model)]]
       ^{:key mid}
       [:button.btn {:type "button"
                     :class (when act? "btn-active")
                     :aria-pressed act?
                     :on-click #(on-select-model mid)}
        [:span.legend-dot {:style {:background (charts/model-color idx)
                                   :margin-right "0.35rem"}}]
        (or (:label m) mid)
        (when (= mid best-id) " *")])]))

(defn- model-comparison-row
  [idx mid m best-id active-model on-select-model]
  (let [mt (:metrics m)]
    ^{:key mid}
    [:tr {:class (when (= mid active-model) "row-selected")
          :on-click #(on-select-model mid)}
     [:td
      [:span.legend-dot {:style {:background (charts/model-color idx)
                                 :margin-right "0.35rem"}}]
      (or (:label m) mid)
      (when (= mid best-id) [:span.badge.badge-tp {:style {:margin-left "0.35rem"}} "Best"])]
     [:td.mono (fmt (:roc_auc mt) 4)]
     [:td.mono (fmt (:pr_auc mt) 4)]
     [:td.mono (fmt (:log_loss mt) 4)]
     [:td.mono (fmt (:f1 mt) 4)]
     [:td.mono (fmt (:best_tau mt) 2)]]))

(defn- model-comparison-table
  [dataset active-model on-select-model]
  (let [ids (st/ordered-model-ids dataset)
        best-id (st/id-str (get-in dataset [:meta :best_model_id]))]
    [:div.table-container {:tabIndex 0 :role "region" :aria-label "Model Comparison"}
     [:table.audit-table
      [:thead
       [:tr [:th "Model"] [:th "ROC-AUC"] [:th "PR-AUC"]
        [:th "Log-Loss"] [:th "F1"] [:th "Best tau"]]]
      (into [:tbody]
            (map-indexed
             (fn [idx mid]
               (model-comparison-row
                idx mid (st/lookup-by-id (:models dataset) mid)
                best-id active-model on-select-model))
             ids))]]))

(defn- confusion-matrix-grid
  [sweep-pt]
  [:div.cm-grid {:role "group" :aria-label "2x2 Confusion Matrix"}
   [:div.cm-cell.cm-tp [:div.cm-lbl "TP (Hit)"] [:div.cm-val (:tp sweep-pt 0)]]
   [:div.cm-cell.cm-fp [:div.cm-lbl "FP (False Alarm)"] [:div.cm-val (:fp sweep-pt 0)]]
   [:div.cm-cell.cm-fn [:div.cm-lbl "FN (Miss)"] [:div.cm-val (:fn sweep-pt 0)]]
   [:div.cm-cell.cm-tn [:div.cm-lbl "TN (Reject)"] [:div.cm-val (:tn sweep-pt 0)]]])

(defn- threshold-kpi-strip
  [sweep-pt]
  [:div.metrics-strip
   [:div.metric-box [:div.metric-label "Precision"] [:div.metric-val (fmt (:precision sweep-pt) 4)]]
   [:div.metric-box [:div.metric-label "Recall"] [:div.metric-val (fmt (:recall sweep-pt) 4)]]
   [:div.metric-box [:div.metric-label "F1"] [:div.metric-val (fmt (:f1 sweep-pt) 4)]]
   [:div.metric-box [:div.metric-label "TNR"] [:div.metric-val (fmt (:tnr sweep-pt) 4)]]
   [:div.metric-box [:div.metric-label "Accuracy"] [:div.metric-val (fmt (:accuracy sweep-pt) 4)]]])

(defn- tau-preset-buttons
  [active-model-entry tau on-set-tau]
  [:div.header-meta {:role "group" :aria-label "Threshold presets"}
   (for [[pk lbl] [[:max_f1 "Max F1"] [:high_precision "High Prec"]
                   [:high_recall "High Recall"] [:default "0.50"]]
         :let [ptau (st/preset-tau active-model-entry pk)
               act? (< (js/Math.abs (- (double tau) (double ptau))) 0.005)]]
     ^{:key pk}
     [:button.btn {:type "button" :class (when act? "btn-active")
                   :aria-pressed act? :on-click #(on-set-tau ptau)} lbl])])

(defn- threshold-controls-box
  [active-model-entry tau sweep-pt on-set-tau]
  [:div.threshold-box
   [:div.scrubber-controls
    [:label.mono {:for "ds-tau-slider"} (str "tau = " (fmt tau 2))]
    [:input#ds-tau-slider.scrubber-slider
     {:type "range" :min 0.02 :max 0.98 :step 0.01 :value (st/clamp-tau tau)
      :aria-label "Operating threshold tau"
      :on-change #(on-set-tau (js/parseFloat (.. % -target -value)))}]
    [:span.badge.mono (str "sweep=" (fmt (:tau sweep-pt) 2))]]
   [tau-preset-buttons active-model-entry tau on-set-tau]
   [confusion-matrix-grid sweep-pt]
   [threshold-kpi-strip sweep-pt]])

(defn- model-operating-section
  [{:keys [dataset active-model tau sweep-pt on-select-model on-set-tau]}]
  (let [meta (:meta dataset)
        sp (:splits meta)
        am (st/active-model-entry dataset active-model)]
    [:section.panel-card {:aria-label "Model Comparison and Operating Point"}
     [:div.panel-header
      [:div
       [:h2.panel-title (str (:name meta) " · " (:target_name meta))]
       [:p.app-subtitle (str (or (:target_desc meta) "")
                             " (train=" (:train sp) " / val=" (:val sp)
                             " / test=" (:test sp) " · " (:n_judgments meta) " judgments)")]]
      [model-selector-pills dataset active-model on-select-model]]
     [:div.eval-two-col
      [model-comparison-table dataset active-model on-select-model]
      [threshold-controls-box am tau sweep-pt on-set-tau]]]))

(defn- model-verdict-row
  [dataset mid sample tau]
  (let [m (st/lookup-by-id (:models dataset) mid)
        p (st/sample-prob sample mid)
        s (st/sample-status sample mid tau)
        ll (st/binary-log-loss (:y_true sample) p)]
    ^{:key mid}
    [:tr
     [:td (or (:label m) mid)]
     [:td.mono (fmt p 4)]
     [:td [:span.badge {:class (status-cls s)} (name s)]]
     [:td.mono (fmt ll 4)]]))

(defn- format-label-info
  [lbl]
  (when (some? lbl)
    [:div.mono.muted-xs (str "Label info: " (if (string? lbl) lbl (pr-str lbl)))]))

(defn- selected-sample-card
  [{:keys [dataset sample active-model tau]}]
  (if-not sample
    [:article.panel-card [:p.mono "No sample selected."]]
    (let [ids (st/ordered-model-ids dataset)
          st-kw (st/sample-status sample active-model tau)]
      [:article.panel-card {:aria-label "Selected Test Example Detail"}
       [:div.panel-header
        [:h3.panel-title (str "Selected Example #" (:test_idx sample))]
        [:div.header-meta
         [:span.badge (str "y=" (:y_true sample))]
         [:span.badge {:class (status-cls st-kw)} (name st-kw)]
         (when (:slice sample) [:span.badge (:slice sample)])]]
       [:div.input-quote (or (:text sample) "(no text payload)")]
       [format-label-info (:label_info sample)]
       [:div.table-container {:tabIndex 0 :role "region" :aria-label "Per-Model Verdicts"}
        [:table.audit-table
         [:thead [:tr [:th "Model"] [:th "Prob"] [:th "Verdict"] [:th "Log-Loss"]]]
         (into [:tbody] (map #(model-verdict-row dataset % sample tau) ids))]]])))

(defn- example-table-row
  [s active-model model-order tau selected-id on-select]
  (let [st-kw (st/sample-status s active-model tau)
        p (st/sample-prob s active-model)
        d (st/sample-disagreement s model-order)]
    ^{:key (:id s)}
    [:tr {:class (when (= (:id s) selected-id) "row-selected")
          :on-click #(on-select (:id s))}
     [:td.mono (str "#" (:test_idx s))]
     [:td.mono (:y_true s)]
     [:td [:span.badge {:class (status-cls st-kw)} (name st-kw)]]
     [:td.mono (fmt p 3)]
     [:td.mono (fmt d 3)]
     [:td.col-hide-narrow [:span.badge (or (:slice s) "—")]]
     [:td (let [txt (str (or (:text s) (:label_info s) ""))]
            (if (> (count txt) 96) (str (subs txt 0 96) "...") txt))]]))

(defn- slice-search-controls
  [slice-key query n-shown n-total on-set-slice on-set-query]
  [:div.header-meta
   [:div.choice-field
    [:label.choice-label {:for "eval-search-input"} "Search"]
    [:input#eval-search-input.filter-input
     {:type "search" :placeholder "Filter text / label..."
      :value (or query "") :aria-label "Search audited examples"
      :on-change #(on-set-query (.. % -target -value))}]]
   [:span.badge.mono (str n-shown "/" n-total)]
   (when (or (not= slice-key :all) (seq (str query)))
     [:button.btn {:type "button"
                   :on-click #(do (on-set-slice :all) (on-set-query ""))}
      "Reset slice"])])

(defn- slice-filter-bar
  [slice-key query n-shown n-total on-set-slice on-set-query]
  (let [slices [[:all "All"] [:disagreements "Disagreements"]
                [:hard-fp "Hard FP"] [:hard-fn "Hard FN"]
                [:tp "TP"] [:tn "TN"]]]
    [:div.panel-header
     [nav/adaptive-choice
      {:id "eval-slice-select" :label "Slice"
       :aria-label "Filter audited examples by slice"
       :options slices :value slice-key :on-change on-set-slice}]
     [slice-search-controls slice-key query n-shown n-total
      on-set-slice on-set-query]]))

(defn- empty-samples-row
  [on-set-slice on-set-query]
  [:tr.empty-state-row
   [:td {:col-span 7}
    [:div.empty-state-inner
     [:span.ds-sub-text "No audited samples match this slice or query."]
     [:button.btn {:type "button"
                   :on-click #(do (on-set-slice :all) (on-set-query ""))}
      "Reset slice"]]]])

(defn- examples-explorer-card
  [{:keys [samples filtered active-model model-order tau slice-key query
           selected-id on-select-sample on-set-slice on-set-query]}]
  [:section.panel-card {:aria-label "Audited Examples Explorer"}
   [slice-filter-bar slice-key query (count filtered) (count samples)
    on-set-slice on-set-query]
   [:div.table-container {:tabIndex 0 :role "region"
                          :aria-label "Audited Examples Table"}
    [:table.audit-table
     [:thead
      [:tr [:th "#Idx"] [:th "y"] [:th "Status"] [:th "Prob"]
       [:th "|Diff|"] [:th.col-hide-narrow "Slice"] [:th "Text / Sample"]]]
     (if (seq filtered)
       (into [:tbody] (map #(example-table-row % active-model model-order tau
                                               selected-id on-select-sample)
                           filtered))
       [:tbody [empty-samples-row on-set-slice on-set-query]])]]])

(defn- what-if-summary-strip
  [p-base p-whatif tau batch]
  (let [dp (- p-whatif p-base)
        flip? (not= (>= p-base tau) (>= p-whatif tau))
        bm (:base batch) wm (:whatif batch)]
    [:div.metrics-strip
     [:div.metric-box [:div.metric-label "Selected Prob (Base->What-If)"]
      [:div.metric-val (str (fmt p-base 3) " -> " (fmt p-whatif 3))]]
     [:div.metric-box [:div.metric-label "Delta Prob / Verdict"]
      [:div.metric-val (str (if (>= dp 0) "+" "") (fmt dp 3) (if flip? " FLIP!" " ok"))]]
     [:div.metric-box [:div.metric-label "Batch F1 (200)"]
      [:div.metric-val (str (fmt (:f1 bm) 4) " -> " (fmt (:f1 wm) 4))]]
     [:div.metric-box [:div.metric-label "Batch Acc (200)"]
      [:div.metric-val (str (fmt (:accuracy bm) 4) " -> " (fmt (:accuracy wm) 4))]]
     [:div.metric-box [:div.metric-label "Batch Flips (+Resc/-Hurt)"]
      [:div.metric-val (str (:n-flips batch) " (+" (:n-rescued batch) "/-" (:n-hurt batch) ")")]]]))

(defn- what-if-judgment-row
  [j on-toggle-mute]
  (let [jid (:id j) muted? (:muted? j) contrib (:contribution j)]
    ^{:key jid}
    [:tr {:class (when muted? "row-muted")}
     [:td [:input {:type "checkbox" :checked (not muted?)
                   :aria-label (str "Toggle judgment " jid)
                   :on-change #(on-toggle-mute jid)}]]
     [:td.mono jid [:div [:span.badge (or (:kind j) "—")]]]
     [:td.mono (fmt (:linear_weight j) 3)]
     [:td.mono (fmt (:univariate_auc j) 3)]
     [:td.mono (fmt (:score j) 3)]
     [:td.mono {:style {:color (if (and (number? contrib) (neg? contrib)) "#fb7185" "#34d399")}}
      (fmt contrib 3)]
     [:td (:question j)
      (when (:pos_label j)
        [:div.mono.muted-xs (str "+ " (:pos_label j) " | - " (:neg_label j))])]]))

(defn- what-if-table
  [rows on-toggle-mute]
  [:div.table-container {:tabIndex 0 :role "region" :aria-label "Judgment Ablation Table"}
   [:table.audit-table
    [:thead [:tr [:th "On"] [:th "Judgment"] [:th "Weight"] [:th "Uni AUC"]
             [:th "Score"] [:th "Contrib"] [:th "Policy Question"]]]
    (into [:tbody] (map #(what-if-judgment-row % on-toggle-mute) rows))]])

(defn- what-if-ablation-section
  [{:keys [dataset sample tau muted-ids on-toggle-mute on-reset-muted]}]
  (let [exp (:linear_explainer dataset)
        p-base (st/eval-what-if-prob exp (:scores sample) #{})
        p-whatif (st/eval-what-if-prob exp (:scores sample) muted-ids)
        batch (st/eval-what-if-batch exp (:eval_samples dataset) muted-ids tau)
        rows (st/judgment-rows-for-sample (:judgments dataset) exp sample muted-ids)]
    [:section.panel-card {:aria-label "What-If Judgment Ablation Evaluator"}
     [:div.panel-header
      [:h2.panel-title "What-If Judgment Ablation Evaluator"]
      [:div.header-meta
       [:span.badge.mono (str (count muted-ids) " / " (count rows) " muted")]
       [:button.btn {:type "button" :disabled (empty? muted-ids)
                     :on-click on-reset-muted} "Reset All"]]]
     [what-if-summary-strip p-base p-whatif tau batch]
     [what-if-table rows on-toggle-mute]]))

(defn- curves-2x2-section
  [dataset am-id sweep-pt]
  [:div.charts-grid-2x2
   [charts/roc-curve-card {:dataset dataset :active-model am-id :sweep-pt sweep-pt}]
   [charts/pr-curve-card {:dataset dataset :active-model am-id :sweep-pt sweep-pt}]
   [charts/calibration-curve-card {:dataset dataset :active-model am-id}]
   [charts/milestone-trajectory-card {:dataset dataset}]])

(defn- per-input-stage
  [{:keys [dataset samples am-id ids tau scatter-mode sel
           on-select-sample on-set-scatter-mode]}]
  [:div.eval-two-col
   [charts/scatter-2d-card {:samples samples :active-model am-id :model-order ids
                            :tau tau :color-mode scatter-mode :selected-id (:id sel)
                            :on-select-sample on-select-sample
                            :on-set-color-mode on-set-scatter-mode}]
   [selected-sample-card {:dataset dataset :sample sel :active-model am-id :tau tau}]])

(defn- build-eval-ctx
  [{:keys [dataset active-model tau slice-key query selected-id] :as props}]
  (let [ids (st/ordered-model-ids dataset)
        am (st/active-model-entry dataset active-model)
        am-id (st/id-str (or (:id am) active-model (first ids)))
        samples (:eval_samples dataset)
        sweep-pt (st/lookup-threshold-point (:threshold_sweep am) tau)
        filtered (st/filter-eval-samples
                  samples {:slice-key slice-key :query query
                           :model-id am-id :model-order ids :tau tau})
        sel (st/select-sample-by-id samples selected-id)]
    (assoc props
           :active-model am-id :am-id am-id :ids ids :model-order ids
           :sweep-pt sweep-pt :samples samples :filtered filtered
           :sel sel :sample sel :selected-id (:id sel))))

(defn- active-dataset-body
  [props]
  (let [ctx (build-eval-ctx props)]
    [:<>
     [model-operating-section ctx]
     [curves-2x2-section (:dataset ctx) (:am-id ctx) (:sweep-pt ctx)]
     [per-input-stage ctx]
     [examples-explorer-card ctx]
     [what-if-ablation-section ctx]]))

(defn dataset-eval-studio
  "Top-level 6-Dataset Best Model Evaluator view."
  [{:keys [manifest active-id dataset loading? error on-select-dataset
           on-view-catalog on-jump-examples] :as props}]
  [:div.replay-studio
   (cond
     error [:section.panel-card [:h2.panel-title "6-Dataset Best Model Evaluator"]
            [:p.mono {:style {:color "#fb7185"}} error]]
     (nil? manifest) [:section.panel-card
                      [:h2.panel-title "6-Dataset Best Model Evaluator"]
                      [:p.mono "Loading ./data/datasets/catalog.json ..."]]
     :else
     [:<>
      [champion-selector-section manifest active-id on-select-dataset
       on-view-catalog on-jump-examples]
      (if (or loading? (nil? dataset))
        [:section.panel-card
         [:p.mono (str "Loading dataset '" (or active-id "...") "' ...")]]
        [active-dataset-body props])])])
