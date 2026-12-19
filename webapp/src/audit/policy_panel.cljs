(ns audit.policy-panel
  "Interactive Policy & 50-Iteration Replay Studio panel for the WebApp.
   Displays live reconstructed policies (rubrics, nested subquestions, chunk
   aggregators, confidence-gated decision modes), version diffs, SoA cache speed
   benchmarks, and the Orthogonal Overfit vs Val-Gated comparison."
  (:require [audit.cluster-panel :as cluster-panel]
            [audit.nav-select :as nav]
            [audit.policy-replay :as pr]))

(defn- fmt
  [v digits]
  (if (number? v) (.toFixed (double v) digits) "—"))

(defn- spark-pts
  [vals w h]
  (let [n (count vals)
        lo (if (seq vals) (apply min vals) 0.0)
        hi (if (seq vals) (apply max vals) 1.0)
        span (max 1e-6 (- hi lo))]
    (map-indexed
     (fn [i v]
       [(+ 8.0 (if (> n 1) (* (/ (double i) (dec n)) (- w 16.0)) (* 0.5 w)))
        (- h 8.0 (* (/ (- (double v) lo) span) (- h 16.0)))])
     vals)))

(defn- mini-sparkline
  [label vals cur-idx color]
  (let [pts (spark-pts vals 240.0 58.0)
        poly (apply str (interpose " " (map (fn [[x y]] (str x "," y)) pts)))
        safe-i (min (max 0 cur-idx) (max 0 (dec (count pts))))
        [cx cy] (nth pts safe-i [8 29])
        cur-v (nth vals safe-i nil)]
    [:div.sparkline-card
     [:div.panel-header
      [:span.metric-label label]
      [:span.mono {:style {:color color :font-size "0.8rem"}} (fmt cur-v 5)]]
     [:svg.sparkline-svg {:viewBox "0 0 240 58" :aria-label label}
      [:polyline {:fill "none" :stroke color :stroke-width "2.0" :points poly}]
      [:circle {:cx cx :cy cy :r "3.8" :fill color :stroke "#070b14" :stroke-width "1.4"}]]]))

(defn- replay-controls-bar
  [{:keys [idx n playing? accepted-iters on-set-idx on-toggle-play]}]
  [:div.replay-bar
   [:div.scrubber-controls
    [:button.btn {:disabled (<= idx 0) :on-click #(on-set-idx (dec idx))} "Prev"]
    [:button.btn {:class (when playing? "btn-active") :on-click on-toggle-play}
     (if playing? "Pause Replay" "Play Replay")]
    [:input.scrubber-slider
     {:type "range" :min 0 :max (max 0 (dec n)) :value idx
      :aria-label "Replay policy version"
      :on-change #(on-set-idx (js/parseInt (.. % -target -value) 10))}]
    [:button.btn {:disabled (>= idx (dec n)) :on-click #(on-set-idx (inc idx))} "Next"]]
   [nav/adaptive-choice
    {:id "policy-jump-accepted"
     :label "Jump accepted"
     :aria-label "Jump to accepted policy version"
     :unlisted-label #(str "Current (v" % ", rejected)")
     :options (mapv (fn [a] [a (str "v" a)]) accepted-iters)
     :value idx
     :on-change on-set-idx}]])

(defn- speed-and-metrics-strip
  [bundle rec]
  (let [sp (:speed_benchmark bundle)
        tm (get-in rec [:metrics :test])
        vm (get-in rec [:metrics :val])
        t (:timing rec)]
    [:div.metrics-strip
     [:div.metric-box [:div.metric-label "Val Log-Loss"] [:div.metric-val (fmt (:log_loss vm) 5)]]
     [:div.metric-box [:div.metric-label "Test Log-Loss"] [:div.metric-val (fmt (:log_loss tm) 5)]]
     [:div.metric-box [:div.metric-label "Test ROC-AUC"] [:div.metric-val (fmt (:roc_auc tm) 5)]]
     [:div.metric-box [:div.metric-label "Test F1"] [:div.metric-val (fmt (:f1 tm) 4)]]
     [:div.metric-box [:div.metric-label "SoA Cold / Warm"]
      [:div.metric-val (str (fmt (:cold_soa_ms t) 1) " / " (fmt (:warm_soa_ms t) 1) "ms")]]
     [:div.metric-box [:div.metric-label "SoA Median Speedup"]
      [:div.metric-val (str (fmt (:median_soa_speedup sp) 1) "x (" (fmt (* 100.0 (or (:cache_hit_rate sp) 0)) 0) "% hit)")]]]))

(defn- diff-block
  [title diff-map]
  (let [{:keys [added removed modified decision-fields]} (pr/summarize-diff diff-map)]
    [:div.diff-card
     [:div.metric-label title]
     (if (and (empty? added) (empty? removed) (empty? modified) (empty? decision-fields))
       [:div.mono {:style {:font-size "0.76rem" :color "var(--text-muted)"}} "No policy mutation applied."]
       [:div.schema-choices
        (for [a added]
          ^{:key (str "a-" a)} [:div.schema-choice.choice-pos [:span.choice-tag "+"] [:span.mono a]])
        (for [r removed]
          ^{:key (str "r-" r)} [:div.schema-choice.choice-neg [:span.choice-tag "-"] [:span.mono r]])
        (for [{:keys [id fields]} modified]
          ^{:key (str "m-" id)}
          [:div.schema-choice.choice-mod
           [:span.choice-tag "~"]
           [:span.mono (str id " (" (apply str (interpose ", " (map :field fields))) ")")]])
        (when (seq decision-fields)
          [:div.schema-choice.choice-mod [:span.choice-tag "D"]
           [:span.mono (str "decisions: " (apply str (interpose ", " decision-fields)))]])])]))

(defn- flip-strip
  [label fl]
  [:div.header-meta
   [:span.metric-label label]
   [:span.badge.badge-tp (str "FP->TN: " (or (:fp_to_tn fl) 0))]
   [:span.badge.badge-flip (str "FN->TP: " (or (:fn_to_tp fl) 0))]
   [:span.badge.badge-fp (str "TP->FN: " (or (:tp_to_fn fl) 0))]
   [:span.badge.badge-fn (str "TN->FP: " (or (:tn_to_fp fl) 0))]])

(defn- rubric-card
  [r]
  (let [agg (:child_agg r)]
    ^{:key (:id r)}
    [:article.schema-card
     [:div.schema-card-head
      [:span.mono.schema-dim (:id r)]
      [:div.header-meta
       [:span.badge.badge-tp "rubric"]
       [:span.badge.mono (str "child_agg: " (:op agg "mean"))]]]
     [:div.schema-question (:question r)]
     [:div.header-meta
      [:span.metric-label "Children:"]
      (for [c (:children r)]
        ^{:key c} [:span.badge.mono c])]]))

(defn- leaf-details
  [j pd?]
  (if pd?
    [:div.schema-choices
     (for [[i p] (map-indexed vector (:pos j))]
       ^{:key (str "p" i)} [:div.schema-choice.choice-pos [:span.choice-tag "+"] [:span p]])
     (for [[i n] (map-indexed vector (:neg j))]
       ^{:key (str "n" i)} [:div.schema-choice.choice-neg [:span.choice-tag "-"] [:span n]])]
    [:div.schema-choices
     [:div.schema-choice.choice-pos [:span.choice-tag "+"] [:span (:pos_label j)]]
     [:div.schema-choice.choice-neg [:span.choice-tag "-"] [:span (:neg_label j)]]]))

(defn- leaf-judgment-card
  [j]
  (let [pd? (= (:kind j) "positive_description")
        cagg (get-in j [:chunk_agg :op] "max")]
    ^{:key (:id j)}
    [:article.schema-card
     [:div.schema-card-head
      [:span.mono.schema-dim (:id j)]
      [:div.header-meta
       [:span.badge {:class (if pd? "badge-flip" "badge-fp")} (:kind j)]
       [:span.badge.mono (str "chunk_agg: " cagg)]
       (when (:temperature j) [:span.badge.mono (str "T=" (:temperature j))])]]
     [:div.schema-question (:question j)]
     [leaf-details j pd?]]))

(defn- modes-table
  [policy rec]
  (let [modes (get-in policy [:decisions :modes])
        evals (:modes_test rec)]
    [:div.table-container
     [:table.audit-table
      [:thead [:tr [:th "Mode"] [:th "Tau"] [:th "Conf Gate"] [:th "Low-Conf"]
               [:th "Coverage"] [:th "Acc F1"] [:th "Acc Accuracy"]]]
      [:tbody
       (for [[mk spec] (sort-by (comp name key) modes)
             :let [ev (get evals mk)]]
         ^{:key mk}
         [:tr [:td.mono (name mk)] [:td.mono (fmt (:threshold spec) 4)]
          [:td.mono (fmt (:confidence_threshold spec) 2)]
          [:td [:span.badge (:on_low_confidence spec "abstain")]]
          [:td.mono (str (fmt (* 100.0 (or (:coverage ev) 0)) 1) "%")]
          [:td.mono (fmt (:accepted_f1 ev) 4)] [:td.mono (fmt (:accepted_accuracy ev) 4)]])]]]))

(defn- orth-row
  [r]
  ^{:key (:key r)}
  [:tr
   [:td.mono (:mode r)] [:td.mono (str (:accepted r) "/50")]
   [:td.mono (fmt (:train-ll r) 5)] [:td.mono (fmt (:test-ll r) 5)]
   [:td.mono (fmt (:train-roc r) 5)]
   [:td.mono (str (fmt (:test-roc r) 5) " (" (fmt (:best-test-roc r) 5) "@r" (:best-test-iter r) ")")]
   [:td.mono (fmt (:test-f1 r) 4)]
   [:td.mono (str (fmt (* 100.0 (or (:min-pres r) 0)) 2) "%")]
   [:td.mono (str (:regressions r) " / " (:gains r))] [:td.mono (fmt (:mean-orth r) 3)]])

(defn- orth-comparison-section
  [orth-data]
  (let [rows (pr/regime-summary-rows orth-data)]
    [:section.panel-card {:aria-label "Orthogonal Residual Overfit vs Val-Gated Comparison"}
     [:div.panel-header
      [:h2.panel-title "Orthogonal Residual APO: Train-Overfit vs Val-Gated (50 Iters)"]
      [:span.badge (if (seq rows) (str (count rows) " regimes") "Loading benchmark JSON...")]]
     (when (seq rows)
       [:div.table-container
        [:table.audit-table
         [:thead [:tr [:th "Regime"] [:th "Acc/50"] [:th "Train LL"] [:th "Test LL"]
                  [:th "Train AUC"] [:th "Test AUC (Best)"] [:th "Test F1"]
                  [:th "Min Preserved"] [:th "Reg / Gains"] [:th "Mean Orth"]]]
         (into [:tbody] (map orth-row rows))]])]))

(defn- reconstructed-policy-grid
  [policy rec]
  (let [{:keys [rubrics leaves]} (pr/judgment-entries policy)]
    [:div.panels-grid
     [:section.panel-card {:aria-label "Reconstructed Policy Judgments"}
      [:div.panel-header
       [:h2.panel-title (str "Policy v" (:version policy) " · Judgments DAG")]
       [:span.badge (str (count rubrics) " rubrics · " (count leaves) " leaves")]]
      [:div.schema-list (map rubric-card rubrics) (map leaf-judgment-card leaves)]]
     [:section.panel-card {:aria-label "Decision Modes and Policy JSON"}
      [:div.panel-header
       [:h2.panel-title "Decision Modes & Confidence Gates"]
       [:span.badge (str "Tree depth=" (get-in policy [:decisions :tree :max_depth])
                         " · nodes=" (count (get-in policy [:decisions :tree :nodes])))]]
      [modes-table policy rec]
      [:details.raw-json-details
       [:summary "Inspect Reconstructed Policy JSON (v" (:version policy) ")"]
       [:pre.raw-json-pre
        (.stringify js/JSON (clj->js (update-in policy [:decisions :tree] dissoc :nodes)) nil 2)]]]]))

(defn- replay-controller-card
  [bundle iters idx rec playing? on-set-iter on-toggle-play]
  (let [acc-iters (vec (keep #(when (:accepted %) (:iteration %)) iters))
        op (:operation rec)]
    [:section.panel-card {:aria-label "50-Iteration Policy Replay Controller"}
     [:div.panel-header
      [:h2.panel-title (str "Policy Replay v" idx " · " (:op op) " -> " (:target op))]
      [:span.badge {:class (if (:accepted rec) "badge-tp" "badge-fn")}
       (if (:accepted rec) "ACCEPTED" "REJECTED")]]
     [replay-controls-bar {:idx idx :n (count iters) :playing? playing?
                           :accepted-iters acc-iters :on-set-idx on-set-iter :on-toggle-play on-toggle-play}]
     [speed-and-metrics-strip bundle rec]
     [:div.sparkline-row
      [mini-sparkline "Val Log-Loss (v0..v50)" (mapv #(get-in % [:metrics :val :log_loss] 0) iters) idx "#22d3ee"]
      [mini-sparkline "Test ROC-AUC (v0..v50)" (mapv #(get-in % [:metrics :test :roc_auc] 0) iters) idx "#10b981"]]
     [:div.diff-grid [diff-block "Applied Version Diff" (:diff rec)]
      (when (:attempted_diff rec) [diff-block "Rejected Attempted Diff" (:attempted_diff rec)])]
     [flip-strip "Applied Test Flips:" (:flips_test rec)]
     (when-not (:accepted rec) [flip-strip "Attempted Test Flips:" (:attempted_flips_test rec)])]))

(defn- source-switcher-bar
  [replay-source has-prosocial? on-set-source]
  [:section.panel-card {:aria-label "Replay Dataset Switcher"}
   [:div.panel-header
    [:h2.panel-title "Policy Evolution Run Selector"]
    [:div.header-meta {:role "group" :aria-label "Policy evolution run"}
     [:button.btn {:type "button"
                   :class (when (= replay-source :prosocial) "btn-active")
                   :aria-pressed (= replay-source :prosocial)
                   :disabled (not has-prosocial?)
                   :on-click #(on-set-source :prosocial)}
      "Prosocial / Topic / Swear + 10-Iter Clusters (v50 -> v50')"]
     [:button.btn {:type "button"
                   :class (when (= replay-source :baseline) "btn-active")
                   :aria-pressed (= replay-source :baseline)
                   :on-click #(on-set-source :baseline)}
      "Baseline First-Principles Policy (v0 -> v50)"]]]])

(defn policy-replay-studio
  "Top-level Policy & 50-Iteration Replay Studio view."
  [{:keys [replay-bundle replay-source has-prosocial? replay-iter playing? orth-data
           snap-iter snap-split on-set-source on-set-iter on-toggle-play on-set-snap-iter on-set-snap-split]}]
  (if-not replay-bundle
    [:section.panel-card [:h2.panel-title "Policy & 50-Iteration Replay Studio"]
     [:p "Loading replay JSON bundle ..."]]
    (let [iters (:iterations replay-bundle)
          idx (pr/clamp-replay-iter replay-bundle replay-iter)
          rec (nth iters idx)
          pol (pr/reconstruct-policy-at replay-bundle idx)]
      [:div.replay-studio
       [source-switcher-bar replay-source has-prosocial? on-set-source]
       [replay-controller-card replay-bundle iters idx rec playing? on-set-iter on-toggle-play]
       [cluster-panel/cluster-snapshots-section
        {:bundle replay-bundle :snap-iter snap-iter :snap-split snap-split
         :on-set-iter on-set-snap-iter :on-set-split on-set-snap-split}]
       [cluster-panel/semantic-audit-slices-section {:bundle replay-bundle}]
       [reconstructed-policy-grid pol rec]
       [orth-comparison-section orth-data]])))
