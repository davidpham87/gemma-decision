(ns audit.ga-diagnostics-panel
  "Interactive GA Evolution (v50+), Parallel Throughput, 1-Minimal Subset
   Reduction, 25-Flip LOO Node Importance & Counterfactuals, and 2x2
   (High/Low Confidence x Choice+/Choice-) Node Diagnostics panel.")

(defn- fmt
  [v digits]
  (if (number? v) (.toFixed (double v) digits) "—"))

(defn- metric-box
  [label val]
  [:div.metric-box [:div.metric-label label] [:div.metric-val val]])

(defn- ga-throughput-banner
  [ga]
  (let [m (:meta ga)
        tb (:throughput_benchmark ga)
        t0 (get-in ga [:baseline_v50_metrics :test])
        tf (get-in ga [:final_ga_metrics :test])]
    [:section.panel-card {:aria-label "GA Throughput and Metrics Summary"}
     [:div.panel-header
      [:h2.panel-title (str "GA Continuation v" (:start_version m) " -> v" (:final_version m)
                            " · Parallel Multi-Subset Evolution")]
      [:span.badge.badge-tp (str (:n_accepted_generations m) "/" (:n_generations m) " gens accepted")]]
     [:div.metrics-strip
      [metric-box "Throughput" (str (fmt (:overall_genomes_per_sec tb) 1) " gen/s")]
      [metric-box "Parallel Speedup" (str (fmt (:parallel_speedup_x tb) 2) "x (" (:total_genomes_evaluated m) " genomes)")]
      [metric-box "Cumulative Flips" (str (:cumulative_test_flips m) " (25+ @g" (or (:flip_audit_trigger_gen m) "end") ")")]
      [metric-box "Test ROC-AUC" (str (fmt (:roc_auc t0) 5) " -> " (fmt (:roc_auc tf) 5))]
      [metric-box "Test Log-Loss" (str (fmt (:log_loss t0) 5) " -> " (fmt (:log_loss tf) 5))]
      [metric-box "Test F1" (str (fmt (:f1 t0) 4) " -> " (fmt (:f1 tf) 4))]]]))

(defn- ga-gen-row
  [g]
  ^{:key (:generation g)}
  [:tr
   [:td.mono (str "g" (:generation g) " (v" (:version g) ")")]
   [:td [:span.badge {:class (if (:accepted g) "badge-tp" "badge-fn")}
         (if (:accepted g) "ACCEPT" "SKIP")]]
   [:td.mono (str (count (:raw_winner_edits g)) " -> " (count (:reduced_edits g)))]
   [:td.mono (if (seq (:reduced_edits g)) (apply str (interpose ", " (:reduced_edits g))) "—")]
   [:td.mono (if (seq (:pruned_hitchhikers g)) (apply str (interpose ", " (:pruned_hitchhikers g))) "none")]
   [:td.mono (str (:n_test_flips g) " (cum " (:cumulative_test_flips g) ")")]
   [:td.mono (fmt (get-in g [:metrics :test :roc_auc]) 5)]
   [:td.mono (str (fmt (:parallel_eval_ms g) 0) "ms")]])

(defn- ga-generations-section
  [ga]
  [:section.panel-card {:aria-label "GA Generations and Delta-Debugging Reduction"}
   [:div.panel-header
    [:h2.panel-title "GA Multi-Mutation Generations & 1-Minimal Subset Reduction"]
    [:span.badge "Delta-debugging prunes hitchhikers & attributes flips"]]
   [:div.table-container
    [:table.audit-table
     [:thead [:tr [:th "Gen"] [:th "Status"] [:th "Bundle->Min"] [:th "Causal Edits"]
              [:th "Pruned Hitchhikers"] [:th "Test Flips"] [:th "Test AUC"] [:th "Par Time"]]]
     (into [:tbody] (map ga-gen-row (:generations ga)))]]])

(defn- loo-node-row
  [r sel-id on-select]
  ^{:key (:node_id r)}
  [:tr {:class (when (= (:node_id r) sel-id) "row-selected")
        :on-click #(on-select (:node_id r))}
   [:td.mono (str "#" (:importance_rank r))]
   [:td.mono (:node_id r)]
   [:td [:span.badge (:kind r)]]
   [:td.mono (fmt (:delta_test_log_loss r) 5)]
   [:td.mono (fmt (:delta_test_roc_auc r) 5)]
   [:td.mono (str (:n_counterfactual_flips_test r)
                  " (+" (:rescued_by_node r) "/-" (:hurt_by_node r) ")")]])

(defn- loo-ranking-card
  [loo audit-view sel-id on-select on-set-view]
  [:section.panel-card {:aria-label "LOO Node Importance Ranking"}
   [:div.panel-header
    [:h2.panel-title "Node Importance & Counterfactual Flips (LOO)"]
    [:div.header-meta {:role "group" :aria-label "LOO audit view"}
     [:button.btn {:type "button"
                   :class (when (= audit-view :at25) "btn-active")
                   :aria-pressed (= audit-view :at25)
                   :on-click #(on-set-view :at25)} "At 25+ Flips"]
     [:button.btn {:type "button"
                   :class (when (= audit-view :final) "btn-active")
                   :aria-pressed (= audit-view :final)
                   :on-click #(on-set-view :final)} "Final Policy"]]]
   [:div.table-container {:style {:max-height "430px"}}
    [:table.audit-table
     [:thead [:tr [:th "Rank"] [:th "Node"] [:th "Kind"] [:th "dTestLL"] [:th "dAUC"] [:th "CF Flips (+Resc/-Hurt)"]]]
     (into [:tbody] (map #(loo-node-row % sel-id on-select) (:nodes loo)))]]])

(defn- quad-example-item
  [ex]
  ^{:key (:test_idx ex)}
  [:div.cluster-ex-row
   [:span.badge {:class (if (= 1 (:y_true ex)) "badge-tp" "badge-fp")}
    (if (= 1 (:y_true ex)) "Anger" "Non")]
   [:span.mono.badge (str "s=" (fmt (:node_score ex) 2) " c=" (fmt (:node_conf ex) 2))]
   [:span.cluster-ex-text (:text ex)]])

(defn- quadrant-box
  [title q tone-cls]
  [:article.schema-card
   [:div.schema-card-head
    [:span.badge {:class tone-cls} title]
    [:div.header-meta
     [:span.badge.mono (str (:count q) " (" (fmt (:share_pct q) 1) "%)")]
     [:span.badge.mono (str "Anger " (fmt (* 100.0 (or (:gold_anger_rate q) 0)) 1) "%")]
     [:span.badge.mono (str "FP:" (:fp_count q) " FN:" (:fn_count q))]]]
   [:div.mono {:style {:font-size "0.74rem" :color "var(--text-muted)"}}
    (str "mean score=" (fmt (:mean_score q) 3) " · mean conf=" (fmt (:mean_conf q) 3)
         " · acc=" (fmt (* 100.0 (or (:accuracy q) 0)) 1) "%")]
   [:div.cluster-examples (map quad-example-item (take 2 (:examples q)))]])

(defn- cf-example-card
  [ex]
  ^{:key (:test_idx ex)}
  [:div.cluster-ex-row
   [:span.badge {:class (if (= (:impact ex) "rescued_by_node") "badge-tp" "badge-fn")}
    (:flip_if_removed ex)]
   [:span.mono.badge (str "p:" (fmt (:p_with_node ex) 2) "->" (fmt (:p_without_node ex) 2))]
   [:span.cluster-ex-text (:text ex)]])

(defn- cf-examples-block
  [node-id loo-row]
  [:<>
   [:div.metric-label {:style {:margin-top "0.55rem"}}
    (str "Counterfactual Flips If '" node-id "' Were Absent ("
         (:n_counterfactual_flips_test loo-row 0) " test flips):")]
   [:div.cluster-examples
    (if (seq (:counterfactual_examples loo-row))
      (map cf-example-card (take 5 (:counterfactual_examples loo-row)))
      [:p.mono {:style {:color "var(--text-muted)"}} "No binary test flips when this node is removed."])]])

(defn- node-diagnosis-detail
  [diag loo-row]
  (let [qs (:quadrants diag)]
    [:section.panel-card {:aria-label "Per-Node 2x2 Choice x Confidence Diagnosis"}
     [:div.panel-header
      [:h2.panel-title (str "Node Diagnosis · " (:node_id diag))]
      [:span.badge.mono (str "mid=" (fmt (:midpoint diag) 3) " · " (:kind diag))]]
     [:div.schema-question (:question diag)]
     [:div.mono {:style {:font-size "0.74rem" :color "var(--text-muted)"}}
      (str "Choice (+): " (:choice_pos_label diag) "  |  Choice (-): " (:choice_neg_label diag))]
     [:div.diff-grid
      [quadrant-box "Choice (+) · High Conf" (:pos_high_conf qs) "badge-tp"]
      [quadrant-box "Choice (-) · High Conf" (:neg_high_conf qs) "badge-flip"]
      [quadrant-box "Choice (+) · Low Conf" (:pos_low_conf qs) "badge-fp"]
      [quadrant-box "Choice (-) · Low Conf" (:neg_low_conf qs) "badge-fn"]]
     [cf-examples-block (:node_id diag) loo-row]]))

(defn ga-diagnostics-studio
  "Top-level GA Evolution, LOO Counterfactuals & 2x2 Node Diagnostics view."
  [{:keys [ga-data selected-node audit-view on-select-node on-set-audit-view]}]
  (if-not ga-data
    [:section.panel-card [:h2.panel-title "GA Evolution & Node Diagnostics"]
     [:p "Loading ./data/goemotions_ga_continuation.json ..."]]
    (let [loo (if (= audit-view :at25) (:loo_audit_at_25_flips ga-data) (:loo_audit_final ga-data))
          nodes (:nodes loo)
          sel-id (or selected-node (:node_id (first nodes)))
          loo-row (or (some #(when (= (:node_id %) sel-id) %) nodes) (first nodes))
          diags (:node_diagnostics ga-data)
          diag (or (some #(when (= (:node_id %) sel-id) %) diags) (first diags))]
      [:div.replay-studio
       [ga-throughput-banner ga-data]
       [ga-generations-section ga-data]
       [:div.panels-grid
        [loo-ranking-card loo audit-view sel-id on-select-node on-set-audit-view]
        (when diag [node-diagnosis-detail diag loo-row])]])))
