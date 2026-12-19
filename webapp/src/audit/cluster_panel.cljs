(ns audit.cluster-panel
  "Interactive 10-Iteration FN/FP Topic Cluster Snapshots & Semantic Audit Slices
   (Swear-Intensifier Polarity + Societally Favored vs Antisocial Intent)."
  (:require [audit.nav-select :as nav]
            [audit.policy-replay :as pr]))

(defn- fmt
  [v digits]
  (if (number? v) (.toFixed (double v) digits) "—"))

(defn- cluster-example-row
  [ex]
  ^{:key (:idx ex)}
  [:div.cluster-ex-row
   [:span.mono.badge (str "p=" (fmt (:prob ex) 2))]
   [:span.cluster-ex-text (:text ex)]])

(defn- cluster-card
  [kind cl]
  ^{:key (str kind "-" (:cluster_id cl))}
  [:article.schema-card
   [:div.schema-card-head
    [:span.badge {:class (if (= kind :fp) "badge-fp" "badge-fn")}
     (pr/topic-label (:topic cl))]
    [:div.header-meta
     [:span.badge.mono (str (:size cl) " (" (fmt (:share_pct cl) 1) "%)")]
     [:span.badge.mono (str "LL=" (fmt (:mean_log_loss cl) 3))]
     [:span.badge.mono (str "cos=" (fmt (:topic_cos cl) 2))]]]
   [:div.header-meta
    [:span.metric-label "Keywords:"]
    (for [kw (:keywords cl)] ^{:key kw} [:span.badge.mono kw])]
   [:div.header-meta
    [:span.metric-label "Co-emotions:"]
    (for [em (:top_emotions cl)]
      ^{:key (:label em)}
      [:span.badge (str (:label em) " " (fmt (:pct em) 0) "%")])]
   [:div.cluster-examples (map cluster-example-row (take 2 (:examples cl)))]])

(defn- cluster-column
  [title kind total clusters]
  [:div.cluster-col
   [:div.panel-header
    [:h3.panel-title title]
    [:span.badge {:class (if (= kind :fp) "badge-fp" "badge-fn")}
     (str total " errors · " (count clusters) " clusters")]]
   (if (seq clusters)
     [:div.schema-list (map #(cluster-card kind %) clusters)]
     [:p.mono {:style {:color "var(--text-muted)"}} "No error clusters in this slice."])])

(defn- snapshot-controls
  [iters cur-iter cur-split on-set-iter on-set-split]
  [:div.header-meta
   [nav/adaptive-choice
    {:id "cluster-iter-select"
     :label "Snapshot"
     :aria-label "Select cluster snapshot iteration"
     :options (mapv (fn [k] [k (str "iter " k)]) iters)
     :value cur-iter
     :on-change on-set-iter}]
   [:div.header-meta {:role "group" :aria-label "Cluster snapshot split"}
    [:button.btn {:type "button"
                  :class (when (= cur-split :test) "btn-active")
                  :aria-pressed (= cur-split :test)
                  :on-click #(on-set-split :test)} "Test Audit"]
    [:button.btn {:type "button"
                  :class (when (= cur-split :train) "btn-active")
                  :aria-pressed (= cur-split :train)
                  :on-click #(on-set-split :train)} "Train Discovery"]]])

(defn cluster-snapshots-section
  "Renders 10-iteration FN/FP topic cluster snapshots side-by-side."
  [{:keys [bundle snap-iter snap-split on-set-iter on-set-split]}]
  (let [iters (pr/snapshot-iterations bundle)
        snap (pr/snapshot-at-iter bundle snap-iter snap-split)]
    (when snap
      [:section.panel-card {:aria-label "10-Iteration FN and FP Topic Cluster Snapshots"}
       [:div.panel-header
        [:h2.panel-title (str "FN / FP Topic Cluster Snapshot · Iter " (:iteration snap))]
        [snapshot-controls iters (:iteration snap) snap-split on-set-iter on-set-split]]
       [:div.panels-grid
        [cluster-column "False Positives (FP) by Topic" :fp (:n_fp snap) (:fp_clusters snap)]
        [cluster-column "False Negatives (FN) by Topic" :fn (:n_fn snap) (:fn_clusters snap)]]])))

(defn- slice-example-card
  [ex score-keys]
  ^{:key (:test_idx ex)}
  [:article.schema-card
   [:div.schema-card-head
    [:span.badge {:class (if (= 1 (:y_true ex)) "badge-tp" "badge-fp")}
     (if (= 1 (:y_true ex)) "Gold Anger" "Non-Anger")]
    [:div.header-meta
     [:span.badge.mono (str "P(anger)=" (fmt (:p_anger ex) 3))]
     (for [[k lbl] score-keys
           :let [v (get-in ex [:scores k])]]
       ^{:key k}
       [:span.badge.mono (str lbl "=" (fmt v 2))])]]
   [:div.schema-question (:text ex)]
   [:div.header-meta
    (for [em (:emotions ex)] ^{:key em} [:span.badge em])]])

(defn- swear-audit-card
  [sw]
  [:section.panel-card {:aria-label "Swear-Word + Adjective Polarity Audit"}
   [:div.panel-header
    [:h2.panel-title "Swear + Adjective Amplitude & Polarity (Test)"]
    [:span.badge (str (:n_swear_test_docs sw) " swear docs · "
                      (fmt (* 100.0 (or (:swear_anger_rate sw) 0)) 1) "% anger")]]
   [:div.metric-label "Positive Swear Intensifiers (e.g. fucking awesome/hilarious)"]
   [:div.schema-list
    (map #(slice-example-card % [[:q_swear_adj_positive_polarity "pos"]
                                 [:q_swear_adj_hostile_amplifier "hostile"]])
         (take 3 (:positive_swear_examples sw)))]
   [:div.metric-label {:style {:margin-top "0.6rem"}}
    "Disgust Amplifiers (e.g. fucking disgusting/gross) vs Hostile Rage"]
   [:div.schema-list
    (map #(slice-example-card % [[:q_swear_adj_disgust_amplifier "disgust"]
                                 [:q_swear_adj_hostile_amplifier "hostile"]])
         (take 3 (:disgust_swear_examples sw)))]])

(defn- prosocial-audit-card
  [ps]
  [:section.panel-card {:aria-label "Societally Favored vs Antisocial Intent Audit"}
   [:div.panel-header
    [:h2.panel-title "Societally Favored Outrage vs Antisocial Hostility"]
    [:span.badge (str (:n_high_anger_candidates ps) " high-anger candidates")]]
   [:div.metric-label "Societally Favored Moral Outrage (Prosocial / Defending Victims)"]
   [:div.schema-list
    (map #(slice-example-card % [[:q_intent_societally_favored "favored"]
                                 [:rubric_prosocial_vs_antisocial "prosocial"]])
         (take 3 (:societally_favored_outrage ps)))]
   [:div.metric-label {:style {:margin-top "0.6rem"}}
    "Antisocial Hostility / Bullying / Cruelty"]
   [:div.schema-list
    (map #(slice-example-card % [[:q_stance_antisocial_harm "antisocial"]
                                 [:rubric_prosocial_vs_antisocial "prosocial"]])
         (take 3 (:antisocial_hostility ps)))]])

(defn semantic-audit-slices-section
  "Renders Swear-Intensifier Polarity and Prosocial-vs-Antisocial test audit slices."
  [{:keys [bundle]}]
  (when-let [slices (:semantic_audit_slices bundle)]
    [:div.panels-grid
     [swear-audit-card (:swear_intensifier_audit slices)]
     [prosocial-audit-card (:prosocial_vs_antisocial_audit slices)]]))
