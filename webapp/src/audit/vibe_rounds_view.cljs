(ns audit.vibe-rounds-view
  "Pure Reagent panels for the 10-dataset 20x20 Evidential + Vibe APO
   diagnostic report: clickable 10-dataset benchmark matrix, active-model
   4-way XGBoost comparison + SHA-256 provenance strip, and per-round
   20-slot parallel Vibe review table."
  (:require [audit.diag-core :as dc]
            [clojure.string :as str]))

(defn fetch-json!
  "Fetches JSON from `url`, calling `on-ok` or optional `on-err`."
  ([url on-ok] (fetch-json! url on-ok nil))
  ([url on-ok on-err]
   (when (exists? js/fetch)
     (-> (js/fetch url)
         (.then (fn [^js r]
                  (if (.-ok r)
                    (.json r)
                    (throw (js/Error. (str "HTTP " (.-status r) " · " url))))))
         (.then (fn [raw]
                  (when raw (on-ok (js->clj raw :keywordize-keys true)))))
         (.catch (fn [e]
                   (when on-err
                     (on-err (or (.-message e) "Fetch failed")))))))))

(defn ensure-diag-bundle!
  "Fetches and caches bundle `id` from `:diag-manifest` if not yet loaded."
  ([app-state id] (ensure-diag-bundle! app-state id nil))
  ([app-state id on-done]
   (let [s @app-state
         models (get-in s [:diag-manifest :models])
         entry (some #(when (= (:id %) id) %) models)]
     (when (and entry (nil? (get-in s [:diag-bundles id])))
       (swap! app-state assoc :diag-error nil)
       (fetch-json! (str "./" (:url entry))
                    (fn [bundle]
                      (swap! app-state
                             #(-> % (assoc-in [:diag-bundles id] bundle)
                                  (assoc :diag-error nil)))
                      (when on-done (on-done)))
                    #(swap! app-state assoc :diag-error %))))))

(defn- prefetch-rest! [app-state models skip-id]
  (doseq [{:keys [id]} models :when (and id (not= id skip-id))]
    (ensure-diag-bundle! app-state id)))

(defn load-diag-manifest!
  "Loads 10-dataset 20x20 manifest, active bundle first, then warm-caches rest."
  [app-state]
  (fetch-json!
   "./data/apo_20x20/manifest.json"
   (fn [manifest]
     (let [models (vec (:models manifest))
           cur (:diag-model-id @app-state)
           tid (or (when (some #(= (:id %) cur) models) cur)
                   (:id (first models)))]
       (swap! app-state assoc :diag-manifest manifest :diag-model-id tid)
       (when tid
         (ensure-diag-bundle! app-state tid
                              #(prefetch-rest! app-state models tid)))))
   #(swap! app-state assoc :diag-error %)))

(defn model-options
  "Builds [id title] options from 20x20 manifest plus any uploaded bundles."
  [manifest bundles]
  (let [ms (when (map? manifest) (:models manifest))
        base (mapv (fn [e] [(:id e) (or (:title e) (:id e))]) ms)
        seen (set (map first base))
        extra (for [[k b] (sort-by first bundles) :when (not (seen k))]
                [k (or (get-in b [:meta :title]) (name k))])]
    (into base extra)))

(defn fmt-delta
  "Formats signed delta (a - b) to `digits` decimals, or em-dash."
  [a b digits]
  (if (and (number? a) (number? b))
    (let [d (- (double a) (double b))]
      (str (when-not (neg? d) "+") (dc/fmt-num d digits)))
    "—"))

(defn slot-kv-pct
  "Computes provider KV prefix cache hit percentage for one Vibe slot."
  [slot]
  (let [inp (double (or (:input_tokens slot) 0))
        cached (double (or (:cached_input_tokens slot) 0))]
    (if (pos? inp) (* 100.0 (/ cached inp)) 0.0)))

(defn slot-target-label
  "Formats concise target label for a parallel Vibe slot proposal."
  [slot]
  (let [pp (:prompt_pair_id slot)
        tn (:target_node slot)
        tr (:target_rubric slot)
        op (:agg_op slot)
        t (:temperature slot)]
    (cond
      (seq pp) pp
      (and (seq tn) (number? t)) (str tn "@T=" t)
      (and (seq tr) (seq op)) (str tr "->" op)
      (seq tn) tn
      (seq tr) tr
      :else "—")))

(defn- cell-pair [m]
  (str (dc/fmt-num (:auc m) 4) " / " (dc/fmt-num (:f1 m) 4)))

(defn- beats-emb? [cand emb]
  (and (number? (:f1 cand)) (number? (:f1 emb)) (> (:f1 cand) (:f1 emb))))

(defn- row-select-attrs [id sel? on-select]
  {:role "button" :tab-index 0 :class (when sel? "row-selected")
   :style {:cursor "pointer"} :on-click #(on-select id)
   :on-key-down #(when (#{"Enter" " "} (.-key %))
                   (.preventDefault %) (on-select id))})

(defn- bench-row [{:keys [id n_iters summary]} active-id on-select]
  (let [{:keys [apo xgb_embeddings xgb_questions xgb_prompt_only
                vibe_reviews obs_verified obs_total kv_hit_pct cost_usd]}
        summary]
    [:tr (row-select-attrs id (= id active-id) on-select)
     [:td.mono id]
     [:td.mono (str n_iters " / " vibe_reviews)]
     [:td.mono (str obs_verified "/" obs_total)]
     [:td.mono {:class (when (beats-emb? apo xgb_embeddings) "badge-tp")}
      (cell-pair apo)]
     [:td.mono (cell-pair xgb_embeddings)]
     [:td.mono {:class (when (beats-emb? xgb_questions xgb_embeddings)
                         "badge-tp")}
      (cell-pair xgb_questions)]
     [:td.mono (cell-pair xgb_prompt_only)]
     [:td.mono (str (dc/fmt-num kv_hit_pct 1) "%")]
     [:td.mono (str "$" (dc/fmt-num cost_usd 2))]]))

(defn- bench-totals-row [t]
  [:tr {:style {:font-weight 700 :border-top "2px solid #5f6368"}}
   [:td.mono (str "MEAN (" (:n_datasets t) " datasets)")]
   [:td.mono (str (:total_rounds t) " / " (:total_reviews t))]
   [:td.mono (str (:total_obs_verified t) "/" (:total_obs_total t))]
   [:td.mono (cell-pair (:apo t))]
   [:td.mono (cell-pair (:xgb_embeddings t))]
   [:td.mono.badge-tp (cell-pair (:xgb_questions t))]
   [:td.mono (cell-pair (:xgb_prompt_only t))]
   [:td.mono (str (dc/fmt-num (:mean_kv_hit_pct t) 1) "%")]
   [:td.mono (str "$" (dc/fmt-num (:total_cost_usd t) 2))]])

(defn- totals-badges [t]
  [:div.header-meta
   [:span.badge.badge-tp
    (str "XGB-Q vs Emb: "
         (fmt-delta (get-in t [:xgb_questions :f1])
                    (get-in t [:xgb_embeddings :f1]) 4) " F1 · "
         (fmt-delta (get-in t [:xgb_questions :auc])
                    (get-in t [:xgb_embeddings :auc]) 4) " AUC")]
   [:span.badge.mono
    (str "Obs SHA-256: " (:total_obs_verified t) "/" (:total_obs_total t))]
   [:span.badge.mono
    (str "Live Vibe: " (:total_reviews t) " · KV "
         (dc/fmt-num (:mean_kv_hit_pct t) 1) "% · $"
         (dc/fmt-num (:total_cost_usd t) 2))]])

(defn- bench-table [models t active-id on-select]
  [:div.table-container {:style {:max-height "360px"}}
   [:table.audit-table
    [:thead
     [:tr [:th "Dataset"] [:th "Rnd/Rev"] [:th "Obs SHA-256"]
      [:th "APO AUC/F1"] [:th "XGB-Emb AUC/F1"] [:th "XGB-Q AUC/F1"]
      [:th "XGB-Prompt AUC/F1"] [:th "KV%"] [:th "Cost"]]]
    (into [:tbody]
          (concat (map #(with-meta [bench-row % active-id on-select]
                          {:key (:id %)}) models)
                  (when t [^{:key "totals"} [bench-totals-row t]])))]])

(defn benchmark-overview-panel
  "Renders clickable 10-dataset 20x20 APO vs XGBoost comparison leaderboard."
  [manifest active-id on-select]
  (when-let [models (seq (:models manifest))]
    (let [t (:totals manifest)]
      [:section.panel-card {:aria-label "10-Dataset 20x20 Benchmark Matrix"}
       [:div.panel-header
        [:h2.panel-title
         (or (:title manifest) "10-Dataset 20x20 Benchmark Matrix")]
        (when t [totals-badges t])]
       [bench-table models t active-id on-select]])))

(defn- bench-card-box [label sub auc f1 n-feat cls]
  [:div.metric-box
   [:div.metric-label (str label (when n-feat (str " (" n-feat "d)")))]
   [:div.metric-val {:class cls}
    (str (dc/fmt-num auc 4) " / " (dc/fmt-num f1 4))]
   [:div.diag-muted sub]])

(defn- xgb-prov-badges [obs vc]
  [:div.header-meta
   (when obs
     [:span.badge.badge-tp
      (str "Obs SHA-256: " (:reviewed_obs_hash_verified obs) "/"
           (:reviewed_obs_total obs))])
   (when vc
     [:span.badge.mono
      (str "Vibe: " (:live_vibe_calls vc) " live · KV "
           (dc/fmt-num (:provider_cache_hit_pct vc) 1) "% · $"
           (dc/fmt-num (:total_cost_usd vc) 2))])])

(defn- xgb-metrics-strip [m xb]
  (let [xe (get-in xb [:xgb_embeddings :test])
        xq (get-in xb [:xgb_questions :test])
        xp (get-in xb [:xgb_prompt_only :test])]
    [:div.metrics-strip
     [bench-card-box "APO + Vibe" "Interpretable Policy"
      (:test_auc m) (:test_f1 m) (:final_nodes m) nil]
     [bench-card-box "XGB-Embeddings" "Raw Dense Vectors"
      (:roc_auc xe) (:f1 xe) (get-in xb [:xgb_embeddings :n_features]) nil]
     [bench-card-box "XGB-Questions" "Policy Question Outputs"
      (:roc_auc xq) (:f1 xq) (get-in xb [:xgb_questions :n_features])
      (when (and (:f1 xq) (:f1 xe) (> (:f1 xq) (:f1 xe))) "badge-tp")]
     [bench-card-box "XGB-PromptOnly" "Zero-Shot (p,r) Prompts"
      (:roc_auc xp) (:f1 xp)
      (get-in xb [:xgb_prompt_only :n_features]) nil]]))

(defn xgb-benchmark-card
  "Displays active model 4-way APO vs XGBoost strip + SHA-256 & KV telemetry."
  [view]
  (let [xb (:xgb_benchmarks view)
        m (:meta view)
        obs (:obs_verification m)
        vc (:vibe_cache_summary m)]
    (when (or xb obs vc)
      [:section.panel-card
       {:aria-label "Dual-XGBoost Benchmark and Provenance"}
       [:div.panel-header
        [:h2.panel-title "APO vs Dual-XGBoost · Provenance & KV Telemetry"]
        [xgb-prov-badges obs vc]]
       [xgb-metrics-strip m xb]])))

(defn compact-cited-ids
  "Formats cited native IDs concisely for table cells (strips train prefix)."
  [ids]
  (let [short (map #(str/replace (str %) #"^[^:]+:train:" "#") (take 2 ids))
        extra (- (count ids) (count short))]
    (if (seq short)
      (str (str/join ", " short) (when (pos? extra) (str " +" extra)))
      "—")))

(defn- slot-table-row [slot win-slot]
  (let [win? (= (:slot_idx slot) win-slot)
        wrap {:white-space "normal" :word-break "break-word"}]
    [:tr {:class (when win? "row-selected")}
     [:td.mono (str "s" (when (< (:slot_idx slot) 10) "0")
                    (:slot_idx slot) (when win? " *"))]
     [:td [:span.badge {:class (if (= "live_vibe" (:cache_source slot))
                                 "badge-tp" "badge-fn")}
           (or (:cache_source slot) "—")]]
     [:td.mono {:style (assoc wrap :max-width "165px")}
      (or (:action slot) "—")]
     [:td.mono {:style (assoc wrap :max-width "210px")}
      (slot-target-label slot)]
     [:td.mono (str (dc/fmt-num (slot-kv-pct slot) 1) "%")]
     [:td.mono {:style (assoc wrap :max-width "135px")}
      (compact-cited-ids (:cited_native_ids slot))]
     [:td {:style (assoc wrap :min-width "260px")}
      (or (:rationale slot) "—")]]))

(defn- round-summary-bar [it rs win-slot]
  [:div.header-meta.diag-mb
   [:h3.diag-subhead
    (str "20-Slot Parallel Vibe Reviews (Round #"
         (or (:round_idx rs) (:iteration it)) ")")]
   (when rs
     [:span.badge.badge-tp
      (str (:n_live_or_cached rs) "/" (:n_reviews rs) " live")])
   (when rs
     [:span.badge.mono (str (:n_unique_proposals rs) " unique edits")])
   (when (number? win-slot)
     [:span.badge.badge-tp (str "Winner: slot #" win-slot)])
   (when rs
     [:span.badge.mono
      (str "KV " (dc/fmt-num (:kv_hit_pct rs) 1) "% · $"
           (dc/fmt-num (:cost_usd rs) 4))])])

(defn round-reviews-panel
  "Renders 20-slot parallel Vibe review summary and proposal table per round."
  [it]
  (when-let [slots (seq (:round_reviews it))]
    (let [rs (:round_summary it)
          win-slot (:winner_slot rs)]
      [:div.diag-subblock.diag-mt
       [round-summary-bar it rs win-slot]
       [:div.table-container {:style {:max-height "320px"}}
        [:table.audit-table {:style {:table-layout "auto" :width "100%"}}
         [:thead
          [:tr [:th "Slot"] [:th "Source"] [:th "Action"] [:th "Target"]
           [:th "KV%"] [:th "Cited"] [:th "Rationale"]]]
         (into [:tbody]
               (for [s slots]
                 ^{:key (:slot_idx s)} [slot-table-row s win-slot]))]]])))
